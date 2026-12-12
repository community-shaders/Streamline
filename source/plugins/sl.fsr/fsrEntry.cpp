/*
* Community Shaders sl.fsr plugin — AMD FidelityFX FSR3 upscaling ONLY (feature kFeatureFSR).
*
* Drives FFX-API through Streamline's evaluate mechanism: amd_fidelityfx_vk.dll on a Vulkan device (DXVK's, or a native one),
* amd_fidelityfx_dx12.dll on a D3D12 device. On D3D12 the plugin hands FFX each image in the state its tag names, and FFX's own
* backend moves what it needs and back, so the plugin records no barriers there.
* The host tags ScalingInputColor / ScalingOutputColor / Depth / MotionVectors + sets common Constants
* (jitter, camera) and calls slEvaluateFeature(kFeatureFSR); fsrEndEvaluation records ffxDispatch(upscale)
* onto the SL-provided command buffer. FSR3 FRAME GENERATION lives in a SEPARATE, independently-loadable
* plugin (kFeatureFSR_G / sl.fsr_g), a structural twin of sl.dlss_g — see source/plugins/sl.fsr_g.
*/

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <map>
#include <mutex>
#include <vector>

#include "include/sl.h"
#include "include/sl_consts.h"
#include "source/core/sl.api/internal.h"
#include "source/core/sl.log/log.h"
#include "source/core/sl.plugin/plugin.h"
#include "source/core/sl.param/parameters.h"
#include "source/platforms/sl.chi/compute.h"
#include "source/plugins/sl.fsr/versions.h"
#include "source/plugins/sl.common/commonInterface.h"
#include "external/json/include/nlohmann/json.hpp"
#include "_artifacts/json/fsr_json.h"
#include "_artifacts/gitVersion.h"

#include "include/sl_fsr.h"

// FFX-API (descriptor structs for the prebuilt amd_fidelityfx_vk.dll, resolved at runtime). FFX now
// lives inside the fork under external/fidelityfx-sdk.
#include "ffx_api/ffx_api.h"
#include "ffx_api/ffx_api_loader.h"
#include "ffx_api/ffx_upscale.h"
#include "ffx_api/vk/ffx_api_vk.h"
#include "source/plugins/sl.fsr/fsrDX12.h"

using json = nlohmann::json;

namespace sl
{
namespace fsr
{
struct FSRContext
{
    SL_PLUGIN_CONTEXT_CREATE_DESTROY(FSRContext);
    void onCreateContext() {};
    void onDestroyContext() {};

    common::PFunRegisterEvaluateCallbacks* registerEvaluateCallbacks{};
    RenderAPI platform = RenderAPI::eVulkan;
    chi::ICompute* compute{};

    // FFX-API runtime.
    HMODULE ffxModule = nullptr;
    ffxFunctions ffxApi{};
    ffxContext upscaleContext = nullptr;
    uint32_t ctxRenderW = 0, ctxRenderH = 0, ctxDisplayW = 0, ctxDisplayH = 0;
    bool ctxColorHDR = false;
    bool dispatchFaulted = false;
    // Replaced contexts and the frame they were replaced on. Frames still in flight may run them.
    std::vector<std::pair<ffxContext, uint32_t>> retiredContexts;

    // Resolved device functions for the FFX backend + our barriers.
    PFN_vkGetDeviceProcAddr realDeviceProcAddr = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;

    std::mutex optionsMutex;
    std::map<uint32_t, FSROptions> upscaleOptions;
    int64_t upscaleLastQpc = 0;              // QPC of the last upscale dispatch, for real frameTimeDelta
};
}

void updateEmbeddedJSON(json& config);

static std::string JSON = std::string(fsr_json, &fsr_json[fsr_json_len]);

SL_PLUGIN_DEFINE("sl.fsr", Version(VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH), Version(0, 0, 1), JSON.c_str(), updateEmbeddedJSON, fsr, FSRContext)

namespace
{
// Skyrim world units -> meters, for FFX's depth-based reactive/reprojection heuristics (~70 units/m).
// Shared by the upscale and FG-prepare dispatches so both describe the scene at the same scale.
constexpr float kSkyrimViewSpaceToMeters = 0.01428222656f;

// --- DXVK ⇄ unmodified prebuilt-FFX VK backend shim (ported from CS FidelityFX.cpp) -------------
// The stock amd_fidelityfx_vk.dll calls two functions that resolve to NULL on DXVK without null-checks:
//   vkGetBufferMemoryRequirements2KHR (DXVK promoted it to core, dropped the KHR alias) and
//   vkCmdWriteBufferMarker(2)AMD (DXVK enumerates VK_AMD_buffer_marker but leaves the entries NULL).
// Route the first to the core entry; stub the markers to a no-op so the UNMODIFIED DLL runs on DXVK.
PFN_vkGetDeviceProcAddr g_realDeviceProcAddr = nullptr;

VKAPI_ATTR void VKAPI_CALL Noop_vkCmdWriteBufferMarker(
    VkCommandBuffer, VkPipelineStageFlagBits, VkBuffer, VkDeviceSize, uint32_t) {}

// Frames a replaced context or an image view FFX destroyed is kept: the host's frames in flight plus 4 frames of margin.
constexpr uint32_t kRetireFrames = kFSRHostFramesInFlight + 4;

// FFX's backend keeps a ring of FFX_MAX_QUEUED_FRAMES (4) frames of image views and, while it records frame N, destroys those of
// frame N - 3. The GPU may still run that frame, so the views are destroyed kRetireFrames evaluated frames later. Evaluated frames
// are counted, not the host's frame ids: ids can skip, and a frame without an evaluate only keeps the views longer. The plugin sees
// no fence or timeline of the host's, so the count is what makes this safe, and it holds while the host keeps to
// kFSRHostFramesInFlight.
struct RetiredView { VkDevice device; VkImageView view; uint32_t evaluated; };
PFN_vkDestroyImageView g_realDestroyImageView = nullptr;
std::mutex g_retiredViewsMutex;
std::vector<RetiredView> g_retiredViews;
uint32_t g_evaluatedFrames = 0;
uint32_t g_lastEvaluatedId = UINT32_MAX;
bool g_destroyViewsNow = false;  // Inside DestroyContext: no frame in flight runs the context any more.

VKAPI_ATTR void VKAPI_CALL Retire_vkDestroyImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks*)
{
    if (view == VK_NULL_HANDLE)
        return;
    std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
    if (g_destroyViewsNow)
        g_realDestroyImageView(device, view, nullptr);
    else
        g_retiredViews.push_back({ device, view, g_evaluatedFrames });
}

// Destroys the retired views no frame in flight can still use. All of them when all is set (shutdown).
void destroyRetiredViews(bool all)
{
    std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
    auto keep = g_retiredViews.begin();
    for (const RetiredView& entry : g_retiredViews) {
        if (!all && g_evaluatedFrames - entry.evaluated < kRetireFrames)
            *keep++ = entry;
        else
            g_realDestroyImageView(entry.device, entry.view, nullptr);
    }
    g_retiredViews.erase(keep, g_retiredViews.end());
}

// Counts the frame with this id once, however many viewports evaluate in it, then destroys the views that are old enough.
void beginEvaluatedFrame(uint32_t id)
{
    if (id == g_lastEvaluatedId)
        return;
    g_lastEvaluatedId = id;
    {
        std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
        ++g_evaluatedFrames;
    }
    destroyRetiredViews(false);
}

// Destroys a context whose frames the GPU has finished, its image views at once.
ffxReturnCode_t destroyContext(fsr::FSRContext& ctx, ffxContext* context)
{
    const auto setNow = [](bool now) {
        std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
        g_destroyViewsNow = now;
    };
    setNow(true);
    const ffxReturnCode_t rc = ctx.ffxApi.DestroyContext(context, nullptr);
    setNow(false);
    return rc;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL DxvkFfxGetDeviceProcAddr(VkDevice device, const char* pName)
{
    if (!pName || !g_realDeviceProcAddr)
        return nullptr;
    if (std::strcmp(pName, "vkGetBufferMemoryRequirements2KHR") == 0) {
        if (auto p = g_realDeviceProcAddr(device, "vkGetBufferMemoryRequirements2KHR"))
            return p;
        return g_realDeviceProcAddr(device, "vkGetBufferMemoryRequirements2");
    }
    if (std::strcmp(pName, "vkCmdWriteBufferMarkerAMD") == 0 ||
        std::strcmp(pName, "vkCmdWriteBufferMarker2AMD") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&Noop_vkCmdWriteBufferMarker);
    if (std::strcmp(pName, "vkDestroyImageView") == 0) {
        g_realDestroyImageView = reinterpret_cast<PFN_vkDestroyImageView>(g_realDeviceProcAddr(device, pName));
        return g_realDestroyImageView ? reinterpret_cast<PFN_vkVoidFunction>(&Retire_vkDestroyImageView) : nullptr;
    }
    return g_realDeviceProcAddr(device, pName);
}

// SEH-guarded FFX calls — kept in their OWN functions so __try has no C++ objects requiring unwinding
// (C2712). The stock FFX DLL can access-violate on DXVK; latch the feature off instead of crashing.
ffxReturnCode_t ffxCreateContextSEH(ffxFunctions& api, ffxContext* context, ffxCreateContextDescHeader* desc)
{
    __try { return api.CreateContext(context, desc, nullptr); }
    __except (EXCEPTION_EXECUTE_HANDLER) { return (ffxReturnCode_t)0xFFFFFFFF; }
}
ffxReturnCode_t ffxDispatchSEH(ffxFunctions& api, ffxContext* context, ffxDispatchDescHeader* desc)
{
    __try { return api.Dispatch(context, desc); }
    __except (EXCEPTION_EXECUTE_HANDLER) { return (ffxReturnCode_t)0xFFFFFFFF; }
}

VkImageLayout ffxStateToLayout(uint32_t state)
{
    switch (state) {
        case FFX_API_RESOURCE_STATE_UNORDERED_ACCESS:
        case FFX_API_RESOURCE_STATE_COMMON:
            return VK_IMAGE_LAYOUT_GENERAL;
        case FFX_API_RESOURCE_STATE_COPY_SRC:
            return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case FFX_API_RESOURCE_STATE_COPY_DEST:
            return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        default:
            return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

std::wstring getPluginDir()
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&getPluginDir), &self);
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(self, path, MAX_PATH);
    std::wstring p = path;
    auto slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : p.substr(0, slash);
}

// Record a layout transition for one image on the SL command buffer; returns the old layout to restore.
struct Barrier { VkImage image; VkImageLayout oldLayout; VkImageLayout newLayout; VkImageAspectFlags aspect; };

void recordBarrier(fsr::FSRContext& ctx, VkCommandBuffer cmd, const Barrier& b)
{
    if (b.oldLayout == b.newLayout || !ctx.vkCmdPipelineBarrier)
        return;
    VkImageMemoryBarrier mb{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    mb.oldLayout = b.oldLayout;
    mb.newLayout = b.newLayout;
    mb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    mb.image = b.image;
    mb.subresourceRange = { b.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS };
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &mb);
}

// Build a VkImageCreateInfo from an SL resource description so ffxApiGetImageResourceDescriptionVK works.
VkImageCreateInfo imageInfoFromDesc(const chi::ResourceDescription& desc)
{
    VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = (VkFormat)desc.nativeFormat;
    info.extent = { desc.width, desc.height, 1 };
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // A depth image cannot be a storage image. Claiming storage would make FFX treat it as a UAV.
    if (!ffxApiIsDepthFormat(info.format))
        info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    return info;
}

bool loadFFX(fsr::FSRContext& ctx)
{
    if (ctx.ffxModule)
        return true;
    const wchar_t* name = ctx.platform == RenderAPI::eD3D12 ? L"amd_fidelityfx_dx12.dll" : L"amd_fidelityfx_vk.dll";
    std::wstring dll = getPluginDir() + L"\\" + name;
    ctx.ffxModule = LoadLibraryExW(dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!ctx.ffxModule) {
        SL_LOG_WARN("sl.fsr: %S not found next to the plugin — FSR disabled", name);
        return false;
    }
    ffxLoadFunctions(&ctx.ffxApi, ctx.ffxModule);
    if (!ctx.ffxApi.CreateContext || !ctx.ffxApi.DestroyContext || !ctx.ffxApi.Configure || !ctx.ffxApi.Dispatch) {
        SL_LOG_ERROR("sl.fsr: %S missing FFX-API entry points", name);
        FreeLibrary(ctx.ffxModule);
        ctx.ffxModule = nullptr;
        return false;
    }
    SL_LOG_INFO("sl.fsr: loaded %S", name);
    return true;
}

// Destroys the retired contexts no frame in flight can still run. All of them when all is set (shutdown).
bool destroyRetired(fsr::FSRContext& ctx, uint32_t frame, bool all)
{
    bool ok = true;
    auto keep = ctx.retiredContexts.begin();
    for (auto& entry : ctx.retiredContexts) {
        if (!all && frame - entry.second < kRetireFrames) {
            *keep++ = entry;
            continue;
        }
        const ffxReturnCode_t rc = destroyContext(ctx, &entry.first);
        if (rc != FFX_API_RETURN_OK) {
            SL_LOG_ERROR("sl.fsr: DestroyContext failed 0x%08X for a retired context", (uint32_t)rc);
            ok = false;
        }
    }
    ctx.retiredContexts.erase(keep, ctx.retiredContexts.end());
    return ok;
}

bool ensureUpscaleContext(fsr::FSRContext& ctx, uint32_t renderW, uint32_t renderH,
    uint32_t displayW, uint32_t displayH, bool colorHDR, uint32_t frame)
{
    beginEvaluatedFrame(frame);
    if (!destroyRetired(ctx, frame, false))
        return false;
    if (ctx.upscaleContext && ctx.ctxRenderW >= renderW && ctx.ctxRenderH >= renderH &&
        ctx.ctxDisplayW == displayW && ctx.ctxDisplayH == displayH && ctx.ctxColorHDR == colorHDR)
        return true;
    // Earlier frames may still run the old context on the GPU, so it is destroyed kRetireFrames later.
    if (ctx.upscaleContext) {
        ctx.retiredContexts.emplace_back(ctx.upscaleContext, frame);
        ctx.upscaleContext = nullptr;
    }

    chi::Device device{};
    ctx.compute->getDevice(device);

    ffxCreateBackendVKDesc backendDesc{};
    ffxCreateContextDescHeader* backend = nullptr;
    if (ctx.platform == RenderAPI::eD3D12) {
        backend = fsr::backendDescDX12(device);
    } else {
        chi::PhysicalDevice physical{};
        ctx.compute->getPhysicalDevice(physical);
        backendDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
        backendDesc.header.pNext = nullptr;
        backendDesc.vkDevice = (VkDevice)device;
        backendDesc.vkPhysicalDevice = (VkPhysicalDevice)physical;
        g_realDeviceProcAddr = ctx.realDeviceProcAddr;
        backendDesc.vkDeviceProcAddr = &DxvkFfxGetDeviceProcAddr;
        backend = &backendDesc.header;
    }

    ffxCreateContextDescUpscale upscaleDesc{};
    upscaleDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    upscaleDesc.header.pNext = backend;
    // Skyrim's depth is standard [0=near .. 1=far], not reversed-Z, so no FFX_UPSCALE_ENABLE_DEPTH_INVERTED.
    upscaleDesc.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE |
        (colorHDR ? FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE : 0);
    upscaleDesc.maxRenderSize = { renderW, renderH };
    upscaleDesc.maxUpscaleSize = { displayW, displayH };
    upscaleDesc.fpMessage = nullptr;

    ffxReturnCode_t rc = ffxCreateContextSEH(ctx.ffxApi, &ctx.upscaleContext, &upscaleDesc.header);
    if (rc != FFX_API_RETURN_OK) {
        SL_LOG_ERROR("sl.fsr: ffxCreateContext(upscale) failed 0x%08X", (uint32_t)rc);
        ctx.upscaleContext = nullptr;
        return false;
    }
    ctx.ctxRenderW = renderW; ctx.ctxRenderH = renderH; ctx.ctxDisplayW = displayW; ctx.ctxDisplayH = displayH;
    ctx.ctxColorHDR = colorHDR;
    SL_LOG_INFO("sl.fsr: FFX upscale context created (render %ux%u display %ux%u HDR=%s)",
        renderW, renderH, displayW, displayH, colorHDR ? "true" : "false");
    return true;
}

// Wrap an SL CommonResource as an FfxApiResource + record its transition to the FFX-expected layout.
FfxApiResource wrapAndTransition(fsr::FSRContext& ctx, VkCommandBuffer cmd, CommonResource& cr, uint32_t ffxState,
    uint32_t usage, bool depth, std::vector<Barrier>& restore)
{
    chi::Resource res = cr;
    if (!res || !res->native)
        return ffxApiGetResourceVK(nullptr, {}, ffxState);
    chi::ResourceDescription desc{};
    ctx.compute->getResourceDescription(res, desc);
    VkImage image = (VkImage)res->native;
    VkImageLayout cur = (VkImageLayout)res->state;
    VkImageLayout want = ffxStateToLayout(ffxState);
    // A depth-stencil image's layout covers both aspects unless separateDepthStencilLayouts is enabled
    // (VUID-VkImageMemoryBarrier-image-03320). AMD backs D24S8 with D32_SFLOAT_S8_UINT.
    VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    if (depth && ffxApiIsStencilFormat((VkFormat)desc.nativeFormat))
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (cur != want) {
        recordBarrier(ctx, cmd, { image, cur, want, aspect });
        restore.push_back({ image, want, cur, aspect });
    }
    VkImageCreateInfo info = imageInfoFromDesc(desc);
    FfxApiResourceDescription fdesc = ffxApiGetImageResourceDescriptionVK(image, info, usage);
    return ffxApiGetResourceVK(reinterpret_cast<void*>(image), fdesc, ffxState);
}

// D3D12: the tagged ID3D12Resource in the state its tag names (the host leaves its images in COMMON). FFX's DX12 backend moves each
// resource from that state to the state its pass needs, and back to it at the end of the dispatch. It reads the description from
// the resource.
FfxApiResource wrapD3D12(CommonResource& cr)
{
    chi::Resource res = cr;
    if (!res || !res->native)
        return fsr::resourceDX12(nullptr, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    return fsr::resourceDX12(res->native, fsr::stateFromD3D12(res->state));
}

}

sl::Result fsrBeginEvaluation(chi::CommandList /*pCmdList*/, const common::EventData& /*evd*/, const sl::BaseStructure** /*inputs*/, uint32_t /*numInputs*/)
{
    return Result::eOk;
}

sl::Result fsrEndEvaluation(chi::CommandList cmdList, const common::EventData& evd, const sl::BaseStructure** inputs, uint32_t numInputs)
{
    auto& ctx = (*fsr::getContext());
    if (ctx.dispatchFaulted || (ctx.platform != RenderAPI::eVulkan && ctx.platform != RenderAPI::eD3D12))
        return Result::eErrorNotInitialized;
    if (!ctx.ffxModule && !loadFFX(ctx))  // lazy load (never in slOnPluginStartup — vkCreateDevice re-entrancy)
        return Result::eErrorNotInitialized;

    sl::Constants* consts{};
    if (!common::getConsts(evd, &consts))
        return Result::eErrorMissingConstants;

    CommonResource colorIn{}, colorOut{}, depth{}, mvec{};
    // FSR UPSCALE tags: color in/out + depth + MV, all required. (Frame generation is a separate feature —
    // kFeatureFSR_G / sl.fsr_g — which tags depth/MV/hudless on its own viewport.)
    getTaggedResource(kBufferTypeScalingInputColor, colorIn, evd.frame, evd.id, false, inputs, numInputs);
    getTaggedResource(kBufferTypeScalingOutputColor, colorOut, evd.frame, evd.id, false, inputs, numInputs);
    getTaggedResource(kBufferTypeDepth, depth, evd.frame, evd.id, false, inputs, numInputs);
    getTaggedResource(kBufferTypeMotionVectors, mvec, evd.frame, evd.id, false, inputs, numInputs);
    if (!colorIn || !colorOut || !depth || !mvec)
        return Result::eErrorMissingInputParameter;

    const uint32_t renderW = colorIn.getExtent().width;
    const uint32_t renderH = colorIn.getExtent().height;
    const uint32_t outputW = colorOut.getExtent().width;
    const uint32_t outputH = colorOut.getExtent().height;
    if (!renderW || !renderH)
        return Result::eErrorMissingInputParameter;

    // Resolve this viewport's options and the FFX context BEFORE recording any layout-transition
    // barriers. Both early-outs below (mode == eOff, and a context-creation failure) return without
    // running the epilogue restore loop, so doing them first is what keeps the depth/MV transitions
    // from leaking and desyncing DXVK's image-layout tracking.
    float sharpness = 0.0f;
    float preExposure = 1.0f;
    bool colorHDR = false;
    {
        std::lock_guard<std::mutex> lock(ctx.optionsMutex);
        auto it = ctx.upscaleOptions.find((uint32_t)evd.id);
        if (it != ctx.upscaleOptions.end()) {
            if (it->second.mode == FSRMode::eOff)
                return Result::eOk;
            sharpness = it->second.sharpness;
            preExposure = it->second.preExposure;
            colorHDR = it->second.colorBuffersHDR == Boolean::eTrue;
        }
    }
    if (!ensureUpscaleContext(ctx, renderW, renderH, outputW, outputH, colorHDR, (uint32_t)evd.frame)) {
        ctx.dispatchFaulted = true;
        return Result::eErrorExceptionHandler;
    }

    VkCommandBuffer cmd = (VkCommandBuffer)cmdList;
    std::vector<Barrier> restore;
    const bool d3d12 = ctx.platform == RenderAPI::eD3D12;

    // Depth + MV feed the upscale; wrap+transition once (D3D12: as the host left them).
    FfxApiResource depthRes = d3d12 ? wrapD3D12(depth) :
        wrapAndTransition(ctx, cmd, depth, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_DEPTHTARGET, true, restore);
    FfxApiResource mvecRes = d3d12 ? wrapD3D12(mvec) :
        wrapAndTransition(ctx, cmd, mvec, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY, false, restore);
    // The motion-vector resource MUST carry the SAME dimensions/subrect as depth — FFX reconstructs MV against
    // the depth grid, so a size mismatch (e.g. a full-res MV texture vs a render-res depth) misaligns the
    // dilation and leaves MV not covering the frame. Force MV's description to depth's so they're sampled
    // identically (renderSize below already defines the shared valid subrect).
    mvecRes.description.width = depthRes.description.width;
    mvecRes.description.height = depthRes.description.height;
    const FfxApiFloatCoords2D motionVectorScale = { (float)renderW, (float)renderH };
    // consts->jitterOffset is ALREADY negated by the host (matching SL/DLSS + FFX's expected -jitter);
    // pass it straight through — negating again was a double-negation that ghosts under motion.
    const FfxApiFloatCoords2D jitterOffset = { consts->jitterOffset.x, consts->jitterOffset.y };

    ffxReturnCode_t rc = FFX_API_RETURN_OK;

    {
        ffxDispatchDescUpscale dp{};
        dp.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dp.commandList = reinterpret_cast<void*>(cmdList);
        dp.color = d3d12 ? wrapD3D12(colorIn) :
            wrapAndTransition(ctx, cmd, colorIn, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY, false, restore);
        dp.depth = depthRes;
        dp.motionVectors = mvecRes;
        const FfxApiResource none = d3d12 ? fsr::resourceDX12(nullptr, FFX_API_RESOURCE_STATE_COMPUTE_READ) :
            ffxApiGetResourceVK(nullptr, {}, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dp.reactive = none;
        dp.transparencyAndComposition = none;
        dp.exposure = none;
        dp.output = d3d12 ? wrapD3D12(colorOut) :
            wrapAndTransition(ctx, cmd, colorOut, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, FFX_API_RESOURCE_USAGE_UAV, false, restore);
        dp.motionVectorScale = motionVectorScale;
        dp.renderSize = { renderW, renderH };
        dp.upscaleSize = { outputW, outputH };
        dp.jitterOffset = jitterOffset;
        // Real frame delta (QPC), not a hardcoded 60Hz value: FSR's reactive/exposure adaptation scales
        // with frameTimeDelta, so a fixed 16.6 mis-adapts at uncapped/high FPS.
        {
            LARGE_INTEGER qpcNow;
            QueryPerformanceCounter(&qpcNow);
            float deltaMs = 16.6f;
            if (ctx.upscaleLastQpc) {
                LARGE_INTEGER qpcFreq;
                QueryPerformanceFrequency(&qpcFreq);
                const double ms = double(qpcNow.QuadPart - ctx.upscaleLastQpc) * 1000.0 / double(qpcFreq.QuadPart);
                deltaMs = (float)std::min(std::max(ms, 1.0), 100.0);
            }
            ctx.upscaleLastQpc = qpcNow.QuadPart;
            dp.frameTimeDelta = deltaMs;
        }
        dp.cameraFar = consts->cameraFar;
        dp.cameraNear = consts->cameraNear;
        dp.enableSharpening = sharpness > 0.0f;
        dp.sharpness = sharpness;
        dp.cameraFovAngleVertical = consts->cameraFOV;
        dp.viewSpaceToMetersFactor = kSkyrimViewSpaceToMeters;
        // Honor the host's camera-cut/reset signal (teleport, fast-travel, menu->game) so FSR flushes its
        // temporal history for one frame instead of smearing the discontinuity.
        dp.reset = (consts->reset == Boolean::eTrue);
        dp.preExposure = preExposure;
        dp.flags = 0;
        rc = ffxDispatchSEH(ctx.ffxApi, &ctx.upscaleContext, &dp.header);

        static ffxReturnCode_t s_logged = ~0u;
        if (rc != s_logged) {
            s_logged = rc;
            SL_LOG_INFO("sl.fsr: ffxDispatch(upscale) rc=0x%08X render=%ux%u output=%ux%u", (uint32_t)rc, renderW, renderH, outputW, outputH);
        }
    }

    for (auto it = restore.rbegin(); it != restore.rend(); ++it)
        recordBarrier(ctx, cmd, { it->image, it->oldLayout, it->newLayout, it->aspect });

    if (rc != FFX_API_RETURN_OK)
        return Result::eErrorComputeFailed;
    return Result::eOk;
}

sl::Result slFSRSetOptions(const sl::ViewportHandle& viewport, const sl::FSROptions& options)
{
    auto& ctx = (*fsr::getContext());
    // A version 1 caller's struct ends before preExposure, so copy the members it has.
    FSROptions stored{};
    stored.mode = options.mode;
    stored.outputWidth = options.outputWidth;
    stored.outputHeight = options.outputHeight;
    stored.sharpness = options.sharpness;
    stored.colorBuffersHDR = options.colorBuffersHDR;
    if (options.structVersion >= kStructVersion2 && std::isfinite(options.preExposure) && options.preExposure > 0.0f)
        stored.preExposure = options.preExposure;
    std::lock_guard<std::mutex> lock(ctx.optionsMutex);
    ctx.upscaleOptions[(uint32_t)viewport] = stored;
    return Result::eOk;
}

sl::Result slFSRGetState(const sl::ViewportHandle& /*viewport*/, sl::FSRState& state)
{
    state.estimatedVRAMUsageInBytes = 0;
    return Result::eOk;
}

sl::Result slFSRGetOptimalSettings(const sl::FSROptions& options, sl::FSROptimalSettings& settings)
{
    float ratio = 0.667f;
    switch (options.mode)
    {
        case FSRMode::eMaxPerformance:   ratio = 0.5f;   break;
        case FSRMode::eBalanced:         ratio = 0.59f;  break;
        case FSRMode::eMaxQuality:       ratio = 0.667f; break;
        case FSRMode::eUltraPerformance: ratio = 0.333f; break;
        case FSRMode::eNativeAA:         ratio = 1.0f;   break;
        default: break;
    }
    settings.optimalRenderWidth = (uint32_t)(options.outputWidth * ratio);
    settings.optimalRenderHeight = (uint32_t)(options.outputHeight * ratio);
    settings.optimalSharpness = options.sharpness;
    return Result::eOk;
}

bool slOnPluginStartup(const char* jsonConfig, void* device)
{
    SL_PLUGIN_COMMON_STARTUP();

    auto& ctx = (*fsr::getContext());
    auto parameters = api::getContext()->parameters;

    if (!param::getPointerParam(parameters, param::common::kPFunRegisterEvaluateCallbacks, &ctx.registerEvaluateCallbacks))
    {
        SL_LOG_ERROR("sl.fsr: failed to obtain kPFunRegisterEvaluateCallbacks");
        return false;
    }
    ctx.registerEvaluateCallbacks(kFeatureFSR, fsrBeginEvaluation, fsrEndEvaluation);

    json& config = *(json*)api::getContext()->loaderConfig;
    uint32_t deviceType{};
    int appId{};
    config.at("appId").get_to(appId);
    config.at("deviceType").get_to(deviceType);
    ctx.platform = (RenderAPI)deviceType;
    // Vulkan and D3D12 (FidelityFX's DX12 backend, amd_fidelityfx_dx12.dll). Anything else turns the plugin off by name, so the host
    // sees the feature as unavailable instead of evaluations that fail one by one.
    if (ctx.platform != RenderAPI::eVulkan && ctx.platform != RenderAPI::eD3D12)
    {
        SL_LOG_WARN("sl.fsr: off, the device is neither Vulkan nor D3D12 (deviceType %u)", deviceType);
        ctx.registerEvaluateCallbacks(kFeatureFSR, nullptr, nullptr);
        return false;
    }

    if (!param::getPointerParam(parameters, sl::param::common::kComputeAPI, &ctx.compute))
    {
        SL_LOG_ERROR("sl.fsr: failed to obtain compute interface");
        return false;
    }
    if (ctx.platform == RenderAPI::eD3D12)
    {
        SL_LOG_INFO("sl.fsr plugin started (D3D12)");
        return true;
    }

    // Resolve the REAL (un-interposed) device functions for the FFX backend + our barriers from the GENUINE
    // driver loader in System32 — NOT GetModuleHandle("vulkan-1.dll"), which under full interposition IS
    // sl.interposer.dll. The DxvkFfxGetDeviceProcAddr shim routes the FFX upscale backend through
    // realDeviceProcAddr; vkCmdPipelineBarrier drives our resource transitions. The interposer already
    // self-loaded this same genuine module, so LoadLibrary just bumps its refcount.
    wchar_t sysDir[MAX_PATH]{};
    std::wstring genuineVkPath = L"vulkan-1.dll";
    if (GetSystemDirectoryW(sysDir, MAX_PATH))
        genuineVkPath = std::wstring(sysDir) + L"\\vulkan-1.dll";
    if (HMODULE vk = LoadLibraryW(genuineVkPath.c_str())) {
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(vk, "vkGetInstanceProcAddr")));
        chi::Instance instance{};
        ctx.compute->getInstance(instance);
        if (gipa) {
            ctx.realDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa((VkInstance)instance, "vkGetDeviceProcAddr"));
            chi::Device dev{};
            ctx.compute->getDevice(dev);
            if (ctx.realDeviceProcAddr)
                ctx.vkCmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(ctx.realDeviceProcAddr((VkDevice)dev, "vkCmdPipelineBarrier"));
        }
    }

    SL_LOG_INFO("sl.fsr plugin started");
    return true;
}

void slOnPluginShutdown()
{
    auto& ctx = (*fsr::getContext());
    // Streamline's shutdown contract: the host has finished all GPU work, so every context can go now.
    if (ctx.ffxApi.DestroyContext) {
        destroyRetired(ctx, 0, true);
        if (ctx.upscaleContext)
            destroyContext(ctx, &ctx.upscaleContext);
    }
    destroyRetiredViews(true);
    ctx.retiredContexts.clear();
    ctx.upscaleContext = nullptr;
    if (ctx.ffxModule)
        FreeLibrary(ctx.ffxModule);
    ctx.ffxModule = nullptr;
    ctx.registerEvaluateCallbacks(kFeatureFSR, nullptr, nullptr);
    plugin::onShutdown(api::getContext());
}

void updateEmbeddedJSON(json& config)
{
    common::SystemCaps* caps = {};
    param::getPointerParam(api::getContext()->parameters, sl::param::common::kSystemCaps, &caps);
    common::PFunUpdateCommonEmbeddedJSONConfig* updateCommonEmbeddedJSONConfig{};
    param::getPointerParam(api::getContext()->parameters, sl::param::common::kPFunUpdateCommonEmbeddedJSONConfig, &updateCommonEmbeddedJSONConfig);
    if (caps && updateCommonEmbeddedJSONConfig)
    {
        common::PluginInfo info{};
        // SHA is mandatory: updateCommonEmbeddedJSONConfig writes config["sha"]=info.SHA, and the plugin
        // manager later does config.at("sha").get_to(string) — a null SHA makes that throw and kills slInit.
        info.SHA = GIT_LAST_COMMIT_SHORT;
        info.minOS = sl::Version(10, 0, 0);
        info.minGPUArchitecture = 0;
        updateCommonEmbeddedJSONConfig(&config, info);
    }
}

SL_EXPORT void* slGetPluginFunction(const char* functionName)
{
    SL_EXPORT_FUNCTION(slOnPluginLoad);
    SL_EXPORT_FUNCTION(slOnPluginShutdown);
    SL_EXPORT_FUNCTION(slOnPluginStartup);

    SL_EXPORT_FUNCTION(slFSRSetOptions);
    SL_EXPORT_FUNCTION(slFSRGetState);
    SL_EXPORT_FUNCTION(slFSRGetOptimalSettings);

    return nullptr;
}

}
