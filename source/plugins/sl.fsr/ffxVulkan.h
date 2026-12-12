/*
 * The device functions sl.fsr and sl.fsr_g hand to FidelityFX's Vulkan backend (amd_fidelityfx_vk.dll), and what the plugins keep
 * alive for it. Each plugin DLL has its own copy of this state, for the contexts it creates.
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <vulkan/vulkan.h>

#include "include/sl_fsr.h"

namespace sl
{
namespace ffxvk
{
// Frames an image view (or a replaced upscaler context) FFX destroyed is kept: the host's frames in flight plus 4 frames of margin.
constexpr uint32_t kRetireFrames = kFSRHostFramesInFlight + 4;

// FFX's backend keeps a ring of FFX_MAX_QUEUED_FRAMES (4) sets of image views for each effect context, and moves it once a
// dispatch: while it records dispatch N it destroys the views of dispatch N - 3. The upscaler dispatches once a frame. Frame
// interpolation dispatches twice, the prepare and the generation, so its views go after one frame and a half. The GPU may still run
// those frames, so the views are destroyed kRetireFrames frames later. Frames with a dispatch are counted, not the host's frame
// ids: ids can skip, and a frame without a dispatch only keeps the views longer. The plugins see no fence or timeline of the
// host's, so the count is what makes this safe, and it holds while the host keeps to kFSRHostFramesInFlight.
struct RetiredView { VkDevice device; VkImageView view; uint32_t frame; };

inline PFN_vkGetDeviceProcAddr g_realDeviceProcAddr = nullptr;
inline PFN_vkDestroyImageView g_realDestroyImageView = nullptr;
// Guards everything below. Frame generation dispatches on the render thread and on the presenting one.
inline std::mutex g_retiredViewsMutex;
inline std::vector<RetiredView> g_retiredViews;
inline uint32_t g_frames = 0;
inline uint64_t g_lastFrameId = UINT64_MAX;
inline bool g_destroyViewsNow = false;

inline VKAPI_ATTR void VKAPI_CALL retireImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks*)
{
    if (view == VK_NULL_HANDLE)
        return;
    std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
    if (g_destroyViewsNow)
        g_realDestroyImageView(device, view, nullptr);
    else
        g_retiredViews.push_back({ device, view, g_frames });
}

// Call with g_retiredViewsMutex held.
inline void destroyRetiredViewsLocked(bool all)
{
    auto keep = g_retiredViews.begin();
    for (const RetiredView& entry : g_retiredViews) {
        if (!all && g_frames - entry.frame < kRetireFrames)
            *keep++ = entry;
        else
            g_realDestroyImageView(entry.device, entry.view, nullptr);
    }
    g_retiredViews.erase(keep, g_retiredViews.end());
}

// Before a frame's first dispatch: counts the frame with this id once, however often it is called for it, then destroys the views
// no frame in flight can still use.
inline void beginFrame(uint64_t id)
{
    std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
    if (id == g_lastFrameId)
        return;
    g_lastFrameId = id;
    ++g_frames;
    destroyRetiredViewsLocked(false);
}

// At shutdown, with no frame in flight.
inline void destroyRetiredViews()
{
    std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
    destroyRetiredViewsLocked(true);
}

// Around the destruction of a context no frame in flight runs any more: the views it destroys go at once.
struct DestroyViewsNow
{
    DestroyViewsNow() { set(true); }
    ~DestroyViewsNow() { set(false); }
    DestroyViewsNow(const DestroyViewsNow&) = delete;
    DestroyViewsNow& operator=(const DestroyViewsNow&) = delete;

private:
    static void set(bool now)
    {
        std::lock_guard<std::mutex> lock(g_retiredViewsMutex);
        g_destroyViewsNow = now;
    }
};

inline VKAPI_ATTR void VKAPI_CALL noopCmdWriteBufferMarker(VkCommandBuffer, VkPipelineStageFlagBits, VkBuffer, VkDeviceSize, uint32_t) {}

// FFX's ffxCreateBackendVKDesc::vkDeviceProcAddr. Set g_realDeviceProcAddr first.
// The stock DLL calls two functions without a null check that DXVK's device may not resolve:
//   vkGetBufferMemoryRequirements2KHR (DXVK promoted it to core and dropped the KHR alias): the core entry point instead.
//   vkCmdWriteBufferMarker(2)AMD (DXVK enumerates VK_AMD_buffer_marker but leaves the entries null): a no-op instead.
inline VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name)
{
    if (!name || !g_realDeviceProcAddr)
        return nullptr;
    if (std::strcmp(name, "vkGetBufferMemoryRequirements2KHR") == 0) {
        if (auto p = g_realDeviceProcAddr(device, name))
            return p;
        return g_realDeviceProcAddr(device, "vkGetBufferMemoryRequirements2");
    }
    if (std::strcmp(name, "vkCmdWriteBufferMarkerAMD") == 0 || std::strcmp(name, "vkCmdWriteBufferMarker2AMD") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&noopCmdWriteBufferMarker);
    if (std::strcmp(name, "vkDestroyImageView") == 0) {
        g_realDestroyImageView = reinterpret_cast<PFN_vkDestroyImageView>(g_realDeviceProcAddr(device, name));
        return g_realDestroyImageView ? reinterpret_cast<PFN_vkVoidFunction>(&retireImageView) : nullptr;
    }
    return g_realDeviceProcAddr(device, name);
}
}
}
