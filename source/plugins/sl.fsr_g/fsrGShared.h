#pragma once

// What sl.fsr_g's entry (fsrGEntry.cpp, FidelityFX's Vulkan backend) shares with its D3D12 backend (fsrGDX12.cpp).
// Each backend includes only its own API's FidelityFX headers, and the two meet only through this one.

#include <atomic>
#include <cstdint>
#include <mutex>

#include "api/include/ffx_api.h"
#include "api/include/ffx_api_types.h"
#include "framegeneration/include/ffx_framegeneration.h"

#include "include/sl.h"
#include "include/sl_consts.h"

namespace sl
{
namespace chi
{
class ICompute;
}

namespace fsr
{
// One prepared frame, handed from the evaluate to the present that shows it. The evaluate has configured FFX for it, with
// generation on, before it recorded the prepare: FFX wants the two in that order.
struct FrameGenerationFrame
{
    uint64_t frameID = 0;
    bool prepared = false;
};

// The camera the prepare describes, from the host's constants.
inline void setPrepareCamera(ffxDispatchDescFrameGenerationPrepareV2& prep, const Constants& consts)
{
    const auto copy = [](float (&to)[3], const float3& from) {
        to[0] = from.x;
        to[1] = from.y;
        to[2] = from.z;
    };
    copy(prep.cameraPosition, consts.cameraPos);
    copy(prep.cameraUp, consts.cameraUp);
    copy(prep.cameraRight, consts.cameraRight);
    copy(prep.cameraForward, consts.cameraFwd);
}

// The debug flags FidelityFX's frame generation of this major version takes. Version 4 has no debug view.
inline uint32_t supportedDebugFlags(uint32_t flags, uint32_t major)
{
    return major >= 4 ? flags & ~static_cast<uint32_t>(FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_VIEW) : flags;
}

// The entry's state the D3D12 backend reads and writes. The options sit under optionsMutex, the prepared frame and the frame
// counter under frameMutex, as in the Vulkan backend.
struct SharedState
{
    chi::ICompute* compute = nullptr;

    std::mutex* optionsMutex = nullptr;
    const bool* fgEnabled = nullptr;
    const bool* fgColorHDR = nullptr;
    const uint32_t* fgDebugFlags = nullptr;
    const bool* fgOnlyPresentGenerated = nullptr;
    const float* fgPacingSafetyMs = nullptr;
    const float* fgPacingVariance = nullptr;
    std::atomic<bool>* fgPacingDirty = nullptr;

    std::mutex* frameMutex = nullptr;
    FrameGenerationFrame* pendingFrame = nullptr;
    uint64_t* frameID = nullptr;

    std::atomic<bool>* dispatchFaulted = nullptr;
    std::atomic<uint32_t>* lastPresentedFrameCount = nullptr;
    std::atomic<uint64_t>* totalPresentedFrames = nullptr;
    std::atomic<uint64_t>* foreignPreparedFrames = nullptr;
};
}
}
