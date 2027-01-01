# FidelityFX in sl.fsr and sl.fsr_g

`external/fidelityfx-sdk` is AMD's FSR SDK, pinned to the release tag `v2.4.0`. The plugins take its headers, and load AMD's
signed DLLs from `Kits/FidelityFX/signedbin` at runtime: a loader for each API, and one DLL for each effect (`ffxRuntime.h`).
Ship those six files beside the plugins, unmodified, with `docs/license.md` and `3rdpartynotice.md`. AMD's license allows
redistribution in binary form and forbids reverse engineering.

An effect DLL holds several versions and runs the newest the device supports. Each plugin logs the list and its choice. FSR 4
upscaling and frame generation need recent Radeon cards. Every other card gets FSR 3.1.

## What the plugins work around

- **Zero HDR luminance range** (`sl.fsr_g`, `createFgSwapchain`). On Vulkan the frame generation swapchain starts with
  `minLuminance` and `maxLuminance` at zero and only sets them from `vkSetHdrMetadataEXT`. With no metadata, both its PQ and
  scRGB conversions divide by zero, and interpolated frames are presented without the UI. The plugin publishes a neutral
  BT.2020 range (0 to 1000 nits) when it creates the swapchain. Metadata published later replaces it.
- **Image views destroyed a frame too early** (`ffxVulkan.h`). While the Vulkan backend records dispatch N it destroys the
  views of dispatch N - 3, which the GPU may still use when the host allows 4 frames in flight. The plugins take over
  `vkDestroyImageView` and keep the views until those frames are done (`kFSRHostFramesInFlight` in `include/sl_fsr.h`).
- **Device-wide wait, and semaphores signalled twice** (`sl.fsr_g`, `loadFFX`). The Vulkan swapchain waits for the whole
  device, which can deadlock with the host's own queues, and its presents reuse a semaphore that is still in use. The plugin
  points the loaded module's imports of `vkDeviceWaitIdle` and `vkQueuePresentKHR` at its own functions. The file on disk
  stays as AMD signed it.
