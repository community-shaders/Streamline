# FidelityFX prebuilt VK backend

`amd_fidelityfx_vk.dll` (+ import lib/exp) is the FFX-API Vulkan backend that
`sl.fsr` and `sl.fsr_g` resolve at runtime for FSR upscaling and frame
generation. The DLL is AMD's official signed binary, unmodified: the same file
as `external/fidelityfx-sdk/PrebuiltSignedDLL/amd_fidelityfx_vk.dll`. The
submodule is pinned to upstream v1.1.4 (`c6efa6b`, the last release before the
2.0 "Kits" restructure removed `ffx-api/`), so its source matches the DLL.

Ship the signed DLL. Work around backend bugs in the plugins, through the
published API, rather than by patching the SDK: a patched SDK means an unsigned
DLL, and a submodule commit that AMD's remote does not have breaks
`git submodule update --init` for fresh clones.

## Backend bugs the plugins work around

- **Zero HDR luminance range** (`sl.fsr_g`, `createFgSwapchain`). The frame
  generation swapchain starts with `minLuminance` and `maxLuminance` at zero
  and only sets them from `vkSetHdrMetadataEXT`. With no metadata, both its PQ
  and scRGB conversions divide by zero, and interpolated frames are presented
  without the UI: the HUD strobes at half the presented rate. The plugin
  publishes a neutral BT.2020 range (0 to 1000 nits) for both colour spaces
  when it creates the swapchain. Metadata published later replaces it.
- **Image views destroyed a frame too early** (`sl.fsr`). While the backend
  records dispatch N it destroys the views of dispatch N - 3, which the GPU may
  still use when the host allows 4 frames in flight. The plugin takes over
  `vkDestroyImageView` and keeps the views until those frames are done (see
  `kFSRHostFramesInFlight` in `include/sl_fsr.h`).

## Building the backend for debugging

A local build is useful for stepping through the backend. Do not commit it
here.

```
cd external/fidelityfx-sdk/ffx-api && mkdir build && cd build
cmake .. -DFFX_API_BACKEND=VK_X64 -A x64
cmake --build . --config Release --parallel 4
```

`BuildFfxApiDll.bat`, kept here, is AMD's original driver script and builds all
three configurations. `../patches/ffx-api-try2-macro.patch` dates from when the
SDK was vendored: it adds `ffx_provider.h` whole, so it does not apply to the
submodule. Its only change wraps the `TRY2` macro in `do { } while(0)`; make
that edit by hand if the build needs it.
