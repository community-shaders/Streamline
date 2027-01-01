/*
 * FidelityFX's signed DLLs, as sl.fsr and sl.fsr_g load them, and which of their versions runs.
 *
 * AMD ships one DLL for each effect and a small loader that hands every call to them. The loader takes an effect DLL that is
 * already loaded before it looks for one, in the game's folder first. So the effect is loaded first, from the plugin's folder.
 * One effect DLL holds several versions of its effect. It offers those the device can run, and the newest of them is made when
 * the application asks for none.
 */
#pragma once

#include <cstdlib>
#include <string>

#include <windows.h>

// ffx_api_loader.h has no body for a compiler that names no platform.
#if !defined(_WINDOWS) && !defined(PLATFORM_WINDOWS)
#define PLATFORM_WINDOWS 1
#endif

#include "api/include/ffx_api.h"
#include "api/include/ffx_api_loader.h"

#include "source/core/sl.log/log.h"

namespace sl
{
namespace ffxrt
{
struct Runtime
{
    HMODULE effect = nullptr;
    HMODULE loader = nullptr;
    ffxFunctions api{};
};

inline std::wstring pluginDir()
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&pluginDir), &self);
    wchar_t path[MAX_PATH]{};
    GetModuleFileNameW(self, path, MAX_PATH);
    std::wstring p = path;
    const auto slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : p.substr(0, slash);
}

// With no context of the effect left.
inline void unload(Runtime& runtime)
{
    if (runtime.loader)
        FreeLibrary(runtime.loader);
    if (runtime.effect)
        FreeLibrary(runtime.effect);
    runtime = {};
}

// Loads an effect DLL and the loader beside the plugin. False, and nothing loaded, when one is missing.
inline bool load(Runtime& runtime, const wchar_t* effect, const wchar_t* loader, const char* plugin)
{
    const auto open = [&](const wchar_t* name) {
        HMODULE module = LoadLibraryExW((pluginDir() + L"\\" + name).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!module)
            SL_LOG_ERROR("%s: %S could not be loaded from the plugin's folder (error %u)", plugin, name, GetLastError());
        return module;
    };
    runtime.effect = open(effect);
    runtime.loader = runtime.effect ? open(loader) : nullptr;
    if (!runtime.loader) {
        unload(runtime);
        return false;
    }
    ffxLoadFunctions(&runtime.api, runtime.loader);
    if (!runtime.api.CreateContext || !runtime.api.DestroyContext || !runtime.api.Configure || !runtime.api.Dispatch || !runtime.api.Query) {
        SL_LOG_ERROR("%s: %S lacks FFX-API entry points", plugin, loader);
        unload(runtime);
        return false;
    }
    SL_LOG_INFO("%s: loaded %S and %S", plugin, effect, loader);
    return true;
}

// Logs the versions of an effect this device can run. device is an ID3D12Device*, or a VkDeviceContext* on Vulkan.
inline void logVersions(const ffxFunctions& api, uint64_t createDescType, void* device, const char* plugin, const char* what)
{
    uint64_t ids[16]{};
    const char* names[16]{};
    uint64_t count = 16;
    ffxQueryDescGetVersions query{};
    query.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    query.createDescType = createDescType;
    query.device = device;
    query.outputCount = &count;
    query.versionIds = ids;
    query.versionNames = names;
    std::string list;
    if (api.Query(nullptr, &query.header) == FFX_API_RETURN_OK) {
        for (uint64_t i = 0; i < count && i < 16; ++i) {
            if (names[i])
                list += (list.empty() ? "" : ", ") + std::string(names[i]);
        }
    }
    SL_LOG_INFO("%s: FidelityFX %s versions for this device: %s", plugin, what, list.empty() ? "none" : list.c_str());
}

// Logs the version a context runs, and returns its major number. 0 when FidelityFX names none.
inline uint32_t logContextVersion(const ffxFunctions& api, ffxContext* context, const char* plugin, const char* what)
{
    ffxQueryGetProviderVersion query{};
    query.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (api.Query(context, &query.header) != FFX_API_RETURN_OK || !query.versionName) {
        SL_LOG_WARN("%s: FidelityFX did not name the version of its %s", plugin, what);
        return 0;
    }
    SL_LOG_INFO("%s: FidelityFX %s %s runs", plugin, what, query.versionName);
    return static_cast<uint32_t>(std::strtoul(query.versionName, nullptr, 10));
}
}
}
