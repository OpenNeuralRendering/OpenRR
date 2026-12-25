// SPDX-License-Identifier: MIT
// OptiScaler without the plugin API (0.9.x and older): OpenRR rides on OptiScaler's own NGX exports, as openrr-amd.asi
// did before OptiScaler had RegisterProvider. Part of rr_asi_main.cpp (its anonymous namespace): InitializeASI hooks the
// exports; a Ray Reconstruction feature goes to the provider functions above, every other call goes on to OptiScaler.
// OptiPluginInit with RegisterProvider takes the hooks off again before the game can reach them (both run inside
// OptiScaler's LoadAsiPlugins, one right after the other).

// ---- Streamline sl.dlss_d.dll load adaptation (DXGI spoofing off, e.g. OptiPatcher) ----
// sl.dlss_d offers RR only if sl.common's SystemCaps report a supported NVIDIA adapter. During its synchronous
// slOnPluginLoad (slInit, before any device or present work) adapters OpenRR can serve are shown as NVIDIA in the
// caps object sl.common shares with it; every touched field is restored on return. This covers DLSS-D's own read and
// the sl.common callbacks it calls from there (NGXGetFeatureRequirements, updateCommonEmbeddedJSONConfig).
// Known limits: no other thread is expected to read the caps during slInit's plugin load, and callbacks a plugin
// might defer past slOnPluginLoad see the real caps.
// sl::param::IParameters with the MSVC ABI: vtable[7] = get(const char*, void**).
struct SlParametersVtable { void* slots[15]; };
struct SlParameters { const SlParametersVtable* vtable; };
struct SlAdapter {
    LUID id{};
    uint32_t vendor{};
    uint32_t bit{};
    uint32_t architecture{};
    uint32_t implementation{};
    uint32_t revision{};
    uint32_t deviceId{};
    void* nativeInterface{};
};
constexpr uint32_t kSlMaxNumSupportedGPUs = 8;
struct SlSystemCaps {
    uint32_t gpuCount{};
    uint32_t osVersionMajor{};
    uint32_t osVersionMinor{};
    uint32_t osVersionBuild{};
    uint32_t driverVersionMajor{};
    uint32_t driverVersionMinor{};
    SlAdapter adapters[kSlMaxNumSupportedGPUs]{};
    uint32_t gpuLoad[kSlMaxNumSupportedGPUs]{};
    bool hwsSupported{};
    bool laptopDevice{};
};

using PFN_slGetPluginFunction = void*(RR_NGX_MSABI*)(const char*);
using PFN_slOnPluginLoad = bool(RR_NGX_MSABI*)(SlParameters*, const char*, const char**);
std::atomic<void*> g_dlssd_hook_target{nullptr};
std::atomic<PFN_slGetPluginFunction> g_real_dlssd_get{nullptr};
std::atomic<PFN_slOnPluginLoad> g_real_dlssd_load{nullptr};

bool sl_caps_usable(const SlSystemCaps* c) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!c || !VirtualQuery(c, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_GUARD) ||
        !(mbi.Protect & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) ||
        reinterpret_cast<uintptr_t>(c) + sizeof(*c) > reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize)
        return false;
    return c->gpuCount > 0 && c->gpuCount <= kSlMaxNumSupportedGPUs && c->osVersionMajor == 10;
}

struct SlCapsPatch {
    SlSystemCaps* caps = nullptr;
    uint32_t mask = 0;
    uint32_t vendor[kSlMaxNumSupportedGPUs]{}, architecture[kSlMaxNumSupportedGPUs]{};
    uint32_t driver_major = 0, driver_minor = 0;
    bool hws = false;

    explicit SlCapsPatch(SlParameters* params) {
        if (!params || !params->vtable || !params->vtable->slots[7] || !openrr::pe::current_config().enabled) return;
        using GetPtr = bool(RR_NGX_MSABI*)(SlParameters*, const char*, void**);
        void* raw = nullptr;
        if (!reinterpret_cast<GetPtr>(params->vtable->slots[7])(params, "sl.param.common.gpuInfo", &raw)) return;
        auto* c = static_cast<SlSystemCaps*>(raw);
        if (!sl_caps_usable(c)) return;
        for (uint32_t i = 0; i < c->gpuCount; ++i) {
            SlAdapter& a = c->adapters[i];
            const bool candidate = a.vendor == 0x1002u || (a.vendor == 0x10DEu && a.architecture < 0x160u);
            if (!candidate || !(a.id.LowPart || a.id.HighPart) || !check_usable(&a.id)) continue;
            vendor[i] = a.vendor;
            architecture[i] = a.architecture;
            mask |= 1u << i;
            a.vendor = 0x10DEu;
            if (a.architecture < 0x160u) a.architecture = 0x190u;
        }
        if (!mask) return;
        caps = c;
        driver_major = c->driverVersionMajor;
        driver_minor = c->driverVersionMinor;
        hws = c->hwsSupported;
        if (driver_major < 535u || (driver_major == 535u && driver_minor < 15u)) {
            c->driverVersionMajor = 999u;
            c->driverVersionMinor = 0u;
        }
        c->hwsSupported = true;
    }
    ~SlCapsPatch() {
        if (!caps) return;
        for (uint32_t i = 0; i < kSlMaxNumSupportedGPUs; ++i) {
            if (!(mask & (1u << i))) continue;
            caps->adapters[i].vendor = vendor[i];
            caps->adapters[i].architecture = architecture[i];
        }
        caps->driverVersionMajor = driver_major;
        caps->driverVersionMinor = driver_minor;
        caps->hwsSupported = hws;
    }
    SlCapsPatch(const SlCapsPatch&) = delete;
    SlCapsPatch& operator=(const SlCapsPatch&) = delete;
};

void remove_json_token(std::string& json, const char* token) {
    const std::string quoted = std::string("\"") + token + "\"";
    auto blank = [](char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
    size_t pos = 0;
    while ((pos = json.find(quoted, pos)) != std::string::npos) {
        size_t start = pos, end = pos + quoted.size(), after = end;
        while (after < json.size() && blank(json[after])) ++after;
        if (after < json.size() && json[after] == ',') {
            end = after + 1;
        } else {
            size_t before = start;
            while (before > 0 && blank(json[before - 1])) --before;
            if (before > 0 && json[before - 1] == ',') start = before - 1;
        }
        json.erase(start, end - start);
        pos = start;
    }
}

bool RR_NGX_MSABI hk_dlssd_on_plugin_load(SlParameters* params, const char* loader_json, const char** plugin_json) {
    const PFN_slOnPluginLoad real = g_real_dlssd_load.load(std::memory_order_acquire);
    if (!real) return false;
    static thread_local bool inside = false;
    if (inside) return real(params, loader_json, plugin_json);
    struct Inside { Inside() { inside = true; } ~Inside() { inside = false; } } guard;

    uint32_t adapted = 0;
    bool result = false;
    {
        SlCapsPatch patch(params);
        adapted = patch.mask;
        result = real(params, loader_json, plugin_json);
    }
    if (!adapted) return result;
    log("[openrr] sl.dlss_d: SystemCaps adapted during slOnPluginLoad (adapter mask 0x%x) -> %s",
        adapted, result ? "loaded" : "refused");
    if (result && plugin_json && *plugin_json) {
        // OpenRR does not use NVIDIA-only Vulkan extensions; the host must not be asked to enable them.
        std::string patched = *plugin_json;
        remove_json_token(patched, "VK_NVX_binary_import");
        remove_json_token(patched, "VK_NVX_image_view_handle");
        static std::mutex mutex;
        static std::unordered_set<std::string> pool; // Returned strings stay valid for the process lifetime.
        std::lock_guard<std::mutex> lock(mutex);
        *plugin_json = pool.insert(std::move(patched)).first->c_str();
    }
    return result;
}

void* RR_NGX_MSABI hk_dlssd_get_plugin_fn(const char* name) {
    const PFN_slGetPluginFunction get = g_real_dlssd_get.load(std::memory_order_acquire);
    void* fn = get ? get(name) : nullptr;
    if (fn && name && std::strcmp(name, "slOnPluginLoad") == 0) {
        g_real_dlssd_load.store(reinterpret_cast<PFN_slOnPluginLoad>(fn), std::memory_order_release);
        return reinterpret_cast<void*>(&hk_dlssd_on_plugin_load);
    }
    return fn;
}

// sl.dlss_d exports only slGetPluginFunction; sl.interposer resolves slOnPluginLoad through it right after loading.
void hook_sl_dlssd(HMODULE mod) {
    void* fn = mod ? reinterpret_cast<void*>(GetProcAddress(mod, "slGetPluginFunction")) : nullptr;
    void* expected = nullptr;
    if (!fn || !g_dlssd_hook_target.compare_exchange_strong(expected, fn, std::memory_order_acq_rel)) return;
    const MH_STATUS init = MH_Initialize();
    void* orig = nullptr;
    if ((init == MH_OK || init == MH_ERROR_ALREADY_INITIALIZED) &&
        MH_CreateHook(fn, reinterpret_cast<void*>(&hk_dlssd_get_plugin_fn), &orig) == MH_OK) {
        g_real_dlssd_get.store(reinterpret_cast<PFN_slGetPluginFunction>(orig), std::memory_order_release);
        if (MH_EnableHook(fn) == MH_OK) return;
        MH_RemoveHook(fn);
    }
    g_real_dlssd_get.store(nullptr, std::memory_order_release);
    g_dlssd_hook_target.store(nullptr, std::memory_order_release);
    log("[openrr] sl.dlss_d.dll: slGetPluginFunction could not be hooked; Streamline RR then needs DXGI spoofing");
}

void unhook_sl_dlssd(const void* base, ULONG size) {
    void* fn = g_dlssd_hook_target.load(std::memory_order_acquire);
    const auto at = reinterpret_cast<uintptr_t>(fn), begin = reinterpret_cast<uintptr_t>(base);
    if (!fn || at < begin || at - begin >= size) return;
    MH_RemoveHook(fn); // The image is still mapped while the unload notification runs.
    g_real_dlssd_load.store(nullptr, std::memory_order_release);
    g_real_dlssd_get.store(nullptr, std::memory_order_release);
    g_dlssd_hook_target.store(nullptr, std::memory_order_release);
}

void unhook_sl_dlssd_all() {
    void* fn = g_dlssd_hook_target.exchange(nullptr, std::memory_order_acq_rel);
    if (!fn) return;
    MH_DisableHook(fn);
    MH_RemoveHook(fn);
    g_real_dlssd_load.store(nullptr, std::memory_order_release);
    g_real_dlssd_get.store(nullptr, std::memory_order_release);
}

HMODULE g_host = nullptr;
std::vector<void*> g_legacy_targets;
std::atomic<bool> g_legacy_on{false};

// dlssnr-amd.asi may already sit on the export (a jmp into its relay): hook the trampoline it calls so both stay in.
bool legacy_hook(const char* name, void* detour, void** real, bool required = false) {
    void* fn = g_host ? reinterpret_cast<void*>(GetProcAddress(g_host, name)) : nullptr;
    if (!fn) {
        if (required) log("[openrr] OptiScaler exports no %s", name);
        return false;
    }
    void* target = fn;
    if (openrr::pe::readable_code(fn, 5) && *static_cast<uint8_t*>(fn) == 0xe9) {
        int32_t rel = 0;
        std::memcpy(&rel, static_cast<uint8_t*>(fn) + 1, sizeof(rel));
        const auto relay = reinterpret_cast<uintptr_t>(fn) + 5 + rel;
        const auto next = openrr::pe::absolute_jump(reinterpret_cast<uint8_t*>(relay));
        HMODULE owner = nullptr;
        if (next && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                      reinterpret_cast<LPCWSTR>(next), &owner)) {
            auto base = openrr::u8::text(openrr::u8::path(openrr::u8::module_file(owner)).filename());
            for (char& c : base) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (base.starts_with("dlssnr-amd") && base.ends_with(".asi")) {
                const auto b = reinterpret_cast<uintptr_t>(owner);
                uintptr_t e = b;
                if (auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(owner); dos->e_magic == IMAGE_DOS_SIGNATURE) {
                    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(reinterpret_cast<const uint8_t*>(owner) + dos->e_lfanew);
                    e = b + nt->OptionalHeader.SizeOfImage;
                }
                if (void* inner = openrr::pe::minhook_inner_target(fn, b, e)) {
                    target = inner;
                    log("[openrr] %s: NR wrapper preserved; hooking trampoline %p (export %p)", name, target, fn);
                } else {
                    log("[openrr] %s: unsupported NR trampoline; ordinary hook", name);
                }
            }
        }
    }
    const MH_STATUS c = MH_CreateHook(target, detour, real);
    const MH_STATUS e = c == MH_OK ? MH_EnableHook(target) : c;
    if (e != MH_OK) {
        log("[openrr] %s could not be hooked (%s)", name, MH_StatusToString(e));
        return false;
    }
    g_legacy_targets.push_back(target);
    return true;
}

// Init, VULKAN_Init and VULKAN_Init_ProjectID as the runtime exports them (no feature info / no GIPA, GDPA), and
// Shutdown1 with the remaining count pointer the SDK lib passes.
using PFN_L_D3D12_Init = NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, NgxVersion);
using PFN_L_D3D12_Init_Ext = NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, NgxVersion, const NgxCommonInfo*);
using PFN_L_D3D12_Init_ProjectID = NgxResult(RR_NGX_MSABI*)(const char*, int, const char*, const wchar_t*, ID3D12Device*, NgxVersion, const NgxCommonInfo*);
using PFN_L_D3D12_Init_with_ProjectID = NgxResult(RR_NGX_MSABI*)(const char*, int, const char*, const wchar_t*, ID3D12Device*, const NgxCommonInfo*, NgxVersion);
using PFN_L_GetParams = NgxResult(RR_NGX_MSABI*)(NgxParams**);
using PFN_L_PopulateParams = NgxResult(RR_NGX_MSABI*)(NgxParams*);
using PFN_L_D3D12_GetFeatureReq = NgxResult(RR_NGX_MSABI*)(IDXGIAdapter*, const NgxDiscoveryInfo*, NgxRequirement*);
using PFN_L_GetScratchSize = NgxResult(RR_NGX_MSABI*)(NgxFeature, const NgxParams*, size_t*);
using PFN_L_D3D12_CreateFeature = NgxResult(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NgxFeature, NgxParams*, NgxHandle**);
using PFN_L_D3D12_EvaluateFeature = NgxResult(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NgxHandle*, NgxParams*, void*);
using PFN_L_ReleaseFeature = NgxResult(RR_NGX_MSABI*)(NgxHandle*);
using PFN_L_Shutdown = NgxResult(RR_NGX_MSABI*)(void);
using PFN_L_D3D12_Shutdown1 = NgxResult(RR_NGX_MSABI*)(ID3D12Device*, unsigned int*);
using PFN_L_VK_Init = NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, NgxVersion);
using PFN_L_VK_Init_Ext = NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, NgxVersion, const NgxCommonInfo*);
using PFN_L_VK_Init_Ext2 = NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, NgxVersion, const NgxCommonInfo*);
using PFN_L_VK_Init_ProjectID = NgxResult(RR_NGX_MSABI*)(const char*, int, const char*, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, NgxVersion, const NgxCommonInfo*);
using PFN_L_VK_Init_ProjectID_Ext = NgxResult(RR_NGX_MSABI*)(const char*, int, const char*, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, NgxVersion, const NgxCommonInfo*);
using PFN_L_VK_GetFeatureReq = NgxResult(RR_NGX_MSABI*)(VkInstance, VkPhysicalDevice, const NgxDiscoveryInfo*, NgxRequirement*);
using PFN_L_VK_CreateFeature1 = NgxResult(RR_NGX_MSABI*)(VkDevice, VkCommandBuffer, NgxFeature, NgxParams*, NgxHandle**);
using PFN_L_VK_CreateFeature = NgxResult(RR_NGX_MSABI*)(VkCommandBuffer, NgxFeature, NgxParams*, NgxHandle**);
using PFN_L_VK_EvaluateFeature = NgxResult(RR_NGX_MSABI*)(VkCommandBuffer, const NgxHandle*, NgxParams*, void*);
using PFN_L_VK_Shutdown1 = NgxResult(RR_NGX_MSABI*)(VkDevice, unsigned int*);

PFN_L_D3D12_Init l_d3d12_init = nullptr;
PFN_L_D3D12_Init_Ext l_d3d12_init_ext = nullptr;
PFN_L_D3D12_Init_ProjectID l_d3d12_init_project = nullptr;
PFN_L_D3D12_Init_with_ProjectID l_d3d12_init_with_project = nullptr;
PFN_L_GetParams l_d3d12_get_cap_params = nullptr, l_d3d12_get_params = nullptr, l_d3d12_alloc_params = nullptr;
PFN_L_PopulateParams l_d3d12_populate_params = nullptr;
PFN_L_D3D12_GetFeatureReq l_d3d12_get_feat_req = nullptr;
PFN_L_GetScratchSize l_d3d12_get_scratch = nullptr;
PFN_L_D3D12_CreateFeature l_d3d12_create = nullptr;
PFN_L_D3D12_EvaluateFeature l_d3d12_evaluate = nullptr;
PFN_L_ReleaseFeature l_d3d12_release = nullptr;
PFN_L_Shutdown l_d3d12_shutdown = nullptr;
PFN_L_D3D12_Shutdown1 l_d3d12_shutdown1 = nullptr;
PFN_L_VK_Init l_vk_init = nullptr;
PFN_L_VK_Init_Ext l_vk_init_ext = nullptr;
PFN_L_VK_Init_Ext2 l_vk_init_ext2 = nullptr;
PFN_L_VK_Init_ProjectID l_vk_init_project = nullptr;
PFN_L_VK_Init_ProjectID_Ext l_vk_init_project_ext = nullptr;
PFN_L_GetParams l_vk_get_cap_params = nullptr, l_vk_get_params = nullptr, l_vk_alloc_params = nullptr;
PFN_L_PopulateParams l_vk_populate_params = nullptr;
PFN_L_VK_GetFeatureReq l_vk_get_feat_req = nullptr;
PFN_L_GetScratchSize l_vk_get_scratch = nullptr;
PFN_L_VK_CreateFeature1 l_vk_create1 = nullptr;
PFN_L_VK_CreateFeature l_vk_create = nullptr;
PFN_L_VK_EvaluateFeature l_vk_evaluate = nullptr;
PFN_L_ReleaseFeature l_vk_release = nullptr;
PFN_L_Shutdown l_vk_shutdown = nullptr;
PFN_L_VK_Shutdown1 l_vk_shutdown1 = nullptr;

bool legacy_owns(const std::unordered_map<unsigned int, std::unique_ptr<RrContext>>& m, const NgxHandle* h) {
    if (!h) return false;
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    return m.count(h->id) != 0;
}

// OptiScaler's parameter block says RR is there (and carries our callbacks) when this GPU can run it; otherwise it
// keeps what OptiScaler wrote.
void legacy_params(NgxParams* p, bool vk) {
    if (!p || !openrr::pe::current_config().enabled) return;
    if (!(vk ? vk_rr_capable() : d3d12_rr_capable())) return;
    if (vk) (void)provider_vk_populate_params(p);
    else (void)provider_d3d12_populate_params(p);
}

NgxResult legacy_get(PFN_L_GetParams real, NgxParams** out, bool vk) {
    const NgxResult r = real(out);
    if (r == kNgxOk && out) legacy_params(*out, vk);
    return r;
}

NgxResult RR_NGX_MSABI lh_d3d12_init(unsigned long long app, const wchar_t* path, ID3D12Device* dev, NgxVersion ver) {
    (void)provider_d3d12_init_impl(dev, nullptr);
    return l_d3d12_init(app, path, dev, ver);
}
NgxResult RR_NGX_MSABI lh_d3d12_init_ext(unsigned long long app, const wchar_t* path, ID3D12Device* dev, NgxVersion ver, const NgxCommonInfo* info) {
    (void)provider_d3d12_init_impl(dev, info);
    return l_d3d12_init_ext(app, path, dev, ver, info);
}
NgxResult RR_NGX_MSABI lh_d3d12_init_project(const char* proj, int eng, const char* ver_str, const wchar_t* path,
                                             ID3D12Device* dev, NgxVersion ver, const NgxCommonInfo* info) {
    g_ngx_engine.store(eng);
    (void)provider_d3d12_init_impl(dev, info);
    return l_d3d12_init_project(proj, eng, ver_str, path, dev, ver, info);
}
NgxResult RR_NGX_MSABI lh_d3d12_init_with_project(const char* proj, int eng, const char* ver_str, const wchar_t* path,
                                                  ID3D12Device* dev, const NgxCommonInfo* info, NgxVersion ver) {
    g_ngx_engine.store(eng);
    (void)provider_d3d12_init_impl(dev, info);
    return l_d3d12_init_with_project(proj, eng, ver_str, path, dev, info, ver);
}
NgxResult RR_NGX_MSABI lh_d3d12_get_cap_params(NgxParams** out) { return legacy_get(l_d3d12_get_cap_params, out, false); }
NgxResult RR_NGX_MSABI lh_d3d12_get_params(NgxParams** out) { return legacy_get(l_d3d12_get_params, out, false); }
NgxResult RR_NGX_MSABI lh_d3d12_alloc_params(NgxParams** out) { return legacy_get(l_d3d12_alloc_params, out, false); }
NgxResult RR_NGX_MSABI lh_d3d12_populate_params(NgxParams* p) {
    const NgxResult r = l_d3d12_populate_params(p);
    if (r == kNgxOk) legacy_params(p, false);
    return r;
}
NgxResult RR_NGX_MSABI lh_d3d12_get_feat_req(IDXGIAdapter* adapter, const NgxDiscoveryInfo* info, NgxRequirement* out) {
    if (info && info->feature == kNgxFeatureRayReconstruction && openrr::pe::current_config().enabled &&
        provider_d3d12_get_feat_req(adapter, info, out) == kNgxOk)
        return kNgxOk;
    return l_d3d12_get_feat_req ? l_d3d12_get_feat_req(adapter, info, out) : kNgxFailFeatureNotSupported;
}
NgxResult RR_NGX_MSABI lh_d3d12_get_scratch(NgxFeature feat, const NgxParams* params, size_t* out) {
    if (feat == kNgxFeatureRayReconstruction && d3d12_rr_capable()) return provider_d3d12_get_scratch(feat, params, out);
    return l_d3d12_get_scratch ? l_d3d12_get_scratch(feat, params, out) : kNgxOk;
}
NgxResult RR_NGX_MSABI lh_d3d12_create(ID3D12GraphicsCommandList* cmd, NgxFeature feature, NgxParams* params, NgxHandle** out) {
    if (feature == kNgxFeatureRayReconstruction && openrr::pe::current_config().enabled && d3d12_rr_capable() &&
        provider_d3d12_create(cmd, feature, params, out) == kNgxOk)
        return kNgxOk;
    return l_d3d12_create(cmd, feature, params, out);
}
NgxResult RR_NGX_MSABI lh_d3d12_evaluate(ID3D12GraphicsCommandList* cmd, const NgxHandle* h, NgxParams* params, void* cb) {
    if (legacy_owns(g_d3d12_rr, h)) return provider_d3d12_evaluate(cmd, h, params, cb);
    return l_d3d12_evaluate(cmd, h, params, cb);
}
NgxResult RR_NGX_MSABI lh_d3d12_release(NgxHandle* h) {
    if (legacy_owns(g_d3d12_rr, h)) return provider_d3d12_release(h);
    return l_d3d12_release(h);
}
NgxResult RR_NGX_MSABI lh_d3d12_shutdown() {
    (void)provider_d3d12_shutdown();
    return l_d3d12_shutdown ? l_d3d12_shutdown() : kNgxOk;
}
NgxResult RR_NGX_MSABI lh_d3d12_shutdown1(ID3D12Device* dev, unsigned int* remaining) {
    (void)provider_d3d12_shutdown1(dev);
    return l_d3d12_shutdown1 ? l_d3d12_shutdown1(dev, remaining) : kNgxOk;
}

NgxResult RR_NGX_MSABI lh_vk_init(unsigned long long app, const wchar_t* path, VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                                  NgxVersion ver) {
    note_ngx_vk(inst, dev, nullptr);
    return l_vk_init(app, path, inst, phys, dev, ver);
}
NgxResult RR_NGX_MSABI lh_vk_init_ext(unsigned long long app, const wchar_t* path, VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                                      NgxVersion ver, const NgxCommonInfo* info) {
    note_ngx_vk(inst, dev, info);
    return l_vk_init_ext(app, path, inst, phys, dev, ver, info);
}
NgxResult RR_NGX_MSABI lh_vk_init_ext2(unsigned long long app, const wchar_t* path, VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                                       PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa, NgxVersion ver, const NgxCommonInfo* info) {
    note_ngx_vk(inst, dev, info);
    return l_vk_init_ext2(app, path, inst, phys, dev, gipa, gdpa, ver, info);
}
NgxResult RR_NGX_MSABI lh_vk_init_project(const char* proj, int eng, const char* ver_str, const wchar_t* path, VkInstance inst,
                                          VkPhysicalDevice phys, VkDevice dev, NgxVersion ver, const NgxCommonInfo* info) {
    g_ngx_engine.store(eng);
    note_ngx_vk(inst, dev, info);
    return l_vk_init_project(proj, eng, ver_str, path, inst, phys, dev, ver, info);
}
NgxResult RR_NGX_MSABI lh_vk_init_project_ext(const char* proj, int eng, const char* ver_str, const wchar_t* path, VkInstance inst,
                                              VkPhysicalDevice phys, VkDevice dev, PFN_vkGetInstanceProcAddr gipa,
                                              PFN_vkGetDeviceProcAddr gdpa, NgxVersion ver, const NgxCommonInfo* info) {
    g_ngx_engine.store(eng);
    note_ngx_vk(inst, dev, info);
    return l_vk_init_project_ext(proj, eng, ver_str, path, inst, phys, dev, gipa, gdpa, ver, info);
}
NgxResult RR_NGX_MSABI lh_vk_get_cap_params(NgxParams** out) { return legacy_get(l_vk_get_cap_params, out, true); }
NgxResult RR_NGX_MSABI lh_vk_get_params(NgxParams** out) { return legacy_get(l_vk_get_params, out, true); }
NgxResult RR_NGX_MSABI lh_vk_alloc_params(NgxParams** out) { return legacy_get(l_vk_alloc_params, out, true); }
NgxResult RR_NGX_MSABI lh_vk_populate_params(NgxParams* p) {
    const NgxResult r = l_vk_populate_params(p);
    if (r == kNgxOk) legacy_params(p, true);
    return r;
}
NgxResult RR_NGX_MSABI lh_vk_get_feat_req(VkInstance inst, VkPhysicalDevice phys, const NgxDiscoveryInfo* info, NgxRequirement* out) {
    if (info && info->feature == kNgxFeatureRayReconstruction && openrr::pe::current_config().enabled &&
        provider_vk_get_feat_req(inst, phys, info, out) == kNgxOk)
        return kNgxOk;
    return l_vk_get_feat_req ? l_vk_get_feat_req(inst, phys, info, out) : kNgxFailFeatureNotSupported;
}
NgxResult RR_NGX_MSABI lh_vk_get_scratch(NgxFeature feat, const NgxParams* params, size_t* out) {
    if (feat == kNgxFeatureRayReconstruction && vk_rr_capable()) return provider_vk_get_scratch(feat, params, out);
    return l_vk_get_scratch ? l_vk_get_scratch(feat, params, out) : kNgxOk;
}
NgxResult RR_NGX_MSABI lh_vk_create1(VkDevice dev, VkCommandBuffer cmd, NgxFeature feature, NgxParams* params, NgxHandle** out) {
    if (feature == kNgxFeatureRayReconstruction && openrr::pe::current_config().enabled && vk_rr_capable() &&
        provider_vk_create1(dev, cmd, feature, params, out) == kNgxOk)
        return kNgxOk;
    return l_vk_create1 ? l_vk_create1(dev, cmd, feature, params, out) : kNgxFail;
}
NgxResult RR_NGX_MSABI lh_vk_create(VkCommandBuffer cmd, NgxFeature feature, NgxParams* params, NgxHandle** out) {
    if (feature == kNgxFeatureRayReconstruction && openrr::pe::current_config().enabled && vk_rr_capable() &&
        provider_vk_create(cmd, feature, params, out) == kNgxOk)
        return kNgxOk;
    return l_vk_create ? l_vk_create(cmd, feature, params, out) : kNgxFail;
}
NgxResult RR_NGX_MSABI lh_vk_evaluate(VkCommandBuffer cmd, const NgxHandle* h, NgxParams* params, void* cb) {
    if (legacy_owns(g_vk_rr, h)) return provider_vk_evaluate(cmd, h, params, cb);
    return l_vk_evaluate(cmd, h, params, cb);
}
NgxResult RR_NGX_MSABI lh_vk_release(NgxHandle* h) {
    if (legacy_owns(g_vk_rr, h)) return provider_vk_release(h);
    return l_vk_release(h);
}
NgxResult RR_NGX_MSABI lh_vk_shutdown() {
    (void)provider_vk_shutdown();
    return l_vk_shutdown ? l_vk_shutdown() : kNgxOk;
}
NgxResult RR_NGX_MSABI lh_vk_shutdown1(VkDevice dev, unsigned int* remaining) {
    (void)provider_vk_shutdown1(dev);
    return l_vk_shutdown1 ? l_vk_shutdown1(dev, remaining) : kNgxOk;
}

#define RR_LEGACY_HOOK(name, fn, real, req) legacy_hook(name, reinterpret_cast<void*>(&fn), reinterpret_cast<void**>(&real), req)

void install_legacy_ngx(HMODULE host) {
    g_host = host;
    const bool d3d12_ok = RR_LEGACY_HOOK("NVSDK_NGX_D3D12_CreateFeature", lh_d3d12_create, l_d3d12_create, true) &&
                          RR_LEGACY_HOOK("NVSDK_NGX_D3D12_EvaluateFeature", lh_d3d12_evaluate, l_d3d12_evaluate, true) &&
                          RR_LEGACY_HOOK("NVSDK_NGX_D3D12_ReleaseFeature", lh_d3d12_release, l_d3d12_release, true);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Init", lh_d3d12_init, l_d3d12_init, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Init_Ext", lh_d3d12_init_ext, l_d3d12_init_ext, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Init_ProjectID", lh_d3d12_init_project, l_d3d12_init_project, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Init_with_ProjectID", lh_d3d12_init_with_project, l_d3d12_init_with_project, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_GetCapabilityParameters", lh_d3d12_get_cap_params, l_d3d12_get_cap_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_GetParameters", lh_d3d12_get_params, l_d3d12_get_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_AllocateParameters", lh_d3d12_alloc_params, l_d3d12_alloc_params, false);
    if (!RR_LEGACY_HOOK("NVSDK_NGX_D3D12_PopulateParameters_Impl", lh_d3d12_populate_params, l_d3d12_populate_params, false))
        RR_LEGACY_HOOK("NVSDK_NGX_D3D12_PopulateParameters", lh_d3d12_populate_params, l_d3d12_populate_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_GetFeatureRequirements", lh_d3d12_get_feat_req, l_d3d12_get_feat_req, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_GetScratchBufferSize", lh_d3d12_get_scratch, l_d3d12_get_scratch, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Shutdown", lh_d3d12_shutdown, l_d3d12_shutdown, false);
    RR_LEGACY_HOOK("NVSDK_NGX_D3D12_Shutdown1", lh_d3d12_shutdown1, l_d3d12_shutdown1, false);

    const bool vk_ok = RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_EvaluateFeature", lh_vk_evaluate, l_vk_evaluate, false) &&
                       RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_ReleaseFeature", lh_vk_release, l_vk_release, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_CreateFeature1", lh_vk_create1, l_vk_create1, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_CreateFeature", lh_vk_create, l_vk_create, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Init", lh_vk_init, l_vk_init, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Init_Ext", lh_vk_init_ext, l_vk_init_ext, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Init_Ext2", lh_vk_init_ext2, l_vk_init_ext2, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Init_ProjectID", lh_vk_init_project, l_vk_init_project, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Init_ProjectID_Ext", lh_vk_init_project_ext, l_vk_init_project_ext, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_GetCapabilityParameters", lh_vk_get_cap_params, l_vk_get_cap_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_GetParameters", lh_vk_get_params, l_vk_get_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_AllocateParameters", lh_vk_alloc_params, l_vk_alloc_params, false);
    if (!RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_PopulateParameters_Impl", lh_vk_populate_params, l_vk_populate_params, false))
        RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_PopulateParameters", lh_vk_populate_params, l_vk_populate_params, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_GetFeatureRequirements", lh_vk_get_feat_req, l_vk_get_feat_req, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_GetScratchBufferSize", lh_vk_get_scratch, l_vk_get_scratch, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Shutdown", lh_vk_shutdown, l_vk_shutdown, false);
    RR_LEGACY_HOOK("NVSDK_NGX_VULKAN_Shutdown1", lh_vk_shutdown1, l_vk_shutdown1, false);

    hook_sl_dlssd(GetModuleHandleW(L"sl.dlss_d.dll"));   // normally loaded later by slInit (the dll notification)
    g_legacy_on.store(!g_legacy_targets.empty(), std::memory_order_release);
    log("[openrr] OptiScaler NGX exports hooked (D3D12=%s, Vulkan=%s); the plugin API, when OptiScaler has it, takes over",
        d3d12_ok ? "ok" : "failed", vk_ok ? "ok" : "failed");
}

// OptiScaler registered us as its DLSSD provider: it calls the provider functions itself from now on.
void remove_legacy_ngx() {
    if (!g_legacy_on.exchange(false, std::memory_order_acq_rel)) return;
    for (void* t : g_legacy_targets) {
        MH_DisableHook(t);
        MH_RemoveHook(t);
    }
    g_legacy_targets.clear();
    unhook_sl_dlssd_all();
    log("[openrr] OptiScaler NGX export hooks removed (provider registered)");
}

#undef RR_LEGACY_HOOK
