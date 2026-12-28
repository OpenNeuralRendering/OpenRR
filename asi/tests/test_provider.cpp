// SPDX-License-Identifier: GPL-3.0-or-later
// openrr-amd.asi driven as OptiScaler's Ray Reconstruction provider, out of game: a feature made at 640x360 for 1280x720,
// then frames at 960x540, as dynamic resolution gives them. The colour's blue rises from left to right, so the right edge
// of the output tells whether the whole frame was used. nvngx_dlssd.dll lies where the plugin looks (the exe's folder).
// test_provider <openrr-amd.asi> [frames] [memory]: with memory, after a first CreateFeature that found none.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include "optiscaler_plugin.h"
#include "rr_ngx_abi.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// The device out of memory while g_no_memory is on: every default-heap resource refused
bool g_no_memory = false;
using PfnCommitted = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*,
                                                 D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**);
PfnCommitted g_committed = nullptr;
HRESULT STDMETHODCALLTYPE committed(ID3D12Device* d, const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS f, const D3D12_RESOURCE_DESC* rd,
                                    D3D12_RESOURCE_STATES s, const D3D12_CLEAR_VALUE* c, REFIID id, void** out) {
    return g_no_memory && hp && hp->Type == D3D12_HEAP_TYPE_DEFAULT ? E_OUTOFMEMORY : g_committed(d, hp, f, rd, s, c, id, out);
}
void patch_committed(ID3D12Device* d) {
    void** slot = *reinterpret_cast<void***>(d) + 27;
    DWORD old = 0;
    g_committed = reinterpret_cast<PfnCommitted>(*slot);
    VirtualProtect(slot, sizeof *slot, PAGE_EXECUTE_READWRITE, &old);
    *slot = reinterpret_cast<void*>(&committed);
    VirtualProtect(slot, sizeof *slot, old, &old);
}
// the same for the Vulkan bridge ([OpenNR-RR] backend=vulkan): vkAllocateMemory answers VK_ERROR_OUT_OF_DEVICE_MEMORY
void vulkan_memory(bool refused) {
    const HMODULE m = LoadLibraryW(L"vulkan-1.dll");
    void* f = m ? reinterpret_cast<void*>(GetProcAddress(m, "vkAllocateMemory")) : nullptr;
    if (!f) return;
    static unsigned char saved[6];
    static const unsigned char kRefuse[6] = {0xb8, 0xfe, 0xff, 0xff, 0xff, 0xc3};   // mov eax, -2; ret
    if (refused) memcpy(saved, f, sizeof saved);
    DWORD old = 0;
    VirtualProtect(f, sizeof saved, PAGE_EXECUTE_READWRITE, &old);
    memcpy(f, refused ? kRefuse : saved, sizeof saved);
    VirtualProtect(f, sizeof saved, old, &old);
    FlushInstructionCache(GetCurrentProcess(), f, sizeof saved);
}

void check(HRESULT hr, const char* what) {
    if (SUCCEEDED(hr)) return;
    char b[128];
    snprintf(b, sizeof b, "%s failed (0x%08lx)", what, (unsigned long)hr);
    throw std::runtime_error(b);
}

struct Params : NgxParams {
    std::map<std::string, void*> ptrs;
    std::map<std::string, double> nums;
    Params();
};
template <class T> void RR_NGX_MSABI set_ptr(NgxParams* p, const char* k, T* v) { static_cast<Params*>(p)->ptrs[k] = v; }
template <class T> void RR_NGX_MSABI set_num(NgxParams* p, const char* k, T v) { static_cast<Params*>(p)->nums[k] = double(v); }
template <class T> NgxResult RR_NGX_MSABI get_ptr(const NgxParams* p, const char* k, T** v) {
    const auto& m = static_cast<const Params*>(p)->ptrs;
    const auto it = m.find(k);
    if (it == m.end()) return kNgxFailUnsupportedParameter;
    *v = static_cast<T*>(it->second);
    return kNgxOk;
}
template <class T> NgxResult RR_NGX_MSABI get_num(const NgxParams* p, const char* k, T* v) {
    const auto& m = static_cast<const Params*>(p)->nums;
    const auto it = m.find(k);
    if (it == m.end()) return kNgxFailUnsupportedParameter;
    *v = T(it->second);
    return kNgxOk;
}
void RR_NGX_MSABI reset(NgxParams*) {}
const NgxParamsVtbl kVtbl = {
    set_ptr<void>, set_ptr<ID3D12Resource>, set_ptr<ID3D11Resource>, set_num<int>, set_num<unsigned>, set_num<double>, set_num<float>,
    set_num<unsigned long long>, get_ptr<void>, get_ptr<ID3D12Resource>, get_ptr<ID3D11Resource>, get_num<int>, get_num<unsigned>,
    get_num<double>, get_num<float>, get_num<unsigned long long>, reset};
Params::Params() : NgxParams{&kVtbl} {}

OptiGetProcFn g_get_proc = nullptr;

OptiPluginApi make_api() {
    OptiPluginApi a{};
    a.size = sizeof a, a.version = OPTI_PLUGIN_API_VERSION;
    a.RegisterTab = [](OptiPlugin*, const char*, const char*, OptiDrawTabFn, void*) { return true; };
    a.Section = a.ItemTooltip = a.Text = a.TextDisabled = [](const char*) {};
    a.Separator = a.SameLine = a.Spacing = [] {};
    a.ItemDeactivatedAfterEdit = [] { return false; };
    a.TextColored = [](float, float, float, float, const char*) {};
    a.Button = [](const char*) { return false; };
    a.Checkbox = [](const char*, bool*) { return false; };
    a.SliderFloat = [](const char*, float*, float, float, const char*) { return false; };
    a.Combo = [](const char*, int32_t*, const char* const*, int32_t, const bool*) { return false; };
    a.GetBool = [](OptiPlugin*, const char*, bool def) { return def; };
    a.GetString = [](OptiPlugin*, const char*, char* buf, size_t n, const char* def) {
        snprintf(buf, n, "%s", def ? def : "");
        return false;
    };
    a.Log = [](OptiPlugin*, OptiLogLevel, const char* m) { printf("  %s\n", m); };
    a.RegisterProvider = [](OptiPlugin*, const char*, OptiProviderKind, OptiGetProcFn f, void*) { g_get_proc = f; return true; };
    return a;
}

constexpr auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr UINT OW = 1280, OH = 720;

struct Gpu {
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    UINT64 fv = 0;

    void init() {
        IDXGIFactory6* f = nullptr;
        IDXGIAdapter1* ad = nullptr;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "CreateDXGIFactory2");
        check(f->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)), "adapter");
        check(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC qd{};
        check(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "queue");
        check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "allocator");
        check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)), "list");
        check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
    }
    void submit() {
        check(cl->Close(), "Close");
        ID3D12CommandList* l = cl;
        q->ExecuteCommandLists(1, &l);
        check(q->Signal(fence, ++fv), "Signal");
        check(fence->SetEventOnCompletion(fv, nullptr), "fence");
        check(dev->GetDeviceRemovedReason(), "device");
        check(ca->Reset(), "allocator Reset");
        check(cl->Reset(ca, nullptr), "list Reset");
    }
    ID3D12Resource* res(D3D12_HEAP_TYPE t, D3D12_RESOURCE_DIMENSION dim, UINT64 w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_STATES st) {
        const bool tex = dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC rd{dim, 0, w, h, 1, 1, f, {1, 0}, tex ? D3D12_TEXTURE_LAYOUT_UNKNOWN : D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                               tex ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource");
        return r;
    }
    void barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        cl->ResourceBarrier(1, &x);
    }
    // a w x h texture with texel(x, y) in every pixel
    template <class F> ID3D12Resource* filled(UINT w, UINT h, DXGI_FORMAT f, UINT bpp, F&& texel) {
        ID3D12Resource* t = res(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, w, h, f, D3D12_RESOURCE_STATE_COPY_DEST);
        const UINT pitch = (w * bpp + 255) & ~255u;
        ID3D12Resource* up = res(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER, UINT64(pitch) * h, 1, DXGI_FORMAT_UNKNOWN,
                                 D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* m = nullptr;
        check(up->Map(0, nullptr, reinterpret_cast<void**>(&m)), "Map");
        for (UINT y = 0; y < h; ++y)
            for (UINT x = 0; x < w; ++x) {
                const auto v = texel(x, y);
                static_assert(sizeof v <= 16);
                memcpy(m + size_t(y) * pitch + x * bpp, &v, bpp);
            }
        up->Unmap(0, nullptr);
        D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        from.PlacedFootprint.Footprint = {f, w, h, 1, pitch};
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        barrier(t, D3D12_RESOURCE_STATE_COPY_DEST, SRV);
        submit();
        up->Release();
        return t;
    }
};

struct F4 { float v[4]; };

template <class T> T proc(const char* n) {
    void* f = g_get_proc(nullptr, n);
    if (!f) throw std::runtime_error(std::string("no ") + n);
    return reinterpret_cast<T>(f);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc < 2) return 2;
        const int frames = argc > 2 ? atoi(argv[2]) : 240;
        const HMODULE asi = LoadLibraryA(argv[1]);
        if (!asi) throw std::runtime_error("LoadLibrary: error " + std::to_string(GetLastError()));
        static const OptiPluginApi api = make_api();
        const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(asi, OPTI_PLUGIN_INIT_NAME)));
        int plugin = 0;
        if (!init || !init(&api, reinterpret_cast<OptiPlugin*>(&plugin)) || !g_get_proc) throw std::runtime_error("OptiPluginInit");
        const auto create = proc<NgxResult(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NgxFeature, NgxParams*, NgxHandle**)>("NVSDK_NGX_D3D12_CreateFeature");
        const auto eval = proc<NgxResult(RR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NgxHandle*, const NgxParams*, void*)>("NVSDK_NGX_D3D12_EvaluateFeature");
        const auto release = proc<NgxResult(RR_NGX_MSABI*)(NgxHandle*)>("NVSDK_NGX_D3D12_ReleaseFeature");

        Gpu g;
        g.init();
        proc<NgxResult(RR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, NgxVersion, const NgxCommonInfo*)>("NVSDK_NGX_D3D12_Init_Ext")(
            1, L".", g.dev, kNgxApiVersion, nullptr);
        Params p;
        p.Set("Width", 640u), p.Set("Height", 360u), p.Set("OutWidth", OW), p.Set("OutHeight", OH);
        p.Set("PerfQualityValue", 2);
        p.Set("DLSS.Feature.Create.Flags", 1 | 2 | 8);   // HDR, render-size motion vectors, depth inverted
        p.Set("DLSS.Use.HW.Depth", 1), p.Set("DLSS.Roughness.Mode", 0);
        NgxHandle old{0x01d};   // as a game that gives CreateFeature the variable it released: only written, never followed
        NgxHandle* handle = &old;
        bool starved = false;
        if (argc > 3 && !strcmp(argv[3], "memory")) {
            patch_committed(g.dev);
            vulkan_memory(g_no_memory = true);
            const NgxResult none = create(g.cl, kNgxFeatureRayReconstruction, &p, &handle);
            g_no_memory = false;
            printf("CreateFeature without memory: 0x%08X\n", unsigned(none));
            // the bridge allocates with the network, beside the first frames: refused until the feature gives up
            starved = ngx_ok(none);
            if (!starved) {
                vulkan_memory(false);
                handle = &old;
            }
        }
        if (!starved)
            if (const NgxResult r = create(g.cl, kNgxFeatureRayReconstruction, &p, &handle); ngx_failed(r) || !handle)
                throw std::runtime_error("CreateFeature failed");
        g.submit();

        ID3D12Resource* out = g.res(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, OW, OH, DXGI_FORMAT_R32G32B32A32_FLOAT, UAV);
        ID3D12Resource* rb = g.res(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_BUFFER, UINT64(OW) * 16 * OH, 1, DXGI_FORMAT_UNKNOWN,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
        static float world[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        static float clip[16] = {1, 0, 0, 0, 0, 1.7778f, 0, 0, 0, 0, 0, 1, 0, 0, 0.1f, 0};
        const auto run = [&](UINT w, UINT h) {
            const auto flat = [&](float a, float b, float c, float d) {
                return g.filled(w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, [=](UINT, UINT) { return F4{a, b, c, d}; });
            };
            p.Set("Color", g.filled(w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, [&](UINT x, UINT) { return F4{0.4f, 0.4f, 0.1f + 0.6f * x / w, 1}; }));
            p.Set("DLSS.Input.DiffuseAlbedo", flat(0.5f, 0.5f, 0.5f, 1)), p.Set("DLSS.Input.SpecularAlbedo", flat(0.04f, 0.04f, 0.04f, 1));
            p.Set("GBuffer.Normals", flat(0, 0, -1, 0));
            p.Set("GBuffer.Roughness", g.filled(w, h, DXGI_FORMAT_R32_FLOAT, 4, [](UINT, UINT) { return 0.5f; }));
            p.Set("Depth", g.filled(w, h, DXGI_FORMAT_R32_FLOAT, 4, [](UINT, UINT) { return 0.02f; }));
            p.Set("MotionVectors", g.filled(w, h, DXGI_FORMAT_R32G32_FLOAT, 8, [](UINT, UINT) { return F4{}; }));
            p.Set("Output", out);
            p.Set("WorldToViewMatrix", static_cast<void*>(world)), p.Set("ViewToClipMatrix", static_cast<void*>(clip));
            p.Set("MV.Scale.X", 1.0f), p.Set("MV.Scale.Y", 1.0f);
            p.Set("DLSS.Render.Subrect.Dimensions.Width", w), p.Set("DLSS.Render.Subrect.Dimensions.Height", h);
            for (int i = 0; i < frames; ++i) {
                p.Set("Reset", i == 0 ? 1 : 0);
                p.Set("Jitter.Offset.X", i & 1 ? 0.25f : -0.25f), p.Set("Jitter.Offset.Y", i & 2 ? 0.125f : -0.125f);
                if (ngx_failed(eval(g.cl, handle, &p, nullptr))) throw std::runtime_error("EvaluateFeature failed");
                g.submit();
                Sleep(20);   // the network is built beside the first frames
            }
            g.barrier(out, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION from{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            to.PlacedFootprint.Footprint = {DXGI_FORMAT_R32G32B32A32_FLOAT, OW, OH, 1, OW * 16};
            g.cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            g.barrier(out, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
            g.submit();
            const float* m = nullptr;
            check(rb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&m))), "Map");
            double blue = 0;
            for (UINT y = OH / 4; y < OH * 3 / 4; ++y)
                for (UINT x = OW - 64; x < OW - 16; ++x) blue += m[(size_t(y) * OW + x) * 4 + 2];
            rb->Unmap(0, nullptr);
            blue /= double(OH / 2) * 48;
            printf("%ux%u: blue near the right edge %.4f\n", w, h, blue);
            return blue;
        };
        if (starved) {
            try { run(640, 360); } catch (const std::exception& e) { printf("without memory: %s\n", e.what()); g.submit(); }
            vulkan_memory(false);
            release(handle), handle = &old;
            if (const NgxResult r = create(g.cl, kNgxFeatureRayReconstruction, &p, &handle); ngx_failed(r) || !handle)
                throw std::runtime_error("CreateFeature failed with memory again");
            g.submit();
        }
        if (handle == &old || old.id != 0x01d) throw std::runtime_error("CreateFeature wrote into the handle the game had");
        const double made = run(640, 360), up = run(960, 540);
        if (ngx_failed(release(handle))) throw std::runtime_error("ReleaseFeature failed");
        g.submit();
        // OptiScaler shuts the provider down first and releases the feature after it
        handle = &old;
        if (const NgxResult r = create(g.cl, kNgxFeatureRayReconstruction, &p, &handle); ngx_failed(r) || handle == &old)
            throw std::runtime_error("CreateFeature after ReleaseFeature failed");
        g.submit();
        const unsigned id = handle->id;
        proc<NgxResult(RR_NGX_MSABI*)(ID3D12Device*)>("NVSDK_NGX_D3D12_Shutdown1")(g.dev);
        if (handle->id != id || !ngx_failed(release(handle))) throw std::runtime_error("the shutdown freed the handle");
        if (!(made > 0.4) || !(std::fabs(up - made) < 0.03)) throw std::runtime_error("the larger frame was cut");
        printf("PROVIDER: ALL OK\n");
        fflush(stdout);
        TerminateProcess(GetCurrentProcess(), 0);
    } catch (const std::exception& e) {
        printf("PROVIDER: FAILED: %s\n", e.what());
        fflush(stdout);
        ExitProcess(1);   // the ASI writes its log out
    }
}
