// SPDX-License-Identifier: GPL-3.0-or-later
// Drives OpenNrRrRuntime.dll through its D3D12 path as a game would: the scene's guides as D3D12 textures,
// RecordInputs on one list, Enqueue between two ExecuteCommandLists, RecordOutput on the second, and compares each
// frame's output texture with the output NGX produced for the same frame in a capture.
//
// usage: opennr_rr_validate <runtime.dll> <data dir> <nvngx_dlssd.dll> <scene dir> <capture frames dir> <out WxH>
//                           [frames] [fast|faithful] [split|loop|display]
// split, loop, display: ABI 2, EnqueueNetwork + EnqueuePost; loop and display send the denoised image through a
// texture of the host and back (no edit), so the output must match the plain run bit for bit.
// ONR_VALIDATE_HALF=1: the image asked for as rgba16f. ONR_VALIDATE_COPIES=n: n buffer -> texture -> buffer round trips (0: none)
// in the hop (2 = the four copies of the mochizuki hop). With ONR_VALIDATE_LOOP, the hop's timeline on the GPU (ABI 3
// GetHopTiming and D3D12 timestamps around the host's lists, in QueryPerformanceCounter ticks).
// ONR_VALIDATE_BACKEND=auto|d3d12|vulkan: the backend asked for at Create (default vulkan). With the D3D12 backend
// (ABI 4) the frame is one Record on the game's list (a hop: Record, the host's list, RecordPost on the second list).
// ONR_VALIDATE_D3D12_DEBUG=1: the D3D12 debug layer (2: also GPU-based validation, under which ELF kernels write nothing),
// every message counted by text and printed at exit (`d3d12 debug:` lines); ONR_VALIDATE_D3D12_DENY=id,id,... drops those ids.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "guide_case.hpp"
#include "opennr_rr_api.h"

namespace {

// ONR_VALIDATE_NO_AMD_EXT=1: the runtime finds no AmdExtD3DCreateInterface, as with a driver that dropped it
FARPROC WINAPI proc_no_amd_ext(HMODULE m, LPCSTR n) {
    return HIWORD(n) && !strcmp(n, "AmdExtD3DCreateInterface") ? nullptr : GetProcAddress(m, n);
}
void hide_amd_ext(HMODULE dll) {
    auto* b = reinterpret_cast<uint8_t*>(dll);
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS*>(b + reinterpret_cast<IMAGE_DOS_HEADER*>(b)->e_lfanew);
    const auto& iat = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IAT];
    const FARPROC real = GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetProcAddress");
    for (auto* p = reinterpret_cast<FARPROC*>(b + iat.VirtualAddress); p < reinterpret_cast<FARPROC*>(b + iat.VirtualAddress + iat.Size); ++p)
        if (DWORD old; *p == real && VirtualProtect(p, sizeof *p, PAGE_READWRITE, &old)) *p = reinterpret_cast<FARPROC>(proc_no_amd_ext);
}

// never destroyed: the debug layer still calls back (live objects) while the DLLs unload
std::map<std::string, int>& g_dbg = *new std::map<std::string, int>;
std::mutex& g_dbg_m = *new std::mutex;

void debug_layer() {
    const char* e = getenv("ONR_VALIDATE_D3D12_DEBUG");
    if (!e || !atoi(e)) return;
    ID3D12Debug1* d = nullptr;
    if (FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&d)))) throw std::runtime_error("D3D12GetDebugInterface failed");
    d->EnableDebugLayer();
    if (atoi(e) >= 2) d->SetEnableGPUBasedValidation(TRUE);
    d->Release();
}

bool debug_messages(ID3D12Device* dev) {
    ID3D12InfoQueue1* iq = nullptr;
    if (!getenv("ONR_VALIDATE_D3D12_DEBUG") || FAILED(dev->QueryInterface(IID_PPV_ARGS(&iq)))) return false;
    std::vector<D3D12_MESSAGE_ID> deny;
    for (const char* p = getenv("ONR_VALIDATE_D3D12_DENY"); p && *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr)
        deny.push_back(D3D12_MESSAGE_ID(atoi(p)));
    if (!deny.empty()) {
        D3D12_INFO_QUEUE_FILTER flt{};
        flt.DenyList.NumIDs = UINT(deny.size());
        flt.DenyList.pIDList = deny.data();
        iq->PushStorageFilter(&flt);
    }
    DWORD cookie = 0;
    auto cb = [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY sev, D3D12_MESSAGE_ID id, LPCSTR text, void*) {
        std::lock_guard<std::mutex> l(g_dbg_m);
        ++g_dbg["sev " + std::to_string(int(sev)) + " id " + std::to_string(int(id)) + ": " + text];
    };
    return SUCCEEDED(iq->RegisterMessageCallback(cb, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &cookie));
}

void debug_report() {
    std::lock_guard<std::mutex> l(g_dbg_m);
    int n = 0;
    for (auto& [t, c] : g_dbg) printf("d3d12 debug: %dx %s\n", c, t.c_str()), n += c;
    printf("d3d12 debug: %d messages\n", n);
}

void hr_check(HRESULT hr, const char* what) {
    if (FAILED(hr)) throw std::runtime_error(std::string(what) + " failed");
}

std::vector<uint8_t> read_file(const std::wstring& p) {
    std::ifstream f(std::filesystem::path(p), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read a scene file");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

// numbers of key[...] in the n-th frame object of sequence.json (the frames array is the last thing with these keys)
std::vector<double> json_list(const std::string& js, size_t from, const char* key) {
    size_t k = js.find(std::string("\"") + key + "\"", from);
    std::vector<double> v;
    if (k == std::string::npos) return v;
    size_t p = js.find_first_of("[0123456789-", js.find(':', k) + 1);
    if (js[p] != '[') return {strtod(js.c_str() + p, nullptr)};
    ++p;
    while (isspace(uint8_t(js[p]))) ++p;
    while (js[p] != ']') {
        char* e;
        v.push_back(strtod(js.c_str() + p, &e));
        p = size_t(e - js.c_str());
        while (js[p] == ',' || isspace(uint8_t(js[p]))) ++p;
    }
    return v;
}

float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}

struct Tex {
    ID3D12Resource* res = nullptr;
    DXGI_FORMAT fmt;
    UINT w, h, bpp;
};

// ONR_VALIDATE_RE9: the scene in Resident Evil Requiem's formats, written and read here on the CPU on their own
// (independently of the runtime's kernels)
uint16_t f2h_exact(double x) {   // x exactly representable in fp16, >= 0
    if (x == 0) return 0;
    int k = 0;
    std::frexp(x, &k);
    if (k - 1 < -14) return uint16_t(std::ldexp(x, 24));
    return uint16_t((k + 14) << 10 | uint32_t(std::ldexp(x, -(k - 1)) * 1024 - 1024));
}
// R9G9B9E5 with round-to-zero (the D3D rule, as the GPU's own typed store does)
uint32_t rgb9e5_of(const float c[3]) {
    double v[3], mx = 0;
    for (int i = 0; i < 3; ++i) v[i] = c[i] > 0 ? std::min(double(c[i]), 65408.0) : 0.0, mx = std::max(mx, v[i]);
    const int e = mx >= std::ldexp(1.0, -16) ? int(std::floor(std::log2(mx))) + 16 : 0;
    uint32_t r = uint32_t(e) << 27;
    for (int i = 0; i < 3; ++i) r |= uint32_t(std::floor(v[i] / std::ldexp(1.0, e - 24))) << (9 * i);
    return r;
}
double rgb9e5_ch(uint32_t u, int i) { return std::ldexp(double((u >> (9 * i)) & 511), int(u >> 27) - 24); }
// unsigned small float, n mantissa bits, bias 15, truncated (values in [0, 1] here)
uint32_t uf_of(double x, int n) {
    if (x < std::ldexp(1.0, -14)) return uint32_t(std::ldexp(x, 14 + n));
    const int k = int(std::floor(std::log2(x)));
    return uint32_t(k + 15) << n | uint32_t(std::ldexp(std::ldexp(x, -k) - 1, n));
}
double uf_val(uint32_t v, int n) {
    const uint32_t e = v >> n, m = v & ((1u << n) - 1);
    return e ? std::ldexp(double(m | 1u << n), int(e) - 15 - n) : std::ldexp(double(m), -14 - n);
}

struct StagedDataDir {
    std::wstring data_dir;
    std::wstring cache_dir;
    std::filesystem::path temp_root;

    StagedDataDir(const wchar_t* orig_data, const wchar_t* env_cache, const char* env_aco) {
        if (env_cache && *env_cache) cache_dir = env_cache;
        const char* env_rm_spv = getenv("ONR_TEST_REMOVE_SPV");
        const bool need_stage = (env_aco && *env_aco) || (env_rm_spv && *env_rm_spv);
        if (!need_stage) {
            data_dir = orig_data ? orig_data : L"";
            return;
        }
        wchar_t tmp[MAX_PATH] = {};
        GetTempPathW(MAX_PATH, tmp);
        wchar_t tag[96] = {};
        swprintf_s(tag, L"openrr_val_stage_%lu_%llu", GetCurrentProcessId(), GetTickCount64());
        temp_root = std::filesystem::path(tmp) / tag;
        std::filesystem::create_directories(temp_root);
        const std::filesystem::path src_data(orig_data);
        for (const wchar_t* sub : {L"shaders", L"shaders-gfx11", L"aco"}) {
            if (std::filesystem::exists(src_data / sub)) {
                std::filesystem::copy(src_data / sub, temp_root / sub,
                                      std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
            }
        }
        if (env_aco && *env_aco) {
            std::filesystem::path aco_src(env_aco);
            std::filesystem::remove_all(temp_root / "aco");
            if (std::filesystem::exists(aco_src)) {
                for (const char* tgt : {"gfx1201", "gfx1200"}) {
                    const auto dst = temp_root / "aco" / tgt / "openrr-d3d12-v1";
                    std::filesystem::create_directories(dst.parent_path());
                    std::filesystem::copy(aco_src, dst,
                                          std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
                }
            }
        }
        if (env_rm_spv && *env_rm_spv) {
            std::string list(env_rm_spv);
            size_t pos = 0;
            while (pos < list.size()) {
                size_t comma = list.find(',', pos);
                if (comma == std::string::npos) comma = list.size();
                std::string name = list.substr(pos, comma - pos);
                if (!name.empty()) {
                    for (const wchar_t* sub : {L"shaders", L"shaders-gfx11"}) {
                        std::error_code ec;
                        std::filesystem::remove(temp_root / sub / name, ec);
                    }
                }
                pos = comma + 1;
            }
        }
        if (cache_dir.empty()) {
            const auto cdir = temp_root / "cache";
            std::filesystem::create_directories(cdir);
            cache_dir = cdir.wstring();
        }
        data_dir = temp_root.wstring();
    }

    ~StagedDataDir() {
        if (!temp_root.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(temp_root, ec);
        }
    }
};

}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 7) {
        printf("usage: opennr_rr_validate <runtime.dll> <data dir> <nvngx_dlssd.dll> <scene dir> <capture frames dir> <WxH> [frames] [fast|faithful] "
               "[split|loop|display]\n");
        return 2;
    }
    try {
        UINT OW = 0, OH = 0;
        swscanf_s(argv[6], L"%ux%u", &OW, &OH);
        int nframes = argc > 7 ? _wtoi(argv[7]) : 12;
        bool faithful = argc > 8 && !wcscmp(argv[8], L"faithful");
        // -1: ABI 1 Enqueue; otherwise the OnrRrEdit given to EnqueueNetwork
        int edit = -1;
        if (argc > 9) edit = !wcscmp(argv[9], L"loop") ? ONR_RR_EDIT_LOOP : !wcscmp(argv[9], L"display") ? ONR_RR_EDIT_DISPLAY : ONR_RR_EDIT_OFF;
        std::wstring scene = argv[4], frames = argv[5];
        std::string js;
        {
            auto b = read_file(scene + L"\\sequence.json");
            js.assign(b.begin(), b.end());
        }
        auto rs = json_list(js, 0, "render_size");
        UINT RW = UINT(rs[0]), RH = UINT(rs[1]);
        size_t fr0 = js.find("\"frames\"");

        HMODULE dll = LoadLibraryW(argv[1]);
        if (!dll) throw std::runtime_error("cannot load the runtime DLL");
        if (getenv("ONR_VALIDATE_NO_AMD_EXT")) hide_amd_ext(dll);
        if (auto vk_load = reinterpret_cast<void(*)()>(GetProcAddress(dll, "rr_vk_load"))) vk_load();
        auto get = reinterpret_cast<PFN_OnrRrGetApi>(GetProcAddress(dll, "OnrRrGetApi"));
        OnrRrApi4 a4{};
        OnrRrApi3& a3 = a4.v3;
        OnrRrApi2& a2 = a3.v2;
        if (!get) throw std::runtime_error("OnrRrGetApi");
        if (get(ONR_RR_ABI_VERSION_4, &a2.v1)) {
            a4 = {};
            if (get(ONR_RR_ABI_VERSION_3, &a2.v1)) throw std::runtime_error("OnrRrGetApi");
        }
        OnrRrApi& api = a2.v1;
        // ONR_VALIDATE_NO_NOTIFY=1: a host without the lifecycle calls (our OptiScaler, 0.1.7 hosts)
        auto sym = [&](const char* n) { return getenv("ONR_VALIDATE_NO_NOTIFY") ? FARPROC(nullptr) : GetProcAddress(dll, n); };
        auto note_list_reset = reinterpret_cast<void (*)(void*, void*)>(sym("OnrRrNotifyD3d12ListReset"));
        auto note_list_released = reinterpret_cast<void (*)(void*)>(sym("OnrRrNotifyD3d12ListReleased"));
        auto note_alloc_reset = reinterpret_cast<void (*)(void*)>(sym("OnrRrNotifyD3d12AllocatorReset"));
        auto note_alloc_released = reinterpret_cast<void (*)(void*)>(sym("OnrRrNotifyD3d12AllocatorReleased"));
        auto reset_pair = [&](ID3D12CommandAllocator* a, ID3D12GraphicsCommandList* l) {
            hr_check(a->Reset(), "allocator reset");
            if (note_alloc_reset) note_alloc_reset(a);
            hr_check(l->Reset(a, nullptr), "list reset");
            if (note_list_reset) note_list_reset(l, a);
        };
        const bool half = getenv("ONR_VALIDATE_HALF") != nullptr;
        const int copies = getenv("ONR_VALIDATE_COPIES") ? std::max(0, atoi(getenv("ONR_VALIDATE_COPIES"))) : 1;

        IDXGIFactory6* fac = nullptr;
        hr_check(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)), "CreateDXGIFactory2");
        IDXGIAdapter1* ad = nullptr;
        const wchar_t* gpu_filter = _wgetenv(L"ONR_GPU_NAME");
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* cand = nullptr;
            if (fac->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&cand)) == DXGI_ERROR_NOT_FOUND)
                break;
            DXGI_ADAPTER_DESC1 d{};
            cand->GetDesc1(&d);
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { cand->Release(); continue; }
            if (gpu_filter && *gpu_filter) {
                if (wcsstr(d.Description, gpu_filter)) { ad = cand; break; }
            } else if (d.VendorId == 0x1002) {
                ad = cand; break;
            }
            cand->Release();
        }
        if (!ad) hr_check(fac->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)), "adapter");
        DXGI_ADAPTER_DESC1 add;
        ad->GetDesc1(&add);
        ID3D12Device* dev = nullptr;
        debug_layer();
        hr_check(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        const bool dbg = debug_messages(dev);
        printf("D3D12 adapter: %ls\n", add.Description);
        LUID luid = dev->GetAdapterLuid();
        char err[512] = {};
        if (api.Check(&luid, argv[3])) {
            api.GetLastError(err, sizeof err);
            printf("Check: unsupported: %s\n", err);
            return 1;
        }
        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        ID3D12CommandQueue* q = nullptr;
        hr_check(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "queue");
        // 0, 1: the game's halves; 2: the host's hop; 3, 4: a timestamp before EnqueueNetwork and after EnqueuePost
        ID3D12CommandAllocator* al[5];
        ID3D12GraphicsCommandList* cl[5];
        for (int i = 0; i < 5; ++i) {
            hr_check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i])), "allocator");
            hr_check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[i], nullptr, IID_PPV_ARGS(&cl[i])), "list");
            if (note_list_reset) note_list_reset(cl[i], al[i]);
            cl[i]->Close();
        }
        ID3D12Fence* fence = nullptr;
        hr_check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
        uint64_t fv = 0;
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        auto wait_gpu = [&] {
            q->Signal(fence, ++fv);
            if (fence->GetCompletedValue() < fv) fence->SetEventOnCompletion(fv, ev), WaitForSingleObject(ev, INFINITE);
        };

        auto make_tex = [&](UINT w, UINT h, DXGI_FORMAT f, UINT bpp, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl};
            Tex t{nullptr, f, w, h, bpp};
            hr_check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&t.res)), "texture");
            return t;
        };
        auto make_buf = [&](UINT64 n, D3D12_HEAP_TYPE type) {
            D3D12_HEAP_PROPERTIES hp{type};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            ID3D12Resource* r = nullptr;
            hr_check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                  type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST,
                                                  nullptr, IID_PPV_ARGS(&r)),
                     "buffer");
            return r;
        };
        const D3D12_RESOURCE_STATES SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        // ONR_VALIDATE_RE9=1: the guides in Resident Evil Requiem's formats (colour R9G9B9E5, albedos R11G11B10, depth in
        // the depth plane of an R32G8X24 depth-stencil, hit distance R32, roughness in normals.w and no roughness
        // texture) and an R9G9B9E5 output; =ref: the same values in the formats above (rgba16f colour / albedos with
        // alpha 1, R32 depth) and an rgba16f output whose hash is taken over its R9G9B9E5 encoding: both must give the
        // same hashes
        const char* re9e = getenv("ONR_VALIDATE_RE9");
        const int re9 = !re9e ? 0 : !strcmp(re9e, "ref") ? 2 : 1;
        struct G { const wchar_t* dir; DXGI_FORMAT f; UINT bpp; DXGI_FORMAT up; D3D12_RESOURCE_FLAGS fl; };
        G gs[8] = {{L"color", DXGI_FORMAT_R16G16B16A16_FLOAT, 8}, {L"diffuse_albedo", DXGI_FORMAT_R8G8B8A8_UNORM, 4},
                   {L"specular_albedo", DXGI_FORMAT_R8G8B8A8_UNORM, 4}, {L"normals", DXGI_FORMAT_R16G16B16A16_FLOAT, 8},
                   {L"roughness", DXGI_FORMAT_R16_FLOAT, 2}, {L"depth", DXGI_FORMAT_R32_FLOAT, 4},
                   {L"motion_vectors", DXGI_FORMAT_R16G16_FLOAT, 4}, {L"specular_hit_distance", DXGI_FORMAT_R16_FLOAT, 2}};
        if (re9 == 1) {
            gs[0].f = DXGI_FORMAT_R9G9B9E5_SHAREDEXP, gs[0].bpp = 4;
            gs[1].f = gs[2].f = DXGI_FORMAT_R11G11B10_FLOAT;
            gs[5].f = DXGI_FORMAT_R32G8X24_TYPELESS, gs[5].up = DXGI_FORMAT_R32_TYPELESS, gs[5].fl = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            gs[7].f = DXGI_FORMAT_R32_FLOAT, gs[7].bpp = 4;
        } else if (re9 == 2) {
            gs[1].f = gs[2].f = DXGI_FORMAT_R16G16B16A16_FLOAT, gs[1].bpp = gs[2].bpp = 8;
        }
        for (auto& g : gs)
            if (!g.up) g.up = g.f;
        // ONR_VALIDATE_TYPELESS=1: the guides and the output as typeless textures (the same hashes)
        const bool typeless = !re9 && getenv("ONR_VALIDATE_TYPELESS");
        if (typeless)
            for (auto& g : gs)
                g.f = g.f == DXGI_FORMAT_R16G16B16A16_FLOAT ? DXGI_FORMAT_R16G16B16A16_TYPELESS : g.f == DXGI_FORMAT_R8G8B8A8_UNORM ? DXGI_FORMAT_R8G8B8A8_TYPELESS
                      : g.f == DXGI_FORMAT_R16_FLOAT        ? DXGI_FORMAT_R16_TYPELESS : g.f == DXGI_FORMAT_R32_FLOAT        ? DXGI_FORMAT_R32_TYPELESS
                                                                                                                         : DXGI_FORMAT_R16G16_TYPELESS;
        // RE9's output: R9G9B9E5 with a UAV when the GPU takes one (the game's has render target and UAV flags)
        D3D12_FEATURE_DATA_FORMAT_SUPPORT e5{DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
        const bool e5_uav = SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &e5, sizeof e5)) &&
                            (e5.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
        const D3D12_RESOURCE_STATES out_state = re9 == 1 && !e5_uav ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const GuideCase gc(RW, RH);
        Tex tex[8];
        // ONR_VALIDATE_TIGHT=1: the guides with USE_TIGHT_ALIGNMENT, as Pragmata's motion vectors; =2: the output too. The same
        // hashes. Every Close() of a list the runtime recorded on is checked before anything runs.
        const int tight = getenv("ONR_VALIDATE_TIGHT") ? atoi(getenv("ONR_VALIDATE_TIGHT")) : 0;
        for (auto& g : gs)
            if (tight) g.fl |= D3D12_RESOURCE_FLAGS(0x400);
        for (int i = 0; i < 8; ++i) tex[i] = make_tex(gc.tw(i, RW), gc.th(i, RH), gs[i].f, gs[i].bpp, gs[i].fl, SRV);
        if (tight) printf("tight alignment: motion vectors' desc flags 0x%x, alignment %llu\n", tex[6].res->GetDesc().Flags, tex[6].res->GetDesc().Alignment);
        Tex out = re9 == 1 ? make_tex(OW, OH, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 4, e5_uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE, out_state)
                           : make_tex(OW, OH, typeless ? DXGI_FORMAT_R16G16B16A16_TYPELESS : DXGI_FORMAT_R16G16B16A16_FLOAT, 8,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAGS(tight == 2 ? 0x400 : 0),
                                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // ONR_VALIDATE_RETEX=1: the guides and the output released and made again before every frame, the GPU done with them
        // (the same hashes: the driver gives handles and memory back for other textures)
        auto retex = [&] {
            for (Tex* t : {&tex[0], &tex[1], &tex[2], &tex[3], &tex[4], &tex[5], &tex[6], &tex[7], &out}) t->res->Release();
            out = make_tex(OW, OH, out.fmt, out.bpp, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, out_state);
            for (int i = 7; i >= 0; --i) tex[i] = make_tex(gc.tw(i, RW), gc.th(i, RH), gs[i].f, gs[i].bpp, gs[i].fl, SRV);
        };
        if (re9) {
            D3D12_RESOURCE_DESC dd = tex[5].res->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            dev->GetCopyableFootprints(&dd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
            printf("RE9 formats (%s): colour %d, albedos %d, depth %d (plane 0 footprint: format %d, row pitch %u), hit %d, output %d%s\n",
                   re9 == 1 ? "as the game" : "reference", int(gs[0].f), int(gs[1].f), int(gs[5].f), int(fp.Footprint.Format), fp.Footprint.RowPitch,
                   int(gs[7].f), int(out.fmt), re9 == 1 ? (e5_uav ? " with a UAV" : " without a UAV") : "");
        }
        // ONR_VALIDATE_DM_SHIFT=n (with ONR_VALIDATE_DM): the mask is a texture of its own, roughness * 2^n (exact in
        // fp16, values far above 1 as Resident Evil Requiem's); ONR_VALIDATE_DM_PRECLAMP=1 clamps it to 0..1 here, so
        // the runtime's ONR_RR_FRAME_DM_CLAMP (ONR_VALIDATE_DM_CLAMP=1) on the unclamped mask must give the same hashes
        const int dm_shift = getenv("ONR_VALIDATE_DM_SHIFT") ? atoi(getenv("ONR_VALIDATE_DM_SHIFT")) : 0;
        const bool dm_preclamp = getenv("ONR_VALIDATE_DM_PRECLAMP") != nullptr;
        Tex dmt = dm_shift ? make_tex(RW, RH, DXGI_FORMAT_R16_FLOAT, 2, D3D12_RESOURCE_FLAG_NONE, SRV) : Tex{};
        // ONR_VALIDATE_TL_SPARSE=p (measurements): the layer is the colour in 32x32 tiles covering ~p% of the frame and +0
        // elsewhere (particles over a mostly empty layer)
        const int tl_sparse = getenv("ONR_VALIDATE_TL_SPARSE") ? atoi(getenv("ONR_VALIDATE_TL_SPARSE")) : -1;
        Tex tlt = tl_sparse >= 0 ? make_tex(RW, RH, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, D3D12_RESOURCE_FLAG_NONE, SRV) : Tex{};
        // ONR_VALIDATE_TLO=1 (with ONR_VALIDATE_TL): the layer's alpha as its opacity, in every channel; the opacity's path
        // must give the layer-only hashes. ONR_VALIDATE_RESP=0 / ONR_VALIDATE_DOF=0: a zero texture as the mask / guide
        // (the 64-byte record path must give the hashes without them). ONR_VALIDATE_TLMV=1: zero layer motion vectors at
        // the output size (committed resources start zeroed)
        const char* tloe = getenv("ONR_VALIDATE_TLO");
        Tex tot = tloe && !strcmp(tloe, "1") ? make_tex(RW, RH, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, D3D12_RESOURCE_FLAGS(tight ? 0x400 : 0), SRV) : Tex{};
        Tex zt = make_tex(RW, RH, DXGI_FORMAT_R16_FLOAT, 2, D3D12_RESOURCE_FLAG_NONE, SRV);
        Tex tmv = getenv("ONR_VALIDATE_TLMV") ? make_tex(OW, OH, DXGI_FORMAT_R16G16_FLOAT, 4, D3D12_RESOURCE_FLAGS(tight ? 0x400 : 0), SRV) : Tex{};
        UINT64 up_stride = ((UINT64(RW) * 8 + 255) & ~255ull) * RH;
        // a game dump's scene (tools/rrdump.py) may also have ColorBeforeTransparency and the SSS guide, per frame
        struct X { const wchar_t* dir; DXGI_FORMAT f; UINT bpp; Tex t; };
        X xs[2] = {{L"color_before_transparency", DXGI_FORMAT_R16G16B16A16_FLOAT, 8}, {L"sss_guide", DXGI_FORMAT_R16_FLOAT, 2}};
        for (auto& x : xs)
            if (GetFileAttributesW((scene + L"\\" + x.dir).c_str()) != INVALID_FILE_ATTRIBUTES) x.t = make_tex(RW, RH, x.f, x.bpp, D3D12_RESOURCE_FLAG_NONE, SRV);
        ID3D12Resource* upload = make_buf(up_stride * 13, D3D12_HEAP_TYPE_UPLOAD);
        UINT opitch = OW * out.bpp;
        ID3D12Resource* rb = make_buf(UINT64(opitch) * OH, D3D12_HEAP_TYPE_READBACK);
        Tex hop = make_tex(RW, RH, half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT, half ? 8 : 16, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COMMON);
        // timestamps: before EnqueueNetwork, hop list start, hop list end, after EnqueuePost
        D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4, 0};
        ID3D12QueryHeap* qh = nullptr;
        hr_check(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh)), "query heap");
        ID3D12Resource* qrb = make_buf(4 * 8, D3D12_HEAP_TYPE_READBACK);
        UINT64 tsf = 0;
        q->GetTimestampFrequency(&tsf);
        LARGE_INTEGER qpf;
        QueryPerformanceFrequency(&qpf);
        struct HostTimes { uint64_t pre, h0, h1, post; };
        std::map<uint64_t, HostTimes> host_times;   // by hop number
        uint64_t hops = 0;
        // ONR_VALIDATE_LOAD=n: n copies of 256 MB on the game's list before the evaluate (a game's frame, so the clock and
        // the queue look like in play); the path's timeline then comes from timestamps around RecordInputs / RecordOutput
        // and, with ONR_RR_TIME_ALL in the runtime, its Vulkan span (GetHopTiming numbers every network frame)
        const int load = getenv("ONR_VALIDATE_LOAD") ? std::max(0, atoi(getenv("ONR_VALIDATE_LOAD"))) : 0;
        ID3D12Resource* lsrc = load ? make_buf(256ull << 20, D3D12_HEAP_TYPE_DEFAULT) : nullptr;
        ID3D12Resource* ldst = load ? make_buf(256ull << 20, D3D12_HEAP_TYPE_DEFAULT) : nullptr;
        ID3D12QueryHeap* ph = nullptr;
        D3D12_QUERY_HEAP_DESC phd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4, 0};
        hr_check(dev->CreateQueryHeap(&phd, IID_PPV_ARGS(&ph)), "query heap");
        ID3D12Resource* prb = make_buf(4 * 8, D3D12_HEAP_TYPE_READBACK);
        std::map<uint64_t, HostTimes> path_times;   // by network frame: inputs start / end, output start / end
        double enqueue_cpu = 0;
        int enqueue_n = 0;
        double record_cpu = 0;   // Record's own time on the CPU
        int record_n = 0;

        const char* be = getenv("ONR_VALIDATE_BACKEND");
        const uint32_t choice = !be ? ONR_RR_BACKEND_CHOICE_VULKAN : !_stricmp(be, "d3d12") ? ONR_RR_BACKEND_CHOICE_D3D12
                                : !_stricmp(be, "auto")                       ? ONR_RR_BACKEND_CHOICE_AUTO
                                                                              : ONR_RR_BACKEND_CHOICE_VULKAN;
        const StagedDataDir staged(argv[2], _wgetenv(L"ONR_CACHE_DIR"), getenv("ONR_ACO_DIR"));
        const wchar_t* log_path_env = _wgetenv(L"ONR_LOG_PATH");
        OnrRrCreateInfo ci{sizeof ci, faithful ? uint32_t(ONR_RR_MODE_FAITHFUL) : uint32_t(ONR_RR_MODE_FAST), dev, RW, RH, OW, OH, argv[3],
                           staged.cache_dir.empty() ? nullptr : staged.cache_dir.c_str(), staged.data_dir.c_str(), log_path_env, choice};
        void* ctx = nullptr;
        if (api.Create(&ci, &ctx)) {
            api.GetLastError(err, sizeof err);
            throw std::runtime_error(std::string("Create: ") + err);
        }
        // ONR_VALIDATE_CFMT / ONR_VALIDATE_DFMT / ONR_VALIDATE_MVFMT / ONR_VALIDATE_AFMT / ONR_VALIDATE_NFMT=<DXGI format>:
        // colour / depth / motion vectors / diffuse albedo / normals in a format the runtime does not read (89, R10G10B10_XR_BIAS_A2, for example); the first Record must refuse the frame
        // with ONR_RR_UNSUPPORTED and no job. Nothing is uploaded or submitted.
        if (const char* fe[5] = {getenv("ONR_VALIDATE_CFMT"), getenv("ONR_VALIDATE_DFMT"), getenv("ONR_VALIDATE_MVFMT"), getenv("ONR_VALIDATE_AFMT"),
                                getenv("ONR_VALIDATE_NFMT")}; fe[0] || fe[1] || fe[2] || fe[3] || fe[4]) {
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            fr.render_width = RW, fr.render_height = RH;
            OnrRrTexture* t[5] = {&fr.color, &fr.depth, &fr.motion, &fr.diffuse_albedo, &fr.normals};
            const int slot[5] = {0, 5, 6, 1, 3};
            Tex odd[5]{};
            for (int i = 0; i < 5; ++i) {
                if (fe[i]) odd[i] = make_tex(RW, RH, DXGI_FORMAT(atoi(fe[i])), 4, D3D12_RESOURCE_FLAG_NONE, SRV);
                *t[i] = OnrRrTexture{fe[i] ? odd[i].res : tex[slot[i]].res, uint32_t(SRV), 0, 0};
            }
            fr.output = OnrRrTexture{out.res, uint32_t(out_state), 0, 0};
            uint32_t now = ONR_RR_BACKEND_VULKAN;
            if (a4.GetBackend) a4.GetBackend(ctx, &now);
            void* job = nullptr;
            const int32_t rc = now == ONR_RR_BACKEND_D3D12 ? a4.Record(ctx, &fr, cl[0], 0, nullptr, &job) : api.RecordInputs(ctx, &fr, cl[0], &job);
            api.GetLastError(err, sizeof err);
            const bool ok = rc == ONR_RR_UNSUPPORTED && !job && strstr(err, "which is not read");
            printf("format refusal (colour %s, depth %s, motion vectors %s, diffuse albedo %s, normals %s; %s): rc %d, %s -> %s\n", fe[0] ? fe[0] : "-", fe[1] ? fe[1] : "-",
                   fe[2] ? fe[2] : "-", fe[3] ? fe[3] : "-", fe[4] ? fe[4] : "-", now == ONR_RR_BACKEND_D3D12 ? "Record" : "RecordInputs", rc, err, ok ? "OK" : "FAIL");
            for (auto& o : odd)
                if (o.res) o.res->Release();
            api.Destroy(ctx);
            if (dbg) debug_report();
            return ok ? 0 : 1;
        }
        // ONR_VALIDATE_SMALL=1: every optional guide as a black 1x1 texture (with ONR_VALIDATE_TL the layer stays full and its
        // opacity is 1x1): the hashes of =0, the same guides black at the render size. Before them each required guide 1x1
        // and with its subrect one texel too far: the network runs.
        // ONR_VALIDATE_SMALL_AT=n: the motion vectors 1x1 at frame n alone
        const int tiny = getenv("ONR_VALIDATE_SMALL") ? atoi(getenv("ONR_VALIDATE_SMALL")) : -1;
        const int small_at = getenv("ONR_VALIDATE_SMALL_AT") ? atoi(getenv("ONR_VALIDATE_SMALL_AT")) : -1;
        Tex dot[3]{};
        int bad_guide = -1;
        if (tiny >= 0 || small_at >= 0) {
            const DXGI_FORMAT df[3] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16G16_FLOAT};
            for (int i = 0; i < 3; ++i) dot[i] = make_tex(tiny ? 1 : RW, tiny ? 1 : RH, df[i], 8, D3D12_RESOURCE_FLAG_NONE, SRV);
        }
        auto small_required = [&](OnrRrFrame& fr) {
            OnrRrTexture* t[6] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.depth, &fr.motion};
            const int k = bad_guide;
            if (k < 6) t[k]->resource = dot[k == 4 ? 1 : k == 5 ? 2 : 0].res;
            else k & 1 ? t[k - 6]->x = 1 : t[k - 6]->y = 1;
        };
        auto small_guides = [&](OnrRrFrame& fr) {
            const bool tl = getenv("ONR_VALIDATE_TL") != nullptr;
            const std::pair<OnrRrTexture*, int> o[] = {{&fr.roughness, 1}, {&fr.specular_hit_distance, 1}, {&fr.disocclusion_mask, 1}, {&fr.sss_guide, 1},
                {&fr.responsivity_mask, 1}, {&fr.color_before_transparency, 0}, {&fr.depth_of_field_guide, 1}, {&fr.specular_motion, 2},
                {&fr.transparency_opacity, 0}, {&fr.transparency_layer, 0}};
            for (auto& [t, d] : o)
                if (t != &fr.transparency_layer || !tl) *t = OnrRrTexture{dot[d].res, uint32_t(SRV), 0, 0};
        };
        auto set_fast = reinterpret_cast<int32_t (*)(void*, int32_t)>(GetProcAddress(dll, "OnrRrSetFastMode"));
        auto get_fast = reinterpret_cast<int32_t (*)(void*)>(GetProcAddress(dll, "OnrRrGetFastMode"));
        if (getenv("ONR_VALIDATE_FAST") && set_fast) set_fast(ctx, atoi(getenv("ONR_VALIDATE_FAST")) == 2 ? 2 : 1);
        // ONR_VALIDATE_FP8=1: the default set's FP8 kernels in the fast mode (OnrRrSetFp8)
        if (auto fp8 = reinterpret_cast<int32_t (*)(void*, int32_t)>(GetProcAddress(dll, "OnrRrSetFp8")); fp8 && getenv("ONR_VALIDATE_FP8")) fp8(ctx, 1);
        // ONR_VALIDATE_IDLE=1: a second context that never records, so two networks live in the process
        void* idle = nullptr;
        if (getenv("ONR_VALIDATE_IDLE")) {
            OnrRrCreateInfo ci2 = ci;
            ci2.max_render_width = 426, ci2.max_render_height = 240, ci2.output_width = 640, ci2.output_height = 360;
            if (api.Create(&ci2, &idle)) throw std::runtime_error("Create (idle)");
        }
        // ONR_VALIDATE_SECOND=1 (D3D12 backend): a second feature as a game's small secondary view, 426x240 -> 640x360 over
        // the scene's top-left corner, made between the main feature's Record and its submit at frame ONR_VALIDATE_SECOND_AT
        // (default 2); its frames go on a compute queue of their own, submitted beside the main ones.
        // ONR_VALIDATE_SECOND_CHURN=n: after n network frames it is destroyed with its last frame in flight and made again
        // on another thread at the other size (376x211 -> 564x317, and back; ONR_VALIDATE_SECOND_GAP=ms waits before making
        // it). ONR_VALIDATE_SECOND_SOLO=1: the main feature
        // records but its lists never run (the second's reference). ONR_VALIDATE_SECOND_LOG=<file>: a hash per network frame
        // of the second; ONR_VALIDATE_MAIN_LOG=<file>: a hash per frame of the main one, loop frames included.
        const bool second_on = getenv("ONR_VALIDATE_SECOND") != nullptr;
        const bool solo = second_on && getenv("ONR_VALIDATE_SECOND_SOLO") != nullptr;
        const int second_at = getenv("ONR_VALIDATE_SECOND_AT") ? atoi(getenv("ONR_VALIDATE_SECOND_AT")) : 2;
        const uint32_t churn = getenv("ONR_VALIDATE_SECOND_CHURN") ? uint32_t(atoi(getenv("ONR_VALIDATE_SECOND_CHURN"))) : 0;
        FILE* slog = getenv("ONR_VALIDATE_SECOND_LOG") ? fopen(getenv("ONR_VALIDATE_SECOND_LOG"), "w") : nullptr;
        FILE* mlog = getenv("ONR_VALIDATE_MAIN_LOG") ? fopen(getenv("ONR_VALIDATE_MAIN_LOG"), "w") : nullptr;
        constexpr UINT SW = 426, SH = 240;
        const UINT ssize[2][4] = {{426, 240, 640, 360}, {376, 211, 564, 317}};
        const UINT64 s_stride = UINT64((SW * 8 + 255) & ~255u) * SH;
        ID3D12CommandQueue* q2 = nullptr;
        ID3D12CommandAllocator* sal = nullptr;
        ID3D12GraphicsCommandList* scl = nullptr;
        ID3D12Fence* sfence = nullptr;
        uint64_t sfv = 0;
        Tex stex[8], sout[2];
        ID3D12Resource *sup = nullptr, *srb[2] = {};
        uint8_t* smap = nullptr;
        std::atomic<void*> s_ctx{nullptr};
        std::thread s_maker;
        bool s_started = false;
        int s_cycle = 0;
        uint32_t s_net = 0;   // its network frames, all cycles
        if (second_on) {
            D3D12_COMMAND_QUEUE_DESC cqd{D3D12_COMMAND_LIST_TYPE_COMPUTE};
            hr_check(dev->CreateCommandQueue(&cqd, IID_PPV_ARGS(&q2)), "queue (second)");
            hr_check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&sal)), "allocator (second)");
            hr_check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, sal, nullptr, IID_PPV_ARGS(&scl)), "list (second)");
            if (note_list_reset) note_list_reset(scl, sal);
            scl->Close();
            hr_check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&sfence)), "fence (second)");
            for (int i = 0; i < 8; ++i) stex[i] = make_tex(SW, SH, gs[i].f, gs[i].bpp, gs[i].fl, SRV);
            for (int k = 0; k < 2; ++k) {
                sout[k] = make_tex(ssize[k][2], ssize[k][3], DXGI_FORMAT_R16G16B16A16_FLOAT, 8, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                srb[k] = make_buf(UINT64(ssize[k][2]) * 8 * ssize[k][3], D3D12_HEAP_TYPE_READBACK);
            }
            sup = make_buf(s_stride * 8, D3D12_HEAP_TYPE_UPLOAD);
            sup->Map(0, nullptr, reinterpret_cast<void**>(&smap));
            if (re9) printf("second feature: the guides in the default formats (ONR_VALIDATE_RE9 is for the main one)\n");
        }
        auto make_second = [&api, ci, &ssize](int k) -> void* {
            OnrRrCreateInfo c2 = ci;
            c2.max_render_width = ssize[k][0], c2.max_render_height = ssize[k][1], c2.output_width = ssize[k][2], c2.output_height = ssize[k][3];
            void* p = nullptr;
            if (api.Create(&c2, &p)) {
                char e[512] = {};
                api.GetLastError(e, sizeof e);
                printf("Create (second): %s\n", e);
                return nullptr;
            }
            return p;
        };
        auto wait_second = [&] {
            q2->Signal(sfence, ++sfv);
            if (sfence->GetCompletedValue() < sfv) {
                HANDLE e2 = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                sfence->SetEventOnCompletion(sfv, e2);
                if (WaitForSingleObject(e2, 20000) != WAIT_OBJECT_0) throw std::runtime_error("the second feature's queue did not finish in 20 s");
                CloseHandle(e2);
            }
        };
        uint32_t backend = ONR_RR_BACKEND_VULKAN;
        if (a4.GetBackend) a4.GetBackend(ctx, &backend);
        printf("render %ux%u -> %ux%u, %d frames, %s, backend %s\n", RW, RH, OW, OH, nframes, faithful ? "faithful" : "fast",
               backend == ONR_RR_BACKEND_D3D12 ? "D3D12" : "Vulkan");

        // the host's hop, recorded: the image buffer -> texture -> buffer on the same queue (cl[2], closed)
        auto hop_lists = [&](const OnrRrDenoisedImage& im) {
            auto* buf = static_cast<ID3D12Resource*>(im.buffer);
            reset_pair(al[2], cl[2]);
            auto tr = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b2) {
                D3D12_RESOURCE_BARRIER t{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                t.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b2};
                cl[2]->ResourceBarrier(1, &t);
            };
            D3D12_TEXTURE_COPY_LOCATION bl{buf, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            bl.PlacedFootprint = {0, {DXGI_FORMAT(im.format), im.width, im.height, 1, im.row_pitch}};
            D3D12_TEXTURE_COPY_LOCATION tl{hop.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            cl[2]->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            for (int n = 0; n < copies; ++n) {
                tr(buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                tr(hop.res, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                cl[2]->CopyTextureRegion(&tl, 0, 0, 0, &bl, nullptr);
                tr(hop.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
                tr(buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
                // the image's own size: under DRS it is smaller than the hop texture
                const D3D12_BOX box{0, 0, 0, im.width, im.height, 1};
                cl[2]->CopyTextureRegion(&bl, 0, 0, 0, &tl, &box);
                tr(buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                tr(hop.res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            }
            cl[2]->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            cl[2]->Close();
        };
        // the output texture into the readback buffer at the end of cl[1], which it closes
        auto readback_output = [&] {
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {out.res, 0, out_state, D3D12_RESOURCE_STATE_COPY_SOURCE};
            cl[1]->ResourceBarrier(1, &b);
            D3D12_TEXTURE_COPY_LOCATION dst{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst.PlacedFootprint = {0, {out.fmt, OW, OH, 1, opitch}};
            D3D12_TEXTURE_COPY_LOCATION src{out.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            cl[1]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            cl[1]->ResourceBarrier(1, &b);
            cl[1]->Close();
        };
        bool d3d_frames = false;
        // ONR_VALIDATE_SHARPEN=k (either backend, a hop in rgba32f): the hop's image edited as x + k (x - box3(x)) on the
        // CPU, a stand-in for an NR that follows the jitter (the display mode's stability on a static scene)
        const float sharpen = getenv("ONR_VALIDATE_SHARPEN") ? float(atof(getenv("ONR_VALIDATE_SHARPEN"))) : 0.0f;
        // ONR_VALIDATE_HOP_DUMP=<prefix> (same hop): the image as <prefix><frame>.raw, rgba32f rows, for an NR run outside.
        // ONR_VALIDATE_EDIT_FILES=<prefix>: the edit is <prefix><frame>.raw, rgba16f rows, what that run gave back.
        const char* hop_dump = getenv("ONR_VALIDATE_HOP_DUMP");
        const char* edit_files = getenv("ONR_VALIDATE_EDIT_FILES");
        ID3D12Resource *erb = nullptr, *eup = nullptr;
        // the image read back, edited on the CPU and written back: an edit that follows the jitter as an NR does
        auto cpu_edit = [&](const OnrRrDenoisedImage& im, int f) {
            wait_gpu();
            auto* buf = static_cast<ID3D12Resource*>(im.buffer);
            const UINT64 bytes = UINT64(im.row_pitch) * im.height;
            if (!erb || erb->GetDesc().Width < bytes) {
                if (erb) erb->Release(), eup->Release();
                erb = make_buf(bytes, D3D12_HEAP_TYPE_READBACK), eup = make_buf(bytes, D3D12_HEAP_TYPE_UPLOAD);
            }
            auto copy = [&](ID3D12Resource* dst, ID3D12Resource* src) {
                reset_pair(al[2], cl[2]);
                cl[2]->CopyBufferRegion(dst, 0, src, 0, bytes);
                cl[2]->Close();
                ID3D12CommandList* l = cl[2];
                q->ExecuteCommandLists(1, &l);
                wait_gpu();
            };
            copy(erb, buf);
            uint8_t *src = nullptr, *dst = nullptr;
            erb->Map(0, nullptr, reinterpret_cast<void**>(&src));
            eup->Map(0, nullptr, reinterpret_cast<void**>(&dst));
            const int W = int(im.width), H = int(im.height);
            auto px = [&](int x, int y) { return reinterpret_cast<const float*>(src + UINT64(std::clamp(y, 0, H - 1)) * im.row_pitch) + 4 * std::clamp(x, 0, W - 1); };
            if (hop_dump) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s%04d.raw", hop_dump, f);
                if (FILE* df = fopen(fn, "wb")) {
                    for (int y = 0; y < H; ++y) fwrite(src + UINT64(y) * im.row_pitch, 16, size_t(W), df);
                    fclose(df);
                }
            }
            std::vector<uint16_t> given;
            if (edit_files) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s%04d.raw", edit_files, f);
                FILE* ef = fopen(fn, "rb");
                if (!ef) throw std::runtime_error(std::string("no edit file ") + fn);
                given.resize(size_t(W) * H * 4);
                const size_t got = fread(given.data(), 2, given.size(), ef);
                fclose(ef);
                if (got != given.size()) throw std::runtime_error(std::string("short edit file ") + fn);
            }
            for (int y = 0; y < H; ++y) {
                float* o = reinterpret_cast<float*>(dst + UINT64(y) * im.row_pitch);
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < 4; ++c) {
                        if (edit_files) {
                            o[4 * x + c] = h2f(given[(size_t(y) * W + x) * 4 + c]);
                            continue;
                        }
                        float s = 0;
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) s += px(x + dx, y + dy)[c];
                        const float v = px(x, y)[c];
                        o[4 * x + c] = c == 3 ? v : std::max(0.0f, v + sharpen * (v - s / 9.0f));
                    }
            }
            erb->Unmap(0, nullptr);
            eup->Unmap(0, nullptr);
            copy(buf, eup);
        };

        // guide i of frame f (the scene's rows, its formats) into gs[i]'s rows
        auto to_re9 = [&](int i, const std::vector<uint8_t>& d, int f) {
            const size_t n = size_t(RW) * RH;
            std::vector<uint8_t> o(n * gs[i].bpp);
            auto h = reinterpret_cast<const uint16_t*>(d.data());
            auto o16 = reinterpret_cast<uint16_t*>(o.data());
            auto o32 = reinterpret_cast<uint32_t*>(o.data());
            switch (i) {
            case 0:   // R9G9B9E5 of the colour; the reference gets its values back, alpha 1
                for (size_t k = 0; k < n; ++k) {
                    const float c[3] = {h2f(h[4 * k]), h2f(h[4 * k + 1]), h2f(h[4 * k + 2])};
                    const uint32_t e = rgb9e5_of(c);
                    if (re9 == 1) o32[k] = e;
                    else for (int ch = 0; ch < 4; ++ch) o16[4 * k + ch] = ch < 3 ? f2h_exact(rgb9e5_ch(e, ch)) : 0x3c00;
                }
                return o;
            case 1: case 2:   // R11G11B10 of the albedo bytes; the reference: its values, alpha 1
                for (size_t k = 0; k < n; ++k) {
                    uint32_t v[3];
                    for (int ch = 0; ch < 3; ++ch) v[ch] = uf_of(d[4 * k + ch] / 255.0, ch < 2 ? 6 : 5);
                    if (re9 == 1) o32[k] = v[0] | v[1] << 11 | v[2] << 22;
                    else for (int ch = 0; ch < 4; ++ch) o16[4 * k + ch] = ch < 3 ? f2h_exact(uf_val(v[ch], ch < 2 ? 6 : 5)) : 0x3c00;
                }
                return o;
            case 3: {   // roughness in normals.w
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\roughness\\%04d.raw", scene.c_str(), f);
                auto r = read_file(p);
                o = d;
                for (size_t k = 0; k < n; ++k) memcpy(&o[8 * k + 6], &r[2 * k], 2);
                return o;
            }
            case 7:
                if (re9 == 1)
                    for (size_t k = 0; k < n; ++k) {
                        const float v = h2f(h[k]);
                        memcpy(&o32[k], &v, 4);
                    }
                else o = d;
                return o;
            default: return d;
            }
        };
        uint8_t* um = nullptr;        upload->Map(0, nullptr, reinterpret_cast<void**>(&um));
        // the second feature's frame on scl (closed after it): its next network frame's guides, the scene's top-left corner
        struct SecondRec { void* ctx; uint32_t before, after; int k, cycle; };
        std::atomic<bool> s_made{false};
        auto record_second = [&](SecondRec& sr) -> bool {
            if (s_maker.joinable() && s_made) {
                s_maker.join();
                if (!s_ctx.load()) throw std::runtime_error("Create (second) failed");
            }
            void* sc = s_ctx.load();
            if (!sc || s_maker.joinable()) return false;
            OnrRrInfo si{sizeof si};
            api.GetInfo(sc, &si);
            if (si.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("second feature failed: ") + si.message);
            const int k = s_cycle & 1, sf = int(si.frames % uint32_t(nframes));
            reset_pair(sal, scl);
            for (int i = 0; i < 8; ++i) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\%s\\%04d.raw", scene.c_str(), gs[i].dir, sf);
                auto d = read_file(p);
                const UINT bpp = gs[i].bpp, pitch = (SW * bpp + 255) & ~255u;
                for (UINT y = 0; y < SH; ++y) memcpy(smap + s_stride * i + UINT64(y) * pitch, d.data() + size_t(y) * RW * bpp, size_t(SW) * bpp);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {stex[i].res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                scl->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{stex[i].res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{sup, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {s_stride * i, {gs[i].f, SW, SH, 1, pitch}};
                scl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                scl->ResourceBarrier(1, &b);
            }
            size_t at = fr0;
            for (int q = 0; q <= sf; ++q) at = js.find("\"jitter\"", at + 1);
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            auto jit = json_list(js, at, "jitter"), mvs = json_list(js, at, "mv_scale"), rst = json_list(js, at, "reset");
            auto w2v = json_list(js, at, "world_to_view"), v2c = json_list(js, at, "view_to_clip");
            fr.render_width = ssize[k][0], fr.render_height = ssize[k][1];
            fr.jitter_x = float(jit[0]), fr.jitter_y = float(jit[1]);
            fr.mv_scale_x = float(mvs[0]), fr.mv_scale_y = float(mvs[1]);
            for (int i = 0; i < 16; ++i) fr.world_to_view[i] = float(w2v[i]), fr.view_to_clip[i] = float(v2c[i]);
            if (!rst.empty() && rst[0] != 0) fr.flags |= ONR_RR_FRAME_RESET;
            OnrRrTexture* t[8] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.roughness, &fr.depth, &fr.motion,
                                  &fr.specular_hit_distance};
            for (int i = 0; i < 8; ++i) *t[i] = OnrRrTexture{stex[i].res, uint32_t(SRV), 0, 0};
            auto envv = [](const char* key) { const char* v = getenv(key); return v ? atoi(v) : -1; };
            const OnrRrTexture r16{stex[4].res, uint32_t(SRV), 0, 0};
            if (getenv("ONR_VALIDATE_DM")) fr.disocclusion_mask = r16;
            if (getenv("ONR_VALIDATE_SSS")) fr.sss_guide = r16;
            if (envv("ONR_VALIDATE_SMV") == 1) fr.specular_motion = fr.motion;
            if (envv("ONR_VALIDATE_CBT") > 0) fr.color_before_transparency = envv("ONR_VALIDATE_CBT") == 1 ? fr.color : fr.normals;
            if (envv("ONR_VALIDATE_RESP") == 1) fr.responsivity_mask = r16;
            if (envv("ONR_VALIDATE_DOF") == 1) fr.depth_of_field_guide = r16;
            fr.output = OnrRrTexture{sout[k].res, uint32_t(D3D12_RESOURCE_STATE_UNORDERED_ACCESS), 0, 0};
            void* job = nullptr;
            if (a4.Record(sc, &fr, scl, 0, nullptr, &job)) {
                api.GetLastError(err, sizeof err);
                throw std::runtime_error(std::string("Record (second): ") + err);
            }
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {sout[k].res, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
            scl->ResourceBarrier(1, &b);
            D3D12_TEXTURE_COPY_LOCATION dst{srb[k], D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst.PlacedFootprint = {0, {DXGI_FORMAT_R16G16B16A16_FLOAT, ssize[k][2], ssize[k][3], 1, ssize[k][2] * 8}};
            D3D12_TEXTURE_COPY_LOCATION src{sout[k].res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            scl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            scl->ResourceBarrier(1, &b);
            hr_check(scl->Close(), "list (second)");
            OnrRrInfo sa{sizeof sa};
            api.GetInfo(sc, &sa);
            sr = {sc, si.frames, sa.frames, k, s_cycle};
            return true;
        };
        // after the second's list was submitted: destroyed with it in flight once a cycle has its network frames
        auto churn_second = [&](const SecondRec& sr) {
            if (!churn || sr.after < churn) return;
            api.Destroy(sr.ctx);
            s_ctx = nullptr;
            s_made = false;
            const int k = ++s_cycle & 1;
            // ONR_VALIDATE_SECOND_GAP=ms: made again that much later (the main feature alone meanwhile: row flags)
            const int gap = getenv("ONR_VALIDATE_SECOND_GAP") ? atoi(getenv("ONR_VALIDATE_SECOND_GAP")) : 0;
            s_maker = std::thread([&, k, gap] {
                if (gap > 0) Sleep(DWORD(gap));
                s_ctx = make_second(k);
                s_made = true;
            });
        };
        auto hash16 = [](const uint16_t* m, size_t n) {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < n; ++i) h = (h ^ m[i]) * 1099511628211ull;
            return h;
        };
        auto finish_second = [&](const SecondRec& sr) {
            wait_second();
            if (sr.after <= sr.before) return;
            ++s_net;
            uint16_t* m = nullptr;
            srb[sr.k]->Map(0, nullptr, reinterpret_cast<void**>(&m));
            const size_t n = size_t(ssize[sr.k][2]) * ssize[sr.k][3] * 4;
            const uint64_t h = hash16(m, n);
            if (const char* dp = getenv("ONR_VALIDATE_SECOND_DUMP")) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s_c%d_%04u.raw", dp, sr.cycle, sr.before);
                if (FILE* df = fopen(fn, "wb")) fwrite(m, 2, n, df), fclose(df);
            }
            srb[sr.k]->Unmap(0, nullptr);
            if (slog) fprintf(slog, "cycle %d %ux%u frame %u %016llx\n", sr.cycle, ssize[sr.k][2], ssize[sr.k][3], sr.before, (unsigned long long)h);
        };
        uint32_t main_logged = 0;
        int jobs_left = 0, jobs_known = 0, jobs_lost = 0;   // ONR_VALIDATE_JOBS
        uint32_t last_backend = ONR_RR_BACKEND_VULKAN;
        void* late_job = nullptr;
        auto run_frame = [&](int f, bool upload_guides = true) {
            // guides into the textures
            if (upload_guides && !re9 && getenv("ONR_VALIDATE_RETEX")) retex();
            reset_pair(al[0], cl[0]);
            for (int i = 0; i < 8 && upload_guides; ++i) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\%s\\%04d.raw", scene.c_str(), gs[i].dir, f);
                auto d = read_file(p);
                if (re9) d = to_re9(i, d, f);
                UINT pitch = (RW * gs[i].bpp + 255) & ~255u;
                const UINT tw = gc.tw(i, RW), th = gc.th(i, RH);
                for (UINT y = 0; y < th; ++y)
                    if (!gc.on) memcpy(um + up_stride * i + UINT64(y) * pitch, d.data() + size_t(y) * RW * gs[i].bpp, size_t(RW) * gs[i].bpp);
                    else for (UINT x = 0; x < tw; ++x) gc.texel(i, x, y, d.data(), RW, gs[i].bpp, um + up_stride * i + UINT64(y) * pitch + size_t(x) * gs[i].bpp);
                // ONR_VALIDATE_NAN=1: every 997th texel of the colour and the motion vectors (fp16) as NaN; =2 every other one
                // as inf, as the Vulkan validator's ONR_VALIDATE_POISON does
                if (const char* nv = getenv("ONR_VALIDATE_NAN"); nv && (i == 0 || i == 6) && gs[i].bpp % 2 == 0)
                    for (size_t k = 0; k < size_t(RW) * RH; k += 997) {
                        const uint16_t v = atoi(nv) == 2 && (k / 997) & 1 ? 0x7C00 : 0x7E00;
                        memcpy(um + up_stride * i + UINT64(k / RW) * pitch + (k % RW) * gs[i].bpp, &v, 2);
                    }
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {tex[i].res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                cl[0]->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{tex[i].res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {up_stride * i, {gs[i].up, tw, th, 1, pitch}};
                cl[0]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &b);
            }
            if (tl_sparse >= 0 && upload_guides) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\color\\%04d.raw", scene.c_str(), f);
                auto d = read_file(p);
                size_t empty = 0;
                for (UINT y = 0; y < RH; ++y)
                    for (UINT x = 0; x < RW; ++x) {
                        const uint32_t k = ((x >> 5) * 73856093u) ^ ((y >> 5) * 19349663u);
                        if ((k * 2654435761u >> 16) % 100 >= uint32_t(tl_sparse)) memset(d.data() + (size_t(y) * RW + x) * 8, 0, 8);
                    }
                auto zero = [&](int x, int y) {
                    x = std::clamp(x, 0, int(RW) - 1), y = std::clamp(y, 0, int(RH) - 1);
                    const uint64_t* v = reinterpret_cast<const uint64_t*>(d.data()) + size_t(y) * RW + x;
                    return *v == 0;
                };
                for (int y = 0; y < int(RH); ++y)
                    for (int x = 0; x < int(RW); ++x) {
                        bool z = true;
                        for (int dy = -1; dy <= 1 && z; ++dy)
                            for (int dx = -1; dx <= 1 && z; ++dx) z = zero(x + dx, y + dy);
                        empty += z;
                    }
                if (f == 0) printf("sparse layer: %.1f%% of the texels with a +0 3x3\n", 100.0 * double(empty) / (double(RW) * RH));
                const UINT pitch = (RW * 8 + 255) & ~255u;
                for (UINT y = 0; y < RH; ++y) memcpy(um + up_stride * 9 + UINT64(y) * pitch, d.data() + size_t(y) * RW * 8, size_t(RW) * 8);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {tlt.res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                cl[0]->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{tlt.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {up_stride * 9, {DXGI_FORMAT_R16G16B16A16_FLOAT, RW, RH, 1, pitch}};
                cl[0]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &b);
            }
            if (tot.res && upload_guides) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\color\\%04d.raw", scene.c_str(), f);
                auto d = read_file(p);
                auto h = reinterpret_cast<uint16_t*>(d.data());
                for (size_t k = 0; k < size_t(RW) * RH; ++k) h[4 * k] = h[4 * k + 1] = h[4 * k + 2] = h[4 * k + 3];
                const UINT pitch = (RW * 8 + 255) & ~255u;
                for (UINT y = 0; y < RH; ++y) memcpy(um + up_stride * 10 + UINT64(y) * pitch, d.data() + size_t(y) * RW * 8, size_t(RW) * 8);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {tot.res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                cl[0]->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{tot.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {up_stride * 10, {DXGI_FORMAT_R16G16B16A16_FLOAT, RW, RH, 1, pitch}};
                cl[0]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &b);
            }
            if (dm_shift && upload_guides) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\roughness\\%04d.raw", scene.c_str(), f);
                auto r = read_file(p);
                auto h = reinterpret_cast<uint16_t*>(r.data());
                for (size_t k = 0; k < size_t(RW) * RH; ++k) {
                    const double v = std::ldexp(double(h2f(h[k])), dm_shift);
                    h[k] = f2h_exact(dm_preclamp ? std::min(v, 1.0) : v);
                }
                const UINT pitch = (RW * 2 + 255) & ~255u;
                for (UINT y = 0; y < RH; ++y) memcpy(um + up_stride * 8 + UINT64(y) * pitch, r.data() + size_t(y) * RW * 2, size_t(RW) * 2);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {dmt.res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                cl[0]->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{dmt.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {up_stride * 8, {DXGI_FORMAT_R16_FLOAT, RW, RH, 1, pitch}};
                cl[0]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &b);
            }
            bool xon[2] = {};
            for (int k = 0; k < 2; ++k) {
                if (!xs[k].t.res) continue;
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\%s\\%04d.raw", scene.c_str(), xs[k].dir, f);
                if (GetFileAttributesW(p) == INVALID_FILE_ATTRIBUTES) continue;
                xon[k] = true;
                if (!upload_guides) continue;
                auto d = read_file(p);
                const UINT pitch = (RW * xs[k].bpp + 255) & ~255u;
                for (UINT y = 0; y < RH; ++y) memcpy(um + up_stride * (11 + k) + UINT64(y) * pitch, d.data() + size_t(y) * RW * xs[k].bpp, size_t(RW) * xs[k].bpp);
                D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                b.Transition = {xs[k].t.res, 0, SRV, D3D12_RESOURCE_STATE_COPY_DEST};
                cl[0]->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION dst{xs[k].t.res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_TEXTURE_COPY_LOCATION src{upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                src.PlacedFootprint = {up_stride * (11 + k), {xs[k].f, RW, RH, 1, pitch}};
                cl[0]->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &b);
            }
            // the game's evaluate: first half, between, second half
            size_t at = fr0;
            for (int k = 0; k <= f; ++k) at = js.find("\"jitter\"", at + 1);
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            auto jit = json_list(js, at, "jitter"), mvs = json_list(js, at, "mv_scale"), rst = json_list(js, at, "reset");
            auto w2v = json_list(js, at, "world_to_view"), v2c = json_list(js, at, "view_to_clip");
            fr.render_width = RW, fr.render_height = RH;
            // ONR_VALIDATE_DRS=n: every other n frames at 85% of the render size, the guides' top-left corner (DRS within max_render)
            if (const char* drs = getenv("ONR_VALIDATE_DRS"); drs && (f / std::max(atoi(drs), 1)) & 1) fr.render_width = (RW * 85 / 100) & ~1u, fr.render_height = (RH * 85 / 100) & ~1u;
            // ONR_VALIDATE_RENDER=WxH: every frame at that render size, the guides' top-left corner (tiny renders)
            if (const char* rs = getenv("ONR_VALIDATE_RENDER"); rs) sscanf_s(rs, "%ux%u", &fr.render_width, &fr.render_height);
            fr.jitter_x = float(jit[0]), fr.jitter_y = float(jit[1]);
            fr.mv_scale_x = float(mvs[0]), fr.mv_scale_y = float(mvs[1]);
            for (int i = 0; i < 16; ++i) fr.world_to_view[i] = float(w2v[i]), fr.view_to_clip[i] = float(v2c[i]);
            if (!rst.empty() && rst[0] != 0) fr.flags |= ONR_RR_FRAME_RESET;
            // a game dump: the host's flags as recorded (depth kind, packed roughness...)
            if (auto fl = json_list(js, at, "flags"); !fl.empty()) fr.flags |= uint32_t(fl[0]);
            OnrRrTexture* t[8] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.roughness, &fr.depth, &fr.motion,
                                  &fr.specular_hit_distance};
            for (int i = 0; i < 8; ++i) *t[i] = OnrRrTexture{tex[i].res, uint32_t(SRV), gc.ox(i), gc.oy(i)};
            if (xon[0]) fr.color_before_transparency = OnrRrTexture{xs[0].t.res, uint32_t(SRV), 0, 0};
            if (xon[1]) fr.sss_guide = OnrRrTexture{xs[1].t.res, uint32_t(SRV), 0, 0};
            // ONR_VALIDATE_DM=1 / ONR_VALIDATE_SSS=1: the roughness texture (R16F) also given as the disocclusion mask /
            // the SSS guide (they run; NGX has no capture with them to compare)
            if (getenv("ONR_VALIDATE_DM")) fr.disocclusion_mask = OnrRrTexture{tex[4].res, uint32_t(SRV), 0, 0};
            if (getenv("ONR_VALIDATE_SSS")) fr.sss_guide = OnrRrTexture{tex[4].res, uint32_t(SRV), 0, 0};
            // ONR_VALIDATE_DM_INVERT=1: the mask read as 1 - mask (the host's diagnostic switch)
            // ONR_VALIDATE_LOST=n (Vulkan backend): frame n asks for a reset and its list is thrown away (Cancel); the next one's
            // output must be that of =-n, where frame n goes without asking and frame n + 1 asks. ONR_VALIDATE_LOST_JOBS=1: not
            // cancelled, but the oldest of 65 jobs. ONR_VALIDATE_LOST_LATE=1: frame n + 1 asks too, and n is cancelled after it: the
            // hashes of =-n, where n does not ask. ONR_VALIDATE_LOST_HOP=1 (loop or display, any backend): n ends at the denoised
            // image and is cancelled after its network ran; =2 (D3D12 backend) its RecordPost comes back BUSY, no list run.
            // ONR_VALIDATE_LOST_REFUSED=1 (any backend): n is refused for its output rectangle
            const bool lost_late = getenv("ONR_VALIDATE_LOST_LATE") != nullptr, lost_hop = getenv("ONR_VALIDATE_LOST_HOP") != nullptr;
            const int lost = getenv("ONR_VALIDATE_LOST") ? atoi(getenv("ONR_VALIDATE_LOST")) : 0;
            if (lost && f == (lost > 0 ? lost : 1 - lost)) fr.flags |= ONR_RR_FRAME_RESET;
            if (lost_late && f == lost + 1) fr.flags |= ONR_RR_FRAME_RESET;
            if (late_job && f == std::abs(lost) + 2) api.Cancel(ctx, std::exchange(late_job, nullptr));
            if (getenv("ONR_VALIDATE_DM_INVERT")) fr.flags |= ONR_RR_FRAME_DM_INVERT;
            if (getenv("ONR_VALIDATE_DM_CLAMP")) fr.flags |= ONR_RR_FRAME_DM_CLAMP;
            if (getenv("ONR_VALIDATE_SSS_CLAMP")) fr.flags |= ONR_RR_FRAME_SSS_CLAMP;
            if (getenv("ONR_VALIDATE_SSS_POS")) fr.flags |= ONR_RR_FRAME_SSS_POSITIVE;
            // ONR_VALIDATE_DM_SCALE=s: the host's mask scale (with DM_SHIFT=12, s = 1/4096 must give the plain mask)
            if (getenv("ONR_VALIDATE_DM_SCALE")) fr.disocclusion_mask_scale = float(atof(getenv("ONR_VALIDATE_DM_SCALE")));
            if (dm_shift && fr.disocclusion_mask.resource) fr.disocclusion_mask.resource = dmt.res;
            if (re9) fr.roughness = {};   // in normals.w
            fr.output = OnrRrTexture{out.res, uint32_t(out_state), 0, 0};
            // ONR_VALIDATE_TL=1: the colour also given as the transparency layer (its alpha lays it over everything);
            // ONR_VALIDATE_V1=1: a host that knows only the frame without the transparency fields
            if (getenv("ONR_VALIDATE_TL")) fr.transparency_layer = *t[0];
            if (tl_sparse >= 0) fr.transparency_layer = OnrRrTexture{tlt.res, uint32_t(SRV), 0, 0};
            // the V4 inputs (docs/NOTA-ENTRADAS.md). ONR_VALIDATE_NO_HIT=1: no specular hit distance (NGX's run without it is
            // the capture A_pan_..._no_specular_hit_distance). ONR_VALIDATE_RAY=1: the hit distance given as the ray direction
            // + hit distance instead (rr2 reads none of it: the NO_HIT hashes). ONR_VALIDATE_SMV=1: the motion vectors also as
            // GBuffer.SpecularMvec (the reflections then move as the pixel: the NO_HIT hashes). ONR_VALIDATE_CBT=1: the colour as
            // ColorBeforeTransparency (attribute 30 is 0: the hashes without it); =2: the normals. ONR_VALIDATE_RESP /
            // ONR_VALIDATE_DOF=1: the roughness as the responsivity mask / the depth of field guide; =0 a zero texture.
            // ONR_VALIDATE_TLO=2: the specular albedo as the layer's opacity.
            auto envv = [](const char* k) { const char* v = getenv(k); return v ? atoi(v) : -1; };
            if (envv("ONR_VALIDATE_NO_HIT") == 1) fr.specular_hit_distance = {};
            if (envv("ONR_VALIDATE_RAY") == 1) fr.specular_ray_direction_hit_distance = fr.specular_hit_distance, fr.specular_hit_distance = {};
            if (envv("ONR_VALIDATE_SMV") == 1) fr.specular_motion = fr.motion;
            if (const int v = envv("ONR_VALIDATE_CBT"); v > 0) fr.color_before_transparency = v == 1 ? fr.color : fr.normals;
            if (const int v = envv("ONR_VALIDATE_RESP"); v >= 0) fr.responsivity_mask = OnrRrTexture{v ? tex[4].res : zt.res, uint32_t(SRV), 0, 0};
            if (const int v = envv("ONR_VALIDATE_DOF"); v >= 0) fr.depth_of_field_guide = OnrRrTexture{v ? tex[4].res : zt.res, uint32_t(SRV), 0, 0};
            if (tot.res) fr.transparency_opacity = OnrRrTexture{tot.res, uint32_t(SRV), 0, 0};
            if (envv("ONR_VALIDATE_TLO") == 2) fr.transparency_opacity = fr.specular_albedo;
            if (tmv.res) fr.transparency_motion = OnrRrTexture{tmv.res, uint32_t(SRV), 0, 0};
            if (tiny >= 0) small_guides(fr);
            if (bad_guide >= 0) small_required(fr);
            if (getenv("ONR_VALIDATE_V1")) fr.size = ONR_RR_FRAME_SIZE_V1;
            if (getenv("ONR_VALIDATE_V4")) fr.size = ONR_RR_FRAME_SIZE_V4;
            void* job = nullptr;
            if (load) {
                D3D12_RESOURCE_BARRIER lb{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
                lb.Transition = {lsrc, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
                cl[0]->ResourceBarrier(1, &lb);
                for (int i = 0; i < load; ++i) cl[0]->CopyBufferRegion(ldst, 0, lsrc, 0, 256ull << 20);
                std::swap(lb.Transition.StateBefore, lb.Transition.StateAfter);
                cl[0]->ResourceBarrier(1, &lb);
            }
            cl[0]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            uint32_t now = ONR_RR_BACKEND_VULKAN;
            if (a4.GetBackend) a4.GetBackend(ctx, &now);
            // the runtime went to Vulkan (ONR_RR_TEST_D3D12_BUILD_FAIL): one more Record, as a host that asked just before
            // (ONR_VALIDATE_LATE=0: without it)
            const char* late = getenv("ONR_VALIDATE_LATE");
            if (!(late && *late == '0') && now == ONR_RR_BACKEND_VULKAN && last_backend == ONR_RR_BACKEND_D3D12) {
                printf("the backend went to Vulkan: one frame more through Record\n");
                now = ONR_RR_BACKEND_D3D12, last_backend = ONR_RR_BACKEND_VULKAN;
            } else {
                last_backend = now;
            }
            if (getenv("ONR_VALIDATE_LOST_REFUSED") && lost && f == std::abs(lost)) {
                fr.output.x = 1u << 20;
                const int32_t rc = now == ONR_RR_BACKEND_D3D12 ? a4.Record(ctx, &fr, cl[0], 0, nullptr, &job) : api.RecordInputs(ctx, &fr, cl[0], &job);
                printf("frame %d: refused, rc %d\n", f, rc);
                if (!rc) throw std::runtime_error("the frame was not refused");
                hr_check(cl[0]->Close(), "Close (refused)");
                return;
            }
            if (now == ONR_RR_BACKEND_D3D12) {
                // the whole frame on the game's list; a hop stops at the image, the host's list, the rest on the second list
                OnrRrDenoisedImage im{sizeof im};
                if (half) im.format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                LARGE_INTEGER r0, r1;
                QueryPerformanceCounter(&r0);
                const int32_t rrc = a4.Record(ctx, &fr, cl[0], edit > 0 ? uint32_t(edit) : 0u, edit > 0 ? &im : nullptr, &job);
                QueryPerformanceCounter(&r1);
                record_cpu += double(r1.QuadPart - r0.QuadPart) * 1000.0 / double(qpf.QuadPart), ++record_n;
                if (rrc) {
                    api.GetLastError(err, sizeof err);
                    throw std::runtime_error(std::string("Record: ") + err);
                }
                // the second feature made while the main one's frame is recorded and not yet submitted
                if (second_on && !s_started && f == second_at) {
                    s_started = true;
                    s_ctx = make_second(0);
                    if (!s_ctx.load()) throw std::runtime_error("Create (second) failed");
                    printf("second feature made at frame %d, between the main one's Record and its submit\n", f);
                }
                cl[0]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                hr_check(cl[0]->Close(), "Close (first list)");
                if (lost_hop && lost && f == std::abs(lost)) {
                    reset_pair(al[1], cl[1]);
                    if (!job) throw std::runtime_error("ONR_VALIDATE_LOST_HOP needs loop or display");
                    if (atoi(getenv("ONR_VALIDATE_LOST_HOP")) == 2) {
                        fr.flags &= ~uint32_t(ONR_RR_FRAME_RESET);
                        void* none = nullptr;
                        int n = 0;
                        while (n < 200 && !a4.Record(ctx, &fr, cl[1], 0, nullptr, &none)) ++n;
                        const int32_t rc = a4.RecordPost(ctx, job, cl[1], 0);
                        printf("frame %d: %d lists more, RecordPost rc %d\n", f, n, rc);
                        if (rc != ONR_RR_BUSY) throw std::runtime_error("RecordPost was not BUSY");
                        hr_check(cl[1]->Close(), "Close (busy)");
                        return;
                    }
                    hr_check(cl[1]->Close(), "Close (cancelled)");
                    ID3D12CommandList* first = cl[0];
                    q->ExecuteCommandLists(1, &first);
                    wait_gpu();
                    api.Cancel(ctx, job);
                    return;
                }
                if (jobs_left) {
                    if (!job) throw std::runtime_error("ONR_VALIDATE_JOBS needs loop or display");
                    ++(a2.PrepareDenoised(ctx, job, ONR_RR_EDIT_OFF, &im) ? jobs_lost : jobs_known);
                    ID3D12CommandList* first = cl[0];
                    q->ExecuteCommandLists(1, &first);
                    wait_gpu();
                    return;
                }
                reset_pair(al[1], cl[1]);
                cl[1]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                if (job) {
                    hop_lists(im);
                    if (a4.RecordPost(ctx, job, cl[1], im.format)) {
                        api.GetLastError(err, sizeof err);
                        throw std::runtime_error(std::string("RecordPost: ") + err);
                    }
                }
                cl[1]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 3);
                cl[1]->ResolveQueryData(ph, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, prb, 0);
                readback_output();
                SecondRec sr{};
                const bool s_rec = second_on && record_second(sr);
                ID3D12CommandList* first = cl[0];
                if (!solo) q->ExecuteCommandLists(1, &first);
                if (s_rec) {
                    ID3D12CommandList* sl = scl;
                    q2->ExecuteCommandLists(1, &sl);
                    churn_second(sr);
                }
                if (solo) {
                } else if (job && (sharpen > 0 || hop_dump || edit_files) && !half) {
                    cpu_edit(im, f);
                } else if (job) {
                    ID3D12CommandList* h = cl[2];
                    q->ExecuteCommandLists(1, &h);
                }
                ID3D12CommandList* second = cl[1];
                if (!solo) q->ExecuteCommandLists(1, &second);
                wait_gpu();
                if (s_rec) finish_second(sr);
                OnrRrInfo fi{sizeof fi};
                api.GetInfo(ctx, &fi);
                if (mlog && !solo && fi.frames > main_logged) {
                    main_logged = fi.frames;
                    uint16_t* m = nullptr;
                    rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
                    fprintf(mlog, "frame %u %016llx\n", fi.frames, (unsigned long long)hash16(m, size_t(opitch) * OH / 2));
                    rb->Unmap(0, nullptr);
                }
                UINT64 g = 0, cpu = 0;
                q->GetClockCalibration(&g, &cpu);
                uint64_t* ts = nullptr;
                prb->Map(0, nullptr, reinterpret_cast<void**>(&ts));
                auto qpc = [&](uint64_t v) { return uint64_t(int64_t(cpu) + int64_t(double(int64_t(v - g)) * double(qpf.QuadPart) / double(tsf))); };
                if (fi.frames) path_times[fi.frames] = HostTimes{qpc(ts[0]), qpc(ts[1]), qpc(ts[2]), qpc(ts[3])};
                prb->Unmap(0, nullptr);
                d3d_frames = true;
                return;
            }
            if (api.RecordInputs(ctx, &fr, cl[0], &job)) {
                api.GetLastError(err, sizeof err);
                throw std::runtime_error(std::string("RecordInputs: ") + err);
            }
            if (lost && f == std::abs(lost) && !lost_hop) {
                if (lost_late) late_job = job;
                else if (!getenv("ONR_VALIDATE_LOST_JOBS")) api.Cancel(ctx, job);
                else {
                    fr.flags &= ~uint32_t(ONR_RR_FRAME_RESET);
                    for (int k = 0; k < 64; ++k)
                        if (api.RecordInputs(ctx, &fr, cl[0], &job)) throw std::runtime_error("RecordInputs (jobs)");
                }
                hr_check(cl[0]->Close(), "Close (thrown away)");
                return;
            }
            cl[0]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            // ABI 2: the host's hop, recorded now: buffer -> texture -> buffer on the same queue
            OnrRrDenoisedImage im{sizeof im};
            if (half) im.format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            if (edit > 0) {
                if (a2.PrepareDenoised(ctx, job, uint32_t(edit), &im)) throw std::runtime_error("PrepareDenoised");
                if (im.buffer) hop_lists(im);

            }
            hr_check(cl[0]->Close(), "Close (first list)");
            reset_pair(al[1], cl[1]);
            cl[1]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 2);
            if (api.RecordOutput(ctx, job, cl[1])) throw std::runtime_error("RecordOutput");
            cl[1]->EndQuery(ph, D3D12_QUERY_TYPE_TIMESTAMP, 3);
            cl[1]->ResolveQueryData(ph, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, prb, 0);
            readback_output();

            ID3D12CommandList* first = cl[0];
            q->ExecuteCommandLists(1, &first);
            if (edit < 0) {
                LARGE_INTEGER e0, e1;
                QueryPerformanceCounter(&e0);
                if (api.Enqueue(ctx, job, q)) {
                    api.GetLastError(err, sizeof err);
                    throw std::runtime_error(std::string("Enqueue: ") + err);
                }
                QueryPerformanceCounter(&e1);
                enqueue_cpu += double(e1.QuadPart - e0.QuadPart) * 1000.0 / double(qpf.QuadPart), ++enqueue_n;
            } else {
                uint32_t exported = 0, format = 0;
                for (int i : {3, 4}) {
                    reset_pair(al[i], cl[i]);
                    cl[i]->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, i == 3 ? 0 : 3);
                    if (i == 4) cl[i]->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, qrb, 0);
                    cl[i]->Close();
                }
                ID3D12CommandList* pre = cl[3];
                q->ExecuteCommandLists(1, &pre);
                if (a2.EnqueueNetwork(ctx, job, q, &exported)) {
                    api.GetLastError(err, sizeof err);
                    throw std::runtime_error(std::string("EnqueueNetwork: ") + err);
                }
                if (lost_hop && lost && f == std::abs(lost)) {
                    if (!exported) throw std::runtime_error("ONR_VALIDATE_LOST_HOP needs loop or display");
                    wait_gpu();
                    api.Cancel(ctx, job);
                    return;
                }
                if (exported && im.buffer) {
                    if ((sharpen > 0 || hop_dump || edit_files) && !half) {
                        cpu_edit(im, f);   // the queue waits for the network (EnqueueNetwork), so the image is there
                    } else {
                        ID3D12CommandList* h = cl[2];
                        q->ExecuteCommandLists(1, &h);
                    }
                    format = im.format;
                }
                if (a2.EnqueuePost(ctx, job, q, format)) {
                    api.GetLastError(err, sizeof err);
                    throw std::runtime_error(std::string("EnqueuePost: ") + err);
                }
                ID3D12CommandList* post = cl[4];
                q->ExecuteCommandLists(1, &post);
                if (exported) ++hops;
            }
            ID3D12CommandList* second = cl[1];
            q->ExecuteCommandLists(1, &second);
            wait_gpu();
            {
                OnrRrInfo fi{sizeof fi};
                api.GetInfo(ctx, &fi);
                UINT64 g = 0, cpu = 0;
                q->GetClockCalibration(&g, &cpu);
                uint64_t* ts = nullptr;
                prb->Map(0, nullptr, reinterpret_cast<void**>(&ts));
                auto qpc = [&](uint64_t v) { return uint64_t(int64_t(cpu) + int64_t(double(int64_t(v - g)) * double(qpf.QuadPart) / double(tsf))); };
                if (fi.frames) path_times[fi.frames] = HostTimes{qpc(ts[0]), qpc(ts[1]), qpc(ts[2]), qpc(ts[3])};
                prb->Unmap(0, nullptr);
            }
            if (edit >= 0 && hops && a3.GetHopTiming) {
                UINT64 g = 0, cpu = 0;
                q->GetClockCalibration(&g, &cpu);
                uint64_t* ts = nullptr;
                qrb->Map(0, nullptr, reinterpret_cast<void**>(&ts));
                auto qpc = [&](uint64_t v) { return uint64_t(int64_t(cpu) + int64_t(double(int64_t(v - g)) * double(qpf.QuadPart) / double(tsf))); };
                host_times[hops] = HostTimes{qpc(ts[0]), qpc(ts[1]), qpc(ts[2]), qpc(ts[3])};
                qrb->Unmap(0, nullptr);
            }
        };

        // the readback's hash, and whether every channel is finite
        auto out_hash = [&](bool& finite) {
            uint16_t* m = nullptr;
            rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
            uint64_t h = 1469598103934665603ull;
            finite = true;
            for (size_t i = 0; i < size_t(OW) * OH * 4; ++i) h = (h ^ m[i]) * 1099511628211ull, finite = finite && (m[i] & 0x7C00) != 0x7C00;
            rb->Unmap(0, nullptr);
            return h;
        };
        // frame 0 until the network has run it (the frames before get the scaled colour while it builds)
        OnrRrInfo info{sizeof info};
        auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            run_frame(0);
            api.GetInfo(ctx, &info);
            if (info.frames > 0) break;
            if (getenv("ONR_VALIDATE_RENDER") && info.state == ONR_RR_STATE_READY) break;   // a render the network may skip
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(5)) throw std::runtime_error("network not ready after 5 minutes");
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        printf("network ready after %.1f s (weights: %s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               info.weights_source);
        if (tiny == 1) {
            bool ok = true;
            for (bad_guide = 0; bad_guide < 12; ++bad_guide) {
                const uint32_t before = info.frames;
                run_frame(0);
                bool fin;
                const uint64_t h = out_hash(fin);
                api.GetInfo(ctx, &info);
                const bool good = fin && info.frames == before + 1 && info.state == ONR_RR_STATE_READY;
                printf("required guide %d %s: %016llx -> %s\n", bad_guide % 6, bad_guide < 6 ? "1x1" : "one texel off", (unsigned long long)h, good ? "OK" : "FAIL");
                ok = ok && good;
            }
            bad_guide = -1;
            if (!ok) return 1;
        }
        if (tiny >= 0) for (int k = 0; k < (tiny ? 1 : 13); ++k) run_frame(0);
        // ONR_VALIDATE_FAST=1: the runtime's fast mode (OnrRrSetFastMode) from the start, built with the network;
        // ONR_VALIDATE_FAST_FLIP=n: and flipped every n frames. ONR_VALIDATE_FAST_AT=n: asked at frame n, and it waits there for
        // the kernels (frame n itself still runs on the others if they are not built)
        const int fast_flip = getenv("ONR_VALIDATE_FAST_FLIP") ? atoi(getenv("ONR_VALIDATE_FAST_FLIP")) : 0;
        const int fast_at = getenv("ONR_VALIDATE_FAST_AT") ? atoi(getenv("ONR_VALIDATE_FAST_AT")) : -1;
        // ONR_VALIDATE_FAST_LEVEL=2: the level FAST_AT and FAST_FLIP ask for (2 is the experimental one); ONR_VALIDATE_FAST=2 too
        const int fast_level = getenv("ONR_VALIDATE_FAST_LEVEL") ? atoi(getenv("ONR_VALIDATE_FAST_LEVEL"))
                               : getenv("ONR_VALIDATE_FAST") && atoi(getenv("ONR_VALIDATE_FAST")) == 2 ? 2 : 1;
        auto fast_sync = [&](int f) {
            if (fast_flip && set_fast && f % fast_flip == 0) set_fast(ctx, (f / fast_flip) % 2 == 0 ? fast_level : 0);
            if (f == fast_at && set_fast) {
                set_fast(ctx, fast_level);
            }
        };
        // ONR_VALIDATE_JOBS=n (D3D12 backend, loop or display): n frames stopped at the denoised image and never finished.
        // Past 64 the runtime drops the oldest job: the one Record has just given must be known, and a frame after them whole.
        if (const char* jn = getenv("ONR_VALIDATE_JOBS")) {
            for (jobs_left = atoi(jn); jobs_left > 0; --jobs_left) run_frame(0);
            printf("jobs left pending: %d known right after Record, %d lost\n", jobs_known, jobs_lost);
            if (!jobs_known) throw std::runtime_error("ONR_VALIDATE_JOBS needs the D3D12 backend");
            if (!jobs_lost) run_frame(0);
            printf("jobs -> %s\n", jobs_lost ? "FAIL" : "OK");
            return jobs_lost ? 1 : 0;
        }
        printf("frame  PSNR dB  equal %%   GPU ms (ingest + network + pack)  output hash\n");
        int bad = 0;
        double lo = 1e9, hi = 0;
        for (int f = 0; f < nframes; ++f) {
            fast_sync(f);
            const auto fast_t0 = std::chrono::steady_clock::now();
            bad_guide = f == small_at ? 5 : -1;
            if (f) run_frame(f);
            if (f == fast_at && get_fast) {
                while (get_fast(ctx) == 2) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                printf("fast mode ready %.2f s after it was asked for (state %d)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - fast_t0).count(), get_fast(ctx));
            }
            api.GetInfo(ctx, &info);
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (getenv("ONR_VALIDATE_FAST") && get_fast && get_fast(ctx) == 3)
                throw std::runtime_error("fast mode failed (GetFastMode=3)");
            uint16_t* m = nullptr;
            rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
            wchar_t p[MAX_PATH];
            swprintf_s(p, L"%s\\f%04d_output.raw", frames.c_str(), f);
            // a scene without an NGX capture (frames dir "-"): the output against itself
            std::vector<uint8_t> ref;
            if (wcscmp(frames.c_str(), L"-")) ref = read_file(p);
            else ref.assign(size_t(opitch) * OH, 0), memcpy(ref.data(), m, ref.size());
            const uint16_t* r = reinterpret_cast<const uint16_t*>(ref.data());
            double se = 0, peak = 0;
            size_t n = 0, eq = 0, non_finite = 0;
            uint64_t hash = 1469598103934665603ull;
            if (re9) {
                // the R9G9B9E5 words: the output's own, or the rgba16f output's encoding (reference)
                const uint32_t* m32 = reinterpret_cast<const uint32_t*>(m);
                for (size_t k = 0; k < size_t(OW) * OH; ++k) {
                    uint32_t e = m32[k];
                    if (re9 == 2) {
                        const float c[3] = {h2f(m[4 * k]), h2f(m[4 * k + 1]), h2f(m[4 * k + 2])};
                        if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2])) non_finite++;
                        e = rgb9e5_of(c);
                    }
                    hash = (hash ^ e) * 1099511628211ull;
                    for (int ch = 0; ch < 3; ++ch) {
                        double u = rgb9e5_ch(e, ch), v = h2f(r[4 * k + ch]);
                        if (!std::isfinite(u) || !std::isfinite(v)) non_finite++;
                        else se += (u - v) * (u - v), peak = std::max(peak, std::fabs(v)), ++n, eq += f2h_exact(u) == r[4 * k + ch];
                    }
                }
            } else
                for (size_t i = 0; i < size_t(OW) * OH * 4; ++i) {
                    hash = (hash ^ m[i]) * 1099511628211ull;
                    if (i % 4 == 3) continue;
                    double u = h2f(m[i]), v = h2f(r[i]);
                    if (!std::isfinite(u) || !std::isfinite(v)) non_finite++;
                    else se += (u - v) * (u - v), peak = std::max(peak, std::fabs(v)), ++n, eq += m[i] == r[i];
                }
            rb->Unmap(0, nullptr);
            double db = (non_finite == 0 && n > 0 && std::isfinite(se) && std::isfinite(peak) && se >= 0.0)
                            ? (se > 0.0 ? (peak > 0.0 ? 10 * std::log10(peak * peak / (se / double(n))) : 0.0) : 999.0)
                            : 0.0;
            if (!std::isfinite(db)) db = 0.0;
            lo = std::min(lo, db), hi = std::max(hi, db);
            printf("%5d  %7.2f  %7.3f  %7.2f  %016llx\n", f, db, n ? 100.0 * double(eq) / double(n) : 0.0, info.gpu_ms_last, (unsigned long long)hash);
            // ONR_VALIDATE_DUMP=<prefix>: every frame's output, rgba16f rows, as <prefix><frame>.raw
            if (const char* dp = getenv("ONR_VALIDATE_DUMP")) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s%04d.raw", dp, f);
                if (FILE* df = fopen(fn, "wb")) rb->Map(0, nullptr, reinterpret_cast<void**>(&m)), fwrite(m, 1, size_t(opitch) * OH, df), rb->Unmap(0, nullptr), fclose(df);
            }
            bad += !(db >= 45.0) || non_finite > 0;
        }
        printf("PSNR %.2f .. %.2f dB over %d frames%s\n", lo, hi, nframes, bad ? " (some below 45 dB)" : "");
        // ONR_VALIDATE_LOOP=n: the last frame n more times without new guides, for the GPU time at a steady clock (the
        // runtime log splits it into ingest, network and pack every 600 frames)
        if (const char* lp = getenv("ONR_VALIDATE_LOOP")) {
            // ONR_VALIDATE_LOOP_CYCLE=1: through the scene's frames over and over instead; ONR_VALIDATE_LOOP_DUMP=<prefix>,<every>:
            // the output every so many loop frames, to look for drift
            const bool cycle = getenv("ONR_VALIDATE_LOOP_CYCLE") != nullptr;
            const char* ld = getenv("ONR_VALIDATE_LOOP_DUMP");
            const char* ldc = ld ? strrchr(ld, ',') : nullptr;
            const int ldn = ldc ? atoi(ldc + 1) : 0;
            record_cpu = 0, record_n = 0;
            // ONR_VALIDATE_RECREATE=k: every k loop frames the feature destroyed, its last frame just run, and made again
            const int recreate = getenv("ONR_VALIDATE_RECREATE") ? atoi(getenv("ONR_VALIDATE_RECREATE")) : 0;
            for (int i = 0, n = atoi(lp); i < n; ++i) {
                if (recreate && i && i % recreate == 0) {
                    api.Destroy(ctx);
                    if (api.Create(&ci, &ctx)) throw std::runtime_error("Create (again) failed");
                    const int want = getenv("ONR_VALIDATE_FAST") ? atoi(getenv("ONR_VALIDATE_FAST")) : 0;
                    if (set_fast) set_fast(ctx, want);
                    for (int w = 0; w < 6000; ++w) {
                        run_frame(0);
                        api.GetInfo(ctx, &info);
                        if (info.state == ONR_RR_STATE_READY && info.frames && (!want || !get_fast || get_fast(ctx) != 2)) break;
                    }
                }
                if (cycle) run_frame(i % nframes);
                else run_frame(nframes - 1, false);
                if (ldn && (i + 1) % ldn == 0) {
                    char fn[512];
                    snprintf(fn, sizeof fn, "%.*sL%05d.raw", int(ldc - ld), ld, i + 1);
                    uint16_t* m = nullptr;
                    rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
                    if (FILE* df = fopen(fn, "wb")) fwrite(m, 1, size_t(opitch) * OH, df), fclose(df);
                    rb->Unmap(0, nullptr);
                }
            }
            api.GetInfo(ctx, &info);
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (getenv("ONR_VALIDATE_FAST") && get_fast && get_fast(ctx) == 3)
                throw std::runtime_error("fast mode failed (GetFastMode=3)");
            printf("loop of %s frames: GPU %.2f ms (average of the last 64: %.2f ms)\n", lp, info.gpu_ms_last, info.gpu_ms_average);
            // the hops the runtime still keeps (its last 16, less the ones whose submits it has not read back yet)
            double sum[7] = {};
            int n = 0;
            for (uint64_t h = hops > 16 ? hops - 16 : 1; h <= hops && a3.GetHopTiming; ++h) {
                OnrRrHopTiming ht{sizeof ht};
                auto it = host_times.find(h);
                if (it == host_times.end() || a3.GetHopTiming(ctx, h, &ht) != ONR_RR_OK) continue;
                const HostTimes& x = it->second;
                const double ms = 1000.0 / double(qpf.QuadPart);
                const double d[7] = {double(int64_t(ht.net_begin - x.pre)) * ms, double(int64_t(ht.net_end - ht.net_begin)) * ms,
                                     double(int64_t(x.h0 - ht.net_end)) * ms,    double(int64_t(x.h1 - x.h0)) * ms,
                                     double(int64_t(ht.post_begin - x.h1)) * ms, double(int64_t(ht.post_end - ht.post_begin)) * ms,
                                     double(int64_t(x.post - ht.post_end)) * ms};
                for (int i = 0; i < 7; ++i) sum[i] += d[i];
                ++n;
            }
            if (n) {
                printf("hop timeline, mean of %d frames (ms): queue -> network %.3f | network %.3f | -> host %.3f | host lists %.3f | "
                       "-> post %.3f | post %.3f | -> queue %.3f | total %.3f\n",
                       n, sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n, sum[4] / n, sum[5] / n, sum[6] / n,
                       (sum[0] + sum[1] + sum[2] + sum[3] + sum[4] + sum[5] + sum[6]) / n);
            }
            // the path without a hop: the game's copies, the two queue crossings and the Vulkan span
            double ps[6] = {};
            int pn = 0;
            const double ms = 1000.0 / double(qpf.QuadPart);
            for (auto it = path_times.size() > 64 ? std::prev(path_times.end(), 64) : path_times.begin(); it != path_times.end(); ++it) {
                OnrRrHopTiming ht{sizeof ht};
                if (a3.GetHopTiming(ctx, it->first, &ht) != ONR_RR_OK) continue;
                const HostTimes& x = it->second;
                const double d[6] = {double(int64_t(x.h0 - x.pre)) * ms, double(int64_t(ht.net_begin - x.h0)) * ms,
                                     double(int64_t(ht.net_end - ht.net_begin)) * ms, double(int64_t(x.h1 - ht.net_end)) * ms,
                                     double(int64_t(x.post - x.h1)) * ms, double(int64_t(x.post - x.pre)) * ms};
                for (int i = 0; i < 6; ++i) ps[i] += d[i];
                ++pn;
            }
            if (pn)
                printf("path timeline, mean of %d frames (ms): inputs %.3f | queue -> vulkan %.3f | vulkan %.3f | -> queue %.3f | output %.3f | "
                       "total %.3f\n",
                       pn, ps[0] / pn, ps[1] / pn, ps[2] / pn, ps[3] / pn, ps[4] / pn, ps[5] / pn);
            // D3D12 backend: the whole path is what Record (and RecordPost) recorded into the game's lists
            if (d3d_frames) {
                double rec = 0, ps2 = 0, ws = 0;
                int dn = 0;
                for (auto it = path_times.size() > 64 ? std::prev(path_times.end(), 64) : path_times.begin(); it != path_times.end(); ++it) {
                    const HostTimes& x = it->second;
                    rec += double(int64_t(x.h0 - x.pre)) * ms, ps2 += double(int64_t(x.post - x.h1)) * ms, ws += double(int64_t(x.post - x.pre)) * ms;
                    ++dn;
                }
                if (dn)
                    printf("path timeline (D3D12, in the game's lists), mean of %d frames (ms): Record %.3f | RecordPost %.3f | first list start to "
                           "second list end %.3f\n",
                           dn, rec / dn, ps2 / dn, ws / dn);
            }
            if (record_n) printf("Record on the CPU: %.4f ms mean over %d calls\n", record_cpu / record_n, record_n);
            if (enqueue_n) printf("Enqueue on the CPU: %.3f ms mean over %d calls\n", enqueue_cpu / enqueue_n, enqueue_n);
        }
        upload->Unmap(0, nullptr);
        wait_gpu();
        for (int i = 0; i < 5; ++i) {
            al[i]->Reset();
            if (note_alloc_reset) note_alloc_reset(al[i]);
            if (note_list_released) note_list_released(cl[i]);
            if (note_alloc_released) note_alloc_released(al[i]);
        }
        if (idle) api.Destroy(idle);
        if (second_on) {
            if (s_maker.joinable()) s_maker.join();
            wait_second();
            sal->Reset();
            if (note_alloc_reset) note_alloc_reset(sal);
            if (note_list_released) note_list_released(scl);
            if (note_alloc_released) note_alloc_released(sal);
            if (void* sc = s_ctx.load()) api.Destroy(sc);
            printf("second feature: %u network frames over %d cycles%s\n", s_net, s_cycle + 1, solo ? " (main lists not run)" : "");
        }
        if (slog) fclose(slog);
        if (mlog) fclose(mlog);
        api.Destroy(ctx);
        if (dbg) debug_report();
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        printf("ERROR: %s\n", e.what());
        return 1;
    }
}
