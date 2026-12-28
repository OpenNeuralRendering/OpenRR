// SPDX-License-Identifier: GPL-3.0-or-later
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <dxgi1_6.h>
#include <winternl.h>
#include <d3dkmthk.h>

#include "opennr_rr/d3d12.hpp"
#include "rr_pal_binary.hpp"
#include "selftest_mark.hpp"
#include "rr_radv_spirv.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace onr {

// The AMD D3D12 driver extension, as exported by amdxc64.dll (AmdExtD3DCreateInterface). Only the vtable order and
// the structure used here are declared; the layout follows the interface headers of the Radeon Developer Tool Suite
// samples (AmdDxExt). Kept outside the anonymous namespace so GCC does not devirtualize pure-virtual COM calls.
constexpr GUID kIID_AmdFactory = {0x014937EC, 0x9288, 0x446F, {0xA9, 0xAC, 0xD7, 0x5A, 0x8E, 0x3A, 0x98, 0x4F}};
constexpr GUID kIID_AmdDevice5 = {0xBDC14598, 0xB7D2, 0x4A8D, {0x9C, 0xA5, 0x67, 0x84, 0x8E, 0x2A, 0xF7, 0x45}};
struct AmdFactory : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** out) = 0;
};
struct AmdElfInfo {
    uint32_t type = 2;   // pipeline ELF
    void* next = nullptr;
    const void* elf = nullptr;
    size_t size = 0;
    uint32_t threads[3] = {1, 1, 1};
};
struct AmdDevice5 : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE PushMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual void STDMETHODCALLTYPE PopMarker(ID3D12GraphicsCommandList*) = 0;
    virtual void STDMETHODCALLTYPE SetMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual HRESULT STDMETHODCALLTYPE CheckExtFeatureSupport(uint32_t, void*, size_t) const = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreatePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE SetPrimitiveTopology(ID3D12GraphicsCommandList*, uint32_t) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineFromElf(AmdElfInfo*, REFIID, void**) = 0;
};

constexpr uint8_t kNopCs[] = {
#include "nop_cs.inc"
};

namespace {

void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char b[128];
        snprintf(b, sizeof b, "%s failed (0x%08lx)", what, (unsigned long)hr);
        throw std::runtime_error(b);
    }
}

template <class T> void release(T*& p) {
    if (p) p->Release(), p = nullptr;
}

ID3D12Resource* buffer(ID3D12Device* dev, uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool uav, bool not_zeroed = false) {
    D3D12_HEAP_PROPERTIES hp{heap};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, std::max<uint64_t>(size, 256), 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                           D3D12_TEXTURE_LAYOUT_ROW_MAJOR, uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
    ID3D12Resource* r = nullptr;
    if (not_zeroed) {
        constexpr D3D12_HEAP_FLAGS kFlagCreateNotZeroed = static_cast<D3D12_HEAP_FLAGS>(0x1000);
        if (SUCCEEDED(dev->CreateCommittedResource(&hp, kFlagCreateNotZeroed, &rd, state, nullptr, IID_PPV_ARGS(&r))) && r)
            return r;
    }
    check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource");
    return r;
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    return x;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    auto b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

std::string hex(uint64_t v) {
    char b[17];
    snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
    return b;
}

constexpr char kCacheMagic[8] = {'O', 'N', 'R', 'E', 'L', 'F', '1', 0};

}  // namespace

// Vulkan (XGL) user data: entry 0 global table, entries 1..64 the push constant dwords 0..63, entry 65 the pointer to
// descriptor set 0; entries at or past the spill threshold are read from the spill table at byte 4 * entry. D3D12:
// entries 0..3 belong to the driver and root parameter 0 starts at entry 4. So the root constants are the push
// constant dwords 3..60 (entries 4..61, as in Vulkan), then dwords 0..2 (entries 62..64) and entry 65: every entry
// >= 4 keeps its Vulkan number (the spill offsets in the ISA stay valid) and only the user SGPRs that held entries
// 1..3 are pointed at 62..64. Only the PAL metadata (msgpack) changes, in place.
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk) {
    std::vector<uint8_t> e = vk;
    auto find = [&](const char* key, size_t n) {
        auto k = reinterpret_cast<const uint8_t*>(key);
        auto it = std::search(e.begin(), e.end(), k, k + n);
        if (it == e.end() || std::search(it + 1, e.end(), k, k + n) != e.end()) throw std::runtime_error(std::string("ELF: one ") + (key + 1) + " expected");
        const size_t at = size_t(it - e.begin()) + n;
        if (at + 5 > e.size()) throw std::runtime_error("ELF: truncated");
        return at;
    };
    // a layout newer than the one this knows is refused here, before the driver or the GPU sees the ELF
    if (const size_t v = find("\xae" "amdpal.version", 15); e[v] != 0x92 || e[v + 1] != 3 || (e[v + 2] > 6 && !driver_path("trust")))
        throw std::runtime_error("PAL metadata version " + std::to_string(e[v + 1]) + "." + std::to_string(e[v + 2]) + ", 3.6 expected");
    // Entries 1..3 at or past the spill threshold could be read from the spill table, where D3D12 keeps its own
    // entries 0..3. With such a threshold the code may hold no scalar load at offsets 4..15 from any base (a
    // conservative test: a buffer read there refuses the kernel too). Kernels whose push constants spill from the
    // start keep their first three dwords unused (ingest).
    size_t t = find("\xb0.spill_threshold", 17);
    const uint32_t thr = e[t] < 0x80 ? e[t] : e[t] == 0xcc ? e[t + 1] : e[t] == 0xcd ? uint32_t(e[t + 1] << 8 | e[t + 2]) : 0;
    if (thr <= 3) {
        auto rd = [&](size_t at, int n) {
            uint64_t v = 0;
            if (at + n > e.size()) throw std::runtime_error("ELF: truncated");
            memcpy(&v, e.data() + at, n);
            return v;
        };
        const uint64_t shoff = rd(0x28, 8);
        const uint32_t shsize = uint32_t(rd(0x3a, 2)), shnum = uint32_t(rd(0x3c, 2)), shstr = uint32_t(rd(0x3e, 2));
        const uint64_t names = rd(shoff + uint64_t(shstr) * shsize + 0x18, 8);
        bool text = false;
        for (uint32_t s = 0; s < shnum; ++s) {
            const uint64_t h = shoff + uint64_t(s) * shsize;
            const char* nm = reinterpret_cast<const char*>(e.data() + names + rd(h, 4));
            if (strcmp(nm, ".text")) continue;
            text = true;
            const uint64_t off = rd(h + 0x18, 8), size = rd(h + 0x20, 8);
            for (uint64_t a = off; a + 8 <= off + size; a += 4) {
                const uint32_t w0 = uint32_t(rd(a, 4)), w1 = uint32_t(rd(a + 4, 4));
                const uint32_t imm = w1 & 0xffffff;
                if ((w0 & 0xfc000000u) == 0xf4000000u && imm >= 4 * std::max(thr, 1u) && imm < 16)
                    throw std::runtime_error("ELF: a scalar load may read push constant dwords 0..2 through the spill table");
            }
        }
        if (!text) throw std::runtime_error("ELF: no .text");
    }
    size_t i = find("\xb2.user_data_reg_map", 19);
    if (e[i] != 0xdc) throw std::runtime_error("ELF: reg map is not an array16");
    uint32_t n = (e[i + 1] << 8) | e[i + 2];
    i += 3;
    if (n > 64 || i + 5 * size_t(n) > e.size()) throw std::runtime_error("ELF: unexpected reg map size");
    for (uint32_t s = 0; s < n; ++s) {
        if (e[i] == 0xce) {   // global table, spill table, workgroup count or unused
            const uint32_t x = uint32_t(e[i + 1]) << 24 | uint32_t(e[i + 2]) << 16 | uint32_t(e[i + 3]) << 8 | e[i + 4];
            if (x != 0xffffffff && x != 0x10000000 && x != 0x10000002 && x != 0x10000006) throw std::runtime_error("ELF: unknown user data in the reg map");
            i += 5;
            continue;
        }
        uint8_t v = e[i];
        if (v >= 0x80) throw std::runtime_error("ELF: reg map entry is not a fixint");
        if (v >= 1 && v <= 3) e[i] = uint8_t(62 + (v - 1));
        else if (v >= 62 && v != 65) throw std::runtime_error("ELF: an SGPR reads push constant dwords past 60");
        ++i;
    }
    i = find("\xb0.user_data_limit", 17);
    if (e[i] >= 0x80) throw std::runtime_error("ELF: user_data_limit is not a fixint");
    e[i] = uint8_t(4 + kRootDwords);
    return e;
}

void elf_threads(const std::vector<uint8_t>& e, uint32_t t[3]) {
    const char key[] = "\xb7.threadgroup_dimensions";
    auto k = reinterpret_cast<const uint8_t*>(key);
    auto it = std::search(e.begin(), e.end(), k, k + 24);
    if (it == e.end() || it + 32 > e.end() || it[24] != 0x93) throw std::runtime_error("ELF: no threadgroup_dimensions");
    for (int d = 0, i = 25; d < 3; ++d) {
        uint8_t c = it[i];
        uint32_t v = c < 0x80 ? c : c == 0xcc ? it[i + 1] : c == 0xcd ? uint32_t(it[i + 1] << 8 | it[i + 2]) : 0;
        if (!v) throw std::runtime_error("ELF: unexpected threadgroup_dimensions encoding");
        i += c < 0x80 ? 1 : c == 0xcc ? 2 : 3;
        t[d] = v;
    }
}

void root_constants(const void* push, uint32_t size, uint32_t* rc) {
    if (size > kMaxPushBytes) throw std::runtime_error("push constants past 244 bytes do not fit the root signature");
    uint32_t w[61] = {};
    memcpy(w, push, size);
    for (uint32_t i = 3; i < 61; ++i) rc[i - 3] = w[i];
    for (uint32_t i = 0; i < 3; ++i) rc[58 + i] = w[i];
    rc[61] = 0;
}

bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs, std::string* err) {
    if (out_rs) *out_rs = nullptr;
    if (err) err->clear();
    auto fail = [&](const char* what, HRESULT hr) {
        if (err) {
            char b[160];
            snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
            *err = b;
        }
        return false;
    };
    if (!dev || !out_rs || dwords == 0) {
        return fail("create_carrier_root_signature: invalid argument", E_INVALIDARG);
    }

    struct ComRel {
        IUnknown* p = nullptr;
        ~ComRel() {
            if (p) p->Release();
        }
    };

    D3D12_ROOT_PARAMETER rp{};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp.Constants.Num32BitValues = dwords;
    D3D12_ROOT_SIGNATURE_DESC rsd{1, &rp};
    ID3DBlob* blob = nullptr;
    ID3DBlob* msg = nullptr;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &msg);
    ComRel hold_blob{blob}, hold_msg{msg};
    if (FAILED(hr) || !blob) return fail("D3D12SerializeRootSignature", FAILED(hr) ? hr : E_FAIL);

    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    ID3D12Heap* heap = nullptr;
    hr = dev->CreateHeap(&hd, IID_PPV_ARGS(&heap));
    ComRel hold_heap{heap};
    if (FAILED(hr) || !heap) return fail("CreateHeap", FAILED(hr) ? hr : E_FAIL);

    ID3D12Device* native = nullptr;
    hr = heap->GetDevice(IID_PPV_ARGS(&native));
    ComRel hold_native{native};
    if (FAILED(hr) || !native) return fail("ID3D12Heap::GetDevice", FAILED(hr) ? hr : E_FAIL);

    hr = native->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(out_rs));
    if (FAILED(hr) || !*out_rs) {
        *out_rs = nullptr;
        return fail("CreateRootSignature", FAILED(hr) ? hr : E_FAIL);
    }
    return true;
}

namespace {

// ReShade proxy unwrap IID ({7F2C9A11-3B4E-4D6A-812F-5E9CD37A1B42}) from crosire/reshade source/com_utils.hpp.
constexpr GUID kIID_ReShadeUnwrappedObject = {
    0x7f2c9a11, 0x3b4e, 0x4d6a, {0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42}};

template <class T>
T* unwrap_com_proxy_qi(T* obj) {
    if (!obj) return nullptr;
    T* cur = obj;
    cur->AddRef();
    for (int hop = 0; hop < 4; ++hop) {
        IUnknown* raw = nullptr;
        if (FAILED(cur->QueryInterface(kIID_ReShadeUnwrappedObject, reinterpret_cast<void**>(&raw))) || !raw) {
            break;
        }
        if (raw == static_cast<IUnknown*>(cur)) {
            raw->Release();
            break;
        }
        T* next = nullptr;
        const HRESULT hr = raw->QueryInterface(IID_PPV_ARGS(&next));
        raw->Release();
        if (FAILED(hr) || !next || next == cur) {
            if (next) next->Release();
            break;
        }
        cur->Release();
        cur = next;
    }
    return cur;
}

}  // namespace

ID3D12Device* unwrap_d3d12_device(ID3D12Device* dev, bool allow_heap_fallback) {
    ID3D12Device* cur = unwrap_com_proxy_qi(dev);
    if (!cur || cur != dev || !allow_heap_fallback) return cur;

    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    ID3D12Heap* heap = nullptr;
    if (SUCCEEDED(cur->CreateHeap(&hd, IID_PPV_ARGS(&heap))) && heap) {
        ID3D12Device* native = nullptr;
        const HRESULT hr = heap->GetDevice(IID_PPV_ARGS(&native));
        heap->Release();
        if (SUCCEEDED(hr) && native) {
            if (native != cur) {
                cur->Release();
                cur = native;
            } else {
                native->Release();
            }
        }
    }
    return cur;
}

ID3D12GraphicsCommandList* unwrap_d3d12_command_list(ID3D12GraphicsCommandList* cl) {
    return unwrap_com_proxy_qi(cl);
}

namespace {
struct AllocTrack {
    uint64_t epoch = 0;
    bool released = false;
};
std::mutex g_alloc_track_m;
std::atomic<uint64_t> g_d3d_next_epoch{1};
std::atomic<int> g_live_d3d_devices{0};
std::unordered_map<ID3D12GraphicsCommandList*, ID3D12CommandAllocator*> g_list_to_alloc;
std::unordered_map<ID3D12GraphicsCommandList*, ID3D12GraphicsCommandList*> g_list_alias;
std::unordered_set<ID3D12GraphicsCommandList*> g_list_native_registered;
std::unordered_map<ID3D12CommandAllocator*, AllocTrack> g_alloc_epoch;
// a host that never calls OnrRrNotifyD3d12* (our OptiScaler, 0.1.7 hosts): a slot retires by age, as 0.1.7's ring did
std::atomic<bool> g_d3d_tracked{false};
constexpr uint64_t kUntrackedAge = 10;

void query_list_allocator(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator*& out_alloc, uint64_t& out_alloc_epoch) {
    out_alloc = nullptr;
    out_alloc_epoch = 0;
    if (!cl) return;
    // A host that tracks nothing has nothing to look up, and the unwrap below is not free of effects: OptiScaler's
    // split proxy passes ReShade's unwrap query on to ReShade's list under it and, as that hands out the native list,
    // refuses to split from then on (no mochizuki on the denoised image with ReShade loaded by OptiScaler).
    if (!g_d3d_tracked) return;
    auto lookup_locked = [&](ID3D12GraphicsCommandList* key) -> bool {
        auto it = g_list_to_alloc.find(key);
        if (it == g_list_to_alloc.end() || !it->second) return false;
        auto eit = g_alloc_epoch.find(it->second);
        if (eit != g_alloc_epoch.end() && !eit->second.released && eit->second.epoch != 0) {
            out_alloc = it->second;
            out_alloc_epoch = eit->second.epoch;
        }
        return true;
    };
    {
        std::lock_guard<std::mutex> lock(g_alloc_track_m);
        ID3D12GraphicsCommandList* key = cl;
        auto ait = g_list_alias.find(cl);
        if (ait != g_list_alias.end()) key = ait->second;
        if (lookup_locked(key)) return;
    }
    ID3D12GraphicsCommandList* native = unwrap_d3d12_command_list(cl);
    if (native) native->Release();
    if (!native || native == cl) return;
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    lookup_locked(native);
}

bool allocator_retired(ID3D12CommandAllocator* alloc, uint64_t rec_epoch) {
    if (!alloc || rec_epoch == 0) return false;
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    auto it = g_alloc_epoch.find(alloc);
    if (it == g_alloc_epoch.end()) return false;
    return it->second.epoch > rec_epoch;
}
}  // namespace

void d3d12_note_list_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc) {
    g_d3d_tracked = true;
    if (!cl) return;
    // Canonicalize wrapper/proxy command lists to a shared native key before acquiring
    // g_alloc_track_m (never call QueryInterface while holding the lock).
    ID3D12GraphicsCommandList* native = unwrap_d3d12_command_list(cl);
    if (native) native->Release();
    ID3D12GraphicsCommandList* key = native ? native : cl;
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    g_list_to_alloc[key] = alloc;
    if (cl != key) g_list_alias[cl] = key;
    else g_list_native_registered.insert(key);
    if (alloc) {
        auto it = g_alloc_epoch.find(alloc);
        if (it == g_alloc_epoch.end() || it->second.released || it->second.epoch == 0) {
            g_alloc_epoch[alloc] = AllocTrack{g_d3d_next_epoch.fetch_add(1, std::memory_order_relaxed), false};
        }
    }
}

void d3d12_note_list_released(ID3D12GraphicsCommandList* cl) {
    g_d3d_tracked = true;
    if (!cl) return;
    // cl is already destroyed (refcount reached 0): never call QueryInterface here; use g_list_alias.
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    auto ait = g_list_alias.find(cl);
    if (ait != g_list_alias.end()) {
        ID3D12GraphicsCommandList* target = ait->second;
        g_list_alias.erase(ait);
        bool still_held = (g_list_native_registered.count(target) != 0);
        if (!still_held) {
            for (const auto& kv : g_list_alias) {
                if (kv.second == target) {
                    still_held = true;
                    break;
                }
            }
        }
        if (!still_held) g_list_to_alloc.erase(target);
        return;
    }
    g_list_native_registered.erase(cl);
    g_list_to_alloc.erase(cl);
    for (auto it = g_list_alias.begin(); it != g_list_alias.end();) {
        if (it->second == cl) it = g_list_alias.erase(it);
        else ++it;
    }
}

void d3d12_note_allocator_reset(ID3D12CommandAllocator* alloc) {
    g_d3d_tracked = true;
    if (!alloc) return;
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    g_alloc_epoch[alloc] = AllocTrack{g_d3d_next_epoch.fetch_add(1, std::memory_order_relaxed), false};
}

void d3d12_note_allocator_released(ID3D12CommandAllocator* alloc) {
    g_d3d_tracked = true;
    if (!alloc) return;
    std::lock_guard<std::mutex> lock(g_alloc_track_m);
    g_alloc_epoch[alloc] = AllocTrack{g_d3d_next_epoch.fetch_add(1, std::memory_order_relaxed), true};
    for (auto it = g_list_to_alloc.begin(); it != g_list_to_alloc.end();) {
        if (it->second == alloc) it = g_list_to_alloc.erase(it);
        else ++it;
    }
}

bool d3d12_host_tracked() { return g_d3d_tracked; }

D3dDevice::~D3dDevice() {
    if (q_ && fence_ && (stuck_ || !wait_own())) return;   // our queue still holds work: everything it may read stays
    reap(true);
    if (clear_range_.pso) static_cast<ID3D12PipelineState*>(clear_range_.pso)->Release();
    if (qrb_ && done_map_) qrb_->Unmap(0, nullptr);
    if (ring_ && ring_map_) ring_->Unmap(0, nullptr);
    release(heap_), release(qrb_), release(qh_), release(ring_), release(fence_), release(own_), release(ca_), release(q_);
    release(dispatch_sig_), release(rs_);
    if (adapter3_) static_cast<IUnknown*>(adapter3_)->Release(), adapter3_ = nullptr;
    if (ext_) static_cast<IUnknown*>(ext_)->Release();
    if (dev_) {
        release(dev_);
        if (--g_live_d3d_devices <= 0) {
            std::lock_guard<std::mutex> lock(g_alloc_track_m);
            g_list_to_alloc.clear();
            g_list_alias.clear();
            g_list_native_registered.clear();
            g_alloc_epoch.clear();
        }
    }
}

bool D3dDevice::init(ID3D12Device* dev, Device* compiler, const std::wstring& cache_dir, std::string& err) {
    try {
        aco_enabled_ = true;
        aco_strict_ = true;
        dev_ = unwrap_d3d12_device(dev, /*allow_heap_fallback=*/true);
        if (!dev_) throw std::runtime_error("D3dDevice::init: null ID3D12Device");
        ++g_live_d3d_devices;
        compiler_ = compiler;
        HMODULE umd = GetModuleHandleA("amdxc64.dll");
        auto create = umd ? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(GetProcAddress(umd, "AmdExtD3DCreateInterface")) : nullptr;
        if (!create) throw std::runtime_error("amdxc64.dll (the AMD D3D12 driver) has no AmdExtD3DCreateInterface");
        AmdFactory* f = nullptr;
        check(create(dev_, kIID_AmdFactory, (void**)&f), "AmdExtD3DCreateInterface");
        AmdDevice5* x = nullptr;
        HRESULT hr = f->CreateInterface(dev_, kIID_AmdDevice5, (void**)&x);
        f->Release();
        if (hr == E_NOINTERFACE) {   // also the driver's answer without memory: a small buffer tells the two apart
            const D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 65536, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            ID3D12Resource* probe = nullptr;
            if (dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&probe)) == E_OUTOFMEMORY)
                hr = E_OUTOFMEMORY;
            if (probe) probe->Release();
        }
        check(hr, "IAmdExtD3DDevice5");
        ext_ = x;

        // the cache key: both drivers' versions (the ELF comes from the Vulkan one, runs on the D3D12 one)
        LARGE_INTEGER umd_ver{};
        IDXGIFactory4* fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)))) {
            IDXGIAdapter* ad = nullptr;
            if (SUCCEEDED(fac->EnumAdapterByLuid(dev_->GetAdapterLuid(), IID_PPV_ARGS(&ad)))) {
                ad->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd_ver);
                IDXGIAdapter3* ad3 = nullptr;
                if (SUCCEEDED(ad->QueryInterface(IID_PPV_ARGS(&ad3)))) adapter3_ = ad3;
                ad->Release();
            }
            fac->Release();
        }
        // the adapter's PCI ids from the kernel driver (D3DKMT, by LUID: an iGPU and a dGPU on one AMD driver never share
        // a folder, and OptiScaler's spoofing does not reach it); without D3DKMT the Vulkan compiler's name as before
        char ids[40] = {};
        D3DKMT_OPENADAPTERFROMLUID open{};
        open.AdapterLuid = dev_->GetAdapterLuid();
        if (D3DKMTOpenAdapterFromLuid(&open) == 0) {
            D3DKMT_QUERY_DEVICE_IDS di{};
            D3DKMT_QUERYADAPTERINFO q{open.hAdapter, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &di, sizeof di};
            if (D3DKMTQueryAdapterInfo(&q) == 0 && di.DeviceIds.VendorID)
                snprintf(ids, sizeof ids, "pci %04x:%04x:%02x", di.DeviceIds.VendorID, di.DeviceIds.DeviceID, di.DeviceIds.RevisionID);
            D3DKMT_CLOSEADAPTER close{open.hAdapter};
            D3DKMTCloseAdapter(&close);
        }
        driver_key_ = (ids[0] ? std::string(ids) : compiler_->info().name) + "|" + std::to_string(compiler_->info().driver_version) + "|" +
                      compiler_->info().driver_info + "|" + std::to_string(umd_ver.QuadPart) + "|patch 2";
        if (!cache_dir.empty()) cache_ = cache_dir + L"\\elf-" + std::filesystem::path(hex(fnv(driver_key_.data(), driver_key_.size()))).wstring();

        std::string rs_err;
        if (!create_carrier_root_signature(dev_, kRootDwords, &rs_, &rs_err))
            throw std::runtime_error(rs_err);
        D3D12_INDIRECT_ARGUMENT_DESC ia{D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH};
        D3D12_COMMAND_SIGNATURE_DESC cs{12, 1, &ia, 0};
        check(dev_->CreateCommandSignature(&cs, nullptr, IID_PPV_ARGS(&dispatch_sig_)), "CreateCommandSignature");

        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        check(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_)), "CreateCommandQueue");
        check(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_)), "CreateCommandAllocator");
        check(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_, nullptr, IID_PPV_ARGS(&own_)), "CreateCommandList");
        q_->SetName(L"OpenRR private queue");
        own_->SetName(L"OpenRR private list");
        own_->Close();
        check(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
        check(q_->GetTimestampFrequency(&ts_freq_), "GetTimestampFrequency");

        ring_ = buffer(dev_, uint64_t(kSlots) << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        check(ring_->Map(0, nullptr, reinterpret_cast<void**>(&ring_map_)), "Map");
        D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kSlots * kSlotQueries};
        check(dev_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh_)), "CreateQueryHeap");
        qrb_ = buffer(dev_, uint64_t(kSlots) * kSlotQueries * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        // The ELFs read set 0 at the low 32 bits in its user data entry with the high bits of their own code address,
        // 32 bytes a view: the convention the driver's own descriptor tables follow, so a shader-visible heap fits.
        // Each recording slot owns kSlotViews (18) + kTableViews (12) descriptors so its sampled-image table is
        // snapshotted per recording and never overwritten in place by a later resize() or set_texture().
        if (dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) == 32) {
            D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, (kSlots + kOverflowDescSlots) * kSlotStride,
                                          D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
            check(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)), "CreateDescriptorHeap");
            heap_cpu_ = heap_->GetCPUDescriptorHandleForHeapStart().ptr;
            heap_gpu_ = heap_->GetGPUDescriptorHandleForHeapStart().ptr;
        }
        void* m = nullptr;
        check(qrb_->Map(0, nullptr, &m), "Map");
        memset(m, 0, size_t(kSlots) * kSlotQueries * 8);
        done_map_ = static_cast<volatile uint64_t*>(m);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool D3dDevice::wait_own() {
    if (fence_->GetCompletedValue() >= fv_) return true;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    fence_->SetEventOnCompletion(fv_, ev);
    WaitForSingleObject(ev, 10000);
    CloseHandle(ev);
    return fence_->GetCompletedValue() >= fv_;
}

void D3dDevice::begin_own() {
    if (stuck_) throw std::runtime_error("our own D3D12 queue did not finish its last list");
    std::unique_lock l(own_m_);
    check(ca_->Reset(), "CommandAllocator::Reset");
    check(own_->Reset(ca_, nullptr), "CommandList::Reset");
    bind(own_, kOwnSlot);
    l.release();   // submit_own() unlocks
}

void D3dDevice::submit_own() {
    const uint32_t s = slot_;
    unbind();
    HRESULT hr = own_->Close();
    if (SUCCEEDED(hr)) {
        ID3D12CommandList* l = own_;
        q_->ExecuteCommandLists(1, &l);
        hr = q_->Signal(fence_, ++fv_);
        slots_[s].own_fv = fv_;
        if (SUCCEEDED(hr)) stuck_ = !wait_own();
    }
    own_m_.unlock();
    check(hr, "own list");
    check(dev_->GetDeviceRemovedReason(), "the D3D12 device was removed");
    // the allocator and whatever the list reads are still the GPU's: no Reset, no Release from here on
    if (stuck_) throw std::runtime_error("our own D3D12 queue did not finish a list in 10 s");
}

bool D3dDevice::slot_retired(SlotState& s, uint32_t) {
    if (!s.serial) return true;
    if (dev_ && FAILED(dev_->GetDeviceRemovedReason())) return true;
    if (s.own) return s.own_fv != 0 && fence_ && fence_->GetCompletedValue() >= s.own_fv;
    if (allocator_retired(s.alloc, s.alloc_epoch))
        return true;
    if (!g_d3d_tracked && binds_ - s.serial >= kUntrackedAge) return true;
    if (binds_ - s.serial >= kGameSlots + kOverflowDescSlots && !s.warned) {
        s.warned = true;
        OutputDebugStringA("[openrr] warning: D3D12 slot awaiting retirement proof past 127 recordings\n");
    }
    return false;
}

bool D3dDevice::overflow_retired(OverflowUpload& o) {
    if (!o.serial) return true;
    if (dev_ && FAILED(dev_->GetDeviceRemovedReason())) return true;
    if (allocator_retired(o.alloc, o.alloc_epoch))
        return true;
    if (!g_d3d_tracked && binds_ - o.serial >= kUntrackedAge) return true;
    if (binds_ - o.serial >= kGameSlots + kOverflowDescSlots && !o.warned) {
        o.warned = true;
        OutputDebugStringA("[openrr] warning: D3D12 overflow slot awaiting retirement proof past 127 recordings\n");
    }
    return false;
}

bool D3dDevice::serial_retired(uint64_t serial) {
    if (!serial || serial == current_serial_) return !serial;
    for (uint32_t i = 0; i < kSlots; ++i)
        if (slots_[i].serial == serial) return slot_retired(slots_[i], i);
    for (auto& o : overflow_)
        if (o.serial == serial) return overflow_retired(o);
    return true;
}

void D3dDevice::reap(bool all) {
    if (all) {
        for (auto& s : slots_) s.serial = 0;
        for (auto& o : overflow_) {
            if (o.qrb && o.done) o.qrb->Unmap(0, nullptr);
            if (o.qrb) o.qrb->Release();
            if (o.qh) o.qh->Release();
            if (o.ring && o.map) o.ring->Unmap(0, nullptr);
            if (o.ring) o.ring->Release();
        }
        overflow_.clear();
        for (auto& g : grave_)
            if (g.obj) g.obj->Release();
        grave_.clear();
        return;
    }
    for (uint32_t i = 0; i < kSlots; ++i)
        if (slots_[i].serial && slots_[i].serial != current_serial_ && slot_retired(slots_[i], i))
            slots_[i].serial = 0;
    for (auto& o : overflow_) {
        if (o.serial && o.serial != current_serial_ && overflow_retired(o)) {
            o.serial = 0;
            o.has_query = false;
            o.alloc = nullptr;
            o.alloc_epoch = 0;
            o.warned = false;
            if (o.done) *o.done = 0;
        }
    }
    size_t keep = 0;
    for (auto& g : grave_) {
        std::erase_if(g.wait_serials, [&](uint64_t s) { return serial_retired(s); });
        if (!g.wait_serials.empty()) {
            grave_[keep++] = std::move(g);
            continue;
        }
        if (g.obj) g.obj->Release();
    }
    grave_.resize(keep);
}

bool D3dDevice::all_retired() {
    reap(false);
    for (uint32_t i = 0; i < kSlots; ++i)
        if (slots_[i].serial && !slot_retired(slots_[i], i)) return false;
    for (auto& o : overflow_)
        if (o.serial && !overflow_retired(o)) return false;
    return grave_.empty();
}

void D3dDevice::bury(IUnknown* u) {
    if (!u) return;
    reap(false);
    Grave g;
    g.obj = u;
    for (uint32_t i = 0; i < kSlots; ++i)
        if (slots_[i].serial && !slot_retired(slots_[i], i)) g.wait_serials.push_back(slots_[i].serial);
    for (auto& o : overflow_)
        if (o.serial && !overflow_retired(o)) g.wait_serials.push_back(o.serial);
    if (current_serial_) g.wait_serials.push_back(current_serial_);
    if (g.wait_serials.empty()) {
        u->Release();
        return;
    }
    grave_.push_back(std::move(g));
}

uint64_t D3dDevice::bind(ID3D12GraphicsCommandList* cl, uint32_t slot) try {
    current_serial_ = ++binds_;
    reap(false);
    // Keep the caller's command list pointer instead of unwrapping ReShade/wrapper proxies so upstream
    // command-list hooks (e.g. peer splitters/wrappers) intercept OpenRR's D3D12 recordings cleanly.
    cl_ = cl;
    uint32_t picked = (cl == own_) ? kOwnSlot : (slot % kGameSlots);
    bool found = cl == own_ || slot_retired(slots_[picked], picked);
    if (!found) {
        for (uint32_t i = 0; i < kGameSlots; ++i) {
            uint32_t cand = (picked + i) % kGameSlots;
            if (slot_retired(slots_[cand], cand)) {
                picked = cand;
                found = true;
                break;
            }
        }
    }
    slot_ = picked;
    nquery_ = 0;
    stamp_names.clear();
    ID3D12CommandAllocator* list_alloc = nullptr;
    uint64_t alloc_epoch = 0;
    if (cl != own_) query_list_allocator(cl, list_alloc, alloc_epoch);
    if (found) {
        using_overflow_ = false;
        active_overflow_idx_ = UINT32_MAX;
        desc_slot_ = slot_;
        auto& s = slots_[slot_];
        s = SlotState{};
        s.serial = current_serial_;
        s.own = (cl == own_);
        s.alloc = list_alloc;
        s.alloc_epoch = alloc_epoch;
        if (done_map_) memset(const_cast<uint64_t*>(done_map_) + size_t(slot_) * kSlotQueries, 0, kSlotQueries * 8);
        cur_ring_ = ring_;
        cur_ring_map_ = ring_map_;
        ring_off_ = uint64_t(slot_) << 16, ring_end_ = ring_off_ + (1u << 16);
    } else {
        uint32_t pool_idx = UINT32_MAX;
        for (uint32_t i = 0; i < overflow_.size(); ++i) {
            const uint32_t cand = (overflow_cursor_ + i) % uint32_t(overflow_.size());
            if (!overflow_[cand].serial) {
                pool_idx = cand;
                overflow_cursor_ = (cand + 1) % uint32_t(overflow_.size());
                break;
            }
        }
        if (pool_idx == UINT32_MAX && overflow_.size() < kOverflowDescSlots) {
            OverflowUpload o;
            o.desc_slot = kSlots + uint32_t(overflow_.size());
            o.ring = buffer(dev_, 1u << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            check(o.ring->Map(0, nullptr, reinterpret_cast<void**>(&o.map)), "Map");
            D3D12_QUERY_HEAP_DESC oqhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1};
            if (SUCCEEDED(dev_->CreateQueryHeap(&oqhd, IID_PPV_ARGS(&o.qh)))) {
                o.qrb = buffer(dev_, 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
                void* dm = nullptr;
                if (SUCCEEDED(o.qrb->Map(0, nullptr, &dm)) && dm) {
                    *static_cast<uint64_t*>(dm) = 0;
                    o.done = static_cast<volatile uint64_t*>(dm);
                }
            }
            pool_idx = uint32_t(overflow_.size());
            overflow_.push_back(std::move(o));
            overflow_cursor_ = (pool_idx + 1) % uint32_t(overflow_.size());
        }
        if (pool_idx == UINT32_MAX) {
            current_serial_ = 0;
            cl_ = nullptr;
            return 0;
        }
        using_overflow_ = true;
        active_overflow_idx_ = pool_idx;
        OverflowUpload& o = overflow_[pool_idx];
        o.serial = current_serial_;
        o.has_query = false;
        o.alloc = list_alloc;
        o.alloc_epoch = alloc_epoch;
        o.warned = false;
        if (o.done) *o.done = 0;
        desc_slot_ = o.desc_slot;
        cur_ring_ = o.ring;
        cur_ring_map_ = o.map;
        ring_off_ = 0, ring_end_ = (1u << 16) - 256;
    }
    if (heap_) {
        const uint64_t base_desc = uint64_t(desc_slot_) * kSlotStride * 32;
        desc_lo_ = uint32_t(heap_gpu_ + base_desc);
        table_lo_ = desc_lo_ + kSlotViews * 32;
        aco_table_lo_ = table_lo_ + kTableViews * 32;
        // CPU descriptor handles can be opaque under third-party hooks.
        if (srd_ok_) {
            auto write_sep_table = [&](uint8_t* dst) {
                for (unsigned i = 0; i < 8; ++i) memcpy(dst + i * 32, tex_table_[i], 32);
                memcpy(dst + 256, tex_smp_, 16);
            };
            write_sep_table(reinterpret_cast<uint8_t*>(heap_cpu_ + base_desc + kSlotViews * 32));
            auto* aco_table = reinterpret_cast<uint8_t*>(heap_cpu_ + base_desc + (kSlotViews + kTableViews) * 32);
            memset(aco_table, 0, kAcoTableViews * 32);
            write_sep_table(aco_table);
        }
    } else {
        desc_lo_ = table_lo_ = aco_table_lo_ = 0;
    }
    bound_ = nullptr;
    dirty_ = false;
    cl_->SetComputeRootSignature(rs_);
    return current_serial_;
} catch (...) {
    // the caller's list must not stay bound when the bind fails
    current_serial_ = 0;
    cl_ = nullptr;
    throw;
}

void D3dDevice::unbind() {
    if (cl_ && !using_overflow_) {
        slots_[slot_].query_count = nquery_;
        if (nquery_)
            cl_->ResolveQueryData(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries, nquery_, qrb_, uint64_t(slot_) * kSlotQueries * 8);
    } else if (cl_ && using_overflow_ && active_overflow_idx_ < overflow_.size()) {
        auto& o = overflow_[active_overflow_idx_];
        if (o.serial == current_serial_ && nquery_ > 0 && o.qh && o.qrb) {
            o.has_query = true;
            cl_->EndQuery(o.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            cl_->ResolveQueryData(o.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, o.qrb, 0);
        }
    }
    current_serial_ = 0;
    using_overflow_ = false;
    active_overflow_idx_ = UINT32_MAX;
    cur_ring_ = nullptr;
    cur_ring_map_ = nullptr;
    cl_ = nullptr;
    bound_ = nullptr;
}

bool D3dDevice::read_stamps(uint32_t slot, std::vector<uint64_t>& ts) {
    const size_t n = ts.size();
    if (!n || n > kSlotQueries || !done_map_) return false;
    slot %= kSlots;
    if (!slot_retired(slots_[slot], slot)) return false;
    const auto* m = reinterpret_cast<const uint64_t*>(const_cast<const uint64_t*>(done_map_)) + size_t(slot) * kSlotQueries;
    memcpy(ts.data(), m, n * 8);
    return ts.front() && ts.back() && ts.back() >= ts.front();
}

Buffer D3dDevice::create(VkDeviceSize size) {
    Buffer b;
    ID3D12Resource* r = buffer(dev_, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true, false);
    b.res = r;
    b.addr = r->GetGPUVirtualAddress();
    b.size = size;
    bytes_ += size;
    if (bytes_ > peak_bytes_) peak_bytes_ = bytes_;
    if (dispatch_probe_) probe_buffers_[b.addr] = b;
    return b;
}

Buffer D3dDevice::create_unzeroed(VkDeviceSize size) {
    Buffer b;
    // Keep CREATE_NOT_ZEROED disabled so freshly allocated buffers are OS-zeroed without cross-queue races.
    ID3D12Resource* r = buffer(dev_, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true, false);
    b.res = r;
    b.addr = r->GetGPUVirtualAddress();
    b.size = size;
    bytes_ += size;
    if (bytes_ > peak_bytes_) peak_bytes_ = bytes_;
    if (dispatch_probe_) probe_buffers_[b.addr] = b;
    return b;
}

void D3dDevice::destroy(Buffer& b) {
    probe_buffers_.erase(b.addr);
    if (b.res && bytes_ >= b.size) bytes_ -= b.size;
    bury(static_cast<ID3D12Resource*>(b.res));
    b = Buffer{};
}

Buffer D3dDevice::create_readback(VkDeviceSize size, void** map) {
    Buffer b;
    ID3D12Resource* rb = buffer(dev_, size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    if (map) {
        try {
            check(rb->Map(0, nullptr, map), "Map readback");
        } catch (...) {
            rb->Release();
            throw;
        }
    }
    b.res = rb;
    b.addr = rb->GetGPUVirtualAddress();
    b.size = size;
    return b;
}

void D3dDevice::destroy_readback(Buffer& b) {
    if (b.res) {
        auto* rb = static_cast<ID3D12Resource*>(b.res);
        D3D12_RANGE empty{0, 0};
        rb->Unmap(0, &empty);
        bury(rb);
    }
    b = Buffer{};
}

void D3dDevice::copy_recorded(const Buffer& src, VkDeviceSize src_off, const Buffer& dst, VkDeviceSize dst_off, VkDeviceSize size) {
    if (!size) return;
    if (!cl_) throw std::runtime_error("D3dDevice::copy_recorded: recording outside bind()");
    auto* s = static_cast<ID3D12Resource*>(src.res);
    auto* d = static_cast<ID3D12Resource*>(dst.res);
    if (!s || !d) throw std::runtime_error("D3dDevice::copy_recorded: null resource");
    if (dirty_) barrier();
    D3D12_RESOURCE_BARRIER t = transition(s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl_->ResourceBarrier(1, &t);
    cl_->CopyBufferRegion(d, dst_off, s, src_off, size);
    t = transition(s, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    cl_->ResourceBarrier(1, &t);
}

bool D3dDevice::recording_tracked(uint64_t serial) {
    if (!serial) return false;
    if (serial == current_serial_) {
        if (using_overflow_ && active_overflow_idx_ < overflow_.size()) {
            const auto& o = overflow_[active_overflow_idx_];
            return o.alloc != nullptr && o.alloc_epoch != 0;
        }
        const auto& s = slots_[slot_];
        return s.own || (s.alloc != nullptr && s.alloc_epoch != 0);
    }
    for (uint32_t i = 0; i < kSlots; ++i)
        if (slots_[i].serial == serial) return slots_[i].own || (slots_[i].alloc != nullptr && slots_[i].alloc_epoch != 0);
    for (const auto& o : overflow_)
        if (o.serial == serial) return o.alloc != nullptr && o.alloc_epoch != 0;
    return true;   // already reaped after retirement proof
}

bool D3dDevice::recording_retired(uint64_t serial) {
    if (!serial) return true;
    return serial_retired(serial);
}

bool D3dDevice::device_lost() const {
    return dev_ && FAILED(dev_->GetDeviceRemovedReason());
}

// Buffers stay in COMMON between the API's own uses of them (copies, indirect arguments): the kernels reach them by
// address, which the API state does not cover. Every copy moves the buffer out of COMMON and back, after a UAV
// barrier when a kernel may still touch it.
void D3dDevice::staged(const Buffer& b, uint64_t off, uint64_t size, const void* data, uint32_t value, bool is_fill) {
    if (!cl_ || !cur_ring_ || !cur_ring_map_) throw std::runtime_error("D3dDevice: recording outside bind()");
    const uint64_t at = (ring_off_ + 255) & ~uint64_t(255);
    if (at + size > ring_end_) throw std::runtime_error("D3dDevice: upload ring slot full");
    if (is_fill) {
        std::fill_n(reinterpret_cast<uint32_t*>(cur_ring_map_ + at), size_t(size / 4), value);
        memcpy(cur_ring_map_ + at + (size & ~uint64_t(3)), &value, size_t(size & 3));
    } else
        memcpy(cur_ring_map_ + at, data, size_t(size));
    ring_off_ = at + size;
    auto* r = static_cast<ID3D12Resource*>(b.res);
    if (dirty_) barrier();
    D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->ResourceBarrier(1, &t);
    cl_->CopyBufferRegion(r, off, cur_ring_, at, size);
    t = transition(r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    cl_->ResourceBarrier(1, &t);
    t = transition(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    cl_->ResourceBarrier(1, &t);
}

void D3dDevice::fill(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) {
    if (!size) return;
    const uint64_t at = (ring_off_ + 255) & ~uint64_t(255);
    if ((!batch_ && size <= 256 && at + size <= ring_end_) || !clear_range_.pso) {
        staged(b, off, size, nullptr, value, true);
        return;
    }
    if (dirty_) barrier();
    constexpr uint64_t kMaxChunk = 65534ull * 256 * 4;
    for (uint64_t done = 0; done < size;) {
        const uint64_t chunk = std::min<uint64_t>(size - done, kMaxChunk);
        struct { uint64_t ptr; uint32_t count; uint32_t value; } pc{b.addr + off + done, uint32_t(chunk), value};
        const uint32_t groups = uint32_t(((chunk + 3) / 4 + 1 + 255) / 256);
        dispatch(clear_range_, &pc, sizeof pc, groups);
        done += chunk;
    }
    barrier();
}

void D3dDevice::update(const Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) { staged(b, off, size, data, 0, false); }

void D3dDevice::upload(const Buffer& b, const void* src, VkDeviceSize size, VkDeviceSize off) {
    ID3D12Resource* up = buffer(dev_, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    void* p = nullptr;
    up->Map(0, nullptr, &p);
    memcpy(p, src, size_t(size));
    up->Unmap(0, nullptr);
    begin_own();
    auto* r = static_cast<ID3D12Resource*>(b.res);
    D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    own_->ResourceBarrier(1, &t);
    own_->CopyBufferRegion(r, off, up, 0, size);
    std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
    own_->ResourceBarrier(1, &t);
    try {
        submit_own();
    } catch (...) {
        if (!stuck_) up->Release();
        throw;
    }
    up->Release();
}

void D3dDevice::download(const Buffer& b, void* dst, VkDeviceSize size, VkDeviceSize off) {
    ID3D12Resource* rb = buffer(dev_, size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    begin_own();
    auto* r = static_cast<ID3D12Resource*>(b.res);
    D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    own_->ResourceBarrier(1, &t);
    own_->CopyBufferRegion(rb, 0, r, off, size);
    std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
    own_->ResourceBarrier(1, &t);
    try {
        submit_own();
    } catch (...) {
        if (!stuck_) rb->Release();
        throw;
    }
    void* p = nullptr;
    rb->Map(0, nullptr, &p);
    memcpy(dst, p, size_t(size));
    rb->Unmap(0, nullptr);
    rb->Release();
}

void D3dDevice::begin_batch() {
    if (batch_ || cl_ || !clear_range_.pso) return;
    begin_own();
    batch_ = true;
    batch_dirty_ = false;
}

void D3dDevice::end_batch() {
    if (!batch_) return;
    batch_ = false;
    if (!batch_dirty_) {
        unbind();
        slots_[kOwnSlot].serial = 0;   // nothing submitted: the own slot has no fence value to retire on
        own_->Close();
        own_m_.unlock();
        return;
    }
    batch_dirty_ = false;
    submit_own();
}

void D3dDevice::fill(const Buffer& b, uint32_t value) {
    if (!b.size) return;
    if (cl_) {
        if (batch_) batch_dirty_ = true;
        fill(b, 0, b.size, value);
        return;
    }
    if (clear_range_.pso) {
        begin_own();
        try {
            fill(b, 0, b.size, value);
        } catch (...) {
            unbind();
            slots_[kOwnSlot].serial = 0;
            own_->Close();
            own_m_.unlock();
            throw;
        }
        submit_own();
        return;
    }
    std::vector<uint32_t> v(size_t((b.size + 3) / 4), value);
    upload(b, v.data(), b.size);
}

void D3dDevice::copy_textures_to_buffer(const TexCopy* c, uint32_t n, const Buffer& dst) {
    auto* d = static_cast<ID3D12Resource*>(dst.res);
    if (dirty_) barrier();
    std::vector<D3D12_RESOURCE_BARRIER> bar{transition(d, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)};
    for (uint32_t i = 0; i < n; ++i) {
        if (c[i].state == D3D12_RESOURCE_STATE_COPY_SOURCE) continue;
        bool seen = false;   // a texture given twice is moved once
        for (auto& x : bar) seen |= x.Transition.pResource == c[i].tex;
        if (!seen) bar.push_back(transition(c[i].tex, D3D12_RESOURCE_STATES(c[i].state), D3D12_RESOURCE_STATE_COPY_SOURCE));
    }
    cl_->ResourceBarrier(UINT(bar.size()), bar.data());
    for (uint32_t i = 0; i < n; ++i) {
        D3D12_RESOURCE_DESC rd = c[i].tex->GetDesc();
        rd.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        dev_->GetCopyableFootprints(&rd, 0, 1, c[i].off, &fp, nullptr, nullptr, nullptr);
        fp.Footprint.RowPitch = c[i].pitch;
        D3D12_TEXTURE_COPY_LOCATION to{d, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        to.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION from{c[i].tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        from.SubresourceIndex = 0;
        cl_->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    }
    for (auto& x : bar) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
    cl_->ResourceBarrier(UINT(bar.size()), bar.data());
}

void D3dDevice::copy_texture_to_buffer(ID3D12Resource* tex, uint32_t state, const Buffer& dst, uint64_t off, uint32_t pitch, uint32_t x,
                                       uint32_t y, uint32_t, uint32_t) {
    TexCopy c{tex, state, off, pitch, x, y};
    copy_textures_to_buffer(&c, 1, dst);
}

void D3dDevice::copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t x, uint32_t y,
                                       uint32_t w, uint32_t h) {
    auto* s = static_cast<ID3D12Resource*>(src.res);
    if (dirty_) barrier();
    D3D12_RESOURCE_BARRIER bar[2] = {transition(s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                     transition(tex, D3D12_RESOURCE_STATES(state), D3D12_RESOURCE_STATE_COPY_DEST)};
    const UINT nb = state == D3D12_RESOURCE_STATE_COPY_DEST ? 1 : 2;
    cl_->ResourceBarrier(nb, bar);
    D3D12_RESOURCE_DESC rd = tex->GetDesc();
    D3D12_TEXTURE_COPY_LOCATION from{s, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    from.PlacedFootprint.Footprint = {rd.Format, w, h, 1, pitch};
    D3D12_TEXTURE_COPY_LOCATION to{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    to.SubresourceIndex = 0;
    D3D12_BOX box{0, 0, 0, w, h, 1};
    cl_->CopyTextureRegion(&to, x, y, 0, &from, &box);
    for (auto& t : bar) std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
    cl_->ResourceBarrier(nb, bar);
}

std::vector<uint8_t> D3dDevice::elf_of(const std::string& spv_path, uint32_t subgroup) {
    const std::filesystem::path fs_spv = u8_to_path(spv_path);
    std::ifstream f(fs_spv, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + spv_path);
    std::vector<char> spv((std::istreambuf_iterator<char>(f)), {});
    uint64_t key = fnv(spv.data(), spv.size(), fnv(&subgroup, 4));
    std::filesystem::path file;
    const std::string stem = path_to_u8(fs_spv.stem());
    if (!cache_.empty()) {
        file = std::filesystem::path(cache_) / u8_to_path(stem + "-" + hex(key) + ".elf");
        std::ifstream c(file, std::ios::binary);
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(c)), {});
        uint64_t h = 0;
        if (d.size() > 16 && !memcmp(d.data(), kCacheMagic, 8) && (memcpy(&h, d.data() + 8, 8), h == fnv(d.data() + 16, d.size() - 16))) {
            ++hits_;
            return std::vector<uint8_t>(d.begin() + 16, d.end());
        }
    }
    std::vector<uint8_t> elf = compiler_->pipeline_elf(spv_path, subgroup);
    if (elf.empty()) throw std::runtime_error("the Vulkan driver gave no pipeline ELF for " + spv_path);
    ++misses_;
    if (!file.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(file.parent_path(), ec);
        std::filesystem::path tmp = file;
        tmp += L".tmp";
        std::ofstream o(tmp, std::ios::binary);
        uint64_t h = fnv(elf.data(), elf.size());
        o.write(kCacheMagic, 8);
        o.write(reinterpret_cast<const char*>(&h), 8);
        o.write(reinterpret_cast<const char*>(elf.data()), std::streamsize(elf.size()));
        o.close();
        if (o) std::filesystem::rename(tmp, file, ec);
        else std::filesystem::remove(tmp, ec);
    }
    return elf;
}

void D3dDevice::set_compiler(bool aco, bool strict) {
    const bool enabled = aco || strict;
    if (enabled != aco_enabled_ && clear_range_.pso) {
        if (bound_ == &clear_range_) bound_ = nullptr;
        bury(static_cast<ID3D12PipelineState*>(clear_range_.pso));
        clear_range_ = Kernel{};
    }
    aco_enabled_ = enabled;
    aco_strict_ = enabled;
}

Kernel D3dDevice::load(const std::string& spv_path, uint32_t subgroup) {
    const std::string stem = path_to_u8(u8_to_path(spv_path).stem());
    Kernel k;
    k.name = spv_path;
    k.views = stem.rfind("d3d_", 0) == 0;
    auto spv = pal::load(spv_path);
    if (stem.rfind("enc0_attr", 0) == 0 || stem.rfind("d3d_enc0_attr", 0) == 0) {
        k.no_ds2 = spirv_enc0_attr_no_ds2(spv.data(), spv.size());
        k.local_size_x = spirv_local_size_x(spv.data(), spv.size());
    }
    const auto key = hex(pal::hash(spv.data(), spv.size()));
    auto log_compiler = [&](const std::string& message) {
        const auto line = "[openrr compiler] " + stem + " spv=" + key + " " + message + "\n";
        OutputDebugStringA(line.c_str());
        std::fputs(line.c_str(), stderr);
        if (compiler_log_) compiler_log_(line.substr(0, line.size() - 1));
    };
    // measurements: ONR_LLPC_KERNELS=a,b,... loads the kernels whose name holds one of those parts through LLPC
    bool llpc_here = false;
    if (const char* e = getenv("ONR_LLPC_KERNELS"))
        for (std::string l = e, part; !l.empty(); l = l.find(',') == std::string::npos ? "" : l.substr(l.find(',') + 1))
            if (part = l.substr(0, l.find(',')), !part.empty() && (part == "*" || stem.find(part) != std::string::npos)) llpc_here = true;
    if (aco_enabled_ && !llpc_loads_ && !llpc_here) {
        try {
            const char* env_target = nullptr;
#ifdef OPENRR_TEST_HOOKS
            env_target = getenv("ONR_ACO_TARGET");
#endif
            const char* target = (env_target && *env_target)
                                     ? env_target
                                     : (compiler_ ? onr::arch::aco_target_for_mach(compiler_->info().elf_mach) : nullptr);
            pal::require(target != nullptr, "no offline ACO target for GPU");
            const uint32_t expected_mach = !std::strcmp(target, "gfx1200") ? 0x48u : !std::strcmp(target, "gfx1201") ? 0x4eu : 0u;
            pal::require(expected_mach != 0, "unsupported offline ACO target");
            auto root = u8_to_path(spv_path).parent_path().parent_path() / "aco" / target / "openrr-d3d12-v1";
#ifdef OPENRR_TEST_HOOKS
            if (const char* dir = getenv("ONR_ACO_DIR")) root = u8_to_path(dir);
#endif
            const auto index = pal::unpack(pal::load(path_to_u8(root / "manifest.msgpack")));
            auto number = [&](const char* field, uint64_t expected) {
                pal::require(index.at(field).number() == expected, "ACO manifest configuration mismatch");
            };
            number("schema", 1);
            const uint64_t pkg_ws = index.at("wave_size").number();
            pal::require(pkg_ws == 32 || pkg_ws == 64, "ACO manifest wave_size mismatch");
            number("layout_push_bytes", 256);
            const auto patch_version = index.at("patch_version").number();
            pal::require(patch_version == 3 || patch_version == 4 || patch_version == 5, "unsupported ACO capture patch version");
            // Production: the single 26.3.0-drirc toolchain. The manifest is
            // pinned to the mesa-26.3.0 release tag commit; all user SGPRs
            // must be claimed (AC_UD_CS_STATE is suppressed at capture time
            // via radv_enable_custom_border_on_compute_queue=true).
            pal::require(index.at("target").s == target && index.at("layout_version").s == "openrr-d3d12-v1" &&
                         index.at("mesa_commit").s == "0a6fa60abb737d26ac8a316a4aad7c9ddf64f9e4",
                         "ACO manifest provenance mismatch");
            const auto json = pal::load(path_to_u8(root / "manifest.json"));
            pal::require(pal::hash(json.data(), json.size()) == index.at("manifest_hash").number(), "ACO manifest checksum mismatch");
            const auto& entry = index.at("records").at(key);
            pal::require(entry.at("spv_hash").s == key && entry.at("record").s == key + ".nrp" &&
                         entry.at("layout").s == (k.views ? "views" : "sampled"), "ACO record identity mismatch");
            const auto record = pal::Record::parse(pal::load(path_to_u8(root / (key + ".nrp"))));
            uint64_t expected_ws = pkg_ws;
            for (const auto& f : entry.fields) {
                if (f.first == "wave_size") {
                    expected_ws = f.second.number();
                    break;
                }
            }
            pal::require(record.wave_size == expected_ws, "ACO record wave_size mismatch");
            pal::require(record.spv_hash == pal::hash(spv.data(), spv.size()) && hex(record.code_hash) == entry.at("code_hash").s &&
                         record.mach == expected_mach && record.push_bytes <= kMaxPushBytes, "ACO record does not match SPIR-V/target/ABI");
            // gfx120x uses hardware scratch_* addressing; RADV adds no scratch
            // SGPR on gfx11+. PAL allocates the per-thread size from metadata.
            pal::require(record.scratch_en == (record.scratch_bytes != 0) && record.scratch_bytes % 4 == 0,
                         "ACO scratch configuration mismatch");
            const auto& dims = entry.at("workgroup");
            pal::require(dims.kind == pal::Value::Array && dims.items.size() == 3, "ACO workgroup dimensions");
            std::array<uint32_t,3> wg{};
            for (unsigned i = 0; i < 3; ++i) { auto n = dims.items[i].number(); pal::require(n > 0 && n <= 1024, "ACO dimension range"); wg[i] = uint32_t(n); }
            // ACO replaces the entire entry and resources. Use the small, relocation-free
            // compute container compiled at the record's exact wave width (32 or 64).
            auto template_path = u8_to_path(spv_path).parent_path() / "clear_range.spv";
            if (!std::filesystem::exists(template_path))
                template_path = root.parent_path().parent_path().parent_path() / "shaders" / "clear_range.spv";
            auto binary = elf_of(path_to_u8(template_path), record.wave_size);
#ifdef OPENRR_TEST_HOOKS
            if (const char* dump = getenv("ONR_ACO_DUMP")) {
                std::filesystem::create_directories(u8_to_path(dump));
                std::ofstream f(u8_to_path(dump) / (key + ".template.elf"), std::ios::binary);
                f.write(reinterpret_cast<const char*>(binary.data()), std::streamsize(binary.size()));
            }
#endif
            const uint32_t tmpl_mach = pal::Elf(binary).mach;
            pal::require((env_target && *env_target) ? pal::is_gfx12(tmpl_mach) : (tmpl_mach == expected_mach),
                         "ACO template ELF mach mismatch");
            binary = pal::splice(binary, record, 256, wg, 4);
#ifdef OPENRR_TEST_HOOKS
            if (const char* dump = getenv("ONR_ACO_DUMP")) {
                std::filesystem::create_directories(u8_to_path(dump));
                std::ofstream f(u8_to_path(dump) / (key + ".spliced.elf"), std::ios::binary);
                f.write(reinterpret_cast<const char*>(binary.data()), std::streamsize(binary.size()));
            }
#endif
            AmdElfInfo info;
            info.elf = binary.data(); info.size = binary.size();
            std::copy(wg.begin(), wg.end(), info.threads);
            ID3D12PipelineState* pso = nullptr;
            const auto hr = static_cast<AmdDevice5*>(ext_)->CreateComputePipelineFromElf(&info, IID_PPV_ARGS(&pso));
            if (FAILED(hr)) { release(pso); check(hr, "ACO CreateComputePipelineFromElf"); }
            pal::require(pso != nullptr, "ACO import returned no pipeline");
            k.pso = pso; k.aco = true;
            log_compiler("compiler=ACO record=" + path_to_u8(root / (key + ".nrp")) + " code=" + hex(record.code_hash) +
                         " rsrc1=" + hex(record.rsrc1) + " scratch=" + std::to_string(record.scratch_bytes) +
                         " manifest=" + path_to_u8(root / "manifest.json") +
                         " wave=" + std::to_string(record.wave_size));
            if (stem == "clear_range" && !clear_range_.pso) { pso->AddRef(); clear_range_ = k; }
            return k;
        } catch (const std::exception& e) {
            // a lost device fails the driver's import too: not a record problem
            if (const HRESULT removed = dev_->GetDeviceRemovedReason(); FAILED(removed)) {
                char hr[16];
                snprintf(hr, sizeof hr, "0x%08x", unsigned(removed));
                throw std::runtime_error(stem + ": the D3D12 device was removed (" + hr + ") while the kernel loaded (" + e.what() + ")");
            }
            throw std::runtime_error(stem + ": required ACO: " + e.what());
        }
    } else log_compiler("compiler=LLPC");
    std::vector<uint8_t> elf = elf_of(spv_path, subgroup);
    if (const char* dump = getenv("ONR_LLPC_DUMP")) {   // measurements
        std::filesystem::create_directories(u8_to_path(dump));
        std::ofstream f(u8_to_path(dump) / (stem + "-" + key + ".llpc.elf"), std::ios::binary);
        f.write(reinterpret_cast<const char*>(elf.data()), std::streamsize(elf.size()));
    }
    std::vector<uint8_t> patched;
    try {
        patched = patch_elf(elf);
    } catch (const std::exception& x) {
        throw std::runtime_error(stem + ": " + x.what());
    }
    // the C = 160 levels run fewer windows than there are CUs: WGP mode gives each workgroup all four SIMDs of a WGP, same code
    // (not on the RX 7000 set: measured there in CU mode)
    if (stem.find("160_256") != std::string::npos && spv_path.find("-gfx11") == std::string::npos) {
        const uint8_t* key = reinterpret_cast<const uint8_t*>("\xa9.wgp_mode");
        auto it = std::search(patched.begin(), patched.end(), key, key + 10);
        if (it != patched.end() && it[10] == 0xc2) it[10] = 0xc3;
    }
    AmdElfInfo info;
    info.elf = patched.data();
    info.size = patched.size();
    elf_threads(elf, info.threads);
    // The ELF chained to the extension's CreateComputePipelineState with a D3D12 desc holding our root signature and an
    // empty DXIL kernel (shaders/nop.hlsl): the driver runs the ELF and the D3D12 runtime knows the PSO's root signature
    // (after CreateComputePipelineFromElf it knows none and the debug layer flags every Dispatch). Not documented as
    // such: d3d_setup's self-test decides (set_rs_pso); a kernel that fails this way alone takes the plain ELF call.
    auto* x = static_cast<AmdDevice5*>(ext_);
    ID3D12PipelineState* pso = nullptr;
    if (rs_pso_) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rs_;
        d.CS = {kNopCs, sizeof kNopCs};
        if (FAILED(x->CreateComputePipelineState(&info, &d, IID_PPV_ARGS(&pso))) || !pso) pso = nullptr, ++plain_;
    }
    if (!pso) check(x->CreateComputePipelineFromElf(&info, IID_PPV_ARGS(&pso)), "CreateComputePipelineFromElf");
    pso->SetName(u8_to_path(stem).c_str());
    k.pso = pso;
    if (stem == "clear_range" && !clear_range_.pso && pso) {
        pso->AddRef();
        clear_range_ = k;
    }
    return k;
}

void D3dDevice::destroy(Kernel& k) {
    bury(static_cast<ID3D12PipelineState*>(k.pso));
    k = Kernel{};
}

void D3dDevice::bind_kernel(const Kernel& k, const void* push, uint32_t push_size) {
    if (!cl_) throw std::runtime_error("D3dDevice: recording outside bind()");
    if (bound_ != &k) cl_->SetPipelineState(static_cast<ID3D12PipelineState*>(k.pso)), bound_ = &k;
    uint32_t rc[kRootDwords];
    if (k.aco) {
        if (push_size > kMaxPushBytes) throw std::runtime_error("ACO push constants past 244 bytes");
        memset(rc, 0, sizeof rc);
        if (push_size) memcpy(rc, push, push_size);
    } else root_constants(push, push_size, rc);
    rc[61] = k.views ? desc_lo_ : k.aco ? aco_table_lo_ : table_lo_;
    cl_->SetComputeRoot32BitConstants(0, kRootDwords, rc, 0);
}

void D3dDevice::dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (dispatch_probe_) { auto probe = dispatch_probe_; probe(k, push, push_size, gx, gy, gz); return; }
    bind_kernel(k, push, push_size);
    if (per_dispatch_) stamp_names.push_back(k.name.substr(k.name.find_last_of("\\/") + 1) + "@" + std::to_string(nquery_)), stamp();
    cl_->Dispatch(gx, gy, gz);
    if (per_dispatch_) stamp();
    dirty_ = true;
    if (dispatch_trace_) dispatch_trace_(k, push, push_size, gx, gy, gz, false);
}

void D3dDevice::dispatch_indirect(const Kernel& k, const void* push, uint32_t push_size, const Buffer& args, VkDeviceSize off) {
    barrier();   // the arguments were written by a kernel
    bind_kernel(k, push, push_size);
    auto* r = static_cast<ID3D12Resource*>(args.res);
    D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    cl_->ResourceBarrier(1, &t);
    if (per_dispatch_) stamp_names.push_back(k.name.substr(k.name.find_last_of("\\/") + 1) + "@" + std::to_string(nquery_)), stamp();
    cl_->ExecuteIndirect(dispatch_sig_, 1, r, off, nullptr, 0);
    if (per_dispatch_) stamp();
    std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
    cl_->ResourceBarrier(1, &t);
    dirty_ = true;
    if (dispatch_trace_) dispatch_trace_(k, push, push_size, 0, 0, 0, true);
}

void D3dDevice::srv(ID3D12Resource* r, uint32_t index, uint32_t fmt) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT(fmt);
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(r, &d, {size_t(heap_cpu_ + (uint64_t(desc_slot_) * kSlotStride + index) * 32)});
}

void D3dDevice::uav(ID3D12Resource* r, uint32_t index, uint32_t fmt) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = DXGI_FORMAT(fmt);
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev_->CreateUnorderedAccessView(r, nullptr, &d, {size_t(heap_cpu_ + (uint64_t(desc_slot_) * kSlotStride + index) * 32)});
}

// The descriptor of a linear w x h image at address a: from the Vulkan device of its own, over a buffer of its own.
// The address is read back from where init_sampler found it.
static bool linear_descriptor(Device& d, uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp, uint8_t out[48], uint64_t& at) {
    Buffer b = d.create(VkDeviceSize(w) * h * bpp + 65536);
    Image im;
    VkSampler s = VK_NULL_HANDLE;
    struct Cleanup {
        Device& d;
        Buffer& b;
        Image& im;
        VkSampler& s;
        ~Cleanup() {
            d.destroy(s);
            d.destroy(im);
            d.destroy(b);
        }
    } cleanup{d, b, im, s};
    im = d.alias_image(b, w, h, fmt, bpp);
    s = d.sampler(true, true);
    at = b.addr;
    return im.img && d.combined_descriptor(im, s, out);
}

static void put_address(uint8_t* srd, uint64_t a) {
    const uint32_t lo = uint32_t(a >> 8);
    memcpy(srd, &lo, 4);
    srd[4] = uint8_t(a >> 40);
}

bool D3dDevice::init_sampler(std::string& why) {
    srd_ok_ = false;
    if (!heap_) return why = "no descriptor table", false;
    // the heap is written by the CPU at its CPU handle: it must be plain mapped memory
    MEMORY_BASIC_INFORMATION mi{};
    if (!VirtualQuery(reinterpret_cast<void*>(heap_cpu_), &mi, sizeof mi) || mi.State != MEM_COMMIT ||
        !(mi.Protect & (PAGE_READWRITE | PAGE_WRITECOMBINE | PAGE_NOCACHE)))
        return why = "the descriptor heap is not CPU-writable memory", false;
    Device* desc_dev = (compiler_ && compiler_->has_descriptors()) ? compiler_ : nullptr;
    if (!desc_dev) {
        srd_ = std::make_unique<Device>();
        LUID luid = dev_->GetAdapterLuid();
        DeviceOptions o;
        o.luid = reinterpret_cast<const uint8_t*>(&luid);
        o.descriptors = true;
        std::string err;
        if (!srd_->init(err, o) || !srd_->has_descriptors())
            return srd_.reset(), why = "Vulkan descriptor device: " + (err.empty() ? "lacks VK_EXT_descriptor_buffer" : err), false;
        desc_dev = srd_.get();
    }
    // two images at two addresses: only the base address may differ, at the bits it is expected at
    uint8_t d[2][48];
    uint64_t a[2];
    for (int i = 0; i < 2; ++i)
        if (!linear_descriptor(*desc_dev, 64, 8, VK_FORMAT_R16G16B16A16_SFLOAT, 8, d[i], a[i]))
            return srd_.reset(), why = "no linear image descriptor from Vulkan", false;
    for (int i = 0; i < 2; ++i) {
        uint8_t t[48];
        memcpy(t, d[i], 48);
        put_address(t, a[i]);
        if (memcmp(t, d[i], 48)) return srd_.reset(), why = "the image descriptor keeps its address elsewhere", false;
        put_address(t, a[i ^ 1]);
        if (memcmp(t, d[i ^ 1], 48)) return srd_.reset(), why = "two image descriptors differ past their address", false;
    }
    srd_ok_ = true;
    return true;
}

Image D3dDevice::alias_image(const Buffer& b, uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp) {
    if (!srd_ok_) return {};
    std::array<uint8_t, 48> t;
    uint64_t a = 0;
    Device* desc_dev = (compiler_ && compiler_->has_descriptors()) ? compiler_ : srd_.get();
    if (!desc_dev || !linear_descriptor(*desc_dev, w, h, fmt, bpp, t.data(), a)) return {};
    put_address(t.data(), b.addr);
    Image im;
    im.img = reinterpret_cast<VkImage>(uintptr_t(next_image_));
    im.w = w, im.h = h;
    images_[next_image_++] = t;
    return im;
}

void D3dDevice::destroy(Image& i) {
    images_.erase(uint64_t(reinterpret_cast<uintptr_t>(i.img)));
    i = Image{};
}

// the only sampler the table holds is the one linear_descriptor makes (linear, unnormalized, clamp)
VkSampler D3dDevice::sampler(bool linear, bool unnormalized) {
    return linear && unnormalized ? reinterpret_cast<VkSampler>(uintptr_t(1)) : VK_NULL_HANDLE;
}

void D3dDevice::set_texture(uint32_t slot, const Image& i, VkSampler s) {
    auto it = images_.find(uint64_t(reinterpret_cast<uintptr_t>(i.img)));
    if (it == images_.end() || slot >= 8 || s != reinterpret_cast<VkSampler>(uintptr_t(1)))
        throw std::runtime_error("D3dDevice::set_texture: no such image or sampler");
    memcpy(tex_table_[slot], it->second.data(), 48);
    memcpy(tex_smp_, it->second.data() + 32, 16);
    if (cl_ && heap_) {
        auto* llpc = reinterpret_cast<uint8_t*>(heap_cpu_ + (uint64_t(desc_slot_) * kSlotStride + kSlotViews) * 32);
        memcpy(llpc + slot * 32, it->second.data(), 32);
        memcpy(llpc + 256, tex_smp_, 16);
        auto* aco = reinterpret_cast<uint8_t*>(heap_cpu_ + (uint64_t(desc_slot_) * kSlotStride + kSlotViews + kTableViews) * 32);
        memcpy(aco + slot * 32, it->second.data(), 32);
        memcpy(aco + 256, tex_smp_, 16);
    }
}

void D3dDevice::barrier() {
    D3D12_RESOURCE_BARRIER u{};
    u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cl_->ResourceBarrier(1, &u);
    dirty_ = false;
}

void D3dDevice::stamp() {
    if (!cl_) return;
    if (!using_overflow_ && nquery_ < kSlotQueries)
        cl_->EndQuery(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries + nquery_++);
    else if (using_overflow_)
        ++nquery_;
}

bool D3dDevice::vram(uint64_t& used, uint64_t& budget) const {
    if (!adapter3_) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(static_cast<IDXGIAdapter3*>(adapter3_)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
        return false;
    used = info.CurrentUsage;
    budget = info.Budget;
    return true;
}

}  // namespace onr
