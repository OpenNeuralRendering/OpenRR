// SPDX-License-Identifier: MIT AND GPL-3.0-or-later
// TheAutomatic's code (OpenRR-ASI) and the shell from DLSSNR-AMD are MIT (THIRD_PARTY.md); judge_executable follows
// OptiScaler's Util.cpp engine check and game list (GPL-3.0), so the file as a whole is GPL-3.0-or-later.
// openrr-amd.asi: Native OptiScaler plugin & Ray Reconstruction (DLSSD) provider for AMD GPUs.
// Shell adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#include "rr_path_win.hpp"
#include "rr_ngx_abi.hpp"
#include "rr_opti_plugin.hpp"
#include "rr_pe_config.hpp"
#include "rr_pe_control.hpp"
#include "rr_pe_crash.hpp"
#include "rr_pe_d3d12_hook_policy.hpp"
#include "rr_pe_d3d12_direct_hooks.hpp"
#include "rr_pe_d3d12split.hpp"
#include "rr_d3d12_record.hpp"
#include "rr_data_paths.hpp"
#include "rr_pe_log.hpp"
#include "rr_mochi_hook.hpp"
#include "rr_pe_nvapi_compat.hpp"
#include "rr_pe_vkdevice.hpp"
#include "rr_pe_vkd3d_interop.hpp"
#include "rr_pe_vkreset.hpp"
#include "rr_pe_watchdog.hpp"
#include "camera_and_sl.hpp"
#include "opennr_rr_api.h"
#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/vk.hpp"
#include "opennr_rr/engine.hpp"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <vulkan/vulkan.h>
#include "MinHook.h"

#include <algorithm>
#include <bit>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef OPENRR_BUILD_STAMP
#define OPENRR_BUILD_STAMP "dev"
#endif

namespace {

using openrr::pe::log;

HMODULE g_self = nullptr;

template <class T>
struct ComPtrHold {
    T* p = nullptr;
    ComPtrHold() = default;
    explicit ComPtrHold(T* ptr) : p(ptr) {}
    ~ComPtrHold() { if (p) p->Release(); }
    ComPtrHold(const ComPtrHold&) = delete;
    ComPtrHold& operator=(const ComPtrHold&) = delete;
};

std::wstring wide_from_utf8(const std::string& s) {
    return openrr::u8::wide(s);
}

std::string utf8_from_wide(const std::wstring& w) {
    return openrr::u8::narrow(w);
}

// ---- Deferred post-DllMain initialization ----
std::once_flag g_deferred_init_once;
void ensure_deferred_init() {
    std::call_once(g_deferred_init_once, [] {
        openrr::pe::restore_ini(openrr::pe::module_folder());
        openrr::pe::control::asi_facts(OPENRR_BUILD_STAMP);
        openrr::pe::watchdog::start();
    });
}

// ---- Coexistence detection (dlssnr-amd*.asi) ----
std::atomic<int> g_coexist_mochi{-1};
using PeerInRecordFn = int (*)();
using PeerOrigListMethodFn = void* (*)(void**, unsigned);
using PeerOrigDevCreateCLFn = void* (*)(void**);
std::atomic<PeerInRecordFn> g_dlssnr_in_record{nullptr};
std::atomic<PeerOrigListMethodFn> g_dlssnr_orig_list_method{nullptr};
std::atomic<PeerOrigDevCreateCLFn> g_dlssnr_orig_dev_create_cl{nullptr};
std::atomic<HMODULE> g_dlssnr_module{nullptr};

void bind_dlssnr_peer_exports(HMODULE mod) {
    if (!mod) return;
    g_dlssnr_module.store(mod, std::memory_order_release);
    g_coexist_mochi.store(1, std::memory_order_release);
    if (auto fn = reinterpret_cast<PeerInRecordFn>(GetProcAddress(mod, "NR_IsInDirectRecord"))) {
        g_dlssnr_in_record.store(fn, std::memory_order_release);
    }
    if (auto fn = reinterpret_cast<PeerOrigListMethodFn>(GetProcAddress(mod, "NR_OrigD3D12ListMethod"))) {
        g_dlssnr_orig_list_method.store(fn, std::memory_order_release);
    }
    if (auto fn = reinterpret_cast<PeerOrigDevCreateCLFn>(GetProcAddress(mod, "NR_OrigD3D12DeviceCreateCL"))) {
        g_dlssnr_orig_dev_create_cl.store(fn, std::memory_order_release);
    }
}

void unbind_dlssnr_peer_exports(HMODULE mod) {
    if (!mod || g_dlssnr_module.load(std::memory_order_acquire) == mod) {
        g_dlssnr_in_record.store(nullptr, std::memory_order_release);
        g_dlssnr_orig_list_method.store(nullptr, std::memory_order_release);
        g_dlssnr_orig_dev_create_cl.store(nullptr, std::memory_order_release);
        g_dlssnr_module.store(nullptr, std::memory_order_release);
        g_coexist_mochi.store(0, std::memory_order_release);
    }
}

bool probe_coexist_mochi() {
    HMODULE mod = g_dlssnr_module.load(std::memory_order_acquire);
    if (!mod) mod = GetModuleHandleW(L"dlssnr-amd.asi");
    if (!mod) mod = GetModuleHandleW(L"dlssnr-amd-loadlate.asi");
    if (mod) {
        bind_dlssnr_peer_exports(mod);
        return true;
    }
    g_coexist_mochi.store(0, std::memory_order_release);
    return false;
}

bool coexist_mochi_detected() {
    const int c = g_coexist_mochi.load(std::memory_order_acquire);
    if (c >= 0) return c == 1;
    return probe_coexist_mochi();
}

bool split_allowed_by_config() {
    const openrr::pe::Config cfg = openrr::pe::current_config();
    if (cfg.coexist_split == "off") return false;
    if (cfg.backend == "vulkan") return true;
    if (coexist_mochi_detected()) return false;
    return true;
}

void log_hook_mem_window(const char* what, void* target, MH_STATUS mh) {
    if (mh != MH_ERROR_MEMORY_ALLOC || !target) return;
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const ULONG_PTR origin = reinterpret_cast<ULONG_PTR>(target);
    constexpr ULONG_PTR kRange = 0x70000000ull; // matches MinHook MAX_MEMORY_RANGE (+/-1.75 GiB)
    ULONG_PTR lo = reinterpret_cast<ULONG_PTR>(si.lpMinimumApplicationAddress);
    if (origin > lo + kRange) lo = origin - kRange;
    ULONG_PTR hi = reinterpret_cast<ULONG_PTR>(si.lpMaximumApplicationAddress);
    if (hi > origin && hi - origin > kRange) hi = origin + kRange;
    ULONG_PTR at = lo, free_bytes = 0, largest = 0;
    while (at < hi) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(reinterpret_cast<LPCVOID>(at), &mbi, sizeof mbi) != sizeof mbi) break;
        const ULONG_PTR base = reinterpret_cast<ULONG_PTR>(mbi.BaseAddress);
        const ULONG_PTR span = static_cast<ULONG_PTR>(mbi.RegionSize);
        if (mbi.State == MEM_FREE && span) {
            const ULONG_PTR end = (base + span < hi) ? base + span : hi;
            const ULONG_PTR len = (end > at) ? end - at : 0;
            free_bytes += len;
            if (len > largest) largest = len;
        }
        const ULONG_PTR next = base + span;
        if (next <= at) break;
        at = next;
    }
    log("[openrr] %s hook memory window: target=%p free within +/-1.75GB=%llu KiB (largest %llu KiB)",
        what, target, static_cast<unsigned long long>(free_bytes >> 10),
        static_cast<unsigned long long>(largest >> 10));
}

// ---- D3D12 MinHook compute-state tracker for Direct mode & Allocator Reset ----
bool in_hookable_d3d12_module(const void* fn, std::string* out_mod = nullptr) {
    return openrr::pe::is_hookable_d3d12_target(fn, g_self, out_mod);
}

struct DirectRootArgs {
    ID3D12RootSignature* rs = nullptr;
    bool rs_set = false;
    uint64_t mask = 0;
    uint8_t kind[64]{};   // 1 table, 2 CBV, 3 SRV, 4 UAV
    uint64_t value[64]{};
    uint64_t const_param_mask = 0;
    uint64_t const_dword_mask[64]{};
    std::unique_ptr<std::array<uint32_t, 64>> const_vals[64]{};

    void clear_bindings() {
        mask = 0;
        const_param_mask = 0;
    }

    void set_rs(ID3D12RootSignature* r) {
        if (!rs_set || r != rs) clear_bindings();
        rs = r;
        rs_set = true;
    }

    void set(UINT index, uint8_t k, uint64_t v) {
        if (index >= 64) return;
        mask |= (1ull << index);
        kind[index] = k;
        value[index] = v;
    }

    void constant(UINT index, UINT offset, uint32_t v) {
        if (index >= 64 || offset >= 64) return;
        if (!const_vals[index]) const_vals[index] = std::make_unique<std::array<uint32_t, 64>>();
        if (!(const_param_mask & (1ull << index))) {
            const_dword_mask[index] = 0;
            const_param_mask |= (1ull << index);
        }
        (*const_vals[index])[offset] = v;
        const_dword_mask[index] |= (1ull << offset);
    }

    void clear_constant_range(UINT index, UINT offset, UINT count) {
        if (index >= 64 || offset >= 64 || count == 0) return;
        for (UINT i = 0; i < count && (offset + i) < 64; ++i) {
            constant(index, offset + i, 0u);
        }
    }

    void clear_root_view(UINT index, uint8_t k) {
        if (index >= 64) return;
        if ((mask & (1ull << index)) && (k == 0 || kind[index] == k)) {
            mask &= ~(1ull << index);
        }
    }
};

struct DirectCmdSigInfo {
    uint8_t pipeline_kind = 0; // 1 = graphics, 2 = compute
    uint64_t view_clear_mask = 0;
    uint8_t view_clear_kind[64]{};
    uint64_t const_clear_param_mask = 0;
    uint64_t const_clear_dword_mask[64]{};
};

void apply_cmd_sig_to_root(DirectRootArgs& r, const DirectCmdSigInfo* sig) {
    if (!sig) return;
    for (UINT i = 0; i < 64; ++i) {
        if (sig->view_clear_mask & (1ull << i)) {
            r.clear_root_view(i, sig->view_clear_kind[i]);
        }
        if (sig->const_clear_param_mask & (1ull << i)) {
            const uint64_t dm = sig->const_clear_dword_mask[i];
            for (UINT off = 0; off < 64; ++off) {
                if (dm & (1ull << off)) r.constant(i, off, 0u);
            }
        }
    }
}

struct ObservedTextureBarrier {
    ID3D12Resource* resource;
    bool enhanced;
    UINT before, after;
    UINT access_before, access_after;
    UINT flags;
    D3D12_BARRIER_SUBRESOURCE_RANGE range;
};

struct DirectListState {
    // Diagnostic history only. A command list can inherit states from earlier submissions.
    std::vector<ObservedTextureBarrier> barriers;
    size_t barrier_cursor = 0;

    void note_barrier(const ObservedTextureBarrier& b) {
        constexpr size_t capacity = 128;
        if (barriers.size() < capacity) barriers.push_back(b);
        else barriers[barrier_cursor] = b;
        barrier_cursor = (barrier_cursor + 1) % capacity;
    }

    void clear_barriers() {
        barriers.clear();
        barrier_cursor = 0;
    }

    const ObservedTextureBarrier* last_barrier(const void* resource) const {
        for (size_t i = 0; i < barriers.size(); ++i) {
            const size_t pos = (barrier_cursor + barriers.size() - i - 1) % barriers.size();
            if (barriers[pos].resource == resource) return &barriers[pos];
        }
        return nullptr;
    }
    bool valid = false;
    bool unknown = false;
    UINT heap_count = 0;
    ID3D12DescriptorHeap* heaps[2]{};
    DirectRootArgs compute_root{};
    ID3D12PipelineState* pso = nullptr;
    bool pso_set = false;
    ID3D12StateObject* state_object = nullptr;
    bool so_set = false;
    bool so_last = false;

    void reset(ID3D12PipelineState* initial) {
        valid = true;
        unknown = false;
        heap_count = 0;
        heaps[0] = heaps[1] = nullptr;
        compute_root.rs = nullptr;
        compute_root.rs_set = false;
        compute_root.clear_bindings();
        pso = initial;
        pso_set = (initial != nullptr);
        state_object = nullptr;
        so_set = false;
        so_last = false;
    }

    void clear_state(ID3D12PipelineState* initial) {
        const bool v = valid;
        const bool u = unknown;
        reset(initial);
        valid = v;
        unknown = u;
    }
};

struct DirectStateShard {
    std::mutex mutex;
    std::unordered_map<void*, DirectListState*> map;
};
DirectStateShard g_direct_shards[16];
thread_local void* t_direct_last_key = nullptr;
thread_local DirectListState* t_direct_last_state = nullptr;

// Entries are never freed so thread_local pointers on other threads never dangle.
DirectListState* direct_state_of(void* list) {
    if (!list) return nullptr;
    if (list == t_direct_last_key && t_direct_last_state) return t_direct_last_state;
    const size_t idx = (reinterpret_cast<uintptr_t>(list) >> 4) & 15u;
    DirectStateShard& shard = g_direct_shards[idx];
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto& ptr = shard.map[list];
    if (!ptr) ptr = new DirectListState();
    t_direct_last_key = list;
    t_direct_last_state = ptr;
    return ptr;
}

void direct_forget_list(void* list) {
    if (!list) return;
    if (t_direct_last_key == list) {
        t_direct_last_key = nullptr;
        t_direct_last_state = nullptr;
    }
    const size_t idx = (reinterpret_cast<uintptr_t>(list) >> 4) & 15u;
    DirectStateShard& shard = g_direct_shards[idx];
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.map.find(list);
    if (it != shard.map.end() && it->second) {
        it->second->reset(nullptr);
        it->second->clear_barriers();
        it->second->valid = false;
    }
}

std::mutex g_direct_cmd_sig_mutex;
std::unordered_map<void*, DirectCmdSigInfo> g_direct_cmd_sigs;

void register_direct_cmd_sig(void* sig, const D3D12_COMMAND_SIGNATURE_DESC* desc) {
    if (!sig || !desc) return;
    DirectCmdSigInfo info{};
    if (desc->pArgumentDescs && desc->NumArgumentDescs > 0) {
        for (UINT i = 0; i < desc->NumArgumentDescs; ++i) {
            const D3D12_INDIRECT_ARGUMENT_DESC& a = desc->pArgumentDescs[i];
            switch (static_cast<uint32_t>(a.Type)) {
                case 0: // D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
                case 1: // D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED
                case 3: // D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW
                case 4: // D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW
                case 10: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH
                    info.pipeline_kind = 1;
                    break;
                case 2: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
                case 9: // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS
                    info.pipeline_kind = 2;
                    break;
                case 5: // D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT
                case 11: { // D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT
                    const UINT idx = a.Constant.RootParameterIndex;
                    const UINT off = a.Constant.DestOffsetIn32BitValues;
                    const UINT cnt = (static_cast<uint32_t>(a.Type) == 11) ? 1u : a.Constant.Num32BitValuesToSet;
                    if (idx < 64 && off < 64 && cnt > 0) {
                        info.const_clear_param_mask |= (1ull << idx);
                        for (UINT k = 0; k < cnt && (off + k) < 64; ++k) {
                            info.const_clear_dword_mask[idx] |= (1ull << (off + k));
                        }
                    }
                    break;
                }
                case 6: { // D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
                    const UINT idx = a.ConstantBufferView.RootParameterIndex;
                    if (idx < 64) {
                        info.view_clear_mask |= (1ull << idx);
                        info.view_clear_kind[idx] = 2;
                    }
                    break;
                }
                case 7: { // D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
                    const UINT idx = a.ShaderResourceView.RootParameterIndex;
                    if (idx < 64) {
                        info.view_clear_mask |= (1ull << idx);
                        info.view_clear_kind[idx] = 3;
                    }
                    break;
                }
                case 8: { // D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW
                    const UINT idx = a.UnorderedAccessView.RootParameterIndex;
                    if (idx < 64) {
                        info.view_clear_mask |= (1ull << idx);
                        info.view_clear_kind[idx] = 4;
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }
    std::lock_guard<std::mutex> lock(g_direct_cmd_sig_mutex);
    g_direct_cmd_sigs[sig] = info;
}

void apply_direct_execute_indirect(DirectListState* s, void* sig) {
    if (!s) return;
    DirectCmdSigInfo info{};
    bool found = false;
    if (sig) {
        std::lock_guard<std::mutex> lock(g_direct_cmd_sig_mutex);
        auto it = g_direct_cmd_sigs.find(sig);
        if (it != g_direct_cmd_sigs.end()) {
            info = it->second;
            found = true;
        }
    }
    if (!found) {
        s->unknown = true;
        return;
    }
    if (info.pipeline_kind == 2) {
        apply_cmd_sig_to_root(s->compute_root, &info);
    }
}

std::mutex g_direct_hook_install_mutex;
std::atomic<bool> g_direct_hooks_installed{false};
std::atomic<bool> g_direct_hooks_ok{false};
std::vector<void*> g_known_direct_hook_fns;
openrr::pe::EntryHookRegistry<8> g_cmd_sig_hooks;
openrr::pe::EntryHookRegistry<4> g_ca_reset_hooks;
openrr::pe::EntryHookRegistry<4> g_ca_release_hooks;
std::atomic<void**> g_alloc_probed_dev_vts[8]{};
std::atomic<size_t> g_alloc_probed_count{0};
thread_local int t_in_openrr_record = 0;
inline bool in_openrr_or_peer_record() {
    if (t_in_openrr_record != 0) return true;
    const PeerInRecordFn fn = g_dlssnr_in_record.load(std::memory_order_acquire);
    return fn && fn() != 0;
}
thread_local int t_in_internal_vk = 0;

struct InternalVkScope {
    InternalVkScope() { ++t_in_internal_vk; }
    ~InternalVkScope() { --t_in_internal_vk; }
};

const GUID kIID_List4 = {0x8754318e, 0xd3a9, 0x4541, {0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74}};
const GUID kIID_Dev4  = {0xe865df17, 0xa9ee, 0x46f9, {0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5}};

using PFN_CL_Reset = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using PFN_CL_ClearState = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using PFN_CL_SetPipelineState = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using PFN_CL_ExecuteBundle = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12GraphicsCommandList*);
using PFN_CL_SetDescriptorHeaps = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
using PFN_CL_SetComputeRootSignature = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
using PFN_CL_SetComputeRootDescriptorTable = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using PFN_CL_SetComputeRoot32BitConstant = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
using PFN_CL_SetComputeRoot32BitConstants = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
using PFN_CL_SetComputeRootView = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
using PFN_CL_ExecuteIndirect = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64);
using PFN_CL_SetPipelineState1 = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12StateObject*);
using PFN_Dev_CreateCommandList = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*, ID3D12PipelineState*, REFIID, void**);
using PFN_Dev_CreateCommandSignature = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMMAND_SIGNATURE_DESC*, ID3D12RootSignature*, REFIID, void**);
using PFN_Dev4_CreateCommandList1 = HRESULT(STDMETHODCALLTYPE*)(void*, UINT, D3D12_COMMAND_LIST_TYPE, UINT, REFIID, void**);
using PFN_CA_Reset = HRESULT(STDMETHODCALLTYPE*)(ID3D12CommandAllocator*);
using PFN_COM_Release = ULONG(STDMETHODCALLTYPE*)(void*);

PFN_CL_Reset real_cl_reset = nullptr;
PFN_CL_ClearState real_cl_clear_state = nullptr;
PFN_CL_SetPipelineState real_cl_set_pso = nullptr;
PFN_CL_ExecuteBundle real_cl_exec_bundle = nullptr;
PFN_CL_SetDescriptorHeaps real_cl_set_heaps = nullptr;
PFN_CL_SetComputeRootSignature real_cl_set_compute_rs = nullptr;
PFN_CL_SetComputeRootDescriptorTable real_cl_set_compute_table = nullptr;
PFN_CL_SetComputeRoot32BitConstant real_cl_set_compute_const = nullptr;
PFN_CL_SetComputeRoot32BitConstants real_cl_set_compute_consts = nullptr;
PFN_CL_SetComputeRootView real_cl_set_compute_cbv = nullptr;
PFN_CL_SetComputeRootView real_cl_set_compute_srv = nullptr;
PFN_CL_SetComputeRootView real_cl_set_compute_uav = nullptr;
PFN_CL_ExecuteIndirect real_cl_exec_indirect = nullptr;
PFN_CL_SetPipelineState1 real_cl_set_pso1 = nullptr;
PFN_Dev_CreateCommandList real_dev_create_cl = nullptr;
PFN_Dev4_CreateCommandList1 real_dev4_create_cl1 = nullptr;
PFN_COM_Release real_cl_release = nullptr;

HRESULT hk_ca_reset_impl(size_t slot, ID3D12CommandAllocator* alloc) {
    auto orig = reinterpret_cast<PFN_CA_Reset>(g_ca_reset_hooks.slots[slot].orig);
    const HRESULT hr = orig(alloc);
    if (SUCCEEDED(hr) && alloc) OnrRrNotifyD3d12AllocatorReset(alloc);
    return hr;
}

template <size_t Slot>
HRESULT STDMETHODCALLTYPE hk_ca_reset_slot(ID3D12CommandAllocator* alloc) {
    return hk_ca_reset_impl(Slot, alloc);
}

void* const kCaResetDetours[4] = {
    reinterpret_cast<void*>(&hk_ca_reset_slot<0>),
    reinterpret_cast<void*>(&hk_ca_reset_slot<1>),
    reinterpret_cast<void*>(&hk_ca_reset_slot<2>),
    reinterpret_cast<void*>(&hk_ca_reset_slot<3>),
};

ULONG hk_ca_release_impl(size_t slot, void* alloc) {
    auto orig = reinterpret_cast<PFN_COM_Release>(g_ca_release_hooks.slots[slot].orig);
    const ULONG left = orig(alloc);
    if (left == 0 && alloc) {
        OnrRrNotifyD3d12AllocatorReleased(alloc);
    }
    return left;
}

template <size_t Slot>
ULONG STDMETHODCALLTYPE hk_ca_release_slot(void* alloc) {
    return hk_ca_release_impl(Slot, alloc);
}

void* const kCaReleaseDetours[4] = {
    reinterpret_cast<void*>(&hk_ca_release_slot<0>),
    reinterpret_cast<void*>(&hk_ca_release_slot<1>),
    reinterpret_cast<void*>(&hk_ca_release_slot<2>),
    reinterpret_cast<void*>(&hk_ca_release_slot<3>),
};

ULONG STDMETHODCALLTYPE hk_cl_release(void* cl) {
    const ULONG left = real_cl_release(cl);
    if (left == 0 && cl) {
        OnrRrNotifyD3d12ListReleased(cl);
        direct_forget_list(cl);
    }
    return left;
}

HRESULT STDMETHODCALLTYPE hk_cl_reset(ID3D12GraphicsCommandList* cl, ID3D12CommandAllocator* alloc, ID3D12PipelineState* pso) {
    const HRESULT hr = real_cl_reset(cl, alloc, pso);
    if (SUCCEEDED(hr) && cl && !in_openrr_or_peer_record()) {
        OnrRrNotifyD3d12ListReset(cl, alloc);
        ComPtrHold<ID3D12GraphicsCommandList> native_cl{onr::unwrap_d3d12_command_list(cl)};
        if (VkCommandBuffer vk_cb = openrr::pe::vkd3d::peek_vk_cmd(native_cl.p ? native_cl.p : cl)) {
            OnrRrNotifyVkCommandBufferReset(vk_cb);
        }
        DirectListState* state = direct_state_of(cl);
        state->reset(pso);
        state->clear_barriers();
    }
    return hr;
}

void STDMETHODCALLTYPE hk_cl_clear_state(ID3D12GraphicsCommandList* cl, ID3D12PipelineState* pso) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->clear_state(pso);
    }
    real_cl_clear_state(cl, pso);
}

void STDMETHODCALLTYPE hk_cl_set_pso(ID3D12GraphicsCommandList* cl, ID3D12PipelineState* pso) {
    if (cl && !in_openrr_or_peer_record()) {
        DirectListState* s = direct_state_of(cl);
        s->pso = pso;
        s->pso_set = true;
        s->so_last = false;
    }
    real_cl_set_pso(cl, pso);
}

void STDMETHODCALLTYPE hk_cl_set_pso1(ID3D12GraphicsCommandList* cl, ID3D12StateObject* so) {
    if (cl && !in_openrr_or_peer_record()) {
        DirectListState* s = direct_state_of(cl);
        s->state_object = so;
        s->so_set = true;
        s->so_last = true;
    }
    real_cl_set_pso1(cl, so);
}

void STDMETHODCALLTYPE hk_cl_exec_bundle(ID3D12GraphicsCommandList* cl, ID3D12GraphicsCommandList* bundle) {
    if (cl && !in_openrr_or_peer_record()) {
        DirectListState* s = direct_state_of(cl);
        const DirectListState* bs = (bundle && bundle != cl) ? direct_state_of(bundle) : nullptr;
        // Point the thread-local cache back at the primary command list.
        if (bundle && bundle != cl) direct_state_of(cl);
        if (bs && bs->valid) {
            if (bs->unknown) {
                s->unknown = true;
            } else {
                const DirectRootArgs& br = bs->compute_root;
                if (br.rs_set) s->compute_root.set_rs(br.rs);
                for (UINT i = 0; i < 64; ++i) {
                    if (br.mask & (1ull << i)) s->compute_root.set(i, br.kind[i], br.value[i]);
                    if ((br.const_param_mask & (1ull << i)) && br.const_vals[i]) {
                        uint64_t dm = br.const_dword_mask[i];
                        for (UINT off = 0; off < 64; ++off)
                            if (dm & (1ull << off)) s->compute_root.constant(i, off, (*br.const_vals[i])[off]);
                    }
                }
                if (bs->pso_set) { s->pso = bs->pso; s->pso_set = true; s->so_last = false; }
                if (bs->so_set) { s->state_object = bs->state_object; s->so_set = true; s->so_last = bs->so_last; }
            }
        }
    }
    real_cl_exec_bundle(cl, bundle);
}

void STDMETHODCALLTYPE hk_cl_set_heaps(ID3D12GraphicsCommandList* cl, UINT count, ID3D12DescriptorHeap* const* heaps) {
    if (cl && !in_openrr_or_peer_record()) {
        DirectListState* s = direct_state_of(cl);
        const UINT n = std::min<UINT>(count, 2u);
        bool same = (n == s->heap_count);
        for (UINT i = 0; same && i < n; ++i) same = (s->heaps[i] == (heaps ? heaps[i] : nullptr));
        if (!same) {
            for (UINT i = 0; i < 64; ++i) {
                if ((s->compute_root.mask & (1ull << i)) && s->compute_root.kind[i] == 1)
                    s->compute_root.mask &= ~(1ull << i);
            }
        }
        s->heap_count = n;
        for (UINT i = 0; i < n; ++i) s->heaps[i] = heaps ? heaps[i] : nullptr;
    }
    real_cl_set_heaps(cl, count, heaps);
}

using LegacyBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using EnhancedBarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList7*, UINT32, const D3D12_BARRIER_GROUP*);
LegacyBarrierFn real_cl_barrier = nullptr;
EnhancedBarrierFn real_cl_barrier7 = nullptr;

void STDMETHODCALLTYPE hk_cl_barrier(ID3D12GraphicsCommandList* cl, UINT count, const D3D12_RESOURCE_BARRIER* barriers) {
    if (cl && barriers && !in_openrr_or_peer_record()) {
        auto* state = direct_state_of(cl);
        for (UINT i = 0; i < count; ++i) {
            const auto& b = barriers[i];
            if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
                const auto& t = b.Transition;
                state->note_barrier({t.pResource, false, UINT(t.StateBefore), UINT(t.StateAfter),
                                     0, 0, UINT(b.Flags), {t.Subresource}});
            } else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING) {
                state->clear_barriers();
            }
        }
    }
    real_cl_barrier(cl, count, barriers);
}

void STDMETHODCALLTYPE hk_cl_barrier7(ID3D12GraphicsCommandList7* cl, UINT32 count, const D3D12_BARRIER_GROUP* groups) {
    if (cl && groups && !in_openrr_or_peer_record()) {
        auto* state = direct_state_of(static_cast<ID3D12GraphicsCommandList*>(cl));
        for (UINT32 i = 0; i < count; ++i) {
            const auto& group = groups[i];
            if (group.Type != D3D12_BARRIER_TYPE_TEXTURE || !group.pTextureBarriers) continue;
            for (UINT32 j = 0; j < group.NumBarriers; ++j) {
                const auto& b = group.pTextureBarriers[j];
                state->note_barrier({b.pResource, true, UINT(b.LayoutBefore), UINT(b.LayoutAfter),
                                     UINT(b.AccessBefore), UINT(b.AccessAfter), UINT(b.Flags), b.Subresources});
            }
        }
    }
    real_cl_barrier7(cl, count, groups);
}

void STDMETHODCALLTYPE hk_cl_set_compute_rs(ID3D12GraphicsCommandList* cl, ID3D12RootSignature* rs) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.set_rs(rs);
    }
    real_cl_set_compute_rs(cl, rs);
}

void STDMETHODCALLTYPE hk_cl_set_compute_table(ID3D12GraphicsCommandList* cl, UINT index, D3D12_GPU_DESCRIPTOR_HANDLE h) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.set(index, 1, h.ptr);
    }
    real_cl_set_compute_table(cl, index, h);
}

void STDMETHODCALLTYPE hk_cl_set_compute_const(ID3D12GraphicsCommandList* cl, UINT index, UINT val, UINT offset) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.constant(index, offset, val);
    }
    real_cl_set_compute_const(cl, index, val, offset);
}

void STDMETHODCALLTYPE hk_cl_set_compute_consts(ID3D12GraphicsCommandList* cl, UINT index, UINT count, const void* data, UINT offset) {
    if (cl && data && !in_openrr_or_peer_record()) {
        DirectRootArgs& r = direct_state_of(cl)->compute_root;
        const auto* v = static_cast<const uint32_t*>(data);
        for (UINT i = 0; i < count; ++i) r.constant(index, offset + i, v[i]);
    }
    real_cl_set_compute_consts(cl, index, count, data, offset);
}

void STDMETHODCALLTYPE hk_cl_set_compute_cbv(ID3D12GraphicsCommandList* cl, UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.set(index, 2, va);
    }
    real_cl_set_compute_cbv(cl, index, va);
}

void STDMETHODCALLTYPE hk_cl_set_compute_srv(ID3D12GraphicsCommandList* cl, UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.set(index, 3, va);
    }
    real_cl_set_compute_srv(cl, index, va);
}

void STDMETHODCALLTYPE hk_cl_set_compute_uav(ID3D12GraphicsCommandList* cl, UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (cl && !in_openrr_or_peer_record()) {
        direct_state_of(cl)->compute_root.set(index, 4, va);
    }
    real_cl_set_compute_uav(cl, index, va);
}

void STDMETHODCALLTYPE hk_cl_exec_indirect(ID3D12GraphicsCommandList* cl, ID3D12CommandSignature* sig,
                                           UINT max_count, ID3D12Resource* arg_buf, UINT64 arg_offset,
                                           ID3D12Resource* count_buf, UINT64 count_offset) {
    if (cl && !in_openrr_or_peer_record()) {
        apply_direct_execute_indirect(direct_state_of(cl), sig);
    }
    real_cl_exec_indirect(cl, sig, max_count, arg_buf, arg_offset, count_buf, count_offset);
}

HRESULT hk_dev_create_cmd_sig_impl(size_t slot, ID3D12Device* dev, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                   ID3D12RootSignature* rs, REFIID riid, void** out) {
    auto orig = reinterpret_cast<PFN_Dev_CreateCommandSignature>(g_cmd_sig_hooks.slots[slot].orig);
    const HRESULT hr = orig(dev, desc, rs, riid, out);
    if (SUCCEEDED(hr) && out && *out && desc) {
        ID3D12CommandSignature* sig = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&sig))) && sig) {
            register_direct_cmd_sig(sig, desc);
            sig->Release();
        } else {
            register_direct_cmd_sig(*out, desc);
        }
    }
    return hr;
}

template <size_t Slot>
HRESULT STDMETHODCALLTYPE hk_dev_create_cmd_sig_slot(ID3D12Device* dev, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                     ID3D12RootSignature* rs, REFIID riid, void** out) {
    return hk_dev_create_cmd_sig_impl(Slot, dev, desc, rs, riid, out);
}

void* const kCmdSigDetours[8] = {
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<0>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<1>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<2>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<3>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<4>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<5>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<6>),
    reinterpret_cast<void*>(&hk_dev_create_cmd_sig_slot<7>),
};

HRESULT STDMETHODCALLTYPE hk_dev_create_cl(ID3D12Device* dev, UINT mask, D3D12_COMMAND_LIST_TYPE type,
                                           ID3D12CommandAllocator* alloc, ID3D12PipelineState* pso, REFIID riid, void** out) {
    const HRESULT hr = real_dev_create_cl(dev, mask, type, alloc, pso, riid, out);
    if (SUCCEEDED(hr) && out && *out && !in_openrr_or_peer_record()) {
        ID3D12GraphicsCommandList* list = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&list))) && list) {
            OnrRrNotifyD3d12ListReset(list, alloc);
            DirectListState* state = direct_state_of(list);
            state->reset(pso);
            state->clear_barriers();
            list->Release();
        }
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE hk_dev4_create_cl1(void* dev4, UINT mask, D3D12_COMMAND_LIST_TYPE type, UINT flags,
                                             REFIID riid, void** out) {
    const HRESULT hr = real_dev4_create_cl1(dev4, mask, type, flags, riid, out);
    if (SUCCEEDED(hr) && out && *out && !in_openrr_or_peer_record()) {
        ID3D12GraphicsCommandList* list = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&list))) && list) {
            OnrRrNotifyD3d12ListReset(list, nullptr);
            DirectListState* state = direct_state_of(list);
            state->reset(nullptr);
            state->clear_barriers();
            list->Release();
        }
    }
    return hr;
}

bool ensure_cmd_sig_hook(ID3D12Device* dev) {
    ComPtrHold<ID3D12Device> dev_hold{onr::unwrap_d3d12_device(dev, /*allow_heap_fallback=*/false)};
    ID3D12Device* target_dev = dev_hold.p;
    if (!target_dev) return false;
    void** dvt = *reinterpret_cast<void***>(target_dev);
    void* fn = dvt[41];
    if (g_cmd_sig_hooks.is_covered_lockfree(fn)) return true;

    std::lock_guard<std::mutex> lock(g_direct_hook_install_mutex);
    auto pred = [](const void* target, std::string* out_mod) {
        return in_hookable_d3d12_module(target, out_mod);
    };
    std::string mod;
    MH_STATUS mh = MH_OK;
    const auto out = openrr::pe::ensure_entry_hook_locked(
        g_cmd_sig_hooks, fn, kCmdSigDetours, g_known_direct_hook_fns, pred, &mod, &mh);
    switch (out) {
        case openrr::pe::EntryHookOutcome::AlreadyCovered:
        case openrr::pe::EntryHookOutcome::Installed:
            return true;
        case openrr::pe::EntryHookOutcome::AlreadyFailed:
            return false;
        case openrr::pe::EntryHookOutcome::RefusedPolicy:
            log("[openrr] CreateCommandSignature slot 41 refused (%s)", mod.c_str());
            return false;
        case openrr::pe::EntryHookOutcome::DuplicateOtherHook:
            log("[openrr] CreateCommandSignature slot 41 duplicates another hook (%s)", mod.c_str());
            return false;
        case openrr::pe::EntryHookOutcome::SlotsFull:
            log("[openrr] CreateCommandSignature hook slots full (%s)", mod.c_str());
            return false;
        case openrr::pe::EntryHookOutcome::CreateFailed:
            log("[openrr] CreateCommandSignature hook create failed in %s (status=%d)", mod.c_str(), int(mh));
            log_hook_mem_window("CreateCommandSignature", fn, mh);
            return false;
        case openrr::pe::EntryHookOutcome::EnableFailed:
            log("[openrr] CreateCommandSignature hook enable failed in %s (status=%d)", mod.c_str(), int(mh));
            log_hook_mem_window("CreateCommandSignature", fn, mh);
            return false;
    }
    return false;
}

bool ensure_allocator_reset_hook(ID3D12Device* dev) {
    ComPtrHold<ID3D12Device> dev_hold{onr::unwrap_d3d12_device(dev, /*allow_heap_fallback=*/false)};
    ID3D12Device* target_dev = dev_hold.p;
    const bool cmd_sig_ok = ensure_cmd_sig_hook(target_dev);
    if (!target_dev) return false;

    void** dvt = *reinterpret_cast<void***>(target_dev);
    const size_t probed_n = g_alloc_probed_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < probed_n; ++i) {
        if (g_alloc_probed_dev_vts[i].load(std::memory_order_relaxed) == dvt) return cmd_sig_ok;
    }

    std::lock_guard<std::mutex> lock(g_direct_hook_install_mutex);
    const size_t cur_n = g_alloc_probed_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < cur_n; ++i) {
        if (g_alloc_probed_dev_vts[i].load(std::memory_order_relaxed) == dvt) return cmd_sig_ok;
    }

    ID3D12CommandAllocator* probe = nullptr;
    if (SUCCEEDED(target_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&probe))) && probe) {
        void** vt = *reinterpret_cast<void***>(probe);
        void* fn_ca_release = vt[2]; // IUnknown::Release on CommandAllocator
        void* fn_ca_reset = vt[8];   // ID3D12CommandAllocator::Reset
        auto pred = [](const void* target, std::string* out_mod) {
            return in_hookable_d3d12_module(target, out_mod);
        };
        std::string mod;
        MH_STATUS mh = MH_OK;
        const auto reset_out = openrr::pe::ensure_entry_hook_locked(
            g_ca_reset_hooks, fn_ca_reset, kCaResetDetours, g_known_direct_hook_fns, pred, &mod, &mh);
        if (reset_out == openrr::pe::EntryHookOutcome::RefusedPolicy ||
            reset_out == openrr::pe::EntryHookOutcome::DuplicateOtherHook ||
            reset_out == openrr::pe::EntryHookOutcome::SlotsFull) {
            log("[openrr] allocator Reset slot 8 refused (%s); not hooking", mod.c_str());
        } else if (reset_out == openrr::pe::EntryHookOutcome::CreateFailed ||
                   reset_out == openrr::pe::EntryHookOutcome::EnableFailed) {
            log("[openrr] allocator Reset slot 8 hook failed in %s (status=%d)", mod.c_str(), int(mh));
            log_hook_mem_window("ID3D12CommandAllocator::Reset", fn_ca_reset, mh);
        }

        openrr::pe::ensure_entry_hook_locked(
            g_ca_release_hooks, fn_ca_release, kCaReleaseDetours, g_known_direct_hook_fns, pred);
        probe->Release();

        if (cur_n < std::size(g_alloc_probed_dev_vts)) {
            g_alloc_probed_dev_vts[cur_n].store(dvt, std::memory_order_relaxed);
            g_alloc_probed_count.store(cur_n + 1, std::memory_order_release);
        }
    }
    return cmd_sig_ok;
}

void* unwrap_dlssnr_list_slot(void** vt, unsigned slot) {
    if (!vt || !vt[slot]) return nullptr;
    HMODULE mod = nullptr;
    using Fn = void* (*)(void**, unsigned);
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(vt[slot]), &mod) &&
        mod) {
        if (auto fn = reinterpret_cast<Fn>(GetProcAddress(mod, "NR_OrigD3D12ListMethod"))) {
            bind_dlssnr_peer_exports(mod);
            return fn(vt, slot);
        }
    }
    if (auto fn = g_dlssnr_orig_list_method.load(std::memory_order_acquire)) return fn(vt, slot);
    if (probe_coexist_mochi()) {
        if (auto fn = g_dlssnr_orig_list_method.load(std::memory_order_acquire)) return fn(vt, slot);
    }
    // DLSSNR-AMD split wraps non-typed slots (e.g. ExecuteIndirect) with VirtualAlloc JIT stubs;
    // recover its module from a slot that holds a C++ typed hook (e.g. Reset or SetDescriptorHeaps).
    constexpr unsigned probe_slots[] = {10u, 28u, 29u, 25u};
    for (unsigned ps : probe_slots) {
        if (!vt[ps]) continue;
        HMODULE pmod = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(vt[ps]), &pmod) &&
            pmod) {
            if (auto fn = reinterpret_cast<Fn>(GetProcAddress(pmod, "NR_OrigD3D12ListMethod"))) {
                bind_dlssnr_peer_exports(pmod);
                return fn(vt, slot);
            }
        }
    }
    return nullptr;
}

void* unwrap_dlssnr_dev_create_cl(void** dvt) {
    if (!dvt || !dvt[12]) return nullptr;
    HMODULE mod = nullptr;
    using Fn = void* (*)(void**);
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(dvt[12]), &mod) &&
        mod) {
        if (auto fn = reinterpret_cast<Fn>(GetProcAddress(mod, "NR_OrigD3D12DeviceCreateCL"))) {
            bind_dlssnr_peer_exports(mod);
            return fn(dvt);
        }
    }
    if (auto fn = g_dlssnr_orig_dev_create_cl.load(std::memory_order_acquire)) return fn(dvt);
    if (probe_coexist_mochi()) {
        if (auto fn = g_dlssnr_orig_dev_create_cl.load(std::memory_order_acquire)) return fn(dvt);
    }
    return nullptr;
}

bool ensure_direct_state_hooks(ID3D12Device* dev, ID3D12GraphicsCommandList* cl = nullptr) {
    const bool cmd_sig_ok = (!dev) ? true : ensure_allocator_reset_hook(dev);
    if (g_direct_hooks_installed.load(std::memory_order_acquire))
        return g_direct_hooks_ok.load(std::memory_order_relaxed) && cmd_sig_ok;
    if (dev && !cmd_sig_ok) {
        static std::atomic<bool> logged_cmd_sig_unavail{false};
        if (!logged_cmd_sig_unavail.exchange(true, std::memory_order_relaxed)) {
            log("[openrr] Direct state hook deferred: CreateCommandSignature (slot 41) unavailable for device");
        }
        return false;
    }

    std::lock_guard<std::mutex> lock(g_direct_hook_install_mutex);
    if (g_direct_hooks_installed.load(std::memory_order_relaxed))
        return g_direct_hooks_ok.load(std::memory_order_relaxed) && cmd_sig_ok;

    ID3D12CommandAllocator* temp_alloc = nullptr;
    ID3D12GraphicsCommandList* temp_cl = nullptr;
    if (!cl && dev) {
        if (SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&temp_alloc))) && temp_alloc) {
            if (SUCCEEDED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, temp_alloc, nullptr, IID_PPV_ARGS(&temp_cl))) && temp_cl) {
                temp_cl->Close();
                cl = temp_cl;
            }
        }
    }
    struct TempHold {
        ID3D12GraphicsCommandList* l;
        ID3D12CommandAllocator* a;
        ~TempHold() {
            if (l) l->Release();
            if (a) a->Release();
        }
    } temp_hold{temp_cl, temp_alloc};

    if (!cl) return false;

    auto resolve_list_fn = [&](void** table, unsigned slot) -> void* {
        return openrr::pe::resolve_hookable_d3d12_target(
            table ? table[slot] : nullptr,
            [&](const void* fn, std::string* out_m) { return in_hookable_d3d12_module(fn, out_m); },
            [&](void*) { return unwrap_dlssnr_list_slot(table, slot); });
    };

    void** vt = *reinterpret_cast<void***>(cl);
    const openrr::pe::BatchHookItem cl_items[] = {
        {"Reset",                             10, resolve_list_fn(vt, 10), reinterpret_cast<void*>(&hk_cl_reset),             reinterpret_cast<void**>(&real_cl_reset)},
        {"ClearState",                        11, resolve_list_fn(vt, 11), reinterpret_cast<void*>(&hk_cl_clear_state),       reinterpret_cast<void**>(&real_cl_clear_state)},
        {"SetPipelineState",                  25, resolve_list_fn(vt, 25), reinterpret_cast<void*>(&hk_cl_set_pso),           reinterpret_cast<void**>(&real_cl_set_pso)},
        {"ExecuteBundle",                     27, resolve_list_fn(vt, 27), reinterpret_cast<void*>(&hk_cl_exec_bundle),       reinterpret_cast<void**>(&real_cl_exec_bundle)},
        {"SetDescriptorHeaps",                28, resolve_list_fn(vt, 28), reinterpret_cast<void*>(&hk_cl_set_heaps),          reinterpret_cast<void**>(&real_cl_set_heaps)},
        {"SetComputeRootSignature",           29, resolve_list_fn(vt, 29), reinterpret_cast<void*>(&hk_cl_set_compute_rs),     reinterpret_cast<void**>(&real_cl_set_compute_rs)},
        {"SetComputeRootDescriptorTable",     31, resolve_list_fn(vt, 31), reinterpret_cast<void*>(&hk_cl_set_compute_table),  reinterpret_cast<void**>(&real_cl_set_compute_table)},
        {"SetComputeRoot32BitConstant",       33, resolve_list_fn(vt, 33), reinterpret_cast<void*>(&hk_cl_set_compute_const),  reinterpret_cast<void**>(&real_cl_set_compute_const)},
        {"SetComputeRoot32BitConstants",      35, resolve_list_fn(vt, 35), reinterpret_cast<void*>(&hk_cl_set_compute_consts), reinterpret_cast<void**>(&real_cl_set_compute_consts)},
        {"SetComputeRootConstantBufferView",  37, resolve_list_fn(vt, 37), reinterpret_cast<void*>(&hk_cl_set_compute_cbv),    reinterpret_cast<void**>(&real_cl_set_compute_cbv)},
        {"SetComputeRootShaderResourceView",  39, resolve_list_fn(vt, 39), reinterpret_cast<void*>(&hk_cl_set_compute_srv),    reinterpret_cast<void**>(&real_cl_set_compute_srv)},
        {"SetComputeRootUnorderedAccessView", 41, resolve_list_fn(vt, 41), reinterpret_cast<void*>(&hk_cl_set_compute_uav),    reinterpret_cast<void**>(&real_cl_set_compute_uav)},
        {"ExecuteIndirect",                   59, resolve_list_fn(vt, 59), reinterpret_cast<void*>(&hk_cl_exec_indirect),      reinterpret_cast<void**>(&real_cl_exec_indirect)},
    };

    std::vector<void*> batch_seen;
    batch_seen.reserve(std::size(cl_items));
    std::string mod_name;
    for (const auto& it : cl_items) {
        if (!in_hookable_d3d12_module(it.target, &mod_name)) {
            log("[openrr] Direct state hook refused: command-list %s (slot %u) is in non-hookable target (%s)",
                it.name, it.slot, mod_name.c_str());
            g_direct_hooks_ok.store(false, std::memory_order_relaxed);
            g_direct_hooks_installed.store(true, std::memory_order_release);
            return false;
        }
        if (std::find(g_known_direct_hook_fns.begin(), g_known_direct_hook_fns.end(), it.target) != g_known_direct_hook_fns.end() ||
            std::find(batch_seen.begin(), batch_seen.end(), it.target) != batch_seen.end()) {
            log("[openrr] Direct state hook refused: duplicate target function on %s (slot %u) in %s",
                it.name, it.slot, mod_name.c_str());
            g_direct_hooks_ok.store(false, std::memory_order_relaxed);
            g_direct_hooks_installed.store(true, std::memory_order_release);
            return false;
        }
        batch_seen.push_back(it.target);
    }

    const auto batch_res = openrr::pe::install_hook_batch(cl_items, std::size(cl_items));
    if (batch_res.error != openrr::pe::BatchInstallError::Ok) {
        if (batch_res.error == openrr::pe::BatchInstallError::ApplyFailed) {
            log("[openrr] Direct state hook batch enable failed (status=%d, trampolines_retained=%d); disabling Direct",
                int(batch_res.mh_status), int(batch_res.trampolines_retained));
        } else {
            const auto& fail_it = cl_items[batch_res.failed_index];
            log("[openrr] Direct state hook failed to %s on %s (slot %u, status=%d)",
                batch_res.error == openrr::pe::BatchInstallError::CreateFailed ? "create" : "queue",
                fail_it.name, fail_it.slot, int(batch_res.mh_status));
            log_hook_mem_window(fail_it.name, fail_it.target, batch_res.mh_status);
        }
        if (batch_res.trampolines_retained) {
            for (void* t : batch_seen) {
                if (std::find(g_known_direct_hook_fns.begin(), g_known_direct_hook_fns.end(), t) == g_known_direct_hook_fns.end())
                    g_known_direct_hook_fns.push_back(t);
            }
        }
        g_direct_hooks_ok.store(false, std::memory_order_relaxed);
        g_direct_hooks_installed.store(true, std::memory_order_release);
        return false;
    }

    for (void* t : batch_seen) g_known_direct_hook_fns.push_back(t);

    std::vector<openrr::pe::BatchHookItem> opt_created;
    opt_created.reserve(6);
    auto create_optional = [&](const char* name, unsigned slot, void* fn, void* detour, void** orig) -> bool {
        if (!in_hookable_d3d12_module(fn)) return false;
        if (std::find(g_known_direct_hook_fns.begin(), g_known_direct_hook_fns.end(), fn) != g_known_direct_hook_fns.end())
            return false;
        for (const auto& existing : opt_created) {
            if (existing.target == fn) return false;
        }
        if (MH_CreateHook(fn, detour, orig) != MH_OK) {
            *orig = nullptr;
            return false;
        }
        opt_created.push_back({name, slot, fn, detour, orig});
        return true;
    };

    create_optional("Release", 2, resolve_list_fn(vt, 2), reinterpret_cast<void*>(&hk_cl_release), reinterpret_cast<void**>(&real_cl_release));

    bool diag_enabled = false;
    bool legacy_created = false;
    bool enhanced_created = false;
    if (openrr::pe::d3d12_diagnostics_enabled()) {
        diag_enabled = true;
        legacy_created = create_optional("ResourceBarrier", 26, resolve_list_fn(vt, 26), reinterpret_cast<void*>(&hk_cl_barrier),
                                         reinterpret_cast<void**>(&real_cl_barrier));
        ID3D12GraphicsCommandList7* cl7 = nullptr;
        if (SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&cl7))) && cl7) {
            void** vt7 = *reinterpret_cast<void***>(cl7);
            enhanced_created = create_optional("Barrier", 80, resolve_list_fn(vt7, 80), reinterpret_cast<void*>(&hk_cl_barrier7),
                                               reinterpret_cast<void**>(&real_cl_barrier7));
            cl7->Release();
        }
    }

    IUnknown* cl4 = nullptr;
    if (SUCCEEDED(cl->QueryInterface(kIID_List4, reinterpret_cast<void**>(&cl4))) && cl4) {
        void** vt4 = *reinterpret_cast<void***>(cl4);
        create_optional("SetPipelineState1", 75, resolve_list_fn(vt4, 75), reinterpret_cast<void*>(&hk_cl_set_pso1),
                        reinterpret_cast<void**>(&real_cl_set_pso1));
        cl4->Release();
    }

    if (dev) {
        void** dvt = *reinterpret_cast<void***>(dev);
        void* create_cl_fn = openrr::pe::resolve_hookable_d3d12_target(
            dvt[12],
            [&](const void* fn, std::string* out_m) { return in_hookable_d3d12_module(fn, out_m); },
            [&](void*) { return unwrap_dlssnr_dev_create_cl(dvt); });
        create_optional("CreateCommandList", 12, create_cl_fn, reinterpret_cast<void*>(&hk_dev_create_cl),
                        reinterpret_cast<void**>(&real_dev_create_cl));
        IUnknown* dev4 = nullptr;
        if (SUCCEEDED(dev->QueryInterface(kIID_Dev4, reinterpret_cast<void**>(&dev4))) && dev4) {
            void** dvt4 = *reinterpret_cast<void***>(dev4);
            create_optional("CreateCommandList1", 51, dvt4[51], reinterpret_cast<void*>(&hk_dev4_create_cl1),
                            reinterpret_cast<void**>(&real_dev4_create_cl1));
            dev4->Release();
        }
    }

    bool opt_ok = true;
    if (!opt_created.empty()) {
        const auto opt_res = openrr::pe::enable_created_hook_batch(opt_created.data(), opt_created.size());
        opt_ok = (opt_res.error == openrr::pe::BatchInstallError::Ok);
        if (opt_ok || opt_res.trampolines_retained) {
            for (const auto& item : opt_created) g_known_direct_hook_fns.push_back(item.target);
        }
        if (!opt_ok) {
            log("[openrr] Direct optional hook batch enable failed (phase=%d, status=%d, retained=%d)",
                int(opt_res.error), int(opt_res.mh_status), int(opt_res.trampolines_retained));
        }
    }
    if (diag_enabled) {
        log("[d3d12 diag] host barrier hooks legacy=%d enhanced=%d",
            int(legacy_created && opt_ok), int(enhanced_created && opt_ok));
    }

    g_direct_hooks_ok.store(true, std::memory_order_relaxed);
    g_direct_hooks_installed.store(true, std::memory_order_release);
    log("[openrr] Direct compute-state hooks installed in %s (13 list methods + CreateCommandList + Allocator::Reset)",
        mod_name.c_str());
    return true;
}

void log_direct_texture_barriers(ID3D12GraphicsCommandList* cmd, const OnrRrFrame& frame) {
    const auto* state = direct_state_of(cmd);
    const std::pair<const char*, const OnrRrTexture*> inputs[] = {
        {"Color", &frame.color}, {"Output", &frame.output}, {"Depth", &frame.depth}, {"MV", &frame.motion},
        {"DiffuseAlbedo", &frame.diffuse_albedo}, {"SpecularAlbedo", &frame.specular_albedo},
        {"Normals", &frame.normals}, {"Roughness", &frame.roughness},
        {"HitDistance", &frame.specular_hit_distance}, {"DisocclusionMask", &frame.disocclusion_mask},
    };
    for (const auto& [name, tex] : inputs) {
        if (!tex->resource) continue;
        const auto* b = state->last_barrier(tex->resource);
        if (!b) {
            log("[d3d12 diag] %s resource=%p declared=0x%X last_host_barrier=unknown", name, tex->resource, tex->state);
        } else if (b->enhanced) {
            log("[d3d12 diag] %s resource=%p declared=0x%X enhanced layout=%u->%u access=0x%X->0x%X"
                " flags=0x%X range=%u,%u,%u,%u,%u,%u",
                name, tex->resource, tex->state, b->before, b->after, b->access_before, b->access_after, b->flags,
                b->range.IndexOrFirstMipLevel, b->range.NumMipLevels, b->range.FirstArraySlice,
                b->range.NumArraySlices, b->range.FirstPlane, b->range.NumPlanes);
        } else {
            log("[d3d12 diag] %s resource=%p declared=0x%X legacy state=0x%X->0x%X flags=0x%X subresource=%u",
                name, tex->resource, tex->state, b->before, b->after, b->flags, b->range.IndexOrFirstMipLevel);
        }
    }
}

bool restore_direct_state(ID3D12GraphicsCommandList* cmd) {
    const DirectListState* s = direct_state_of(cmd);
    if (!s || !s->valid || s->unknown) return false;

    ++t_in_openrr_record;
    const DirectRootArgs& r = s->compute_root;
    if (r.rs_set && r.rs) {
        cmd->SetComputeRootSignature(r.rs);
        for (UINT i = 0; i < 64; ++i) {
            if (r.mask & (1ull << i)) {
                switch (r.kind[i]) {
                    case 1: cmd->SetComputeRootDescriptorTable(i, {r.value[i]}); break;
                    case 2: cmd->SetComputeRootConstantBufferView(i, r.value[i]); break;
                    case 3: cmd->SetComputeRootShaderResourceView(i, r.value[i]); break;
                    case 4: cmd->SetComputeRootUnorderedAccessView(i, r.value[i]); break;
                    default: break;
                }
            }
            if ((r.const_param_mask & (1ull << i)) && r.const_vals[i]) {
                uint64_t dm = r.const_dword_mask[i];
                while (dm) {
                    const UINT start = UINT(std::countr_zero(dm));
                    UINT count = 0;
                    while (start + count < 64 && (dm & (1ull << (start + count)))) ++count;
                    cmd->SetComputeRoot32BitConstants(i, count, &(*r.const_vals[i])[start], start);
                    const uint64_t run = (count == 64) ? ~0ull : ((1ull << count) - 1ull);
                    dm &= ~(run << start);
                }
            }
        }
    }
    if (s->so_last && s->so_set && s->state_object) {
        ID3D12GraphicsCommandList4* cl4 = nullptr;
        if (SUCCEEDED(cmd->QueryInterface(kIID_List4, reinterpret_cast<void**>(&cl4))) && cl4) {
            cl4->SetPipelineState1(s->state_object);
            cl4->Release();
        }
    } else if (s->pso_set && s->pso) {
        cmd->SetPipelineState(s->pso);
    }
    --t_in_openrr_record;
    return true;
}

// ---- Runtime API & nvngx_dlssd.dll discovery ----
std::mutex g_rt_mutex;
OnrRrApi5 g_api5{};
OnrRrApi4& g_api4 = g_api5.v4;
OnrRrApi& g_api = g_api5.v4.v3.v2.v1;
std::atomic<bool> g_api_ready{false};

std::vector<std::wstring> g_ngx_search_paths;
std::wstring g_dlssd_path;
std::string g_blocked_reason;

bool ensure_api() {
    if (g_api_ready.load(std::memory_order_acquire)) return true;
    static std::mutex api_init_mutex;
    std::lock_guard lock(api_init_mutex);
    if (g_api_ready.load(std::memory_order_relaxed)) return true;
    if (OnrRrGetApi(ONR_RR_ABI_VERSION_5, &g_api) == ONR_RR_OK && g_api.Check && g_api.Create && g_api.Destroy) {
        g_api_ready.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

std::string runtime_last_error() {
    char buf[256]{};
    if (ensure_api() && g_api.GetLastError) g_api.GetLastError(buf, sizeof buf);
    return buf;
}

void note_feature_common_info(const NgxCommonInfo* info) {
    if (!info || !info->paths.list || info->paths.count == 0 || info->paths.count > 64) return;
    std::lock_guard<std::mutex> lock(g_rt_mutex);
    for (unsigned int i = 0; i < info->paths.count; ++i) {
        const wchar_t* p = info->paths.list[i];
        if (!p || !p[0]) continue;
        std::wstring ws(p);
        if (std::find(g_ngx_search_paths.begin(), g_ngx_search_paths.end(), ws) == g_ngx_search_paths.end())
            g_ngx_search_paths.push_back(std::move(ws));
    }
}

// The first nvngx_dlssd.dll whose weights the runtime can build (a known layout), in this order; a game's older
// copy no longer hides a usable one elsewhere (OptiScaler's streamline folder). With none usable, the first one
// found, for the caller's message.
std::wstring find_dlssd_locked(const char** out_source) {
    std::error_code ec;
    std::wstring first;
    const char* first_source = nullptr;
    std::wstring found;
    const auto take = [&](const char* source, const std::filesystem::path& p) {
        std::error_code fec;
        if (!std::filesystem::is_regular_file(p, fec)) return false;
        std::string why;
        if (onr::dlssd_layout_known(p.wstring(), why)) {
            found = p.wstring();
            if (out_source) *out_source = source;
            return true;
        }
        if (first.empty()) {
            first = p.wstring();
            first_source = source;
        }
        return false;
    };
    const std::filesystem::path opti_dir = wide_from_utf8(openrr::pe::module_folder());

    const auto data_dir = openrr::pe::installed_data_dir(opti_dir, L"nvngx_dlssd.dll");
    if (!data_dir.empty() && take("installed OpenRR data folder", data_dir / L"nvngx_dlssd.dll")) return found;
    if (take("OptiScaler folder", opti_dir / L"nvngx_dlssd.dll")) return found;
    // OptiScaler's streamline folder is beside OptiScaler's DLL, the parent of its plugins folder
    const auto opti_dll_dir = _wcsicmp(opti_dir.filename().c_str(), L"plugins") == 0 ? opti_dir.parent_path() : opti_dir;
    if (take("OptiScaler streamline folder", opti_dll_dir / L"streamline" / L"nvngx_dlssd.dll")) return found;

    if (HMODULE loaded = GetModuleHandleW(L"nvngx_dlssd.dll")) {
        wchar_t path[MAX_PATH]{};
        if (GetModuleFileNameW(loaded, path, MAX_PATH) != 0 && take("loaded in process", path)) return found;
    }

    for (const auto& dir : g_ngx_search_paths)
        if (take("NGX PathListInfo", std::filesystem::path(dir) / L"nvngx_dlssd.dll")) return found;

    wchar_t exe_buf[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, exe_buf, MAX_PATH) != 0) {
        const std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
        if (take("beside game exe", exe_dir / L"nvngx_dlssd.dll")) return found;
        // Walk up to 2 parent levels and 3 child levels (e.g. Cyberpunk bin\x64 or Streamline subfolders)
        std::filesystem::path root = exe_dir;
        for (int up = 0; up < 2; ++up) {
            for (auto it = std::filesystem::recursive_directory_iterator(
                     root, std::filesystem::directory_options::skip_permission_denied, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
                if (it.depth() > 3) {
                    it.disable_recursion_pending();
                    continue;
                }
                if (_wcsicmp(it->path().filename().c_str(), L"nvngx_dlssd.dll") == 0 && take("game directory tree", it->path()))
                    return found;
            }
            if (root.has_parent_path()) root = root.parent_path();
        }
    }

    if (out_source) *out_source = first.empty() ? "not found" : first_source;
    return first;
}

std::wstring resolve_data_dir() {
    std::error_code ec;
    const std::filesystem::path opti_dir = wide_from_utf8(openrr::pe::module_folder());
    const wchar_t legacy_name[] = {L'o', L'p', L'e', L'n', L'n', L'r', L'-', L'r', L'r', 0};
    if (std::filesystem::exists(opti_dir / legacy_name, ec)) {
        static std::atomic<bool> logged_legacy{false};
        if (!logged_legacy.exchange(true, std::memory_order_relaxed)) {
            log("[openrr] note: legacy %ls\\ directory detected and ignored; using openrr-amd\\", legacy_name);
        }
    }
    const auto data_dir = openrr::pe::installed_data_dir(opti_dir, L"shaders");
    if (!data_dir.empty()) return data_dir.wstring();

    wchar_t self_buf[MAX_PATH]{};
    if (g_self && GetModuleFileNameW(g_self, self_buf, MAX_PATH) != 0) {
        const std::filesystem::path asi_dir = std::filesystem::path(self_buf).parent_path();
        if (std::filesystem::exists(asi_dir / L"openrr-amd" / L"shaders", ec))
            return (asi_dir / L"openrr-amd").wstring();
        if (std::filesystem::exists(asi_dir / L"shaders", ec))
            return asi_dir.wstring();
    }
    return (opti_dir / L"openrr-amd").wstring();
}

std::wstring resolve_log_path() {
    return wide_from_utf8(openrr::pe::log_path());
}

void block_session(const std::string& why) {
    std::lock_guard<std::mutex> lock(g_rt_mutex);
    if (g_blocked_reason.empty()) {
        g_blocked_reason = why;
        log("[openrr] session blocked: %s", why.c_str());
    }
}

uint64_t file_mtime_64(const std::wstring& path) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &d)) return 0;
    return (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime;
}

} // namespace

namespace {

bool enumerate_borrowed_vk_physical_devices(std::vector<VkPhysicalDevice>& out_devs);

bool check_gpu_cheap_vulkan(const LUID* luid, VkPhysicalDevice known_phys, std::string& out_gpu_name, std::string& why) {
    openrr::pe::vulkan_entry_points();
    struct InstHold {
        VkInstance i = VK_NULL_HANDLE;
        ~InstHold() {
            if (i) {
                InternalVkScope vk_scope;
                vkDestroyInstance(i, nullptr);
            }
        }
    } hold;

    std::vector<VkPhysicalDevice> devs;
    if (known_phys != VK_NULL_HANDLE) {
        devs.push_back(known_phys);
    }
    if (devs.empty()) {
        enumerate_borrowed_vk_physical_devices(devs);
    }
    if (devs.empty()) {
        InternalVkScope vk_scope;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "openrr-probe";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        const VkResult ir = vkCreateInstance(&ici, nullptr, &inst);
        if (ir != VK_SUCCESS || !inst) {
            why = "vkCreateInstance failed (" + std::to_string(int(ir)) + ")";
            return false;
        }
        hold.i = inst;

        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || !count) {
            why = "no Vulkan physical devices found";
            return false;
        }
        devs.resize(count);
        const VkResult er = vkEnumeratePhysicalDevices(inst, &count, devs.data());
        if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || !count) {
            why = "no Vulkan physical devices found";
            return false;
        }
        devs.resize(count);
    }

    std::string picked_name;
    uint32_t picked_api_version = 0;
    bool picked_is_amd = false;
    const VkPhysicalDevice picked = onr::pick_vk_physical_device(
        devs, reinterpret_cast<const uint8_t*>(luid), &picked_name, &picked_api_version, &picked_is_amd);
    if (!picked) {
        why = luid ? "adapter LUID not found in Vulkan" : "no discrete AMD GPU found in Vulkan";
        return false;
    }
    const onr::TrustedVkIdentity tid = onr::identify_vk_physical_device(picked);
    out_gpu_name = tid.name.empty() ? picked_name : tid.name;
    const bool trusted_amd = (tid.vendor == 0x1002) || (tid.arch != onr::arch::GpuArch::Unknown) || picked_is_amd;
    if (tid.arch == onr::arch::GpuArch::Rdna1 || tid.arch == onr::arch::GpuArch::Rdna2) {
        why = out_gpu_name + ": " + onr::arch::arch_name(tid.arch) + " GPU is not supported (requires RDNA3 or RDNA4)";
        return false;
    }

    if (picked_api_version < VK_API_VERSION_1_3) {
        why = out_gpu_name + ": Vulkan API older than 1.3";
        return false;
    }

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(picked, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(picked, nullptr, &ne, exts.data());
    auto has_ext = [&](const char* name) {
        return std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& x) {
            return std::strcmp(x.extensionName, name) == 0;
        });
    };
    const bool has_cm = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (!has_cm) {
        why = out_gpu_name + (trusted_amd ? ": no cooperative matrices (needs an RDNA4 or RDNA3 GPU)" : ": not an AMD GPU");
        return false;
    }
    const bool has_f8 = has_ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);

    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                                                    has_f8 ? &f8 : nullptr};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &cm};
    vkGetPhysicalDeviceFeatures2(picked, &f2);
    if (!cm.cooperativeMatrix) {
        why = out_gpu_name + ": no cooperative matrices (needs an RDNA4 or RDNA3 GPU)";
        return false;
    }
    const bool fp8_coopmat = has_f8 && f8.shaderFloat8 && f8.shaderFloat8CooperativeMatrix;
    if (!fp8_coopmat) {
        if (!trusted_amd || (tid.arch != onr::arch::GpuArch::Unknown && !onr::arch::has_runtime_support(tid.arch))) {
            why = out_gpu_name + ": not a supported AMD RDNA3/RDNA4 GPU";
            return false;
        }
        std::error_code ec;
        const std::filesystem::path gfx11_dir = std::filesystem::path(resolve_data_dir()) / L"shaders-gfx11";
        if (!std::filesystem::is_directory(gfx11_dir, ec)) {
            why = out_gpu_name + ": not an RDNA4 GPU, and no RDNA3 kernels (openrr-amd\\shaders-gfx11)";
            return false;
        }
    }
    return true;
}

struct UsabilityCheck {
    bool usable = false;
    ULONGLONG tick = 0;
    uint64_t mtime = 0;
    std::wstring path;
};
// One cached result per adapter LUID (plus the automatic selection): an iGPU that fails the check
// (e.g. enumerated by Streamline) must not disable OpenRR for the dGPU, and vice versa.
std::map<std::pair<uint8_t, uint64_t>, UsabilityCheck> g_usability_checks;

bool check_usable(const LUID* luid, VkPhysicalDevice known_phys = VK_NULL_HANDLE) {
    if (!openrr::pe::current_config().enabled) return false;
    std::lock_guard<std::mutex> lock(g_rt_mutex);
    if (!g_blocked_reason.empty()) return false;
    if (!ensure_api()) return false;

    uint8_t key_kind = 0;
    uint64_t id = 0;
    if (luid) {
        key_kind = 1;
        std::memcpy(&id, luid, sizeof(id));
    } else if (known_phys) {
        key_kind = 2;
        id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(known_phys));
    }
    auto& cached = g_usability_checks[{key_kind, id}];
    const ULONGLONG now = GetTickCount64();
    if (cached.tick && ((!cached.usable && now - cached.tick < 30000) ||
        (cached.usable && cached.mtime && file_mtime_64(cached.path) == cached.mtime))) {
        g_dlssd_path = cached.path;
        return cached.usable;
    }
    bool usable = false;
    struct SaveCheck {
        UsabilityCheck& entry;
        ULONGLONG now;
        bool& usable;
        ~SaveCheck() {
            entry = {usable, now, g_dlssd_path.empty() ? 0 : file_mtime_64(g_dlssd_path), g_dlssd_path};
        }
    } save{cached, now, usable};

    const auto t0 = std::chrono::steady_clock::now();
    const char* source = nullptr;
    g_dlssd_path = find_dlssd_locked(&source);

    if (g_dlssd_path.empty()) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        log("[openrr] cheap Check failed in %.1f ms: nvngx_dlssd.dll not found", ms);
        return false;
    }

    std::string why;
    if (!onr::dlssd_layout_known(g_dlssd_path, why)) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        log("[openrr] cheap Check failed in %.1f ms: nvngx_dlssd.dll %s (%s)", ms, why.c_str(), utf8_from_wide(g_dlssd_path).c_str());
        return false;
    }

    std::string gpu_name;
    if (!check_gpu_cheap_vulkan(luid, known_phys, gpu_name, why)) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        log("[openrr] cheap Check failed in %.1f ms: %s", ms, why.c_str());
        return false;
    }

    usable = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    log("[openrr] Check passed (cheap check in %.1f ms; GPU: %s; dlssd from %s: %s)",
        ms, gpu_name.c_str(), source ? source : "", utf8_from_wide(g_dlssd_path).c_str());
    return true;
}

// ---- Engine & Barrier config from OptiScaler.ini ----
bool g_unreal_by_exe = false;
bool g_game_colour_readable = false;
bool g_game_motion_readable = false;
int g_barrier_color = -1, g_barrier_mv = -1, g_barrier_depth = -1, g_barrier_output = -1;

std::wstring lower_w(std::wstring s) {
    for (wchar_t& c : s) c = wchar_t(std::towlower(c));
    return s;
}
bool contains_any(const std::wstring& s, std::initializer_list<const wchar_t*> words) {
    for (const wchar_t* w : words)
        if (s.find(w) != std::wstring::npos) return true;
    return false;
}

// OptiScaler's Util.cpp game-engine check, mirrored verbatim from dlssnr-amd (Unity first, then Unreal).
void judge_executable() {
    wchar_t path[MAX_PATH * 2] = {};
    GetModuleFileNameW(nullptr, path, MAX_PATH * 2);
    const std::wstring full = path;
    const size_t slash = full.find_last_of(L"\\/");
    const std::wstring exe = lower_w(slash == std::wstring::npos ? full : full.substr(slash + 1));
    const std::wstring dir = slash == std::wstring::npos ? std::wstring() : full.substr(0, slash);
    auto version_string = [&](const wchar_t* name) -> std::wstring {
        DWORD handle = 0;
        const DWORD size = GetFileVersionInfoSizeW(path, &handle);
        if (!size) return {};
        std::vector<uint8_t> data(size);
        if (!GetFileVersionInfoW(path, 0, size, data.data())) return {};
        struct Translation { WORD language, codepage; }* tr = nullptr;
        UINT n = 0;
        if (!VerQueryValueW(data.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<LPVOID*>(&tr), &n) || !tr ||
            n < sizeof(Translation))
            return {};
        wchar_t query[128];
        std::swprintf(query, 128, L"\\StringFileInfo\\%04x%04x\\%ls", tr->language, tr->codepage, name);
        LPWSTR value = nullptr;
        UINT len = 0;
        if (VerQueryValueW(data.data(), query, reinterpret_cast<LPVOID*>(&value), &len) && value && len) return value;
        return {};
    };
    const std::wstring product = lower_w(version_string(L"ProductName")),
                       copyright = lower_w(version_string(L"LegalCopyright")),
                       company = lower_w(version_string(L"CompanyName")),
                       description = lower_w(version_string(L"FileDescription"));
    const bool unity = GetFileAttributesW((dir + L"\\UnityPlayer.dll").c_str()) != INVALID_FILE_ATTRIBUTES ||
                       GetFileAttributesW((dir + L"\\GameAssembly.dll").c_str()) != INVALID_FILE_ATTRIBUTES ||
                       contains_any(product, {L"unity"}) || contains_any(company, {L"unity"}) ||
                       contains_any(copyright, {L"unity"}) || contains_any(description, {L"unity"});
    if (unity) return;
    auto ends = [&](const wchar_t* tail) {
        const size_t t = std::wcslen(tail);
        return exe.size() >= t && exe.compare(exe.size() - t, t, tail) == 0;
    };
    const bool shipping = ends(L"-win64-shipping.exe") || ends(L"-wingdk-shipping.exe") || ends(L"-windows-shipping.exe") ||
                          ends(L"-win64-test.exe") || ends(L"-win64-debug.exe") || ends(L"-windows-test.exe") ||
                          ends(L"-windows-debug.exe");
    bool binaries = false;
    {
        const size_t a = dir.find_last_of(L"\\/");
        if (a != std::wstring::npos) {
            const std::wstring platform = lower_w(dir.substr(a + 1)), parent = dir.substr(0, a);
            const size_t b = parent.find_last_of(L"\\/");
            const std::wstring bins = lower_w(b == std::wstring::npos ? parent : parent.substr(b + 1));
            binaries = bins == L"binaries" && platform.rfind(L"win", 0) == 0;
        }
    }
    g_unreal_by_exe = contains_any(product, {L"unreal"}) || contains_any(company, {L"epic games"}) ||
                      contains_any(copyright, {L"epic games", L"unreal"}) || contains_any(description, {L"unreal"}) ||
                      shipping || binaries;
    // misc/GameConfigs.cpp: the Unreal games whose colour (and motion vectors) OptiScaler keeps in
    // NON_PIXEL_SHADER_RESOURCE, and the games it takes for Unreal whatever their executable says.
    const std::string name(exe.begin(), exe.end());
    auto ue = [&](const char* project) {
        return name == std::string(project) + "-win64-shipping.exe" || name == std::string(project) + "-wingdk-shipping.exe";
    };
    for (const char* p : {"returnal", "hellbladegame", "outriders", "medium", "sackboy", "pumpkinjack", "dungeonhaven", "pal7"})
        if (ue(p)) g_game_colour_readable = g_game_motion_readable = true;
    if (ue("avowed")) g_game_colour_readable = true;
    if (name == "observersystemredux.exe") g_game_colour_readable = g_game_motion_readable = true;
    if (name == "gwt.exe" || name == "ff7rebirth_.exe" || name == "soulstice.exe") g_unreal_by_exe = true;
}

// [Hotfix] *ResourceBarrier in OptiScaler.ini beside OptiScaler (auto / absent: not set).
void read_ini_barriers() {
    const std::string base = openrr::pe::module_folder();
    const std::string ini = (base.empty() ? std::string() : base + "\\") + "OptiScaler.ini";
    auto get = [&](const char* key) {
        char v[32] = {};
        openrr::u8::profile("Hotfix", key, "", v, sizeof v, ini);
        return v[0] >= '0' && v[0] <= '9' ? std::atoi(v) : -1;
    };
    g_barrier_color = get("ColorResourceBarrier");
    g_barrier_depth = get("DepthResourceBarrier");
    g_barrier_mv = get("MotionVectorResourceBarrier");
    if (g_barrier_mv < 0) g_barrier_mv = get("MVResourceBarrier");
    g_barrier_output = get("OutputResourceBarrier");
}

std::atomic<int> g_ngx_engine{-1};   // the engine type a game gave NGX Init (OptiScaler without the plugin API)

bool is_unreal_engine() {
    return g_unreal_by_exe || g_ngx_engine.load(std::memory_order_relaxed) == int(kNgxEngineUnreal);
}

// ---- Optimal settings & stats callbacks for DLSS-D ----
NgxResult RR_NGX_MSABI hk_dlssd_optimal_settings(NgxParams* InParams) {
    if (!InParams) return kNgxFailInvalidParameter;
    unsigned int Width = 0, Height = 0;
    int PerfQualityValue = 0;
    if (InParams->Get(ngxkey::width, &Width) != kNgxOk ||
        InParams->Get(ngxkey::height, &Height) != kNgxOk ||
        InParams->Get(ngxkey::perfQuality, &PerfQualityValue) != kNgxOk ||
        Width == 0 || Height == 0) {
        return kNgxFail;
    }

    float divisor = 1.7f;
    switch (static_cast<NgxQuality>(PerfQualityValue)) {
        case kNgxQualityUltraPerformance: divisor = 3.0f; break;
        case kNgxQualityMaxPerf:          divisor = 2.0f; break;
        case kNgxQualityBalanced:         divisor = 1.7f; break;
        case kNgxQualityMaxQuality:       divisor = 1.5f; break;
        case kNgxQualityUltraQuality:     divisor = 1.3f; break;
        case kNgxQualityDlaa:             divisor = 1.0f; break;
        default:                                           divisor = 1.7f; break;
    }

    const unsigned int OutWidth = std::max(1u, static_cast<unsigned int>(float(Width) / divisor));
    const unsigned int OutHeight = std::max(1u, static_cast<unsigned int>(float(Height) / divisor));
    const float scale = 1.0f / divisor;

    InParams->Set(ngxkey::scale, scale);
    InParams->Set(ngxkey::ssScaleFactor, scale);
    InParams->Set(ngxkey::outWidth, OutWidth);
    InParams->Set(ngxkey::outHeight, OutHeight);

    const bool dlaa = static_cast<NgxQuality>(PerfQualityValue) == kNgxQualityDlaa;
    const unsigned int minW = dlaa ? Width : std::min(OutWidth, static_cast<unsigned int>(float(Width) * 0.5f));
    const unsigned int minH = dlaa ? Height : std::min(OutHeight, static_cast<unsigned int>(float(Height) * 0.5f));

    InParams->Set(ngxkey::dynMinW, minW);
    InParams->Set(ngxkey::dynMinH, minH);
    InParams->Set(ngxkey::dynMaxW, Width);
    InParams->Set(ngxkey::dynMaxH, Height);
    const unsigned long long size_in_bytes = 31ULL * Width * Height;
    InParams->Set(ngxkey::sizeInBytes, size_in_bytes);
    InParams->Set(ngxkey::dlssMode, static_cast<int>(kNgxDlssModeDlssDlisp));

    InParams->Set(ngxkey::shortScale, scale);
    InParams->Set(ngxkey::shortOutWidth, OutWidth);
    InParams->Set(ngxkey::shortOutHeight, OutHeight);
    InParams->Set(ngxkey::shortSizeInBytes, size_in_bytes);
    InParams->Set(ngxkey::shortDlssMode, static_cast<int>(kNgxDlssModeDlssDlisp));
    return kNgxOk;
}

NgxResult RR_NGX_MSABI hk_dlssd_get_stats(NgxParams* InParams) {
    if (!InParams) return kNgxOk;
    unsigned int Width = 1920, Height = 1080;
    InParams->Get(ngxkey::width, &Width);
    InParams->Get(ngxkey::height, &Height);
    InParams->Set(ngxkey::sizeInBytes, 31ULL * Width * Height);
    return kNgxOk;
}

// ---- Capability checks & parameter population for OptiProvider_Dlssd ----
std::atomic<uint64_t> g_last_d3d12_luid_bits{0};
std::atomic<bool> g_has_d3d12_luid{false};
std::unordered_map<unsigned int, std::shared_ptr<openrr::pe::vkd3d::InteropSession>> g_vkd3d_sessions;

bool d3d12_rr_capable() {
    LUID luid{};
    const LUID* p_luid = nullptr;
    if (g_has_d3d12_luid.load(std::memory_order_acquire)) {
        const uint64_t bits = g_last_d3d12_luid_bits.load(std::memory_order_acquire);
        static_assert(sizeof(LUID) == sizeof(uint64_t));
        std::memcpy(&luid, &bits, sizeof(luid));
        p_luid = &luid;
    }
    return check_usable(p_luid);
}

bool vk_rr_capable(VkPhysicalDevice phys = VK_NULL_HANDLE, VkDevice dev = VK_NULL_HANDLE,
                   bool allow_pre_device = false) {
    openrr::pe::vkdevice::DeviceInfo di{};
    const bool have_dev = dev ? openrr::pe::vkdevice::get_device_info(dev, &di)
                              : openrr::pe::vkdevice::latest_device_info(&di);
    if (have_dev) {
        if (!di.prepared) {
            static std::atomic<bool> logged_unprepared{false};
            if (!logged_unprepared.exchange(true, std::memory_order_relaxed)) {
                log("[openrr] Vulkan capability check: game's VkDevice was not prepared at vkCreateDevice; Ray Reconstruction not offered");
            }
            return false;
        }
        if (!phys) phys = di.physical;
    } else if (!allow_pre_device || !phys) {
        return false;
    }
    if (phys) {
        openrr::pe::vulkan_entry_points();
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(phys, &props);
        if (id.deviceLUIDValid) {
            LUID luid{};
            std::memcpy(&luid, id.deviceLUID, sizeof(luid));
            return check_usable(&luid, phys);
        }
        return check_usable(nullptr, phys);
    }
    return check_usable(nullptr);
}

void populate_dlssd_callbacks(NgxParams* params) {
    if (!params) return;
    void* cb = nullptr;
    if (params->Get(ngxkey::rrOptimalCallback, &cb) != kNgxOk || !cb) {
        params->Set(ngxkey::rrOptimalCallback,
                    reinterpret_cast<void*>(&hk_dlssd_optimal_settings));
    }
    cb = nullptr;
    if (params->Get(ngxkey::rrStatsCallback, &cb) != kNgxOk || !cb) {
        params->Set(ngxkey::rrStatsCallback,
                    reinterpret_cast<void*>(&hk_dlssd_get_stats));
    }
}

// ---- Parameter reading helpers (DLSSD.* first, then generic fallback) ----
ID3D12Resource* get_d3d12_res(const NgxParams& p, const char* k1, const char* k2 = nullptr) {
    auto try_key = [&](const char* k) -> ID3D12Resource* {
        if (!k) return nullptr;
        ID3D12Resource* r = nullptr;
        if (p.Get(k, &r) == kNgxOk && r) return r;
        void* vp = nullptr;
        if (p.Get(k, &vp) == kNgxOk && vp) return static_cast<ID3D12Resource*>(vp);
        return nullptr;
    };
    if (ID3D12Resource* r = try_key(k1)) return r;
    return try_key(k2);
}

NgxVkResource* get_vk_res(const NgxParams& p, const char* k1, const char* k2 = nullptr) {
    auto try_key = [&](const char* k) -> NgxVkResource* {
        if (!k) return nullptr;
        void* vp = nullptr;
        if (p.Get(k, &vp) == kNgxOk && vp) return static_cast<NgxVkResource*>(vp);
        return nullptr;
    };
    if (NgxVkResource* r = try_key(k1)) return r;
    return try_key(k2);
}

// Read create-time dimensions matching OptiScaler's IFeature::SetInitParameters:
// GetOptimalSettingsCallback writes OutWidth/OutHeight = render size into a parameter block that still holds
// Width/Height = display size, and some games pass that block straight to CreateFeature without swapping.
void read_create_sizes(const NgxParams* p, uint32_t& rw, uint32_t& rh, uint32_t& ow, uint32_t& oh) {
    rw = rh = ow = oh = 0;
    if (!p) return;
    unsigned int w = 0, h = 0, out_w = 0, out_h = 0;
    p->Get(ngxkey::width, &w);
    p->Get(ngxkey::height, &h);
    // Render.Subrect.Dimensions belongs to Evaluate and can still describe the previous feature after a resize.
    p->Get(ngxkey::outWidth, &out_w);
    p->Get(ngxkey::outHeight, &out_h);

    if (w > 16384 || w < 20) w = 0;
    if (h > 16384 || h < 20) h = 0;
    if (out_w > 16384 || out_w < 20) out_w = 0;
    if (out_h > 16384 || out_h < 20) out_h = 0;

    if (w && h && out_w && out_h) {
        ow = std::max(w, out_w);
        oh = std::max(h, out_h);
        rw = std::min(w, out_w);
        rh = std::min(h, out_h);
    } else {
        rw = w ? w : out_w;
        rh = h ? h : out_h;
        ow = out_w ? out_w : rw;
        oh = out_h ? out_h : rh;
    }
}

struct RrCreateParams {
    uint32_t max_render_w = 0, max_render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    uint32_t flags = 0;
    int hw_depth = -1;
    int roughness_packed = -1;
};

RrCreateParams read_create_params(const NgxParams& params) {
    // Streamline can reuse the parameter table for settings queries while RR is initializing.
    RrCreateParams create;
    read_create_sizes(&params, create.max_render_w, create.max_render_h, create.output_w, create.output_h);
    int value = 0;
    if (params.Get(ngxkey::createFlags, &value) == kNgxOk)
        create.flags = uint32_t(value);
    if (params.Get(ngxkey::hwDepth, &value) == kNgxOk)
        create.hw_depth = value == kNgxDepthHw;
    if (params.Get(ngxkey::roughnessMode, &value) == kNgxOk)
        create.roughness_packed = value == kNgxRoughnessPacked;
    return create;
}

// Read per-frame render resolution matching OptiScaler's IFeature::GetRenderResolution.
void read_eval_render_size(const NgxParams* p, uint32_t max_rw, uint32_t max_rh, uint32_t& rw, uint32_t& rh) {
    rw = max_rw;
    rh = max_rh;
    if (!p) return;
    unsigned int sub_w = 0, sub_h = 0;
    if (p->Get(ngxkey::renderW, &sub_w) == kNgxOk &&
        p->Get(ngxkey::renderH, &sub_h) == kNgxOk &&
        sub_w > 0 && sub_h > 0) {
        rw = std::min(sub_w, max_rw);
        rh = std::min(sub_h, max_rh);
        return;
    }
    unsigned int w = 0, h = 0, out_w = 0, out_h = 0;
    if (p->Get(ngxkey::width, &w) == kNgxOk &&
        p->Get(ngxkey::height, &h) == kNgxOk && w > 0 && h > 0) {
        if (p->Get(ngxkey::outWidth, &out_w) == kNgxOk &&
            p->Get(ngxkey::outHeight, &out_h) == kNgxOk && out_w > 0 && out_h > 0) {
            const unsigned int cand_w = std::min(w, out_w);
            const unsigned int cand_h = std::min(h, out_h);
            rw = std::min(cand_w, max_rw);
            rh = std::min(cand_h, max_rh);
        } else if (w <= max_rw && h <= max_rh) {
            rw = w;
            rh = h;
        }
    }
}

enum class DepthKind { Unknown, Hardware, GameWritten };

DepthKind classify_d3d12_depth(ID3D12Resource* depth) {
    if (!depth) return DepthKind::Unknown;
    const D3D12_RESOURCE_DESC desc = depth->GetDesc();
    if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0) return DepthKind::Hardware;
    switch (desc.Format) {
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_D16_UNORM:
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
            return DepthKind::Hardware;
        default: break;
    }
    if ((desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) != 0)
        return DepthKind::GameWritten;
    return DepthKind::Unknown;
}

bool is_vk_depth_format(VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D16_UNORM_S8_UINT;
}

// ---- RR Feature Contexts (D3D12 & Vulkan) ----
constexpr unsigned int kRrHandleBase = 0x4F525200u;
std::atomic<unsigned int> g_next_rr_handle{kRrHandleBase};

struct RuntimeHolder {
    std::mutex mutex;
    void* ctx = nullptr;
};

struct RrContext {
    unsigned int handle_id = 0;
    NgxHandle* allocated_handle = nullptr;
    bool is_vk = false;
    ID3D12Device* d3d12_device = nullptr;
    ID3D12Device* native_d3d12_device = nullptr;
    VkDevice vk_device = VK_NULL_HANDLE;
    void* runtime_ctx = nullptr;
    std::shared_ptr<RuntimeHolder> holder = std::make_shared<RuntimeHolder>();
    uint32_t max_render_w = 0, max_render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    uint32_t create_flags = 0;
    bool has_ngx_depth_type = false;
    bool ngx_hw_depth = true;
    int roughness_packed = -1;
    int mode_applied = -1;
    uint64_t frame_count = 0;
    uint32_t unknown_streak = 0;
    ULONGLONG last_eval_tick = 0;
    bool guides_logged = false;
    int logged_hw_depth = -1;
    uint32_t ngx_log_count = 0;
    uint64_t ngx_log_sig = ~0ull;
    bool ready_logged = false;
    bool allow_split = false;
    OnrRrVkImage vk_images[24]{};
    int num_vk_images = 0;
};

std::mutex g_ctx_mutex;
std::unordered_map<unsigned int, std::unique_ptr<RrContext>> g_d3d12_rr;
std::unordered_map<unsigned int, std::unique_ptr<RrContext>> g_vk_rr;
std::atomic<int> g_ngx_hw_depth{-1};
std::atomic<int> g_ngx_roughness_packed{-1};

void apply_create_params(RrContext& ctx, const RrCreateParams& create) {
    ctx.max_render_w = create.max_render_w;
    ctx.max_render_h = create.max_render_h;
    ctx.output_w = create.output_w;
    ctx.output_h = create.output_h;
    ctx.create_flags = create.flags;
    if (create.hw_depth >= 0) g_ngx_hw_depth.store(create.hw_depth);
    const int hw_depth = create.hw_depth >= 0 ? create.hw_depth : g_ngx_hw_depth.load();
    ctx.has_ngx_depth_type = hw_depth >= 0;
    ctx.ngx_hw_depth = hw_depth != 0;
    if (create.roughness_packed >= 0) g_ngx_roughness_packed.store(create.roughness_packed);
    ctx.roughness_packed = create.roughness_packed >= 0 ? create.roughness_packed : g_ngx_roughness_packed.load();
}

void log_d3d12_ngx_inputs(RrContext& ctx, const NgxParams& params, const OnrRrFrame& frame) {
    if (ctx.ngx_log_count >= 16) return;

    struct KeyInfo {
        const char* name;
        bool ignored;
    };
    static constexpr KeyInfo kKeys[] = {
        {ngxkey::color, false},
        {ngxkey::output, false},
        {ngxkey::depth, false},
        {ngxkey::motionVectors, false},
        {ngxkey::diffuseAlbedo, false},
        {ngxkey::specularAlbedo, false},
        {ngxkey::normals, false},
        {ngxkey::roughness, false},
        {ngxkey::specHitDist, false},
        {ngxkey::specRayHit, false},
        {ngxkey::beforeParticles, false},
        {"DLSS.TransparencyLayer", false},
        {"DLSS.TransparencyLayerOpacity", false},
        {"DLSS.TransparencyLayerMvecs", false},
        {"DLSS.DisocclusionMask", false},
        {ngxkey::beforeFog, false},
        {ngxkey::sssGuide, false},
        {"DLSSD.ResponsivityMask", false},
        {ngxkey::beforeTransparency, false},
        {ngxkey::dofGuide, false},
        {ngxkey::specularMvec, false},
        {"RayTracingHitDistance", true},
        {"MotionVectorsReflection", true},
    };

    uint64_t sig = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            sig ^= (v >> (i * 8)) & 0xFFu;
            sig *= 1099511628211ull;
        }
    };

    std::string detail;
    int present_count = 0;
    for (size_t i = 0; i < std::size(kKeys); ++i) {
        ID3D12Resource* res = get_d3d12_res(params, kKeys[i].name, nullptr);
        if (!res) continue;
        ++present_count;
        const D3D12_RESOURCE_DESC d = res->GetDesc();
        mix(uint64_t(i + 1));
        mix(uint64_t(d.Width));
        mix(uint64_t(d.Height));
        mix(uint64_t(d.Format));
        mix(uint64_t(d.Flags));
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s%s=%p(%llux%u fmt=%d flags=0x%X)%s",
                      detail.empty() ? "" : ", ",
                      kKeys[i].name,
                      static_cast<void*>(res),
                      static_cast<unsigned long long>(d.Width),
                      static_cast<unsigned int>(d.Height),
                      static_cast<int>(d.Format),
                      static_cast<unsigned int>(d.Flags),
                      kKeys[i].ignored ? "[ignored]" : "");
        detail += buf;
    }

    if (sig == ctx.ngx_log_sig) return;
    ctx.ngx_log_sig = sig;
    ++ctx.ngx_log_count;
    log("[openrr] NGX D3D12 inputs (#%u, count=%d, render=%ux%u, jitter=(%.4f,%.4f), mv_scale=(%.4f,%.4f), sub_col=(%u,%u), sub_out=(%u,%u), flags=0x%X): %s",
        ctx.ngx_log_count, present_count,
        frame.render_width, frame.render_height,
        frame.jitter_x, frame.jitter_y,
        frame.mv_scale_x, frame.mv_scale_y,
        frame.color.x, frame.color.y,
        frame.output.x, frame.output.y,
        ctx.create_flags,
        detail.c_str());
    openrr::pe::flush_log();
}

bool fill_d3d12_frame(RrContext& ctx, const NgxParams& params, OnrRrFrame& frame) {
    const openrr::pe::Config cfg = openrr::pe::current_config();
    frame = {};
    frame.size = sizeof(frame);

    read_eval_render_size(&params, ctx.max_render_w, ctx.max_render_h, frame.render_width, frame.render_height);

    params.Get(ngxkey::jitterX, &frame.jitter_x);
    params.Get(ngxkey::jitterY, &frame.jitter_y);
    if (!std::isfinite(frame.jitter_x)) frame.jitter_x = 0.0f;
    if (!std::isfinite(frame.jitter_y)) frame.jitter_y = 0.0f;

    if (params.Get(ngxkey::mvScaleX, &frame.mv_scale_x) != kNgxOk ||
        !std::isfinite(frame.mv_scale_x) || frame.mv_scale_x == 0.0f)
        frame.mv_scale_x = 1.0f;
    if (params.Get(ngxkey::mvScaleY, &frame.mv_scale_y) != kNgxOk ||
        !std::isfinite(frame.mv_scale_y) || frame.mv_scale_y == 0.0f)
        frame.mv_scale_y = 1.0f;

    const bool depth_inverted = (ctx.create_flags & kNgxFlagDepthInverted) != 0;
    openrr::camera::ResolveCameraMatrices(params, depth_inverted, frame.world_to_view, frame.view_to_clip);

    const bool unreal = is_unreal_engine();
    const uint32_t read_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const uint32_t color_state = g_barrier_color >= 0
                                     ? uint32_t(g_barrier_color)
                                     : (g_game_colour_readable ? read_state : (unreal ? D3D12_RESOURCE_STATE_RENDER_TARGET : read_state));
    const uint32_t mv_state = g_barrier_mv >= 0
                                  ? uint32_t(g_barrier_mv)
                                  : (g_game_motion_readable ? read_state : (unreal ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : read_state));
    const uint32_t depth_state = g_barrier_depth >= 0 ? uint32_t(g_barrier_depth) : read_state;
    const uint32_t output_state = g_barrier_output >= 0 ? uint32_t(g_barrier_output) : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    auto tex = [&](const char* key, const char* bx, const char* by, uint32_t st) {
        OnrRrTexture t{};
        if (ID3D12Resource* r = get_d3d12_res(params, key, nullptr)) {
            t.resource = r;
            t.state = st;
            if (bx) params.Get(bx, &t.x);
            if (by) params.Get(by, &t.y);
        }
        return t;
    };

    // Exact NGX parameter keys & subrects matching OpenNrRrFeature_Dx12.cpp (nvngx_dlssd.dll 310.9.1).
    frame.color = tex(ngxkey::color,
                      ngxkey::colorX,
                      ngxkey::colorY, color_state);
    frame.diffuse_albedo = tex(ngxkey::diffuseAlbedo,
                               ngxkey::diffuseAlbedoX,
                               ngxkey::diffuseAlbedoY, read_state);
    frame.specular_albedo = tex(ngxkey::specularAlbedo,
                                ngxkey::specularAlbedoX,
                                ngxkey::specularAlbedoY, read_state);
    frame.normals = tex(ngxkey::normals,
                        ngxkey::normalsX,
                        ngxkey::normalsY, read_state);
    frame.roughness = tex(ngxkey::roughness,
                          ngxkey::roughnessX,
                          ngxkey::roughnessY, read_state);
    frame.depth = tex(ngxkey::depth,
                      ngxkey::depthX,
                      ngxkey::depthY, depth_state);
    frame.motion = tex(ngxkey::motionVectors,
                       ngxkey::mvX,
                       ngxkey::mvY, mv_state);
    frame.specular_hit_distance = tex(ngxkey::specHitDist,
                                      ngxkey::specHitDistX,
                                      ngxkey::specHitDistY, read_state);
    frame.specular_ray_direction_hit_distance = tex(ngxkey::specRayHit,
                                                    ngxkey::specRayHitX,
                                                    ngxkey::specRayHitY, read_state);
    frame.output = tex(ngxkey::output,
                       ngxkey::outputX,
                       ngxkey::outputY, output_state);

    frame.transparency_layer = tex(ngxkey::beforeParticles,
                                   "DLSS.TransparencyLayer.Subrect.Base.X",
                                   "DLSS.TransparencyLayer.Subrect.Base.Y", read_state);
    if (!frame.transparency_layer.resource)
        frame.transparency_layer = tex("DLSS.TransparencyLayer",
                                       "DLSS.TransparencyLayer.Subrect.Base.X",
                                       "DLSS.TransparencyLayer.Subrect.Base.Y", read_state);
    frame.transparency_opacity = tex("DLSS.TransparencyLayerOpacity",
                                     "DLSS.TransparencyLayerOpacity.Subrect.Base.X",
                                     "DLSS.TransparencyLayerOpacity.Subrect.Base.Y", read_state);
    frame.disocclusion_mask = tex("DLSS.DisocclusionMask",
                                  "DLSS.DisocclusionMask.Subrect.Base.X",
                                  "DLSS.DisocclusionMask.Subrect.Base.Y", read_state);
    frame.sss_guide = tex(ngxkey::beforeFog, nullptr, nullptr, read_state);
    if (!frame.sss_guide.resource)
        frame.sss_guide = tex(ngxkey::sssGuide, nullptr, nullptr, read_state);
    frame.sss_guide.x = frame.color.x;
    frame.sss_guide.y = frame.color.y;

    frame.responsivity_mask = tex("DLSSD.ResponsivityMask",
                                  "DLSSD.ResponsivityMask.Subrect.Base.X",
                                  "DLSSD.ResponsivityMask.Subrect.Base.Y", read_state);
    frame.color_before_transparency = tex(ngxkey::beforeTransparency, nullptr, nullptr, read_state);
    frame.color_before_transparency.x = frame.color.x;
    frame.color_before_transparency.y = frame.color.y;

    frame.depth_of_field_guide = tex(ngxkey::dofGuide, nullptr, nullptr, read_state);
    frame.depth_of_field_guide.x = frame.color.x;
    frame.depth_of_field_guide.y = frame.color.y;

    frame.specular_motion = tex(ngxkey::specularMvec, nullptr, nullptr, read_state);
    frame.specular_motion.x = frame.motion.x;
    frame.specular_motion.y = frame.motion.y;

    frame.transparency_motion = tex("DLSS.TransparencyLayerMvecs",
                                    "DLSS.TransparencyLayerMvecs.Subrect.Base.X",
                                    "DLSS.TransparencyLayerMvecs.Subrect.Base.Y", read_state);

    frame.disocclusion_mask_scale = cfg.disocclusion_mask_scale > 0.0f ? cfg.disocclusion_mask_scale : 1.0f;
    if (!cfg.use_disocclusion_mask) frame.disocclusion_mask = {};
    if (!cfg.use_sss_guide) frame.sss_guide = {};
    if (!cfg.use_responsivity_mask) frame.responsivity_mask = {};
    if (!cfg.use_color_before_transparency) frame.color_before_transparency = {};
    if (!cfg.use_depth_of_field_guide) frame.depth_of_field_guide = {};
    if (!cfg.use_reflection_motion_vectors) frame.specular_motion = {};
    if (!cfg.use_layer_opacity_and_motion) frame.transparency_opacity = frame.transparency_motion = {};

    log_d3d12_ngx_inputs(ctx, params, frame);

    if (!frame.color.resource || !frame.depth.resource || !frame.motion.resource || !frame.output.resource) {
        log("[openrr] D3D12 evaluate missing required resource (color=%p depth=%p motion=%p output=%p)",
            frame.color.resource, frame.depth.resource, frame.motion.resource, frame.output.resource);
        return false;
    }

    // dynamic resolution past the size the game created with (DLSS takes any up to the output's)
    unsigned int sub_w = 0, sub_h = 0;
    if (params.Get(ngxkey::renderW, &sub_w) == kNgxOk && params.Get(ngxkey::renderH, &sub_h) == kNgxOk &&
        (sub_w > ctx.max_render_w || sub_h > ctx.max_render_h) && sub_w <= ctx.output_w && sub_h <= ctx.output_h) {
        const D3D12_RESOURCE_DESC cd = static_cast<ID3D12Resource*>(frame.color.resource)->GetDesc();
        if (sub_w <= cd.Width && sub_h <= cd.Height) frame.render_width = sub_w, frame.render_height = sub_h;
    }

    if (!ctx.guides_logged) {
        ctx.guides_logged = true;
        log("[openrr] guides diffuse_albedo=%d specular_albedo=%d normals=%d roughness=%d hit=%d dir_hit=%d(not read) tl=%d tl_op=%d tl_mv=%d dm=%d sss=%d resp=%d cbt=%d dof=%d smv=%d",
            int(frame.diffuse_albedo.resource != nullptr), int(frame.specular_albedo.resource != nullptr),
            int(frame.normals.resource != nullptr), int(frame.roughness.resource != nullptr),
            int(frame.specular_hit_distance.resource != nullptr), int(frame.specular_ray_direction_hit_distance.resource != nullptr),
            int(frame.transparency_layer.resource != nullptr), int(frame.transparency_opacity.resource != nullptr),
            int(frame.transparency_motion.resource != nullptr), int(frame.disocclusion_mask.resource != nullptr),
            int(frame.sss_guide.resource != nullptr), int(frame.responsivity_mask.resource != nullptr),
            int(frame.color_before_transparency.resource != nullptr), int(frame.depth_of_field_guide.resource != nullptr),
            int(frame.specular_motion.resource != nullptr));
    }

    int rough_mode = -1;
    if (params.Get(ngxkey::roughnessMode, &rough_mode) == kNgxOk) {
        ctx.roughness_packed = (rough_mode == kNgxRoughnessPacked) ? 1 : 0;
    } else if (ctx.roughness_packed < 0) {
        ctx.roughness_packed = frame.roughness.resource == nullptr ? 1 : 0;
    }

    int depth_type = -1;
    if (params.Get(ngxkey::hwDepth, &depth_type) == kNgxOk) {
        ctx.has_ngx_depth_type = true;
        ctx.ngx_hw_depth = (depth_type == kNgxDepthHw);
    }

    bool hw_depth = true;
    const DepthKind dkind = classify_d3d12_depth(static_cast<ID3D12Resource*>(frame.depth.resource));
    if (cfg.hardware_depth.has_value()) hw_depth = cfg.hardware_depth.value();
    else if (dkind == DepthKind::Hardware) hw_depth = true;
    else if (ctx.has_ngx_depth_type) hw_depth = ctx.ngx_hw_depth;
    else hw_depth = (dkind != DepthKind::GameWritten);

    if (int(hw_depth) != ctx.logged_hw_depth) {
        ctx.logged_hw_depth = int(hw_depth);
        log("[openrr] depth is %s (%s), %s",
            hw_depth ? "hardware" : "linear",
            ctx.has_ngx_depth_type ? (ctx.ngx_hw_depth ? "NGX says hardware" : "NGX says linear") : "NGX says nothing",
            depth_inverted ? "reversed Z" : "standard Z");
    }

    const ULONGLONG now_tick = GetTickCount64();
    const bool stale_history = ctx.last_eval_tick != 0 && (now_tick - ctx.last_eval_tick) > 250;
    ctx.last_eval_tick = now_tick;

    uint32_t reset = 0;
    if ((params.Get(ngxkey::reset, &reset) == kNgxOk && reset != 0) || stale_history)
        frame.flags |= ONR_RR_FRAME_RESET;
    if (hw_depth) frame.flags |= ONR_RR_FRAME_HW_DEPTH;
    if (depth_inverted) frame.flags |= ONR_RR_FRAME_DEPTH_INVERTED;
    if ((ctx.create_flags & kNgxFlagMvJittered) != 0) frame.flags |= ONR_RR_FRAME_MV_JITTERED;
    if (ctx.roughness_packed == 1) frame.flags |= ONR_RR_FRAME_ROUGHNESS_PACKED;
    if (cfg.invert_disocclusion_mask) frame.flags |= ONR_RR_FRAME_DM_INVERT;
    if (cfg.clamp_disocclusion_mask) frame.flags |= ONR_RR_FRAME_DM_CLAMP;

    return true;
}

bool fill_vk_frame(RrContext& ctx, const NgxParams& params, OnrRrFrame& frame) {
    const openrr::pe::Config cfg = openrr::pe::current_config();
    frame = {};
    frame.size = sizeof(frame);
    ctx.num_vk_images = 0;

    read_eval_render_size(&params, ctx.max_render_w, ctx.max_render_h, frame.render_width, frame.render_height);

    params.Get(ngxkey::jitterX, &frame.jitter_x);
    params.Get(ngxkey::jitterY, &frame.jitter_y);
    if (!std::isfinite(frame.jitter_x)) frame.jitter_x = 0.0f;
    if (!std::isfinite(frame.jitter_y)) frame.jitter_y = 0.0f;

    if (params.Get(ngxkey::mvScaleX, &frame.mv_scale_x) != kNgxOk ||
        !std::isfinite(frame.mv_scale_x) || frame.mv_scale_x == 0.0f)
        frame.mv_scale_x = 1.0f;
    if (params.Get(ngxkey::mvScaleY, &frame.mv_scale_y) != kNgxOk ||
        !std::isfinite(frame.mv_scale_y) || frame.mv_scale_y == 0.0f)
        frame.mv_scale_y = 1.0f;

    const bool depth_inverted = (ctx.create_flags & kNgxFlagDepthInverted) != 0;
    openrr::camera::ResolveCameraMatrices(params, depth_inverted, frame.world_to_view, frame.view_to_clip);

    const uint32_t read_layout = (cfg.vk_input_layout == "general")
                                     ? VK_IMAGE_LAYOUT_GENERAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const uint32_t output_layout = VK_IMAGE_LAYOUT_GENERAL;

    auto tex = [&](const char* key, const char* bx, const char* by, uint32_t layout) {
        OnrRrTexture t{};
        NgxVkResource* res = get_vk_res(params, key, nullptr);
        if (!res || res->kind != kNgxVkImageView ||
            !res->res.view.image || ctx.num_vk_images >= int(std::size(ctx.vk_images)))
            return t;
        const auto& v = res->res.view;
        OnrRrVkImage& img = ctx.vk_images[ctx.num_vk_images++];
        // NgxVkResource carries only ImageViewInfo + bool ReadWrite (no VkImageUsageFlags).
        // NVIDIA's SDK defines ReadWrite for STORAGE capability on the associated VkImage and assumes
        // output views passed to NGX allow storage imageStore without VkImageViewUsageCreateInfo stripping it.
        img = {reinterpret_cast<uint64_t>(v.image),
               reinterpret_cast<uint64_t>(v.view),
               uint32_t(v.format),
               v.width,
               v.height,
               v.range.base_mip,
               v.range.base_layer,
               uint32_t(VK_IMAGE_USAGE_SAMPLED_BIT | (res->rw ? VK_IMAGE_USAGE_STORAGE_BIT : 0))};
        t.resource = &img;
        t.state = layout;
        if (bx) params.Get(bx, &t.x);
        if (by) params.Get(by, &t.y);
        return t;
    };

    frame.color = tex(ngxkey::color,
                      ngxkey::colorX,
                      ngxkey::colorY, read_layout);
    frame.diffuse_albedo = tex(ngxkey::diffuseAlbedo,
                               ngxkey::diffuseAlbedoX,
                               ngxkey::diffuseAlbedoY, read_layout);
    frame.specular_albedo = tex(ngxkey::specularAlbedo,
                                ngxkey::specularAlbedoX,
                                ngxkey::specularAlbedoY, read_layout);
    frame.normals = tex(ngxkey::normals,
                        ngxkey::normalsX,
                        ngxkey::normalsY, read_layout);
    frame.roughness = tex(ngxkey::roughness,
                          ngxkey::roughnessX,
                          ngxkey::roughnessY, read_layout);
    frame.depth = tex(ngxkey::depth,
                      ngxkey::depthX,
                      ngxkey::depthY, read_layout);
    frame.motion = tex(ngxkey::motionVectors,
                       ngxkey::mvX,
                       ngxkey::mvY, read_layout);
    frame.specular_hit_distance = tex(ngxkey::specHitDist,
                                      ngxkey::specHitDistX,
                                      ngxkey::specHitDistY, read_layout);
    frame.specular_ray_direction_hit_distance = tex(ngxkey::specRayHit,
                                                    ngxkey::specRayHitX,
                                                    ngxkey::specRayHitY, read_layout);
    frame.output = tex(ngxkey::output,
                       ngxkey::outputX,
                       ngxkey::outputY, output_layout);

    frame.transparency_layer = tex(ngxkey::beforeParticles,
                                   "DLSS.TransparencyLayer.Subrect.Base.X",
                                   "DLSS.TransparencyLayer.Subrect.Base.Y", read_layout);
    if (!frame.transparency_layer.resource)
        frame.transparency_layer = tex("DLSS.TransparencyLayer",
                                       "DLSS.TransparencyLayer.Subrect.Base.X",
                                       "DLSS.TransparencyLayer.Subrect.Base.Y", read_layout);
    frame.transparency_opacity = tex("DLSS.TransparencyLayerOpacity",
                                     "DLSS.TransparencyLayerOpacity.Subrect.Base.X",
                                     "DLSS.TransparencyLayerOpacity.Subrect.Base.Y", read_layout);
    frame.disocclusion_mask = tex("DLSS.DisocclusionMask",
                                  "DLSS.DisocclusionMask.Subrect.Base.X",
                                  "DLSS.DisocclusionMask.Subrect.Base.Y", read_layout);
    frame.sss_guide = tex(ngxkey::beforeFog, nullptr, nullptr, read_layout);
    if (!frame.sss_guide.resource)
        frame.sss_guide = tex(ngxkey::sssGuide, nullptr, nullptr, read_layout);
    frame.sss_guide.x = frame.color.x;
    frame.sss_guide.y = frame.color.y;

    frame.responsivity_mask = tex("DLSSD.ResponsivityMask",
                                  "DLSSD.ResponsivityMask.Subrect.Base.X",
                                  "DLSSD.ResponsivityMask.Subrect.Base.Y", read_layout);
    frame.color_before_transparency = tex(ngxkey::beforeTransparency, nullptr, nullptr, read_layout);
    frame.color_before_transparency.x = frame.color.x;
    frame.color_before_transparency.y = frame.color.y;

    frame.depth_of_field_guide = tex(ngxkey::dofGuide, nullptr, nullptr, read_layout);
    frame.depth_of_field_guide.x = frame.color.x;
    frame.depth_of_field_guide.y = frame.color.y;

    frame.specular_motion = tex(ngxkey::specularMvec, nullptr, nullptr, read_layout);
    frame.specular_motion.x = frame.motion.x;
    frame.specular_motion.y = frame.motion.y;

    frame.transparency_motion = tex("DLSS.TransparencyLayerMvecs",
                                    "DLSS.TransparencyLayerMvecs.Subrect.Base.X",
                                    "DLSS.TransparencyLayerMvecs.Subrect.Base.Y", read_layout);

    frame.disocclusion_mask_scale = cfg.disocclusion_mask_scale > 0.0f ? cfg.disocclusion_mask_scale : 1.0f;
    if (!cfg.use_disocclusion_mask) frame.disocclusion_mask = {};
    if (!cfg.use_sss_guide) frame.sss_guide = {};
    if (!cfg.use_responsivity_mask) frame.responsivity_mask = {};
    if (!cfg.use_color_before_transparency) frame.color_before_transparency = {};
    if (!cfg.use_depth_of_field_guide) frame.depth_of_field_guide = {};
    if (!cfg.use_reflection_motion_vectors) frame.specular_motion = {};
    if (!cfg.use_layer_opacity_and_motion) frame.transparency_opacity = frame.transparency_motion = {};

    if (!frame.color.resource || !frame.depth.resource || !frame.motion.resource || !frame.output.resource) {
        log("[openrr] Vulkan evaluate missing required resource");
        return false;
    }

    int rough_mode = -1;
    if (params.Get(ngxkey::roughnessMode, &rough_mode) == kNgxOk) {
        ctx.roughness_packed = (rough_mode == kNgxRoughnessPacked) ? 1 : 0;
    } else if (ctx.roughness_packed < 0) {
        ctx.roughness_packed = frame.roughness.resource == nullptr ? 1 : 0;
    }

    int depth_type = -1;
    if (params.Get(ngxkey::hwDepth, &depth_type) == kNgxOk) {
        ctx.has_ngx_depth_type = true;
        ctx.ngx_hw_depth = (depth_type == kNgxDepthHw);
    }

    const auto* depth_img = static_cast<const OnrRrVkImage*>(frame.depth.resource);
    bool hw_depth = true;
    if (cfg.hardware_depth.has_value()) hw_depth = cfg.hardware_depth.value();
    else if (is_vk_depth_format(VkFormat(depth_img->format))) hw_depth = true;
    else if (ctx.has_ngx_depth_type) hw_depth = ctx.ngx_hw_depth;

    const ULONGLONG now_tick_vk = GetTickCount64();
    const bool stale_history_vk = ctx.last_eval_tick != 0 && (now_tick_vk - ctx.last_eval_tick) > 250;
    ctx.last_eval_tick = now_tick_vk;

    uint32_t reset = 0;
    if ((params.Get(ngxkey::reset, &reset) == kNgxOk && reset != 0) || stale_history_vk)
        frame.flags |= ONR_RR_FRAME_RESET;
    if (hw_depth) frame.flags |= ONR_RR_FRAME_HW_DEPTH;
    if (depth_inverted) frame.flags |= ONR_RR_FRAME_DEPTH_INVERTED;
    if ((ctx.create_flags & kNgxFlagMvJittered) != 0) frame.flags |= ONR_RR_FRAME_MV_JITTERED;
    if (ctx.roughness_packed == 1) frame.flags |= ONR_RR_FRAME_ROUGHNESS_PACKED;
    if (cfg.invert_disocclusion_mask) frame.flags |= ONR_RR_FRAME_DM_INVERT;
    if (cfg.clamp_disocclusion_mask) frame.flags |= ONR_RR_FRAME_DM_CLAMP;

    return true;
}

void update_status_from_context(const RrContext& ctx) {
    OnrRrInfo info{};
    info.size = sizeof(info);
    if (g_api.GetInfo(ctx.runtime_ctx, &info) != ONR_RR_OK) return;

    if (info.state == ONR_RR_STATE_FAILED) {
        block_session(std::string("runtime failed: ") + info.message);
    }

    openrr::pe::control::Status st{};
    st.route = ctx.is_vk ? 2u : 1u;
    st.rr_active = true;
    st.state = info.state;
    st.backend = info.backend;
    st.fast_mode = uint32_t(OnrRrGetFastMode(ctx.runtime_ctx));
    st.frames = info.frames;
    st.gpu_ms_last = info.gpu_ms_last;
    st.gpu_ms_average = info.gpu_ms_average;
    OnrRrGetGpuTiming(ctx.runtime_ctx, &st.gpu_raw_last, &st.gpu_raw_p50, &st.gpu_raw_p95, &st.gpu_ms_last, &st.gpu_ms_average);
    st.render_width = info.render_width ? info.render_width : ctx.max_render_w;
    st.render_height = info.render_height ? info.render_height : ctx.max_render_h;
    st.output_width = info.output_width ? info.output_width : ctx.output_w;
    st.output_height = info.output_height ? info.output_height : ctx.output_h;
    st.coexist_mochi = coexist_mochi_detected();
    if (info.backend == ONR_RR_BACKEND_D3D12) {
        OnrRrDirectStatus ds{};
        ds.size = sizeof(ds);
        if (OnrRrGetDirectStatus(ctx.runtime_ctx, &ds) == ONR_RR_OK && ds.sampler_ok == 0) {
            st.sampler_fallback = true;
            st.sampler_fallback_reason = ds.fallback_sampler;
        }
    }
    st.weights_source = info.weights_source;
    st.message = info.message;
    st.backend_message = info.backend_message;
    if (info.size >= ONR_RR_INFO_SIZE_V2 + sizeof(info.compiler)) {
        st.compiler = info.compiler;
        st.compiler_message = info.compiler_message;
    }
    openrr::pe::control::report(st);
}

// ---- Native OptiScaler DLSSD Provider (OptiProvider_Dlssd) ----
void sync_watchdog_rr_active_locked() {
    openrr::pe::watchdog::set_rr_active(!g_d3d12_rr.empty() || !g_vk_rr.empty());
}

void on_d3d12_device_seen(ID3D12Device* dev) {
    ensure_cmd_sig_hook(dev);
    ensure_deferred_init();
    if (!dev) return;
    ComPtrHold<ID3D12Device> ndev{onr::unwrap_d3d12_device(dev, /*allow_heap_fallback=*/false)};
    const bool is_vkd3d = openrr::pe::vkd3d::is_vkd3d_device(dev) ||
                          (ndev.p && ndev.p != dev && openrr::pe::vkd3d::is_vkd3d_device(ndev.p));
    if (is_vkd3d) rr_vk_use_loader(0);
    const LUID luid = dev->GetAdapterLuid();
    uint64_t luid_bits = 0;
    std::memcpy(&luid_bits, &luid, sizeof(luid));
    g_last_d3d12_luid_bits.store(luid_bits, std::memory_order_release);
    g_has_d3d12_luid.store(true, std::memory_order_release);
    if (check_usable(&luid)) {
        const openrr::pe::Config cfg = openrr::pe::current_config();
        if (!is_vkd3d && cfg.backend == "vulkan" && split_allowed_by_config()) {
            ensure_allocator_reset_hook(dev);
        } else if (!is_vkd3d) {
            ensure_direct_state_hooks(dev, nullptr);
        }
    }
}

NgxResult provider_d3d12_init_impl(ID3D12Device* dev, const NgxCommonInfo* info) {
    note_feature_common_info(info);
    on_d3d12_device_seen(dev);
    if (!dev) return kNgxFailInvalidParameter;
    const LUID luid = dev->GetAdapterLuid();
    if (!check_usable(&luid)) {
        return kNgxFailFeatureNotSupported;
    }
    return kNgxOk;
}

NgxResult RR_NGX_MSABI provider_d3d12_init(unsigned long long, const wchar_t*, ID3D12Device* dev,
                                                  const NgxCommonInfo* info, NgxVersion) {
    try { return provider_d3d12_init_impl(dev, info); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_init_ext(unsigned long long, const wchar_t*, ID3D12Device* dev,
                                                      NgxVersion, const void*) {
    // the last argument is opaque: an NVSDK_NGX_Parameter* on current OptiScaler, never a FeatureCommonInfo
    try { return provider_d3d12_init_impl(dev, nullptr); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_populate_params(NgxParams* params) {
    try {
        ensure_deferred_init();
        if (!params) return kNgxFailInvalidParameter;
        if (!d3d12_rr_capable()) {
            params->Set(ngxkey::rrAvailable, 0);
            params->Set(ngxkey::rrInitResult,
                        static_cast<int>(kNgxFailFeatureNotSupported));
            return kNgxFailFeatureNotSupported;
        }
        params->Set(ngxkey::rrAvailable, 1);
        params->Set(ngxkey::rrNeedsDriver, 0);
        params->Set(ngxkey::rrInitResult, 1);
        populate_dlssd_callbacks(params);
        return kNgxOk;
    } catch (...) {
        return kNgxFail;
    }
}

NgxResult RR_NGX_MSABI provider_d3d12_get_feat_req(IDXGIAdapter* adapter,
                                                          const NgxDiscoveryInfo* info,
                                                          NgxRequirement* out) {
    try {
        ensure_deferred_init();
        if (!info || !out) return kNgxFailInvalidParameter;
        note_feature_common_info(info->common);
        if (info->feature != kNgxFeatureRayReconstruction) {
            out->supported = kNgxSupportAdapterUnsupported;
            return kNgxFailFeatureNotSupported;
        }
        LUID luid{};
        const LUID* p_luid = nullptr;
        if (adapter) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                luid = desc.AdapterLuid;
                p_luid = &luid;
            }
        }
        if (p_luid ? check_usable(p_luid) : d3d12_rr_capable()) {
            out->supported = kNgxSupportSupported;
            out->min_arch = 0;
            std::snprintf(out->min_os, sizeof(out->min_os), "10.0.10240.16384");
            return kNgxOk;
        }
        out->supported = kNgxSupportAdapterUnsupported;
        return kNgxFailFeatureNotSupported;
    } catch (...) {
        return kNgxFail;
    }
}

NgxResult RR_NGX_MSABI provider_d3d12_get_scratch(NgxFeature feat, const NgxParams*,
                                                         size_t* out) {
    if (!out) return kNgxFailInvalidParameter;
    if (feat != kNgxFeatureRayReconstruction) return kNgxFailFeatureNotSupported;
    *out = 0;
    return kNgxOk;
}

NgxResult create_d3d12_rr(ID3D12GraphicsCommandList* cmd, NgxFeature feature,
                                 NgxParams* params, NgxHandle** out) {
    if (feature != kNgxFeatureRayReconstruction) {
        return kNgxFailFeatureNotSupported;
    }
    if (!cmd || !params || !out) return kNgxFailInvalidParameter;
    const RrCreateParams create = read_create_params(*params);
    ensure_deferred_init();

    ID3D12Device* dev = nullptr;
    if (FAILED(cmd->GetDevice(IID_PPV_ARGS(&dev))) || !dev) {
        return kNgxFailUnableToInitializeFeature;
    }
    ComPtrHold<ID3D12Device> hold{dev};
    on_d3d12_device_seen(dev);

    const LUID luid = dev->GetAdapterLuid();
    if (!check_usable(&luid)) {
        return kNgxFailFeatureNotSupported;
    }

    const openrr::pe::Config cfg = openrr::pe::current_config();

    // Re-probe mochi coexistence at Create time in case dlssnr-amd-loadlate.asi finished loading.
    const bool mochi = probe_coexist_mochi();
    ComPtrHold<ID3D12Device> ndev{onr::unwrap_d3d12_device(dev, /*allow_heap_fallback=*/false)};
    ID3D12Device* vkd3d_dev =
        openrr::pe::vkd3d::is_vkd3d_device(dev)
            ? dev
            : (ndev.p && ndev.p != dev && openrr::pe::vkd3d::is_vkd3d_device(ndev.p) ? ndev.p : nullptr);
    const bool is_vkd3d = (vkd3d_dev != nullptr);

    // Only install command-list split hooks when the Vulkan interop bridge is requested or needed as
    // fallback; D3D12 Direct records straight into the game's list without splitting,
    // and vkd3d-proton always uses RecordVk interop directly.
    const bool want_vulkan = !is_vkd3d && cfg.backend == "vulkan" && split_allowed_by_config();
    bool fallback_vulkan = false;
    if (want_vulkan) {
        ensure_allocator_reset_hook(dev);
        std::string why;
        openrr::pe::split::prepare(cmd, &why);
        if (openrr::pe::split::disabled()) {
            log("[openrr] D3D12 CreateFeature: Vulkan bridge requested but command-list split unavailable (%s)",
                why.c_str());
            return kNgxFailFeatureNotSupported;
        }
    } else if (!is_vkd3d) {
        if (!ensure_direct_state_hooks(dev, cmd)) {
            if (cfg.backend == "auto" && split_allowed_by_config()) {
                ensure_allocator_reset_hook(dev);
                std::string why;
                openrr::pe::split::prepare(cmd, &why);
                if (!openrr::pe::split::disabled()) {
                    fallback_vulkan = true;
                    log("[openrr] D3D12 Direct state hooks unavailable; falling back to Vulkan interop bridge");
                } else {
                    log("[openrr] D3D12 Direct state hooks unavailable and Vulkan bridge split failed (%s); "
                        "Ray Reconstruction unavailable in this session", why.c_str());
                    return kNgxFailFeatureNotSupported;
                }
            } else {
                log("[openrr] D3D12 Direct state hooks unavailable%s; Ray Reconstruction unavailable in this session",
                    (mochi && cfg.coexist_split != "off")
                        ? " (dlssnr-amd coexistence keeps split off under Backend = auto; set Backend = vulkan to try the bridge)"
                        : "");
                return kNgxFailFeatureNotSupported;
            }
        }
    }

    auto ctx = std::make_unique<RrContext>();
    ctx->is_vk = false;
    ctx->d3d12_device = dev;
    ctx->native_d3d12_device = ndev.p;

    if (!create.max_render_w || !create.max_render_h) {
        log("[openrr] D3D12 CreateFeature: invalid dimensions (%ux%u)", create.max_render_w, create.max_render_h);
        return kNgxFailInvalidParameter;
    }
    apply_create_params(*ctx, create);

    const std::wstring data_dir = resolve_data_dir();
    const std::wstring log_path = resolve_log_path();
    std::wstring dlssd;
    {
        std::lock_guard<std::mutex> lock(g_rt_mutex);
        dlssd = g_dlssd_path;
    }

    std::shared_ptr<openrr::pe::vkd3d::InteropSession> vkd3d_session;
    OnrRrVkDevice vkd_info{};
    if (is_vkd3d) {
        auto sess = std::make_shared<openrr::pe::vkd3d::InteropSession>();
        std::string vkd3d_why;
        if (!openrr::pe::vkd3d::probe_and_open(vkd3d_dev, *sess, vkd3d_why)) {
            log("[openrr] vkd3d-proton interop unavailable: %s", vkd3d_why.c_str());
            block_session("vkd3d-proton interop unavailable: " + vkd3d_why);
            return kNgxFailUnableToInitializeFeature;
        }
        vkd_info = {sizeof(vkd_info), sess->api_version, sess->instance, sess->physical, sess->device,
                    sess->queue_family, sess->queue_index};
        vkd3d_session = std::move(sess);
    }

    // Coexistence rule: when dlssnr-amd*.asi is loaded, Backend=auto chooses D3D12 Direct (no split).
    // An explicit Backend=vulkan (unless CoexistSplit=off) or an auto fallback when Direct hooks failed uses Vulkan.
    uint32_t backend_choice = ONR_RR_BACKEND_CHOICE_AUTO;
    if (want_vulkan || fallback_vulkan) {
        backend_choice = ONR_RR_BACKEND_CHOICE_VULKAN;
    } else if (cfg.backend == "d3d12" || mochi || cfg.coexist_split == "off") {
        backend_choice = ONR_RR_BACKEND_CHOICE_D3D12;
    }

    OnrRrCreateInfo ci{};
    ci.size = sizeof(ci);
    ci.mode = ONR_RR_MODE_FAST;
    ci.d3d12_device = vkd3d_session ? nullptr : dev;
    ci.max_render_width = ctx->max_render_w;
    ci.max_render_height = ctx->max_render_h;
    ci.output_width = ctx->output_w;
    ci.output_height = ctx->output_h;
    ci.dlssd_path = dlssd.c_str();
    ci.data_dir = data_dir.c_str();
    ci.log_path = log_path.c_str();
    ci.backend = vkd3d_session ? uint32_t(ONR_RR_BACKEND_CHOICE_AUTO) : backend_choice;
    ci.vk_device = vkd3d_session ? &vkd_info : nullptr;
    ci.compiler = cfg.compiler;

    openrr::pe::vulkan_entry_points();
    {
        onr::CaptureConfig cap_cfg{};
        cap_cfg.enabled = cfg.capture_enabled;
        cap_cfg.dir = cfg.capture_dir;
        cap_cfg.frames = cfg.capture_frames;
        cap_cfg.ref_mode = cfg.capture_ref;
        onr::set_capture_config(cap_cfg);
        if (cap_cfg.enabled) {
            const std::string resolved = onr::resolve_capture_dir(cap_cfg.dir);
            log("[openrr] [Debug] diagnostic capture armed (hotkey=Pause or ONR_RR_CAPTURE_KEY, dir=%s, frames=%d, ref=%d)",
                resolved.c_str(), cap_cfg.frames, cap_cfg.ref_mode);
        }
    }
    int32_t rc = ONR_RR_FAILED;
    {
        InternalVkScope vk_scope;
        ++t_in_openrr_record;
        rc = g_api.Create(&ci, &ctx->runtime_ctx);
        --t_in_openrr_record;
    }
    if (rc != ONR_RR_OK || !ctx->runtime_ctx) {
        const std::string err = runtime_last_error();
        log("[openrr] D3D12 Create failed (rc=%d): %s", rc, err.c_str());
        // E_OUTOFMEMORY is of the moment, not of the session
        if (err.find("(0x8007000e)") == std::string::npos) block_session("Create failed: " + err);
        return kNgxFailUnableToInitializeFeature;
    }
    struct CreateCleanup {
        RrContext* ctx;
        bool committed = false;
        ~CreateCleanup() {
            if (!committed && ctx) {
                if (ctx->runtime_ctx) {
                    InternalVkScope vk_scope;
                    g_api.Destroy(ctx->runtime_ctx);
                    ctx->runtime_ctx = nullptr;
                }
                if (ctx->holder) ctx->holder->ctx = nullptr;
                if (ctx->allocated_handle) {
                    delete ctx->allocated_handle;
                    ctx->allocated_handle = nullptr;
                }
            }
        }
    } cleanup{ctx.get()};
    ctx->holder->ctx = ctx->runtime_ctx;

    ctx->mode_applied = cfg.mode;
    OnrRrSetFastMode(ctx->runtime_ctx, cfg.mode);

    const unsigned int id = g_next_rr_handle.fetch_add(1);
    ctx->handle_id = id;
    if (*out == nullptr) {
        ctx->allocated_handle = new NgxHandle{id};
    }

    uint32_t running_be = ONR_RR_BACKEND_D3D12;
    if (g_api4.GetBackend) g_api4.GetBackend(ctx->runtime_ctx, &running_be);
    if (!vkd3d_session && running_be == ONR_RR_BACKEND_VULKAN) {
        if (!split_allowed_by_config()) {
            log("[openrr] D3D12 CreateFeature: Vulkan bridge selected but command-list split is disallowed by config/coexistence");
            return kNgxFailFeatureNotSupported;
        }
        ensure_allocator_reset_hook(dev);
        std::string why;
        openrr::pe::split::prepare(cmd, &why);
        if (openrr::pe::split::disabled()) {
            log("[openrr] D3D12 CreateFeature: Vulkan bridge selected but command-list split unavailable (%s)",
                why.c_str());
            return kNgxFailFeatureNotSupported;
        }
        ctx->allow_split = true;
    }

    log("[openrr] D3D12 Ray Reconstruction feature created (handle=0x%X, render=%ux%u -> output=%ux%u, backend=%s, coexist_mochi=%s)",
        id, ctx->max_render_w, ctx->max_render_h, ctx->output_w, ctx->output_h,
        vkd3d_session ? "vkd3d-proton Vulkan Host"
                      : (running_be == ONR_RR_BACKEND_D3D12 ? "D3D12 Direct" : "Vulkan Bridge"),
        mochi ? "yes" : "no");

    update_status_from_context(*ctx);
    NgxHandle* allocated_out = ctx->allocated_handle;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        if (vkd3d_session) g_vkd3d_sessions[id] = std::move(vkd3d_session);
        g_d3d12_rr[id] = std::move(ctx);
        sync_watchdog_rr_active_locked();
    }
    cleanup.committed = true;
    if (allocated_out) {
        *out = allocated_out;
    } else {
        (*out)->id = id;
    }
    return kNgxOk;
}

std::atomic<uint64_t> g_d3d_skipped_frames{0};

NgxResult evaluate_vkd3d_interop_rr(ID3D12GraphicsCommandList* cmd, NgxParams* params,
                                           RrContext& ctx, openrr::pe::vkd3d::InteropSession& session,
                                           std::unique_lock<std::mutex> lock) {
    if (!cmd || !params || !ctx.runtime_ctx || !g_api5.RecordVk) {
        return kNgxFailInvalidParameter;
    }
    openrr::pe::watchdog::beat();

    OnrRrFrame d3d_frame{};
    if (!fill_d3d12_frame(ctx, *params, d3d_frame)) {
        return kNgxFail;
    }

    OnrRrFrame vk_frame = d3d_frame;
    vk_frame.size = sizeof(vk_frame);
    OnrRrVkImage vk_imgs[19]{};
    struct TexPair {
        const OnrRrTexture* src;
        OnrRrTexture* dst;
    };
    const TexPair pairs[19] = {
        {&d3d_frame.color, &vk_frame.color},
        {&d3d_frame.diffuse_albedo, &vk_frame.diffuse_albedo},
        {&d3d_frame.specular_albedo, &vk_frame.specular_albedo},
        {&d3d_frame.normals, &vk_frame.normals},
        {&d3d_frame.roughness, &vk_frame.roughness},
        {&d3d_frame.depth, &vk_frame.depth},
        {&d3d_frame.motion, &vk_frame.motion},
        {&d3d_frame.specular_hit_distance, &vk_frame.specular_hit_distance},
        {&d3d_frame.specular_ray_direction_hit_distance, &vk_frame.specular_ray_direction_hit_distance},
        {&d3d_frame.output, &vk_frame.output},
        {&d3d_frame.transparency_layer, &vk_frame.transparency_layer},
        {&d3d_frame.transparency_opacity, &vk_frame.transparency_opacity},
        {&d3d_frame.disocclusion_mask, &vk_frame.disocclusion_mask},
        {&d3d_frame.sss_guide, &vk_frame.sss_guide},
        {&d3d_frame.responsivity_mask, &vk_frame.responsivity_mask},
        {&d3d_frame.color_before_transparency, &vk_frame.color_before_transparency},
        {&d3d_frame.depth_of_field_guide, &vk_frame.depth_of_field_guide},
        {&d3d_frame.specular_motion, &vk_frame.specular_motion},
        {&d3d_frame.transparency_motion, &vk_frame.transparency_motion},
    };
    for (size_t i = 0; i < std::size(pairs); ++i) {
        if (!openrr::pe::vkd3d::fill_vk_image(session, *pairs[i].src, vk_imgs[i], *pairs[i].dst)) {
            log("[openrr] vkd3d-proton: failed to extract Vulkan image for guide slot %zu", i);
            return kNgxFail;
        }
    }

    const openrr::pe::Config cfg = openrr::pe::current_config();
    if (cfg.mode != ctx.mode_applied) {
        ctx.mode_applied = cfg.mode;
        OnrRrSetFastMode(ctx.runtime_ctx, cfg.mode);
    }

    ComPtrHold<ID3D12GraphicsCommandList> native_cmd{onr::unwrap_d3d12_command_list(cmd)};
    ID3D12GraphicsCommandList* interop_cmd = native_cmd.p ? native_cmd.p : cmd;
    openrr::pe::vkd3d::ScopedCmdInterop cmd_scope(session, interop_cmd);
    if (!cmd_scope.vk_cmd) {
        const uint64_t skip_n = ++g_d3d_skipped_frames;
        if (skip_n == 1 || (skip_n & (skip_n - 1)) == 0) {
            log("[openrr] vkd3d-proton: BeginVkCommandBufferInterop failed (count=%llu)",
                static_cast<unsigned long long>(skip_n));
        }
        return kNgxFail;
    }

    int32_t rc = ONR_RR_FAILED;
    {
        InternalVkScope vk_scope;
        rc = g_api5.RecordVk(ctx.runtime_ctx, &vk_frame, cmd_scope.vk_cmd);
    }
    if (rc == ONR_RR_BUSY) {
        const uint64_t skip_n = ++g_d3d_skipped_frames;
        if (skip_n == 1 || (skip_n & (skip_n - 1)) == 0) {
            log("[openrr] vkd3d-proton: all recording slots in flight; skipping frame (count=%llu)",
                static_cast<unsigned long long>(skip_n));
        }
        return kNgxOk;
    }
    if (rc != ONR_RR_OK) {
        update_status_from_context(ctx);
        log("[openrr] vkd3d-proton RecordVk failed (rc=%d): %s", rc, runtime_last_error().c_str());
        return kNgxFail;
    }
    ++ctx.frame_count;
    if (ctx.frame_count <= 32 || ctx.frame_count % 30 == 0) {
        update_status_from_context(ctx);
    }
    (void)lock;
    return kNgxOk;
}

NgxResult evaluate_d3d12_rr(ID3D12GraphicsCommandList* cmd, const NgxHandle* handle,
                                   NgxParams* params) {
    if (!handle) return kNgxFailInvalidParameter;

    std::unique_lock<std::mutex> lock(g_ctx_mutex);
    auto it = g_d3d12_rr.find(handle->id);
    if (it == g_d3d12_rr.end()) {
        return kNgxFailFeatureNotFound;
    }
    if (auto vit = g_vkd3d_sessions.find(handle->id); vit != g_vkd3d_sessions.end() && vit->second) {
        auto sess = vit->second;
        return evaluate_vkd3d_interop_rr(cmd, params, *it->second, *sess, std::move(lock));
    }
    if (!cmd || !params) return kNgxFailInvalidParameter;

    openrr::pe::watchdog::beat();

    RrContext& ctx = *it->second;
    const openrr::pe::Config cfg = openrr::pe::current_config();
    if (cfg.mode != ctx.mode_applied) {
        ctx.mode_applied = cfg.mode;
        OnrRrSetFastMode(ctx.runtime_ctx, cfg.mode);
    }

    OnrRrFrame frame{};
    if (!fill_d3d12_frame(ctx, *params, frame)) {
        return kNgxFail;
    }

    uint32_t running_be = ONR_RR_BACKEND_D3D12;
    if (g_api4.GetBackend) g_api4.GetBackend(ctx.runtime_ctx, &running_be);

    const bool can_split = (running_be == ONR_RR_BACKEND_VULKAN) && ctx.allow_split;
    bool split_ok = false;
    bool direct_hooks_ok = false;
    std::string split_why;
    if (can_split) {
        split_ok = openrr::pe::split::prepare(cmd, &split_why);
    } else {
        direct_hooks_ok = ensure_direct_state_hooks(ctx.d3d12_device, cmd);
    }

    // When Vulkan interop bridge is running and this command list was already Reset before split hooks
    // were installed, skip at most 2 frames so the next Reset is tracked cleanly; otherwise fail cleanly.
    if (running_be == ONR_RR_BACKEND_VULKAN && !split_ok) {
        if (can_split && !openrr::pe::split::disabled() &&
            openrr::pe::split::is_untracked_reset_reason(split_why) && ++ctx.unknown_streak <= 2) {
            const uint64_t skip_n = ++g_d3d_skipped_frames;
            log("[openrr] command list state before Reset not yet tracked (%s, streak=%u); skipping this frame (output not written, count=%llu)",
                split_why.c_str(), ctx.unknown_streak, static_cast<unsigned long long>(skip_n));
            return kNgxOk;
        }
        static std::atomic<bool> logged_fallback{false};
        if (!logged_fallback.exchange(true, std::memory_order_relaxed)) {
            log("[openrr] Vulkan bridge cannot split command list (%s)",
                can_split ? split_why.c_str() : "disabled by coexistence rule");
        }
        return kNgxFail;
    }

    if (running_be == ONR_RR_BACKEND_D3D12) {
        ID3D12Device* diag_dev = ctx.d3d12_device;
        if (!split_ok) {
            if (!direct_hooks_ok) {
                static std::atomic<bool> logged_unavail{false};
                if (!logged_unavail.exchange(true, std::memory_order_relaxed)) {
                    log("[openrr] D3D12 Direct: state hooks unavailable; failing evaluation");
                }
                return kNgxFail;
            }
            if (ctx.native_d3d12_device) diag_dev = ctx.native_d3d12_device;
            const DirectListState* st = direct_state_of(cmd);
            if (!st || !st->valid || st->unknown) {
                const uint32_t streak = ++ctx.unknown_streak;
                if (streak <= 2) {
                    const uint64_t skip_n = ++g_d3d_skipped_frames;
                    if (skip_n == 1 || (skip_n & (skip_n - 1)) == 0) {
                        log("[openrr] D3D12 Direct: command-list state is not known yet (%s, streak=%u); skipping this frame (output not written, count=%llu)",
                            (!st || !st->valid) ? "recorded before Reset hook" : "bundle state unknown",
                            streak, static_cast<unsigned long long>(skip_n));
                    }
                    return kNgxOk;
                }
                if (streak == 3) {
                    log("[openrr] D3D12 Direct: command-list state remained untracked for %u frames; failing evaluation", streak);
                }
                return kNgxFail;
            }
            ctx.unknown_streak = 0;
        }
        bool just_became_ready = false;
        if (!ctx.ready_logged && g_api.GetInfo) {
            OnrRrInfo pre_info{};
            pre_info.size = sizeof(pre_info);
            if (g_api.GetInfo(ctx.runtime_ctx, &pre_info) == ONR_RR_OK && pre_info.state == ONR_RR_STATE_READY) {
                ctx.ready_logged = true;
                just_became_ready = true;
                log("[openrr] D3D12 runtime transitioned to READY on frame %llu; recording first full network frame",
                    static_cast<unsigned long long>(ctx.frame_count));
            }
        }
        if (just_became_ready || ctx.frame_count < 4) {
            openrr::pe::flush_log();
        }
        const auto state = split_ok ? openrr::pe::split::snapshot(cmd) : nullptr;
        bool host_bound = false;
        const bool trace = openrr::pe::d3d12_diagnostics_enabled() && (ctx.frame_count < 4 || just_became_ready);
        if (trace) {
            log("[d3d12 diag] Evaluate list=%p next_frame=%llu", static_cast<void*>(cmd),
                static_cast<unsigned long long>(ctx.frame_count + 1));
            log_direct_texture_barriers(cmd, frame);
        }
        ++t_in_openrr_record;
        const int32_t rc = openrr::pe::record_d3d12(ctx.runtime_ctx, &frame, cmd, host_bound, trace);
        --t_in_openrr_record;
        const bool device_removed = (rc != ONR_RR_OK && rc != ONR_RR_BUSY) &&
                                    openrr::pe::log_d3d12_device_removed(diag_dev, "Record");
        bool restored = false;
        if (host_bound && !device_removed) {
            if (split_ok && state) {
                openrr::pe::split::restore(cmd, state);
                restored = true;
            } else {
                restored = restore_direct_state(cmd);
            }
        }
        if (trace) {
            log("[d3d12 diag] list=%p Record rc=%d host_bound=%d restore=%d",
                static_cast<void*>(cmd), rc, int(host_bound), int(restored));
        }
        if (trace || just_became_ready || ctx.frame_count < 4) openrr::pe::flush_log();
        if (rc == ONR_RR_BUSY) {
            const uint64_t skip_n = ++g_d3d_skipped_frames;
            if (skip_n == 1 || (skip_n & (skip_n - 1)) == 0) {
                log("[openrr] D3D12 Direct: all 127 recording slots in flight; skipping this frame (output not written, count=%llu)",
                    static_cast<unsigned long long>(skip_n));
            }
            return kNgxOk;
        }
        if (rc != ONR_RR_OK) {
            update_status_from_context(ctx);
            log("[openrr] D3D12 Record failed (rc=%d): %s", rc, runtime_last_error().c_str());
            return kNgxFail;
        }
    } else {
        // Vulkan interop bridge via command-list split (RecordInputs -> cut(Enqueue) -> RecordOutput)
        const auto state = openrr::pe::split::snapshot(cmd);
        void* job = nullptr;
        const int32_t rc_in = g_api.RecordInputs(ctx.runtime_ctx, &frame, cmd, &job);
        if (rc_in != ONR_RR_OK || !job) {
            openrr::pe::split::restore(cmd, state);
            update_status_from_context(ctx);
            log("[openrr] D3D12 RecordInputs failed (rc=%d): %s", rc_in, runtime_last_error().c_str());
            return kNgxFail;
        }
        const auto holder = ctx.holder;
        const auto out_ok = std::make_shared<std::atomic<bool>>(false);
        std::string cut_why;
        openrr::pe::split::Job split_job{
            [holder, job, out_ok](ID3D12CommandQueue* q) {
                std::lock_guard<std::mutex> hlock(holder->mutex);
                if (!holder->ctx) return;
                if (out_ok->load(std::memory_order_acquire))
                    g_api.Enqueue(holder->ctx, job, q);
                else
                    g_api.Cancel(holder->ctx, job);
            },
            [holder, job]() {
                std::lock_guard<std::mutex> hlock(holder->mutex);
                if (holder->ctx) g_api.Cancel(holder->ctx, job);
            }};
        if (!openrr::pe::split::cut(cmd, std::move(split_job), state, &cut_why)) {
            g_api.Cancel(ctx.runtime_ctx, job);
            openrr::pe::split::restore(cmd, state);
            log("[openrr] D3D12 split cut refused (%s)", cut_why.c_str());
            return kNgxFail;
        }
        const int32_t rc_out = g_api.RecordOutput(ctx.runtime_ctx, job, cmd);
        if (rc_out != ONR_RR_OK) {
            update_status_from_context(ctx);
            log("[openrr] D3D12 RecordOutput failed (rc=%d): %s", rc_out, runtime_last_error().c_str());
            return kNgxFail;
        }
        out_ok->store(true, std::memory_order_release);
    }

    ++ctx.frame_count;
    if (ctx.frame_count <= 32 || ctx.frame_count % 30 == 0) {
        update_status_from_context(ctx);
    }
    return kNgxOk;
}

void destroy_d3d12_rr_context(RrContext& ctx) {
    void* rt = nullptr;
    if (ctx.holder) {
        std::lock_guard<std::mutex> hlock(ctx.holder->mutex);
        rt = ctx.holder->ctx;
        ctx.holder->ctx = nullptr;
    } else {
        rt = ctx.runtime_ctx;
    }
    ctx.runtime_ctx = nullptr;
    if (rt) {
        InternalVkScope vk_scope;
        g_api.Destroy(rt);
    }
}

NgxResult release_d3d12_rr(NgxHandle* handle) {
    if (!handle) return kNgxFailInvalidParameter;
    std::unique_ptr<RrContext> gone;
    std::shared_ptr<openrr::pe::vkd3d::InteropSession> gone_vkd3d;
    bool any_active = false;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        auto it = g_d3d12_rr.find(handle->id);
        if (it != g_d3d12_rr.end()) {
            gone = std::move(it->second);
            g_d3d12_rr.erase(it);
        }
        if (auto vit = g_vkd3d_sessions.find(handle->id); vit != g_vkd3d_sessions.end()) {
            gone_vkd3d = std::move(vit->second);
            g_vkd3d_sessions.erase(vit);
        }
        any_active = !g_d3d12_rr.empty() || !g_vk_rr.empty();
        sync_watchdog_rr_active_locked();
    }
    if (!gone) return kNgxFailFeatureNotFound;
    log("[openrr] D3D12 Ray Reconstruction feature released (handle=0x%X)", gone->handle_id);
    destroy_d3d12_rr_context(*gone);
    gone_vkd3d.reset();
    if (gone->allocated_handle == handle) delete gone->allocated_handle;
    if (!any_active) {
        openrr::pe::control::Status st{};
        openrr::pe::control::report(st);
    }
    return kNgxOk;
}

void destroy_all_d3d12_rr(ID3D12Device* filter_dev = nullptr) {
    std::vector<std::unique_ptr<RrContext>> list;
    std::vector<std::shared_ptr<openrr::pe::vkd3d::InteropSession>> vkd3d_list;
    bool any_active = false;
    ComPtrHold<ID3D12Device> native_filter{
        filter_dev ? onr::unwrap_d3d12_device(filter_dev, /*allow_heap_fallback=*/false) : nullptr};
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        for (auto it = g_d3d12_rr.begin(); it != g_d3d12_rr.end();) {
            const bool match = !filter_dev ||
                               (it->second &&
                                (it->second->d3d12_device == filter_dev ||
                                 (native_filter.p &&
                                  (it->second->native_d3d12_device == native_filter.p ||
                                   it->second->d3d12_device == native_filter.p))));
            if (match) {
                const unsigned int id = it->first;
                list.push_back(std::move(it->second));
                it = g_d3d12_rr.erase(it);
                if (auto vit = g_vkd3d_sessions.find(id); vit != g_vkd3d_sessions.end()) {
                    vkd3d_list.push_back(std::move(vit->second));
                    g_vkd3d_sessions.erase(vit);
                }
            } else {
                ++it;
            }
        }
        any_active = !g_d3d12_rr.empty() || !g_vk_rr.empty();
        sync_watchdog_rr_active_locked();
    }
    for (auto& ctx : list) {
        if (ctx) {
            destroy_d3d12_rr_context(*ctx);
            if (ctx->allocated_handle) delete ctx->allocated_handle;
        }
    }
    vkd3d_list.clear();
    if (!list.empty() && !any_active) {
        openrr::pe::control::Status st{};
        openrr::pe::control::report(st);
    }
}

NgxResult RR_NGX_MSABI provider_d3d12_create(ID3D12GraphicsCommandList* cmd, NgxFeature feature,
                                                    NgxParams* params, NgxHandle** out) {
    try { return create_d3d12_rr(cmd, feature, params, out); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_evaluate(ID3D12GraphicsCommandList* cmd, const NgxHandle* handle,
                                                      const NgxParams* params, void*) {
    try { return evaluate_d3d12_rr(cmd, handle, const_cast<NgxParams*>(params)); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_release(NgxHandle* handle) {
    try { return release_d3d12_rr(handle); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_shutdown() {
    try { destroy_all_d3d12_rr(); return kNgxOk; }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_d3d12_shutdown1(ID3D12Device* dev) {
    try { destroy_all_d3d12_rr(dev); return kNgxOk; }
    catch (...) { return kNgxFail; }
}

// ---- Vulkan Provider Implementation ----
std::mutex g_vk_ngx_mutex;
VkInstance g_ngx_vk_instance = VK_NULL_HANDLE;
VkDevice g_ngx_vk_device = VK_NULL_HANDLE;

void note_ngx_vk(VkInstance inst, VkDevice dev, const NgxCommonInfo* info) {
    ensure_deferred_init();
    note_feature_common_info(info);
    std::lock_guard<std::mutex> lock(g_vk_ngx_mutex);
    if (inst) g_ngx_vk_instance = inst;
    if (dev) g_ngx_vk_device = dev;
}

NgxResult provider_vk_init_impl(VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                                       const NgxCommonInfo* info) {
    note_ngx_vk(inst, dev, info);
    if (!vk_rr_capable(phys, dev)) {
        return kNgxFailFeatureNotSupported;
    }
    return kNgxOk;
}

NgxResult RR_NGX_MSABI provider_vk_init(unsigned long long, const wchar_t*, VkInstance inst,
                                               VkPhysicalDevice phys, VkDevice dev,
                                               PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
                                               const NgxCommonInfo* info, NgxVersion) {
    try { return provider_vk_init_impl(inst, phys, dev, info); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_vk_init_ext(unsigned long long, const wchar_t*, VkInstance inst,
                                                   VkPhysicalDevice phys, VkDevice dev, NgxVersion,
                                                   const void*) {
    try { return provider_vk_init_impl(inst, phys, dev, nullptr); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_vk_init_ext2(unsigned long long, const wchar_t*, VkInstance inst,
                                                    VkPhysicalDevice phys, VkDevice dev,
                                                    PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
                                                    NgxVersion, const void*) {
    try { return provider_vk_init_impl(inst, phys, dev, nullptr); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_vk_populate_params(NgxParams* params) {
    try {
        ensure_deferred_init();
        if (!params) return kNgxFailInvalidParameter;
        if (!vk_rr_capable()) {
            params->Set(ngxkey::rrAvailable, 0);
            params->Set(ngxkey::rrInitResult,
                        static_cast<int>(kNgxFailFeatureNotSupported));
            return kNgxFailFeatureNotSupported;
        }
        params->Set(ngxkey::rrAvailable, 1);
        params->Set(ngxkey::rrNeedsDriver, 0);
        params->Set(ngxkey::rrInitResult, 1);
        populate_dlssd_callbacks(params);
        return kNgxOk;
    } catch (...) {
        return kNgxFail;
    }
}

NgxResult RR_NGX_MSABI provider_vk_get_feat_req(VkInstance, VkPhysicalDevice phys,
                                                       const NgxDiscoveryInfo* info,
                                                       NgxRequirement* out) {
    try {
        ensure_deferred_init();
        if (!info || !out) return kNgxFailInvalidParameter;
        note_feature_common_info(info->common);
        if (info->feature != kNgxFeatureRayReconstruction) {
            out->supported = kNgxSupportAdapterUnsupported;
            return kNgxFailFeatureNotSupported;
        }
        if (vk_rr_capable(phys, VK_NULL_HANDLE, true)) {
            out->supported = kNgxSupportSupported;
            out->min_arch = 0;
            std::snprintf(out->min_os, sizeof(out->min_os), "10.0.10240.16384");
            return kNgxOk;
        }
        out->supported = kNgxSupportAdapterUnsupported;
        return kNgxFailFeatureNotSupported;
    } catch (...) {
        return kNgxFail;
    }
}

NgxResult RR_NGX_MSABI provider_vk_get_scratch(NgxFeature feat, const NgxParams*,
                                                      size_t* out) {
    if (!out) return kNgxFailInvalidParameter;
    if (feat != kNgxFeatureRayReconstruction) return kNgxFailFeatureNotSupported;
    *out = 0;
    return kNgxOk;
}

NgxResult create_vk_rr_feature(VkDevice dev, const RrCreateParams& create, NgxHandle** out) {
    ensure_deferred_init();

    openrr::pe::vkdevice::DeviceInfo di{};
    if (!openrr::pe::vkdevice::get_device_info(dev, &di) || !di.prepared) {
        log("[openrr] Vulkan CreateFeature: device %p was not prepared with runtime extensions/queue", static_cast<void*>(dev));
        return kNgxFailUnableToInitializeFeature;
    }
    if (!di.instance) {
        std::lock_guard<std::mutex> lock(g_vk_ngx_mutex);
        di.instance = g_ngx_vk_instance;
    }
    if (!vk_rr_capable(di.physical, di.device)) {
        return kNgxFailFeatureNotSupported;
    }
    probe_coexist_mochi();

    auto ctx = std::make_unique<RrContext>();
    ctx->is_vk = true;
    ctx->vk_device = di.device;

    if (!create.max_render_w || !create.max_render_h) return kNgxFailInvalidParameter;
    apply_create_params(*ctx, create);

    const std::wstring data_dir = resolve_data_dir();
    const std::wstring log_path = resolve_log_path();
    std::wstring dlssd;
    {
        std::lock_guard<std::mutex> lock(g_rt_mutex);
        dlssd = g_dlssd_path;
    }

    OnrRrVkDevice vkd{};
    vkd.size = sizeof(vkd);
    vkd.api_version = di.api_version ? di.api_version : VK_API_VERSION_1_3;
    vkd.instance = di.instance;
    vkd.physical_device = di.physical;
    vkd.device = di.device;
    vkd.queue_family = di.queue_family;
    vkd.queue_index = di.queue_index;

    OnrRrCreateInfo ci{};
    ci.size = sizeof(ci);
    ci.mode = ONR_RR_MODE_FAST;
    ci.max_render_width = ctx->max_render_w;
    ci.max_render_height = ctx->max_render_h;
    ci.output_width = ctx->output_w;
    ci.output_height = ctx->output_h;
    ci.dlssd_path = dlssd.c_str();
    ci.data_dir = data_dir.c_str();
    ci.log_path = log_path.c_str();
    ci.vk_device = &vkd;
    ci.compiler = openrr::pe::current_config().compiler;

    openrr::pe::vulkan_entry_points();
    {
        const openrr::pe::Config cfg_pre = openrr::pe::current_config();
        onr::CaptureConfig cap_cfg{};
        cap_cfg.enabled = cfg_pre.capture_enabled;
        cap_cfg.dir = cfg_pre.capture_dir;
        cap_cfg.frames = cfg_pre.capture_frames;
        cap_cfg.ref_mode = cfg_pre.capture_ref;
        onr::set_capture_config(cap_cfg);
        if (cap_cfg.enabled) {
            const std::string resolved = onr::resolve_capture_dir(cap_cfg.dir);
            log("[openrr] [Debug] diagnostic capture armed (hotkey=Pause or ONR_RR_CAPTURE_KEY, dir=%s, frames=%d, ref=%d)",
                resolved.c_str(), cap_cfg.frames, cap_cfg.ref_mode);
        }
    }
    int32_t rc = ONR_RR_FAILED;
    {
        InternalVkScope vk_scope;
        ++t_in_openrr_record;
        rc = g_api.Create(&ci, &ctx->runtime_ctx);
        --t_in_openrr_record;
    }
    if (rc != ONR_RR_OK || !ctx->runtime_ctx) {
        const std::string err = runtime_last_error();
        log("[openrr] Vulkan Create failed (rc=%d): %s", rc, err.c_str());
        block_session("Vulkan Create failed: " + err);
        return kNgxFailUnableToInitializeFeature;
    }
    struct VkCreateCleanup {
        RrContext* ctx;
        bool committed = false;
        ~VkCreateCleanup() {
            if (!committed && ctx) {
                if (ctx->runtime_ctx) {
                    InternalVkScope vk_scope;
                    g_api.Destroy(ctx->runtime_ctx);
                    ctx->runtime_ctx = nullptr;
                }
                if (ctx->allocated_handle) {
                    delete ctx->allocated_handle;
                    ctx->allocated_handle = nullptr;
                }
            }
        }
    } cleanup{ctx.get()};

    const openrr::pe::Config cfg = openrr::pe::current_config();
    ctx->mode_applied = cfg.mode;
    OnrRrSetFastMode(ctx->runtime_ctx, cfg.mode);

    const unsigned int id = g_next_rr_handle.fetch_add(1);
    ctx->handle_id = id;
    if (*out == nullptr) {
        ctx->allocated_handle = new NgxHandle{id};
    }

    log("[openrr] Vulkan Ray Reconstruction feature created (handle=0x%X, render=%ux%u -> output=%ux%u)",
        id, ctx->max_render_w, ctx->max_render_h, ctx->output_w, ctx->output_h);

    update_status_from_context(*ctx);
    NgxHandle* allocated_out = ctx->allocated_handle;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        g_vk_rr[id] = std::move(ctx);
        sync_watchdog_rr_active_locked();
    }
    cleanup.committed = true;
    if (allocated_out) {
        *out = allocated_out;
    } else {
        (*out)->id = id;
    }
    return kNgxOk;
}

NgxResult RR_NGX_MSABI provider_vk_create1(VkDevice dev, VkCommandBuffer, NgxFeature feature,
                                                  NgxParams* params, NgxHandle** out) {
    try {
        if (feature != kNgxFeatureRayReconstruction) return kNgxFailFeatureNotSupported;
        if (!params || !out) return kNgxFailInvalidParameter;
        const RrCreateParams create = read_create_params(*params);
        return create_vk_rr_feature(dev, create, out);
    } catch (...) {
        return kNgxFail;
    }
}

NgxResult RR_NGX_MSABI provider_vk_create(VkCommandBuffer cmd, NgxFeature feature,
                                                 NgxParams* params, NgxHandle** out) {
    try {
        VkDevice dev = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lock(g_vk_ngx_mutex);
            dev = g_ngx_vk_device;
        }
        return provider_vk_create1(dev, cmd, feature, params, out);
    } catch (...) {
        return kNgxFail;
    }
}

std::atomic<uint64_t> g_vk_skipped_frames{0};

NgxResult evaluate_vk_rr(VkCommandBuffer cmd, const NgxHandle* handle, NgxParams* params) {
    if (!handle) return kNgxFailInvalidParameter;
    std::unique_lock<std::mutex> lock(g_ctx_mutex);
    auto it = g_vk_rr.find(handle->id);
    if (it == g_vk_rr.end()) {
        return kNgxFailFeatureNotFound;
    }
    if (!cmd || !params || !g_api5.RecordVk) return kNgxFailInvalidParameter;

    openrr::pe::watchdog::beat();

    RrContext& ctx = *it->second;
    const openrr::pe::Config cfg = openrr::pe::current_config();
    if (cfg.mode != ctx.mode_applied) {
        ctx.mode_applied = cfg.mode;
        OnrRrSetFastMode(ctx.runtime_ctx, cfg.mode);
    }

    OnrRrFrame frame{};
    if (!fill_vk_frame(ctx, *params, frame)) return kNgxFail;

    int32_t rc = ONR_RR_FAILED;
    {
        InternalVkScope vk_scope;
        rc = g_api5.RecordVk(ctx.runtime_ctx, &frame, cmd);
    }
    if (rc == ONR_RR_BUSY) {
        const uint64_t skip_n = ++g_vk_skipped_frames;
        if (skip_n == 1 || (skip_n & (skip_n - 1)) == 0) {
            log("[openrr] Vulkan: all recording slots in flight; skipping this frame (output not written, count=%llu)",
                static_cast<unsigned long long>(skip_n));
        }
        return kNgxOk;
    }
    if (rc != ONR_RR_OK) {
        update_status_from_context(ctx);
        log("[openrr] RecordVk failed (rc=%d): %s", rc, runtime_last_error().c_str());
        return kNgxFail;
    }

    ++ctx.frame_count;
    if (ctx.frame_count == 1 || ctx.frame_count % 30 == 0) {
        update_status_from_context(ctx);
    }
    return kNgxOk;
}

NgxResult RR_NGX_MSABI provider_vk_evaluate(VkCommandBuffer cmd, const NgxHandle* handle,
                                                   const NgxParams* params, void*) {
    try { return evaluate_vk_rr(cmd, handle, const_cast<NgxParams*>(params)); }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_vk_release(NgxHandle* handle) {
    try {
        if (!handle) return kNgxFailInvalidParameter;
        std::unique_ptr<RrContext> gone;
        bool any_active = false;
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            auto it = g_vk_rr.find(handle->id);
            if (it != g_vk_rr.end()) {
                gone = std::move(it->second);
                g_vk_rr.erase(it);
            }
            any_active = !g_d3d12_rr.empty() || !g_vk_rr.empty();
            sync_watchdog_rr_active_locked();
        }
        if (!gone) return kNgxFailFeatureNotFound;
        log("[openrr] Vulkan Ray Reconstruction feature released (handle=0x%X)", gone->handle_id);
        if (gone->runtime_ctx) {
            InternalVkScope vk_scope;
            g_api.Destroy(gone->runtime_ctx);
        }
        if (gone->allocated_handle == handle) delete gone->allocated_handle;
        if (!any_active) {
            openrr::pe::control::Status st{};
            openrr::pe::control::report(st);
        }
        return kNgxOk;
    } catch (...) {
        return kNgxFail;
    }
}

void destroy_all_vk_rr(VkDevice filter_dev = VK_NULL_HANDLE) {
    std::vector<std::unique_ptr<RrContext>> list;
    bool any_active = false;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        for (auto it = g_vk_rr.begin(); it != g_vk_rr.end();) {
            if (!filter_dev || (it->second && it->second->vk_device == filter_dev)) {
                list.push_back(std::move(it->second));
                it = g_vk_rr.erase(it);
            } else {
                ++it;
            }
        }
        any_active = !g_d3d12_rr.empty() || !g_vk_rr.empty();
        sync_watchdog_rr_active_locked();
    }
    for (auto& ctx : list) {
        if (!ctx) continue;
        if (ctx->vk_device) {
            openrr::pe::vulkan_entry_points();
            vkDeviceWaitIdle(ctx->vk_device);
        }
        if (ctx->runtime_ctx) {
            InternalVkScope vk_scope;
            g_api.Destroy(ctx->runtime_ctx);
        }
        if (ctx->allocated_handle) delete ctx->allocated_handle;
    }
    if (!list.empty() && !any_active) {
        openrr::pe::control::Status st{};
        openrr::pe::control::report(st);
    }
}

NgxResult RR_NGX_MSABI provider_vk_shutdown() {
    try { destroy_all_vk_rr(); return kNgxOk; }
    catch (...) { return kNgxFail; }
}

NgxResult RR_NGX_MSABI provider_vk_shutdown1(VkDevice dev) {
    try { destroy_all_vk_rr(dev); return kNgxOk; }
    catch (...) { return kNgxFail; }
}

void* openrr_provider_get_proc(void*, const char* export_name) {
    if (!export_name) return nullptr;
    // D3D12 DLSSD provider exports
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Init") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_init);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Init_Ext") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_init_ext);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Shutdown") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_shutdown);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Shutdown1") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_shutdown1);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_GetScratchBufferSize") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_get_scratch);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_CreateFeature") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_create);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_ReleaseFeature") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_release);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_GetFeatureRequirements") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_get_feat_req);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_EvaluateFeature") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_evaluate);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_PopulateParameters_Impl") == 0)
        return reinterpret_cast<void*>(&provider_d3d12_populate_params);

    // Vulkan DLSSD provider exports
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_Init") == 0)
        return reinterpret_cast<void*>(&provider_vk_init);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_Init_Ext") == 0)
        return reinterpret_cast<void*>(&provider_vk_init_ext);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_Init_Ext2") == 0)
        return reinterpret_cast<void*>(&provider_vk_init_ext2);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_Shutdown") == 0)
        return reinterpret_cast<void*>(&provider_vk_shutdown);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_Shutdown1") == 0)
        return reinterpret_cast<void*>(&provider_vk_shutdown1);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_GetScratchBufferSize") == 0)
        return reinterpret_cast<void*>(&provider_vk_get_scratch);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_CreateFeature") == 0)
        return reinterpret_cast<void*>(&provider_vk_create);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_CreateFeature1") == 0)
        return reinterpret_cast<void*>(&provider_vk_create1);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_ReleaseFeature") == 0)
        return reinterpret_cast<void*>(&provider_vk_release);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_GetFeatureRequirements") == 0)
        return reinterpret_cast<void*>(&provider_vk_get_feat_req);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_EvaluateFeature") == 0)
        return reinterpret_cast<void*>(&provider_vk_evaluate);
    if (std::strcmp(export_name, "NVSDK_NGX_VULKAN_PopulateParameters_Impl") == 0)
        return reinterpret_cast<void*>(&provider_vk_populate_params);
    return nullptr;
}

// ---- Vulkan Device & Command-Buffer Lifetime Hooks (vkCreateDevice, vkDestroyDevice) ----
std::mutex g_vk_dev_mutex;
std::unordered_map<VkPhysicalDevice, VkInstance> g_phys_to_inst;
std::unordered_map<VkInstance, uint32_t> g_inst_api_ver;
std::unordered_set<VkInstance> g_internal_vk_instances;
std::unordered_map<VkPhysicalDevice, VkInstance> g_internal_vk_phys_to_inst;
std::unordered_set<VkDevice> g_internal_vk_devices;
std::unordered_map<VkInstance, PFN_vkDestroyInstance> g_inst_destroy_procs;
std::unordered_map<VkInstance, PFN_vkEnumeratePhysicalDevices> g_inst_enum_phys_procs;
std::unordered_map<VkInstance, PFN_vkCreateDevice> g_internal_inst_create_dev_procs;
std::unordered_map<VkDevice, PFN_vkDestroyDevice> g_dev_destroy_procs;
std::atomic<VkInstance> g_last_vk_instance{VK_NULL_HANDLE};
std::atomic<PFN_vkCreateDevice> g_next_vk_create_device{nullptr};
std::atomic<PFN_vkGetDeviceProcAddr> g_next_vk_gdpa{nullptr};
std::atomic<PFN_vkDestroyInstance> g_next_vk_destroy_instance{nullptr};
std::atomic<PFN_vkEnumeratePhysicalDevices> g_next_vk_enum_phys{nullptr};

PFN_vkCreateInstance real_vk_create_instance = nullptr;
PFN_vkDestroyInstance real_vk_destroy_instance = nullptr;
PFN_vkEnumeratePhysicalDevices real_vk_enum_phys = nullptr;
PFN_vkGetInstanceProcAddr real_vk_gipa = nullptr;
PFN_vkGetDeviceProcAddr real_vk_export_gdpa = nullptr;
PFN_vkCreateDevice real_vk_export_create_device = nullptr;
PFN_vkDestroyDevice real_vk_destroy_device = nullptr;
std::atomic<PFN_vkDestroyDevice> g_gdpa_destroy_device{nullptr};

PFN_vkAllocateCommandBuffers real_vk_export_alloc_cbs = nullptr;
PFN_vkBeginCommandBuffer real_vk_export_begin_cb = nullptr;
PFN_vkResetCommandBuffer real_vk_export_reset_cb = nullptr;
PFN_vkFreeCommandBuffers real_vk_export_free_cbs = nullptr;
PFN_vkResetCommandPool real_vk_export_reset_pool = nullptr;
PFN_vkDestroyCommandPool real_vk_export_destroy_pool = nullptr;

std::atomic<PFN_vkAllocateCommandBuffers> g_gdpa_alloc_cbs{nullptr};
std::atomic<PFN_vkBeginCommandBuffer> g_gdpa_begin_cb{nullptr};
std::atomic<PFN_vkResetCommandBuffer> g_gdpa_reset_cb{nullptr};
std::atomic<PFN_vkFreeCommandBuffers> g_gdpa_free_cbs{nullptr};
std::atomic<PFN_vkResetCommandPool> g_gdpa_reset_pool{nullptr};
std::atomic<PFN_vkDestroyCommandPool> g_gdpa_destroy_pool{nullptr};

void* g_vk_export_addrs[16]{};
void* g_vk_enum_phys_export_addr = nullptr;
thread_local int t_in_vk_create_device = 0;
thread_local int t_in_vk_destroy_instance = 0;
thread_local int t_in_vk_destroy_device = 0;
thread_local int t_in_vk_enum_phys = 0;

bool is_internal_vk_device(VkDevice dev) {
    if (!dev) return false;
    std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
    return g_internal_vk_devices.count(dev) != 0;
}

void destroy_vk_instance_common(PFN_vkDestroyInstance destroy, VkInstance instance, const VkAllocationCallbacks* a) {
    struct Inside { Inside() { ++t_in_vk_destroy_instance; } ~Inside() { --t_in_vk_destroy_instance; } } inside;
    if (instance) {
        VkInstance expected = instance;
        g_last_vk_instance.compare_exchange_strong(expected, VK_NULL_HANDLE, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        g_inst_api_ver.erase(instance);
        g_inst_destroy_procs.erase(instance);
        g_inst_enum_phys_procs.erase(instance);
        g_internal_inst_create_dev_procs.erase(instance);
        g_internal_vk_instances.erase(instance);
        for (auto it = g_phys_to_inst.begin(); it != g_phys_to_inst.end();) {
            if (it->second == instance) it = g_phys_to_inst.erase(it);
            else ++it;
        }
        for (auto it = g_internal_vk_phys_to_inst.begin(); it != g_internal_vk_phys_to_inst.end();) {
            if (it->second == instance) it = g_internal_vk_phys_to_inst.erase(it);
            else ++it;
        }
    }
    if (destroy) destroy(instance, a);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_export_destroy_instance(VkInstance instance, const VkAllocationCallbacks* a) {
    if (t_in_vk_destroy_instance) {
        if (real_vk_destroy_instance) real_vk_destroy_instance(instance, a);
        return;
    }
    destroy_vk_instance_common(real_vk_destroy_instance, instance, a);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_gipa_destroy_instance(VkInstance instance, const VkAllocationCallbacks* a) {
    PFN_vkDestroyInstance next = nullptr;
    if (instance) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        if (const auto it = g_inst_destroy_procs.find(instance); it != g_inst_destroy_procs.end()) {
            next = it->second;
            g_inst_destroy_procs.erase(it);
        }
    }
    if (!next) next = g_next_vk_destroy_instance.load(std::memory_order_acquire);
    if (!next) next = real_vk_destroy_instance;
    if (!next) return;
    if (t_in_vk_destroy_instance) {
        next(instance, a);
        return;
    }
    destroy_vk_instance_common(next, instance, a);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_create_instance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* out) {
    const VkResult r = real_vk_create_instance(ci, a, out);
    const char* app_name = (ci && ci->pApplicationInfo) ? ci->pApplicationInfo->pApplicationName : nullptr;
    const bool internal = (t_in_internal_vk > 0) || openrr::pe::is_internal_vk_app_name(app_name);
    if (r == VK_SUCCESS && out && *out) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        if (internal) {
            g_internal_vk_instances.insert(*out);
        } else {
            const uint32_t ver = (ci && ci->pApplicationInfo && ci->pApplicationInfo->apiVersion)
                                     ? ci->pApplicationInfo->apiVersion
                                     : VK_API_VERSION_1_3;
            g_inst_api_ver[*out] = ver;
            g_last_vk_instance.store(*out);
        }
    }
    return r;
}

VkResult enum_phys_common(PFN_vkEnumeratePhysicalDevices enumerate, VkInstance instance, uint32_t* count, VkPhysicalDevice* list) {
    struct Inside { Inside() { ++t_in_vk_enum_phys; } ~Inside() { --t_in_vk_enum_phys; } } inside;
    const VkResult r = enumerate(instance, count, list);
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && instance && list && count) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        const bool internal = (t_in_internal_vk > 0) || (g_internal_vk_instances.count(instance) != 0);
        if (internal) {
            for (uint32_t i = 0; i < *count; ++i)
                if (list[i] != VK_NULL_HANDLE) g_internal_vk_phys_to_inst[list[i]] = instance;
        } else {
            g_last_vk_instance.store(instance);
            for (uint32_t i = 0; i < *count; ++i)
                if (list[i] != VK_NULL_HANDLE) g_phys_to_inst[list[i]] = instance;
        }
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_enum_phys(VkInstance instance, uint32_t* count, VkPhysicalDevice* list) {
    if (t_in_vk_enum_phys) return real_vk_enum_phys(instance, count, list);
    return enum_phys_common(real_vk_enum_phys, instance, count, list);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gipa_enum_phys(VkInstance instance, uint32_t* count, VkPhysicalDevice* list) {
    PFN_vkEnumeratePhysicalDevices next = nullptr;
    if (instance) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        if (const auto it = g_inst_enum_phys_procs.find(instance); it != g_inst_enum_phys_procs.end())
            next = it->second;
    }
    if (!next) next = g_next_vk_enum_phys.load(std::memory_order_acquire);
    if (!next) next = real_vk_enum_phys;
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;
    if (t_in_vk_enum_phys) return next(instance, count, list);
    return enum_phys_common(next, instance, count, list);
}

bool enumerate_borrowed_vk_physical_devices(std::vector<VkPhysicalDevice>& out_devs) {
    VkInstance inst = g_last_vk_instance.load(std::memory_order_acquire);
    PFN_vkEnumeratePhysicalDevices enum_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        auto usable_inst = [&](VkInstance candidate) {
            if (!candidate || g_internal_vk_instances.count(candidate) != 0) return false;
            const auto vit = g_inst_api_ver.find(candidate);
            return vit == g_inst_api_ver.end() || vit->second >= VK_API_VERSION_1_1;
        };
        if (!usable_inst(inst)) {
            inst = VK_NULL_HANDLE;
            for (const auto& [cand, ver] : g_inst_api_ver) {
                if (ver >= VK_API_VERSION_1_1 && g_internal_vk_instances.count(cand) == 0) {
                    inst = cand;
                    break;
                }
            }
        }
        if (!inst) return false;
        if (const auto it = g_inst_enum_phys_procs.find(inst); it != g_inst_enum_phys_procs.end())
            enum_fn = it->second;
    }
    if (!enum_fn) enum_fn = g_next_vk_enum_phys.load(std::memory_order_acquire);
    if (!enum_fn) enum_fn = real_vk_enum_phys;
    if (!enum_fn) enum_fn = vkEnumeratePhysicalDevices;
    // Bypass hk_vk_enum_phys so game physical devices are never added to g_internal_vk_phys_to_inst.
    struct Inside { Inside() { ++t_in_vk_enum_phys; } ~Inside() { --t_in_vk_enum_phys; } } inside;
    uint32_t count = 0;
    if (enum_fn(inst, &count, nullptr) != VK_SUCCESS || !count) return false;
    out_devs.resize(count);
    const VkResult r = enum_fn(inst, &count, out_devs.data());
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !count) {
        out_devs.clear();
        return false;
    }
    out_devs.resize(count);
    return true;
}

VkResult do_vk_create_device(PFN_vkCreateDevice create, VkInstance inst, VkPhysicalDevice phys,
                             const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* out) {
    bool internal = (t_in_internal_vk > 0);
    if (!internal) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        internal = (phys && g_internal_vk_phys_to_inst.count(phys) != 0) ||
                   (inst && g_internal_vk_instances.count(inst) != 0);
    }
    if (internal) {
        struct Inside { Inside() { ++t_in_vk_create_device; } ~Inside() { --t_in_vk_create_device; } } inside;
        const VkResult r = create(phys, ci, a, out);
        if (r == VK_SUCCESS && out && *out) {
            std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
            g_internal_vk_devices.insert(*out);
        }
        return r;
    }
    ensure_deferred_init();
    openrr::pe::watchdog::Phase phase("vkCreateDevice (OpenRR)");
    struct Inside { Inside() { ++t_in_vk_create_device; } ~Inside() { --t_in_vk_create_device; } } inside;

    uint32_t api_ver = VK_API_VERSION_1_3;
    {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        auto it = g_phys_to_inst.find(phys);
        if (it != g_phys_to_inst.end()) inst = it->second;
        if (!inst) inst = g_last_vk_instance.load();
        auto vit = g_inst_api_ver.find(inst);
        if (vit != g_inst_api_ver.end()) api_ver = vit->second;
    }

    const VkResult r = openrr::pe::vkdevice::create_with_runtime(create, inst, api_ver, phys, ci, a, out, nullptr);
    if (r == VK_SUCCESS && out && *out) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        g_internal_vk_devices.erase(*out);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                                   const VkAllocationCallbacks* a, VkDevice* out) {
    return do_vk_create_device(g_next_vk_create_device.load(), g_last_vk_instance.load(), phys, ci, a, out);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_export_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                                          const VkAllocationCallbacks* a, VkDevice* out) {
    if (t_in_vk_create_device) return real_vk_export_create_device(phys, ci, a, out);
    return do_vk_create_device(real_vk_export_create_device, VK_NULL_HANDLE, phys, ci, a, out);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gipa_internal_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                                                 const VkAllocationCallbacks* a, VkDevice* out) {
    PFN_vkCreateDevice next = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        if (phys) {
            if (const auto pit = g_internal_vk_phys_to_inst.find(phys); pit != g_internal_vk_phys_to_inst.end()) {
                if (const auto cit = g_internal_inst_create_dev_procs.find(pit->second);
                    cit != g_internal_inst_create_dev_procs.end()) {
                    next = cit->second;
                }
            }
        }
        if (!next && g_internal_inst_create_dev_procs.size() == 1)
            next = g_internal_inst_create_dev_procs.begin()->second;
    }
    if (!next) next = real_vk_export_create_device;
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;
    struct Inside { Inside() { ++t_in_vk_create_device; } ~Inside() { --t_in_vk_create_device; } } inside;
    const VkResult r = next(phys, ci, a, out);
    if (r == VK_SUCCESS && out && *out) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        g_internal_vk_devices.insert(*out);
    }
    return r;
}

void on_vk_device_destroying(VkDevice device) {
    if (!device) return;
    destroy_all_vk_rr(device);
    OnrRrNotifyVkDeviceDestroyed(device);
    openrr::pe::vkdevice::forget_device(device);
}

void destroy_vk_device_common(PFN_vkDestroyDevice destroy, VkDevice device, const VkAllocationCallbacks* a) {
    struct Inside { Inside() { ++t_in_vk_destroy_device; } ~Inside() { --t_in_vk_destroy_device; } } inside;
    bool internal = false;
    if (device) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        internal = g_internal_vk_devices.erase(device) != 0;
        g_dev_destroy_procs.erase(device);
    }
    if (device && !internal && t_in_internal_vk == 0) on_vk_device_destroying(device);
    if (destroy) destroy(device, a);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_destroy_device(VkDevice device, const VkAllocationCallbacks* a) {
    if (t_in_vk_destroy_device) {
        if (real_vk_destroy_device) real_vk_destroy_device(device, a);
        return;
    }
    destroy_vk_device_common(real_vk_destroy_device, device, a);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_gdpa_destroy_device(VkDevice device, const VkAllocationCallbacks* a) {
    PFN_vkDestroyDevice next = nullptr;
    if (device) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        if (const auto it = g_dev_destroy_procs.find(device); it != g_dev_destroy_procs.end()) {
            next = it->second;
            g_dev_destroy_procs.erase(it);
        }
    }
    if (!next) next = g_gdpa_destroy_device.load(std::memory_order_acquire);
    if (!next) next = real_vk_destroy_device;
    if (!next) return;
    if (t_in_vk_destroy_device) {
        next(device, a);
        return;
    }
    destroy_vk_device_common(next, device, a);
}

// Command buffer / pool reset hooks for Vulkan retirement proofs
VKAPI_ATTR VkResult VKAPI_CALL hk_vk_export_alloc_cbs(VkDevice dev, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* out) {
    if (is_internal_vk_device(dev)) return real_vk_export_alloc_cbs(dev, ai, out);
    return openrr::pe::vkreset::track_alloc_cbs(real_vk_export_alloc_cbs, &OnrRrNotifyVkCommandBuffersAllocated, dev, ai, out);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gdpa_alloc_cbs(VkDevice dev, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* out) {
    auto fn = g_gdpa_alloc_cbs.load();
    if (is_internal_vk_device(dev)) return fn ? fn(dev, ai, out) : VK_ERROR_INITIALIZATION_FAILED;
    return openrr::pe::vkreset::track_alloc_cbs(fn, &OnrRrNotifyVkCommandBuffersAllocated, dev, ai, out);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_export_begin_cb(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    return openrr::pe::vkreset::track_begin_cb(real_vk_export_begin_cb, &OnrRrNotifyVkCommandBufferReset, cb, bi);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gdpa_begin_cb(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    return openrr::pe::vkreset::track_begin_cb(g_gdpa_begin_cb.load(), &OnrRrNotifyVkCommandBufferReset, cb, bi);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_export_reset_cb(VkCommandBuffer cb, VkCommandBufferResetFlags flags) {
    return openrr::pe::vkreset::track_reset_cb(real_vk_export_reset_cb, &OnrRrNotifyVkCommandBufferReset, cb, flags);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gdpa_reset_cb(VkCommandBuffer cb, VkCommandBufferResetFlags flags) {
    return openrr::pe::vkreset::track_reset_cb(g_gdpa_reset_cb.load(), &OnrRrNotifyVkCommandBufferReset, cb, flags);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_export_free_cbs(VkDevice dev, VkCommandPool pool, uint32_t count, const VkCommandBuffer* cbs) {
    if (is_internal_vk_device(dev)) {
        real_vk_export_free_cbs(dev, pool, count, cbs);
        return;
    }
    openrr::pe::vkreset::track_free_cbs(real_vk_export_free_cbs, &OnrRrNotifyVkCommandBuffersFreed, dev, pool, count, cbs);
}
VKAPI_ATTR void VKAPI_CALL hk_vk_gdpa_free_cbs(VkDevice dev, VkCommandPool pool, uint32_t count, const VkCommandBuffer* cbs) {
    auto fn = g_gdpa_free_cbs.load();
    if (is_internal_vk_device(dev)) {
        if (fn) fn(dev, pool, count, cbs);
        return;
    }
    openrr::pe::vkreset::track_free_cbs(fn, &OnrRrNotifyVkCommandBuffersFreed, dev, pool, count, cbs);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_vk_export_reset_pool(VkDevice dev, VkCommandPool pool, VkCommandPoolResetFlags flags) {
    if (is_internal_vk_device(dev)) return real_vk_export_reset_pool(dev, pool, flags);
    return openrr::pe::vkreset::track_reset_pool(real_vk_export_reset_pool, &OnrRrNotifyVkCommandPoolReset, dev, pool, flags);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_vk_gdpa_reset_pool(VkDevice dev, VkCommandPool pool, VkCommandPoolResetFlags flags) {
    auto fn = g_gdpa_reset_pool.load();
    if (is_internal_vk_device(dev)) return fn ? fn(dev, pool, flags) : VK_SUCCESS;
    return openrr::pe::vkreset::track_reset_pool(fn, &OnrRrNotifyVkCommandPoolReset, dev, pool, flags);
}

VKAPI_ATTR void VKAPI_CALL hk_vk_export_destroy_pool(VkDevice dev, VkCommandPool pool, const VkAllocationCallbacks* a) {
    if (is_internal_vk_device(dev)) {
        real_vk_export_destroy_pool(dev, pool, a);
        return;
    }
    openrr::pe::vkreset::track_destroy_pool(real_vk_export_destroy_pool, &OnrRrNotifyVkCommandPoolDestroyed, dev, pool, a);
}
VKAPI_ATTR void VKAPI_CALL hk_vk_gdpa_destroy_pool(VkDevice dev, VkCommandPool pool, const VkAllocationCallbacks* a) {
    auto fn = g_gdpa_destroy_pool.load();
    if (is_internal_vk_device(dev)) {
        if (fn) fn(dev, pool, a);
        return;
    }
    openrr::pe::vkreset::track_destroy_pool(fn, &OnrRrNotifyVkCommandPoolDestroyed, dev, pool, a);
}

PFN_vkVoidFunction wrap_vk_device_proc(VkDevice dev, const char* name, PFN_vkVoidFunction f);

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hk_vk_gdpa(VkDevice dev, const char* name) {
    PFN_vkGetDeviceProcAddr next = g_next_vk_gdpa.load();
    if (!next) next = real_vk_export_gdpa;
    const PFN_vkVoidFunction f = next ? next(dev, name) : nullptr;
    if (name && std::strcmp(name, "vkDestroyDevice") != 0 && is_internal_vk_device(dev)) return f;
    return wrap_vk_device_proc(dev, name, f);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hk_vk_export_gdpa(VkDevice dev, const char* name) {
    const PFN_vkVoidFunction f = real_vk_export_gdpa ? real_vk_export_gdpa(dev, name) : nullptr;
    if (name && std::strcmp(name, "vkDestroyDevice") != 0 && is_internal_vk_device(dev)) return f;
    return wrap_vk_device_proc(dev, name, f);
}

PFN_vkVoidFunction wrap_vk_device_proc(VkDevice dev, const char* name, PFN_vkVoidFunction f) {
    if (!f || !name) return f;
    const void* fp = reinterpret_cast<const void*>(f);
    for (void* exp : g_vk_export_addrs) {
        if (exp && fp == exp) return f; // Already hooked via MinHook on vulkan-1.dll export
    }
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_gdpa))
            g_next_vk_gdpa.store(reinterpret_cast<PFN_vkGetDeviceProcAddr>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa);
    }
    if (std::strcmp(name, "vkDestroyDevice") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_destroy_device) &&
            f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_destroy_device)) {
            if (dev) {
                std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
                g_dev_destroy_procs[dev] = reinterpret_cast<PFN_vkDestroyDevice>(f);
                if (g_internal_vk_devices.count(dev) == 0) {
                    g_gdpa_destroy_device.store(reinterpret_cast<PFN_vkDestroyDevice>(f), std::memory_order_release);
                }
            } else {
                g_gdpa_destroy_device.store(reinterpret_cast<PFN_vkDestroyDevice>(f), std::memory_order_release);
            }
        }
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_destroy_device);
    }
    if (std::strcmp(name, "vkAllocateCommandBuffers") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_alloc_cbs) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_alloc_cbs))
            g_gdpa_alloc_cbs.store(reinterpret_cast<PFN_vkAllocateCommandBuffers>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_alloc_cbs);
    }
    if (std::strcmp(name, "vkBeginCommandBuffer") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_begin_cb) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_begin_cb))
            g_gdpa_begin_cb.store(reinterpret_cast<PFN_vkBeginCommandBuffer>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_begin_cb);
    }
    if (std::strcmp(name, "vkResetCommandBuffer") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_reset_cb) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_reset_cb))
            g_gdpa_reset_cb.store(reinterpret_cast<PFN_vkResetCommandBuffer>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_reset_cb);
    }
    if (std::strcmp(name, "vkFreeCommandBuffers") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_free_cbs) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_free_cbs))
            g_gdpa_free_cbs.store(reinterpret_cast<PFN_vkFreeCommandBuffers>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_free_cbs);
    }
    if (std::strcmp(name, "vkResetCommandPool") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_reset_pool) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_reset_pool))
            g_gdpa_reset_pool.store(reinterpret_cast<PFN_vkResetCommandPool>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_reset_pool);
    }
    if (std::strcmp(name, "vkDestroyCommandPool") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_destroy_pool) && f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_destroy_pool))
            g_gdpa_destroy_pool.store(reinterpret_cast<PFN_vkDestroyCommandPool>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gdpa_destroy_pool);
    }
    return f;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hk_vk_gipa(VkInstance instance, const char* name) {
    bool internal_inst = (t_in_internal_vk > 0);
    if (instance) {
        std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
        internal_inst = internal_inst || (g_internal_vk_instances.count(instance) != 0);
        if (!internal_inst) g_last_vk_instance.store(instance);
    }
    const PFN_vkVoidFunction f = real_vk_gipa(instance, name);
    if (!f || !name) return f;
    if (internal_inst) {
        if (std::strcmp(name, "vkDestroyInstance") == 0) {
            if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_destroy_instance) &&
                f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_destroy_instance)) {
                if (instance) {
                    std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
                    g_inst_destroy_procs[instance] = reinterpret_cast<PFN_vkDestroyInstance>(f);
                }
            }
            return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_destroy_instance);
        }
        if (std::strcmp(name, "vkEnumeratePhysicalDevices") == 0) {
            const void* fp = reinterpret_cast<const void*>(f);
            if (fp == g_vk_enum_phys_export_addr ||
                f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_enum_phys) ||
                f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_enum_phys))
                return f;
            if (instance) {
                std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
                g_inst_enum_phys_procs[instance] = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(f);
            }
            return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_enum_phys);
        }
        if (std::strcmp(name, "vkCreateDevice") == 0) {
            if (f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_internal_create_device) ||
                f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_export_create_device))
                return f;
            if (instance) {
                std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
                g_internal_inst_create_dev_procs[instance] = reinterpret_cast<PFN_vkCreateDevice>(f);
            }
            return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_internal_create_device);
        }
        return f;
    }
    if (std::strcmp(name, "vkDestroyInstance") == 0) {
        if (f != reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_destroy_instance)) {
            if (instance) {
                std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
                g_inst_destroy_procs[instance] = reinterpret_cast<PFN_vkDestroyInstance>(f);
            }
            g_next_vk_destroy_instance.store(reinterpret_cast<PFN_vkDestroyInstance>(f), std::memory_order_release);
        }
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_destroy_instance);
    }
    if (std::strcmp(name, "vkEnumeratePhysicalDevices") == 0) {
        const void* fp = reinterpret_cast<const void*>(f);
        if (fp == g_vk_enum_phys_export_addr ||
            f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_enum_phys) ||
            f == reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_enum_phys))
            return f;
        if (instance) {
            std::lock_guard<std::mutex> lock(g_vk_dev_mutex);
            g_inst_enum_phys_procs[instance] = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(f);
        }
        g_next_vk_enum_phys.store(reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(f), std::memory_order_release);
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_gipa_enum_phys);
    }
    if (std::strcmp(name, "vkCreateDevice") == 0) {
        g_next_vk_create_device.store(reinterpret_cast<PFN_vkCreateDevice>(f));
        return reinterpret_cast<PFN_vkVoidFunction>(&hk_vk_create_device);
    }
    return wrap_vk_device_proc(VK_NULL_HANDLE, name, f);
}

std::atomic<bool> g_vk_dev_hooks_done{false};

HMODULE active_vk_module() {
    if (HMODULE wm = GetModuleHandleW(L"winevulkan.dll")) {
        if (GetProcAddress(wm, "vkCreateDevice") && GetProcAddress(wm, "vkGetInstanceProcAddr")) return wm;
    }
    return GetModuleHandleW(L"vulkan-1.dll");
}

void hook_device_creation() {
    HMODULE m = active_vk_module();
    if (!m) return;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                            reinterpret_cast<LPCWSTR>(m), &m)) return;
    if (g_vk_dev_hooks_done.exchange(true, std::memory_order_acq_rel)) return;
    int exp_idx = 0;
    auto try_hk = [&](const char* name, void* detour, void** orig, bool track_export = false) {
        void* fn = reinterpret_cast<void*>(GetProcAddress(m, name));
        if (fn && MH_CreateHook(fn, detour, orig) == MH_OK) {
            MH_EnableHook(fn);
            if (std::strcmp(name, "vkEnumeratePhysicalDevices") == 0) g_vk_enum_phys_export_addr = fn;
            if (track_export && exp_idx < int(std::size(g_vk_export_addrs)))
                g_vk_export_addrs[exp_idx++] = fn;
        }
    };
    try_hk("vkCreateInstance", reinterpret_cast<void*>(&hk_vk_create_instance), reinterpret_cast<void**>(&real_vk_create_instance));
    try_hk("vkDestroyInstance", reinterpret_cast<void*>(&hk_vk_export_destroy_instance), reinterpret_cast<void**>(&real_vk_destroy_instance));
    try_hk("vkEnumeratePhysicalDevices", reinterpret_cast<void*>(&hk_vk_enum_phys), reinterpret_cast<void**>(&real_vk_enum_phys));
    try_hk("vkGetInstanceProcAddr", reinterpret_cast<void*>(&hk_vk_gipa), reinterpret_cast<void**>(&real_vk_gipa));
    try_hk("vkGetDeviceProcAddr", reinterpret_cast<void*>(&hk_vk_export_gdpa), reinterpret_cast<void**>(&real_vk_export_gdpa), true);
    try_hk("vkCreateDevice", reinterpret_cast<void*>(&hk_vk_export_create_device), reinterpret_cast<void**>(&real_vk_export_create_device));
    try_hk("vkDestroyDevice", reinterpret_cast<void*>(&hk_vk_destroy_device), reinterpret_cast<void**>(&real_vk_destroy_device), true);
    try_hk("vkAllocateCommandBuffers", reinterpret_cast<void*>(&hk_vk_export_alloc_cbs), reinterpret_cast<void**>(&real_vk_export_alloc_cbs), true);
    try_hk("vkBeginCommandBuffer", reinterpret_cast<void*>(&hk_vk_export_begin_cb), reinterpret_cast<void**>(&real_vk_export_begin_cb), true);
    try_hk("vkResetCommandBuffer", reinterpret_cast<void*>(&hk_vk_export_reset_cb), reinterpret_cast<void**>(&real_vk_export_reset_cb), true);
    try_hk("vkFreeCommandBuffers", reinterpret_cast<void*>(&hk_vk_export_free_cbs), reinterpret_cast<void**>(&real_vk_export_free_cbs), true);
    try_hk("vkResetCommandPool", reinterpret_cast<void*>(&hk_vk_export_reset_pool), reinterpret_cast<void**>(&real_vk_export_reset_pool), true);
    try_hk("vkDestroyCommandPool", reinterpret_cast<void*>(&hk_vk_export_destroy_pool), reinterpret_cast<void**>(&real_vk_export_destroy_pool), true);
}

using PFN_D3D12CreateDevice = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
PFN_D3D12CreateDevice real_d3d12_create_device = nullptr;
std::atomic<bool> g_d3d12_dev_hook_done{false};

HRESULT WINAPI hk_d3d12_create_device(IUnknown* adapter, D3D_FEATURE_LEVEL min_level, REFIID riid, void** out) {
    const HRESULT hr = real_d3d12_create_device(adapter, min_level, riid, out);
    if (SUCCEEDED(hr) && out && *out) {
        ID3D12Device* dev = nullptr;
        if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&dev))) && dev) {
            ensure_cmd_sig_hook(dev);
            dev->Release();
        }
    }
    return hr;
}

void hook_d3d12_device_creation() {
    HMODULE m = GetModuleHandleW(L"d3d12.dll");
    if (!m) return;
    if (g_d3d12_dev_hook_done.exchange(true, std::memory_order_acq_rel)) return;
    void* fn = reinterpret_cast<void*>(GetProcAddress(m, "D3D12CreateDevice"));
    if (fn && MH_CreateHook(fn, reinterpret_cast<void*>(&hk_d3d12_create_device), reinterpret_cast<void**>(&real_d3d12_create_device)) == MH_OK) {
        MH_EnableHook(fn);
    }
}

// ---- NVAPI NvAPI_GPU_GetGPUInfo (0xafd1b02c) fallback ----
openrr::pe::nvapi::QueryInterfaceHooks<4> g_nvapi_hooks;

bool nvapi_can_provide() {
    if (!openrr::pe::current_config().enabled) return false;
    ensure_deferred_init();
    return check_usable(nullptr);
}

void nvapi_log_msg(const char* msg) {
    if (msg) log("[openrr] %s", msg);
}

#include "rr_legacy_ngx.inl"

// Late vulkan-1.dll / d3d12.dll / nvapi64.dll load notification via LdrRegisterDllNotification
struct UNICODE_STRING_LDR {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR Buffer;
};
struct LDR_DLL_LOADED_NOTIFICATION_DATA_T {
    ULONG Flags;
    const UNICODE_STRING_LDR* FullDllName;
    const UNICODE_STRING_LDR* BaseDllName;
    PVOID DllBase;
    ULONG SizeOfImage;
};
union LDR_DLL_NOTIFICATION_DATA_T {
    LDR_DLL_LOADED_NOTIFICATION_DATA_T Loaded;
};
using PFN_LdrDllNotification = VOID(NTAPI*)(ULONG, const LDR_DLL_NOTIFICATION_DATA_T*, PVOID);
using PFN_LdrRegisterDllNotification = LONG(NTAPI*)(ULONG, PFN_LdrDllNotification, PVOID, PVOID*);
PVOID g_dll_notif_cookie = nullptr;

VOID NTAPI on_dll_loaded_notification(ULONG reason, const LDR_DLL_NOTIFICATION_DATA_T* data, PVOID) {
    // 1 = LDR_DLL_NOTIFICATION_REASON_LOADED, 2 = LDR_DLL_NOTIFICATION_REASON_UNLOADED
    if ((reason != 1 && reason != 2) || !data || !data->Loaded.BaseDllName || !data->Loaded.BaseDllName->Buffer) return;
    const USHORT chars = data->Loaded.BaseDllName->Length / sizeof(wchar_t);
    if (chars == 11 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"nvapi64.dll", 11) == 0) {
        if (reason == 1) g_nvapi_hooks.hook_module(static_cast<HMODULE>(data->Loaded.DllBase));
        else g_nvapi_hooks.unhook_module(data->Loaded.DllBase, data->Loaded.SizeOfImage);
        return;
    }
    if (chars >= 10 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"dlssnr-amd", 10) == 0) {
        HMODULE mod = static_cast<HMODULE>(data->Loaded.DllBase);
        if (reason == 1) bind_dlssnr_peer_exports(mod);
        else unbind_dlssnr_peer_exports(mod);
        return;
    }
    if (chars == 13 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"sl.dlss_d.dll", 13) == 0) {
        if (!g_legacy_on.load(std::memory_order_acquire)) return;
        if (reason == 1) hook_sl_dlssd(static_cast<HMODULE>(data->Loaded.DllBase));
        else unhook_sl_dlssd(data->Loaded.DllBase, data->Loaded.SizeOfImage);
        return;
    }
    if (reason != 1) return;
    if ((chars == 12 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"vulkan-1.dll", 12) == 0) ||
        (chars == 14 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"winevulkan.dll", 14) == 0)) {
        hook_device_creation();
    } else if (chars == 9 && _wcsnicmp(data->Loaded.BaseDllName->Buffer, L"d3d12.dll", 9) == 0) {
        hook_d3d12_device_creation();
    }
}

using PFN_LdrUnregisterDllNotification = LONG(NTAPI*)(PVOID);

void register_dll_notification() {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) return;
    auto reg = reinterpret_cast<PFN_LdrRegisterDllNotification>(GetProcAddress(ntdll, "LdrRegisterDllNotification"));
    if (reg) reg(0, &on_dll_loaded_notification, nullptr, &g_dll_notif_cookie);
}

void unregister_dll_notification() {
    if (!g_dll_notif_cookie) return;
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        auto unreg = reinterpret_cast<PFN_LdrUnregisterDllNotification>(GetProcAddress(ntdll, "LdrUnregisterDllNotification"));
        if (unreg) unreg(g_dll_notif_cookie);
    }
    g_dll_notif_cookie = nullptr;
}

// ---- Process Termination Watch ----
using PFN_NtTerminateProcess = LONG(NTAPI*)(HANDLE, LONG);
PFN_NtTerminateProcess real_terminate = nullptr;
std::atomic<bool> g_terminate_said{false}, g_exiting{false};

LONG NTAPI hk_terminate(HANDLE process, LONG status) {
    const bool self = process == GetCurrentProcess() || (process && GetProcessId(process) == GetCurrentProcessId());
    if (self && !g_exiting.load(std::memory_order_acquire)) {
        if (static_cast<uint32_t>(status) < 0x40000000u) {
            openrr::pe::opti_plugin::flush_pending_font();
        }
        if (!g_terminate_said.exchange(true)) {
            log("[openrr] process is being ended by TerminateProcess (exit status 0x%08lX), thread %lu",
                static_cast<unsigned long>(status), GetCurrentThreadId());
        }
    }
    return real_terminate(process, status);
}

void watch_termination() {
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        void* fn = reinterpret_cast<void*>(GetProcAddress(ntdll, "NtTerminateProcess"));
        if (fn && MH_CreateHook(fn, reinterpret_cast<void*>(&hk_terminate), reinterpret_cast<void**>(&real_terminate)) == MH_OK)
            MH_EnableHook(fn);
    }
}

} // namespace

#ifdef _MSC_VER
#include <intrin.h>
#define RR_RETURN_ADDRESS() _ReturnAddress()
#else
#define RR_RETURN_ADDRESS() __builtin_return_address(0)
#endif

std::once_flag g_asi_init_once;
std::atomic<bool> g_asi_initialized{false};
bool g_host_has_openrr = false;

// OpenNR's OptiScaler runs OpenRR itself, and its plugin API comes from another OptiScaler edition with another table
// layout: the plugin stays out of that host. Its product version carries the fork tag.
bool host_runs_openrr(HMODULE host) {
    wchar_t path[MAX_PATH * 4]{};
    const DWORD n = host ? GetModuleFileNameW(host, path, DWORD(std::size(path))) : 0;
    if (!n || n >= std::size(path)) return false;
    DWORD ignored = 0;
    const DWORD size = GetFileVersionInfoSizeW(path, &ignored);
    if (!size) return false;
    std::vector<uint8_t> info(size);
    if (!GetFileVersionInfoW(path, 0, size, info.data())) return false;
    const std::wstring_view all(reinterpret_cast<const wchar_t*>(info.data()), size / sizeof(wchar_t));
    return all.find(L"-opennr") != std::wstring_view::npos;
}

void initialize_asi_from(void* caller) {
    std::call_once(g_asi_init_once, [caller] {
        HMODULE self = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                                reinterpret_cast<LPCWSTR>(&initialize_asi_from), &self))
            throw std::runtime_error("could not pin openrr-amd.asi");

        HMODULE opti = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(caller), &opti);
        if (!opti || opti == g_self) opti = GetModuleHandleW(nullptr);

        openrr::pe::set_module(opti);
        openrr::pe::enable_d3d12_dred();
        openrr::pe::install_crash_watch(opti);
        std::set_terminate([] {
            log("[openrr] std::terminate: an unhandled exception terminated an OpenRR thread");
            std::abort();
        });

        log("[openrr] openrr-amd.asi v%s (%s) loaded by %s",
            ONR_RR_RUNTIME_VERSION, OPENRR_BUILD_STAMP, openrr::u8::module_file(opti).c_str());
        if (host_runs_openrr(opti)) {
            g_host_has_openrr = true;
            log("[openrr] this OptiScaler is OpenNR's, with OpenRR built in: the plugin stays idle");
            g_asi_initialized.store(true, std::memory_order_release);
            return;
        }

        judge_executable();
        read_ini_barriers();
        probe_coexist_mochi();
        (void)openrr::pe::current_config();

        const MH_STATUS init = MH_Initialize();
        if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) {
            log("[openrr] MinHook could not start (%s): OpenRR device hooks unavailable", MH_StatusToString(init));
            g_asi_initialized.store(true, std::memory_order_release);
            return;
        }
        watch_termination();
        hook_device_creation();
        hook_d3d12_device_creation();
        register_dll_notification();

        g_nvapi_hooks.set_callbacks(&nvapi_can_provide, &nvapi_log_msg);
        if (opti && GetProcAddress(opti, "nvapi_QueryInterface") && !g_nvapi_hooks.hook_module(opti)) {
            log("[openrr] nvapi_QueryInterface could not be hooked in host module");
        }
        g_nvapi_hooks.hook_module(GetModuleHandleW(L"nvapi64.dll"));

        install_legacy_ngx(opti);

        g_asi_initialized.store(true, std::memory_order_release);
        log("[openrr] native OptiScaler plugin hooks ready (UnrealByExe=%s)", g_unreal_by_exe ? "yes" : "no");
    });
}

// Called by OptiScaler from its DllMain, under the loader lock: hooks and INI read only.
extern "C" __declspec(dllexport) int OpenRR_IsInDirectRecord() {
    return t_in_openrr_record != 0 ? 1 : 0;
}

extern "C" __declspec(dllexport) void InitializeASI() {
    try {
        initialize_asi_from(RR_RETURN_ADDRESS());
    } catch (...) {
    }
}

// Called by OptiScaler right after InitializeASI (still under loader lock for normal ASI plugins).
extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin) {
    try {
        initialize_asi_from(RR_RETURN_ADDRESS());
        if (g_host_has_openrr) return false;
        // With RegisterProvider OptiScaler calls the provider itself: the export hooks of InitializeASI come off
        // (also when Enabled = false keeps the provider out, so nothing of ours runs then).
        if (api && OPTI_API_HAS(api, RegisterProvider)) remove_legacy_ngx();
        return openrr::pe::opti_plugin::init(api, plugin, &openrr_provider_get_proc, &ensure_deferred_init);
    } catch (...) {
        return false;
    }
}

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = module;
        openrr::pe::split::set_self_module(module);
        DisableThreadLibraryCalls(module);
    } else if (reason == DLL_PROCESS_DETACH && reserved) {
        g_exiting = true;
        openrr::pe::opti_plugin::flush_pending_font();
        openrr::pe::remove_crash_watch();
        if (std::unique_lock<std::mutex> lock(g_ctx_mutex, std::try_to_lock); lock.owns_lock()) {
            for (auto& [id, sess] : g_vkd3d_sessions) if (sess) sess->abandon();
            for (auto& [id, ctx] : g_d3d12_rr) (void)ctx.release();
            for (auto& [id, ctx] : g_vk_rr) (void)ctx.release();
        }
        if (g_asi_initialized.load(std::memory_order_relaxed))
            openrr::pe::try_log("[openrr] process is ending (ExitProcess)");
        else
            openrr::pe::try_flush_log();
    } else if (reason == DLL_PROCESS_DETACH) {
        unregister_dll_notification();
        openrr::pe::remove_crash_watch();
        openrr::pe::flush_log();
    }
    return TRUE;
}
