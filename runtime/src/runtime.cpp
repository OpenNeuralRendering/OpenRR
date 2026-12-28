// SPDX-License-Identifier: GPL-3.0-or-later
// OpenNrRrRuntime.dll: the rr2 network (gpu/ library) behind the C interface of opennr_rr_api.h, on a Vulkan device
// of its own on the game's adapter. The game's textures are copied into a shared D3D12 buffer on the game's list,
// the network reads them there through Vulkan, and writes the result into a second shared buffer the game's list
// copies into its output texture. A shared fence pair orders the two queues. ABI 2 splits the network's submit at
// the denoised image (EnqueueNetwork / EnqueuePost) so the host can edit it on the game's queue in between.
// ABI 4, D3D12 backend: the same kernels (the Vulkan driver's pipeline ELFs) on the game's device, recorded into the
// game's list by Record / RecordPost; the Vulkan device then only builds the ELFs (and is the fallback).
// ABI 5, Vulkan host backend: a Vulkan game's own device (set up at its vkCreateDevice by PrepareVkDevice), the frame
// recorded into the game's command buffer by RecordVk.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef ONR_RR_BUILDING
#define ONR_RR_BUILDING
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <share.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "opennr_rr/d3d12.hpp"
#include "opennr_rr/engine.hpp"
#include "opennr_rr/gpu_arch.hpp"
#include "opennr_rr_api.h"
#include "../../gpu/src/rr_pal_binary.hpp"
#include "../../gpu/src/selftest_mark.hpp"
#include "vk_host.hpp"
#include "aco_runtime_trace.hpp"
#ifdef ONR_RR_STATIC
extern "C" void rr_vk_load(void);
#include "rr_pe_log.hpp"
#include "rr_d3d12_record.hpp"
#endif

using namespace onr;

namespace {

thread_local char t_error[1024] = {};

// contexts alive in the process. The flow kernels' windows spin on row flags, which only holds while one network runs
// at a time: two of them on two queues can fill the GPU with waiting windows whose producers never get launched (a
// GPU hang; Indiana Jones creates a second, small feature for another view). With more than one context every level
// keeps its barrier, and on a Vulkan game's device always (its features come and go with others in flight).
// ONR_RR_FLOW=0: never, =1: always (measurements).
std::atomic<int> g_live{0};
inline bool flow_env_enabled() {
    const char* e = getenv("ONR_RR_FLOW");
    return e && strcmp(e, "0") != 0;
}

// No memory is of the moment (another program, a level loading), not of the session: the hosts look for this start.
std::string memory_first(const std::string& what) {
    static constexpr const char* kCodes[] = {"(0x8007000e)", "failed (-1)", "failed (-2)", "bad allocation"};
    if (what.rfind(ONR_RR_OUT_OF_MEMORY, 0) != 0)
        for (const char* code : kCodes)
            if (what.find(code) != std::string::npos) return ONR_RR_OUT_OF_MEMORY + what;
    return what;
}

void check_hr(HRESULT hr, const char* what) {
    char b[200];
    snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
    if (FAILED(hr)) throw std::runtime_error(b);
}

void check_vk(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

int32_t fail(int32_t code, const std::string& what) {
    std::snprintf(t_error, sizeof(t_error), "%s", memory_first(what).c_str());
    return code;
}

std::wstring module_dir() {
    HMODULE m = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&module_dir), &m);
    wchar_t p[MAX_PATH] = {};
    GetModuleFileNameW(m, p, MAX_PATH);
    return std::filesystem::path(p).parent_path().wstring();
}

std::string utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

void copy_str(char* dst, size_t n, const std::string& s) {
    if (!n) return;
    size_t k = std::min(n - 1, s.size());
    memcpy(dst, s.data(), k);
    dst[k] = 0;
}

class Log {
public:
    ~Log() { close(); }
    void open(const std::wstring& path, bool new_session = false) {
#ifdef ONR_RR_STATIC
        // The plugin's own logger (rr_pe_log) owns openrr::pe::log_path() (beside OptiScaler in
        // game, or beside the module when loaded standalone); a host-specified path (the bench's
        // per-run log) is still written here, so every consumer keeps its file contract.
        auto norm = [](std::string s) {
            for (char& ch : s) if (ch == '/') ch = '\\';
            return s;
        };
        if (path == module_dir() + L"\\openrr-amd.log" ||
            _stricmp(norm(utf8(path)).c_str(), norm(openrr::pe::log_path()).c_str()) == 0) {
            std::lock_guard l(m_);
            if (new_session && f_) fclose(f_), f_ = nullptr;
            return;
        }
#endif
        std::lock_guard l(m_);
        if (new_session && f_) fclose(f_), f_ = nullptr;
        if (!f_) f_ = _wfsopen(path.c_str(), L"a", _SH_DENYNO);
    }
    void flush() {
#ifdef ONR_RR_STATIC
        openrr::pe::flush_log();
#endif
        std::lock_guard l(m_);
        if (f_) fflush(f_);
    }
    void close() {
        std::lock_guard l(m_);
        if (f_) fclose(f_), f_ = nullptr;
    }
    void operator()(const char* fmt, ...) {
        char b[4096];
        va_list a;
        va_start(a, fmt);
        vsnprintf(b, sizeof b, fmt, a);
        va_end(a);
#ifdef ONR_RR_STATIC
        // everything also goes to the plugin's crash-watch trail
        {
            size_t len = std::strlen(b);
            while (len > 0 && (b[len - 1] == '\n' || b[len - 1] == '\r')) b[--len] = '\0';
            openrr::pe::log("%s", b);
        }
#endif
        SYSTEMTIME t;
        GetLocalTime(&t);
        const ULONGLONG now = GetTickCount64();
        const bool urgent = std::strstr(b, "failed") || std::strstr(b, "error") || std::strstr(b, "warning") ||
                            std::strstr(b, "stall") || std::strstr(b, "crash") || std::strstr(b, "exception");
        std::lock_guard l(m_);
        if (!f_) return;
        fprintf(f_, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, b);
        if (urgent || now - last_flush_ >= 100) {
            fflush(f_);
            last_flush_ = now;
        }
    }

private:
    std::mutex m_;
    FILE* f_ = nullptr;
    ULONGLONG last_flush_ = 0;
};
Log g_log;

// ------------------------------------------------------------------------------------------------ formats

// runtime texel format codes (gpu/shaders/include/onr_texel.glsl)
enum Tf : uint32_t {
    TF_NONE = 0, TF_RGBA16F, TF_RGBA32F, TF_R11G11B10F, TF_RGB10A2, TF_RGBA8, TF_BGRA8, TF_RG16F, TF_RG32F, TF_R16F, TF_R32F,
    TF_R8, TF_R16, TF_D24, TF_D32S8, TF_RGBA16, TF_RGBA8_SNORM, TF_RGBA16_SNORM, TF_RG8, TF_RG16, TF_RGBA8_SRGB, TF_BGRA8_SRGB,
    TF_RG16_SNORM, TF_RGB9E5
};

Tf tf_of(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return TF_RGBA16F;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return TF_RGBA32F;
    case DXGI_FORMAT_R11G11B10_FLOAT: return TF_R11G11B10F;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return TF_RGB10A2;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return TF_RGBA8;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return TF_RGBA8_SRGB;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM: return TF_BGRA8;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return TF_BGRA8_SRGB;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: return TF_RG16F;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: return TF_RG32F;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: return TF_R16F;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT: return TF_R32F;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return TF_R8;
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM: return TF_R16;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: return TF_D24;
    case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: return TF_D32S8;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return TF_RGBA16;
    case DXGI_FORMAT_R8G8B8A8_SNORM: return TF_RGBA8_SNORM;
    case DXGI_FORMAT_R16G16B16A16_SNORM: return TF_RGBA16_SNORM;
    case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R8G8_UNORM: return TF_RG8;
    case DXGI_FORMAT_R16G16_UNORM: return TF_RG16;
    case DXGI_FORMAT_R16G16_SNORM: return TF_RG16_SNORM;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return TF_RGB9E5;
    default: return TF_NONE;
    }
}

// a Vulkan game's formats; depth formats as their depth aspect copies (D32S8 gives 4-byte texels, D24S8 the depth in
// the low 24 bits of 4)
Tf tf_of_vk(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: return TF_RGBA16F;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return TF_RGBA32F;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return TF_R11G11B10F;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return TF_RGB10A2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return TF_RGBA8;
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return TF_RGBA8_SRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return TF_BGRA8;
    case VK_FORMAT_B8G8R8A8_SRGB: return TF_BGRA8_SRGB;
    case VK_FORMAT_R16G16_SFLOAT: return TF_RG16F;
    case VK_FORMAT_R32G32_SFLOAT: return TF_RG32F;
    case VK_FORMAT_R16_SFLOAT: return TF_R16F;
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: return TF_R32F;
    case VK_FORMAT_R8_UNORM: return TF_R8;
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_D16_UNORM: return TF_R16;
    case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32: return TF_D24;
    case VK_FORMAT_R16G16B16A16_UNORM: return TF_RGBA16;
    case VK_FORMAT_R8G8B8A8_SNORM: return TF_RGBA8_SNORM;
    case VK_FORMAT_R16G16B16A16_SNORM: return TF_RGBA16_SNORM;
    case VK_FORMAT_R8G8_UNORM: return TF_RG8;
    case VK_FORMAT_R16G16_UNORM: return TF_RG16;
    case VK_FORMAT_R16G16_SNORM: return TF_RG16_SNORM;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return TF_RGB9E5;
    default: return TF_NONE;
    }
}

bool vk_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
// the aspects a layout transition of the image names: depth and stencil together for a combined format
VkImageAspectFlags vk_aspects(VkFormat f) {
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT)
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return vk_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

bool tf_unorm(Tf t) { return t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 || t == TF_RGBA16 || t == TF_RGBA8_SRGB || t == TF_BGRA8_SRGB; }
bool tf_writable(Tf t) {
    return t == TF_RGBA16F || t == TF_RGBA32F || t == TF_R11G11B10F || t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 ||
           t == TF_RGBA8_SRGB || t == TF_BGRA8_SRGB || t == TF_RGBA16 || t == TF_RGB9E5;
}
// as tf_bytes in onr_texel.glsl
uint32_t tf_bytes(Tf t) {
    switch (t) {
    case TF_RGBA32F: return 16;
    case TF_RGBA16F: case TF_RG32F: case TF_D32S8: case TF_RGBA16: case TF_RGBA16_SNORM: return 8;
    case TF_R16F: case TF_R16: case TF_RG8: return 2;
    case TF_R8: return 1;
    default: return 4;
    }
}

// ------------------------------------------------------------------------------------------------ interop

struct VkFns {
    PFN_vkGetMemoryWin32HandlePropertiesKHR memProps = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR importSem = nullptr;
};

// A committed D3D12 buffer of the game's device that the Vulkan device reads and writes by address.
struct SharedBuffer {
    ID3D12Resource* res = nullptr;
    HANDLE handle = nullptr;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
    UINT64 size = 0;

    void create_d3d(ID3D12Device* d, UINT64 bytes) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        // small shared buffers had their handles refused for a while in a game (E_INVALIDARG): never below 16 MB
        rd.Width = std::max((bytes + 65535) & ~UINT64(65535), UINT64(16) << 20);
        rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        HRESULT hr = d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
        check_hr(hr, "shared buffer: CreateCommittedResource");
        hr = d->CreateSharedHandle(res, nullptr, GENERIC_ALL, nullptr, &handle);
        check_hr(hr, "shared buffer: CreateSharedHandle");
        size = rd.Width;
    }

    void import(Device& dev, const VkFns& fn, ID3D12Device* d) {
        if (buf) return;
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check_vk(vkCreateBuffer(dev.vk(), &bi, nullptr, &buf), "vkCreateBuffer (shared)");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev.vk(), buf, &req);
        VkMemoryWin32HandlePropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
        if (fn.memProps(dev.vk(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, handle, &props) != VK_SUCCESS)
            throw std::runtime_error("vkGetMemoryWin32HandlePropertiesKHR");
        VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &af};
        ded.buffer = buf;
        VkImportMemoryWin32HandleInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &ded};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        imp.handle = handle;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        D3D12_RESOURCE_DESC rd = res->GetDesc();
        ai.allocationSize = std::max<UINT64>(req.size, d->GetResourceAllocationInfo(0, 1, &rd).SizeInBytes);
        ai.memoryTypeIndex = dev.mem_type_index(req.memoryTypeBits & props.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check_vk(vkAllocateMemory(dev.vk(), &ai, nullptr, &mem), "import of a D3D12 buffer");
        vkBindBufferMemory(dev.vk(), buf, mem, 0);
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = buf;
        addr = vkGetBufferDeviceAddress(dev.vk(), &da);
    }

    void release(VkDevice v) {
        if (buf) vkDestroyBuffer(v, buf, nullptr);
        if (mem) vkFreeMemory(v, mem, nullptr);
        if (handle) CloseHandle(handle);
        if (res) res->Release();
        *this = {};
    }
};

// A shared D3D12 fence the Vulkan device sees as a timeline semaphore.
struct SharedFence {
    ID3D12Fence* fence = nullptr;
    HANDLE handle = nullptr;
    VkSemaphore sem = VK_NULL_HANDLE;

    void create(ID3D12Device* d, Device& dev, const VkFns& fn) {
        if (FAILED(d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)))) throw std::runtime_error("shared fence");
        if (FAILED(d->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle))) throw std::runtime_error("shared fence handle");
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
        if (vkCreateSemaphore(dev.vk(), &si, nullptr, &sem) != VK_SUCCESS) throw std::runtime_error("vkCreateSemaphore");
        VkImportSemaphoreWin32HandleInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        im.semaphore = sem;
        im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
        im.handle = handle;
        if (fn.importSem(dev.vk(), &im) != VK_SUCCESS) throw std::runtime_error("import of the D3D12 fence");
    }

    void release(VkDevice v) {
        if (sem && v) vkDestroySemaphore(v, sem, nullptr);
        if (handle) CloseHandle(handle);
        if (fence) fence->Release();
        *this = {};
    }
};

void transition(ID3D12GraphicsCommandList* c, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    if (from == to) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
    c->ResourceBarrier(1, &b);
}

// ------------------------------------------------------------------------------------------------ context

// G_RAY is never read (rr2 has no input for it); the slots from G_RESP on get their buffers on their first frame, and
// from 16 on they are always copied (the D3D12 table holds 16 views)
enum Slot { G_COLOR, G_ALBEDO, G_SPEC, G_NORMALS, G_ROUGH, G_DEPTH, G_MV, G_HIT, G_RAY, G_TL, G_DM, G_SSS, G_RESP, G_CBT, G_DOF, G_SMV, G_TLO, G_TLMV,
           G_COUNT };

void frame_textures(const OnrRrFrame& g, const OnrRrTexture* (&tex)[G_COUNT]) {
    const OnrRrTexture* t[G_COUNT] = {&g.color, &g.diffuse_albedo, &g.specular_albedo, &g.normals, &g.roughness, &g.depth,
                                       &g.motion, &g.specular_hit_distance, &g.specular_ray_direction_hit_distance, &g.transparency_layer,
                                       &g.disocclusion_mask, &g.sss_guide, &g.responsivity_mask, &g.color_before_transparency,
                                       &g.depth_of_field_guide, &g.specular_motion, &g.transparency_opacity, &g.transparency_motion};
    std::copy(t, t + G_COUNT, tex);
}

struct Copy {
    bool present = false;
    Tf tf = TF_NONE;
    UINT64 offset = 0;
    UINT pitch = 0;
    uint32_t x = 0, y = 0;   // subrect base
    bool direct = false;     // D3D12: read from the texture itself, view `slot` of the recording's table
    uint32_t tw = 0, th = 0; // the texture's size
    uint32_t fmt = 0;        // its DXGI_FORMAT or VkFormat
    uint32_t rows = 0;       // rows of its copy
    bool padded = false;     // the extent read goes past the texture: the copy has that part too, zeros
};

struct Job {
    uint64_t seq = 0;
    OnrRrFrame f{};
    Copy in[G_COUNT];
    std::shared_ptr<SharedBuffer> input, output, image;
    UINT64 out_bytes = 0;
    UINT out_pitch = 0;
    Tf out_tf = TF_NONE;
    bool enqueued = false, output_recorded = false;
    // ABI 2: the network ran up to the denoised image; EnqueuePost runs the rest
    bool post_pending = false;
    uint32_t edit = ONR_RR_EDIT_OFF;
    UINT image_pitch = 0;
    bool image_half = false;   // rgba16f export (the host asked for it)
    bool colour_only = false;  // D3D12 -> Vulkan switch, a late Record: the scaled colour, without the network
    bool d3d = false;          // ABI 4: Record stopped at the image, RecordPost runs the rest
    std::unique_ptr<OnrRrVkImage[]> vk;   // vkd3d-proton hop: the frame's textures as Vulkan images, for RecordPost
};

// a readback copy of the disocclusion mask or the SSS guide, summed up in the log some frames later
struct GuideStats {
    ID3D12Resource* rb = nullptr;
    UINT64 bytes = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t tw = 0, th = 0, x = 0, y = 0, w = 0, h = 0;
    bool pending = false;
};

// frames in flight; each has a submit for the network (or the whole frame) and one for the post (ABI 2)
constexpr int kSlots = 3;
constexpr int kSubmits = 2 * kSlots;

}  // namespace

// vkd3d-proton's interop interfaces (include/vkd3d_device_vkd3d_ext.idl, LGPL-2.1-or-later, the vkd3d-proton authors),
// as TheAutomatic's OpenRR-ASI Linux port declares them (asi/src/rr_pe_vkd3d_interop.hpp)
MIDL_INTERFACE("39da4e09-bd1c-4198-9fae-86bbe3be41fd")
ID3D12DXVKInteropDevice : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetDXGIAdapter(REFIID iid, void** object) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetInstanceExtensions(UINT* count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceExtensions(UINT* count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceFeatures(const VkPhysicalDeviceFeatures2** features) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanHandles(VkInstance* instance, VkPhysicalDevice* physical, VkDevice* device) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanQueueInfo(ID3D12CommandQueue* queue, VkQueue* vk_queue, UINT32* family) = 0;
    virtual void STDMETHODCALLTYPE GetVulkanImageLayout(ID3D12Resource* resource, D3D12_RESOURCE_STATES state, VkImageLayout* layout) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo(ID3D12Resource* resource, UINT64* handle, UINT64* offset) = 0;
    virtual HRESULT STDMETHODCALLTYPE LockCommandQueue(ID3D12CommandQueue* queue) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnlockCommandQueue(ID3D12CommandQueue* queue) = 0;
};
MIDL_INTERFACE("902d8115-59eb-4406-9518-fe00f991ee65")
ID3D12DXVKInteropDevice1 : public ID3D12DXVKInteropDevice {
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo1(ID3D12Resource* resource, UINT64* handle, UINT64* offset, VkFormat* format) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, UINT32 family, ID3D12CommandQueue** queue) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandAllocator(D3D12_COMMAND_LIST_TYPE type, UINT32 family, ID3D12CommandAllocator** allocator) = 0;
    virtual HRESULT STDMETHODCALLTYPE BeginVkCommandBufferInterop(ID3D12CommandList* list, VkCommandBuffer* cmd) = 0;
    virtual HRESULT STDMETHODCALLTYPE EndVkCommandBufferInterop(ID3D12CommandList* list) = 0;
};
#ifdef __MINGW32__
__CRT_UUID_DECL(ID3D12DXVKInteropDevice, 0x39da4e09, 0xbd1c, 0x4198, 0x9f, 0xae, 0x86, 0xbb, 0xe3, 0xbe, 0x41, 0xfd)
__CRT_UUID_DECL(ID3D12DXVKInteropDevice1, 0x902d8115, 0x59eb, 0x4406, 0x95, 0x18, 0xfe, 0x00, 0xf9, 0x91, 0xee, 0x65)
#endif

namespace {

// vkd3d-proton (Proton): its interop and the D3D12 queue whose Vulkan queue takes our one-shot submits. Declared before
// the Device in Ctx so it goes after it: the Device's objects live on vkd3d-proton's VkDevice, which these keep alive.
struct Vkd3d {
    ID3D12DXVKInteropDevice1* vi = nullptr;
    ID3D12CommandQueue* q = nullptr;
    bool d24s8 = false;   // the GPU has D24_UNORM_S8_UINT (vkd3d-proton makes D24S8 resources D32S8 without it)
    // the denoised image of a hop: a D3D12 buffer of vkd3d-proton's the host reads, written by address; the ones it
    // replaced, kept until the end (lists in flight may still use them)
    ID3D12Resource* image = nullptr;
    UINT64 image_bytes = 0;
    VkDeviceAddress image_addr = 0;
    std::vector<ID3D12Resource*> old;
    ~Vkd3d() {
        for (auto* r : old) r->Release();
        if (image) image->Release();
        if (q) q->Release();
        if (vi) vi->Release();
    }
};

struct Ctx {
    Ctx() { ++g_live; }
    std::mutex m;
    ID3D12Device* d3d = nullptr;
    std::unique_ptr<Vkd3d> vkd3d;     // set: the frames go through Record into the game's list, on vkd3d-proton's device
    Device dev;
    VkFns fn;
    Kernels kern;                    // ingest, pack
    Kernels net;                      // the fast network (*_f); published by `built`
    Kernels net_legacy;               // beside the ACO set: the default set's, for Legacy (LLPC)
    std::atomic<bool> legacy_llpc{false};
    // the user's "Fast mode": the cheaper kernels (*_lt, Engine::set_lite), built once it is asked for
    Kernels net_lite, net_lx;   // net_lx: the experimental level, its _lx kernels and the mode's for the rest
    std::atomic<bool> lx_want{false};
    int lx_logged = -1;
    std::atomic<bool> lite_want{false}, lite_started{false}, lite_built{false}, lite_failed{false};
    std::atomic<bool> lx_built{false}, lx_failed{false};
    std::string lx_error;
    std::thread lite_builder;
    bool lite_logged = false;
    std::atomic<bool> f8_host_req{false};
    bool lite_has_fp8 = false;
    // FP8 on the default set (OnrRrSetFp8, 0.1.7): the mode's sets again with the _l8 kernels in front
    Kernels net_l8, net_lx8;
    std::atomic<bool> f8_started{false}, f8_built{false}, f8_failed{false};
    std::thread f8_builder;
    int f8_logged = -1;
    std::atomic<bool> built{false};
    std::atomic<bool> building{false};
    std::atomic<bool> quit{false};    // Destroy: the builders stop at the next kernel
    std::thread builder;
    Weights w;
    std::atomic<bool> weights_ok{false};
    Engine engine;
    RuntimeTrace trace;
    bool engine_ready = false;
    std::atomic<uint32_t> state{ONR_RR_STATE_BUILDING};
    std::string message, weights_source;
    std::wstring dlssd_path, shader_dir;
    uint32_t compiler_choice = 0;
    bool aco = false;
    bool aco_strict = false;
    bool aco_set = false;   // shader_dir holds the ACO set (its weight layout and push ABI), whatever compiles it
    std::string compiler_why;     // the ACO set asked for and not used: why
    I2 out_size{}, max_render{};
    SharedFence toVk, fromVk;
    uint64_t value = 0;
    std::shared_ptr<SharedBuffer> input, output, image, zeros;
    std::vector<std::shared_ptr<SharedBuffer>> retired;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kSubmits] = {};
    VkFence done[kSubmits] = {};
    VkQueryPool qp[kSubmits] = {};
    bool inflight[kSubmits] = {}, timed[kSubmits] = {};
    uint32_t nq[kSubmits] = {};
    uint32_t qnet[kSubmits][2] = {};   // first and end query of the network's dispatches in the submit
    uint64_t span[kSubmits][2] = {};   // GPU ticks of the first dispatch's start and the last one's end
    uint64_t hop_of[kSubmits] = {};    // ABI 3: the hop a submit belongs to, 0 for none
    uint64_t hops = 0;
    OnrRrHopTiming hop_ring[16] = {};
    float split[3] = {};               // ingest / network / pack time, ms, summed over split_n submits since the last log
    std::vector<double> gaps;          // ONR_RR_STAMPS: every timestamp interval, summed over gaps_n recordings
    uint32_t gaps_n = 0;
    std::vector<std::string> stamp_names;   // ONR_RR_STAMPS on D3D12: the dispatches, logged once
    uint32_t split_n = 0;
    Buffer guides[G_COUNT];
    Gpu* guides_dev = nullptr;
    Buffer out16;
    I2 guide_size{};
    uint64_t seq = 0, frames = 0;
    uint64_t reset_seq = 0;            // the last frame planned with a reset
    float gpu_last = 0;
    std::vector<float> gpu_hist;
    float gpu_raw_last = 0;
    std::vector<float> gpu_raw_hist;
    uint32_t gpu_timing_key = 0;
    float gpu_base_ms = 0;
    float gpu_clean_ms = 0;
    std::map<Job*, std::unique_ptr<Job>> jobs;
    std::string last_logged_error;
    uint32_t logged_edit = ONR_RR_EDIT_OFF;
    int logged_tl = -1;                // the transparency layer's presence last logged
    int logged_opt = -1;               // the disocclusion mask's and the SSS guide's presence last logged
    float logged_dm_scale = 1.0f;
    int logged_more = -1;              // the V4 guides' presence (and the hit distance's absence) last logged
    bool logged_ray = false;
    uint32_t logged_small = 0;         // the guides (bit = slot) logged as smaller than what is read of them
    bool reset_lost = false;           // a reset asked for by a frame that went unfinished
    GuideStats stats[2];               // disocclusion mask, SSS guide
    std::shared_ptr<std::atomic<bool>> stats_busy = std::make_shared<std::atomic<bool>>(false);   // a summing thread runs
    std::thread stats_thread;
    uint64_t stats_seq = 0;            // the frame their copies were recorded on
    ULONGLONG stats_tick = 0;
    // D3D12 backend (ABI 4): the game's device, its own kernels and buffers; d3d says it runs the frames
    std::unique_ptr<D3dDevice> dx;
    std::atomic<bool> use_d3d{false};
    std::string d3d_message;           // why it is not used
    Kernels dkern;                     // ingest, pack, d3d_ingest, d3d_pack, selftest on dx
    bool direct_ok = false;            // d3d_ingest / d3d_pack read and write the game's textures (their check passed)
    bool sampler_ok = true;            // D3D12: true once init_sampler()+d3d_check_sampler() pass; false on post_f fallback
    std::string last_fallback_sampler; // D3D12: reason why post fell back to manual post_f (empty when sampler_ok)
    Buffer dinput, doutput, dimage;    // the guides' copies, the output's rows, the denoised image (hop)
    uint64_t drecords = 0;             // recordings into the game's lists (dx ring slots)
    // the last footprint per guide slot: GetCopyableFootprints only when the texture's description or offset changes
    struct Footprint { D3D12_RESOURCE_DESC desc; UINT64 off, total; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; };
    Footprint fps[G_COUNT] = {};
    uint32_t dq[D3dDevice::kSlots] = {}, dqnet[D3dDevice::kSlots][2] = {};
    bool dqhop[D3dDevice::kSlots] = {};   // the slot holds a hop's first half, its RecordPost the rest
    float dhop_ms = 0;                    // that first half's time, added to the RecordPost's
    std::wstring cache_dir;
    std::wstring data_dir;
    // Vulkan host backend (ABI 5): dev is the game's device, the frames recorded into its command buffers
    bool vk_host = false;
    bool tiny_logged = false;          // the render is 16 pixels or fewer on an axis (prepare_network)
    bool small_view = false;           // Vulkan host: a secondary view's feature, the colour scaled without the network
    bool vk_direct_in_req = false;
    bool vk_direct_out_req = false;
    bool vk_direct_in_ok = false;
    bool vk_direct_out_ok = false;
    bool last_direct_in = false;
    bool last_direct_out = false;
    bool last_direct_out_downsample = false;
    uint32_t last_direct_in_mask = 0;
    std::string last_fallback_in;
    std::string last_fallback_out;
    std::string logged_direct;
    static constexpr uint32_t kHostSlots = 64;
    VkQueryPool hqp[kHostSlots] = {};
    uint32_t hq[kHostSlots] = {}, hqnet[kHostSlots][2] = {};
    bool hqhop[kHostSlots] = {};      // vkd3d-proton: the slot holds a hop's first half, its RecordPost the rest
    float hhop_ms = 0;                // that first half's time, added to the RecordPost's
    uint64_t hrecords = 0;
    Buffer vhq_seq;
    uint64_t* vhq_seq_map = nullptr;
    uint64_t hq_seq_gen = 0;
    uint64_t hq_expect[kHostSlots] = {};
    Buffer vinput, voutput;            // the guides' copies, the output's rows
    VkImageLayout logged_layout[G_COUNT + 1] = {};
    int logged_flow = -1;
    int logged_paths = -1;

    void set_message(const std::string& s) {
        message = memory_first(s);
        g_log("%s", message.c_str());
    }
};

std::string format_pipeline_error(const Ctx* c, const char* backend, const char* stage, const std::string& kernel,
                                  const std::string& underlying) {
    if (underlying.rfind("[backend=", 0) == 0) return underlying;
    const auto& info = c->dev.info();
    const char* aco_target = onr::arch::aco_target_for_mach(info.elf_mach);
    std::string pkg = utf8(c->shader_dir);
    if (c->dev.info().is_radv && !c->use_d3d) {
        pkg = utf8(c->shader_dir) + " (radv-native-aco)";
    } else if (c->aco) {
        pkg = utf8(c->data_dir) + "\\aco\\" + (aco_target ? aco_target : "none") + "\\openrr-d3d12-v1";
#ifdef OPENRR_TEST_HOOKS
        if (const char* env_dir = getenv("ONR_ACO_DIR"); env_dir && *env_dir) pkg = env_dir;
#endif
    }
    char hdr[512];
    snprintf(hdr, sizeof hdr, "[backend=%s arch=%s mach=0x%x target=%s pkg=%s stage=%s kernel=%s]: ",
             backend, onr::arch::arch_name(info.arch), info.elf_mach, aco_target ? aco_target : "none",
             pkg.c_str(), stage, kernel.empty() ? "<none>" : kernel.c_str());
    return std::string(hdr) + underlying;
}

void load_named(Ctx* c, Kernels& k, Gpu& d, const char* backend, const char* stage, const std::vector<std::string>& names,
                const char* lite = nullptr) {
    for (const auto& n : names) {
        if (c->quit) throw std::runtime_error("destroyed while building");
        try {
            lite ? k.load_required_variants(d, utf8(c->shader_dir), {n}, lite) : k.load(d, utf8(c->shader_dir), {n});
        } catch (const std::exception& e) {
            throw std::runtime_error(format_pipeline_error(c, backend, stage, lite ? (n + lite) : n, e.what()));
        }
    }
}

// optional: the enc0 halves with the 64-byte record, for a depth of field guide or a responsivity mask
void load_wide(Ctx* c, Kernels& k, Gpu& d, const char* backend) {
    for (const char* n : {"enc0_attr_f_w", "enc0_stage_32_64_f_w", "d3d_enc0_attr_f_w"}) {
        if (!strncmp(n, "d3d_", 4) && !k.has("d3d_enc0_attr_f")) continue;
        try {
            load_named(c, k, d, backend, "wide", {n});
        } catch (const std::exception& e) {
            if (c->aco || (!c->use_d3d && c->dev.info().is_radv)) throw;
            g_log("%s not loaded (the responsivity mask and the depth of field guide are left out): %s", n, e.what());
        }
    }
}

// the small levels without barriers between them (Engine::flow_kernel_names), only with ONR_RR_FLOW=1; without them
// each keeps its barrier (the package has no _fl kernels: they come from a build folder)
void load_flow(Ctx* c, Kernels& k, Gpu& d, const char* backend) {
    if (!flow_env_enabled()) return;
    try {
        load_named(c, k, d, backend, "flow", Engine::flow_kernel_names());
    } catch (const std::exception& e) {
        g_log("small levels with barriers (flow kernels not loaded): %s", e.what());
    }
}

void build_lite(Ctx* c);

void load_vk_net_all(Ctx* c, Kernels& k, const std::vector<std::string>& names) {
    const char* be = c->vk_host ? "vulkan-host" : "vulkan-bridge";
    load_named(c, k, c->dev, be, "base", names);
    if (c->vk_host && c->vk_direct_out_ok) {
        try {
            load_named(c, k, c->dev, be, "direct", {"d3d_downsample", "d3d_downsample_tl"});
        } catch (const std::exception& e) {
            if (c->aco) throw;
            g_log("downsample into the output image off: %s", e.what());
        }
    }
    if (c->vk_host && c->vk_direct_in_ok) {
        try {
            load_named(c, k, c->dev, be, "direct", {"d3d_enc0_attr_f", "d3d_ae"});
        } catch (const std::exception& e) {
            if (c->aco) throw;
            g_log("guides through the ingest: %s", e.what());
        }
    }
    load_wide(c, k, c->dev, be);
    load_flow(c, k, c->dev, be);
}

void resolve_compiler(Ctx* c, bool vulkan_backend);

// RADV with the ACO set (shaders-radv): the set as on Windows, compiled from its SPIR-V by the driver's own ACO
bool radv_aco_set(const Ctx* c) { return !c->use_d3d && c->dev.info().is_radv && c->aco_set; }

const char* active_compiler_label(const Ctx* c) {
    return (c->aco || (!c->use_d3d && c->dev.info().is_radv)) ? "ACO" : "LLPC";
}

// the GPU or its device went with it: nothing else is tried
bool d3d_gone(const Ctx* c, const char* why) {
    return (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) || strstr(why, "did not finish");
}

// A driver this build does not know (other PAL metadata, an ELF or a record it refuses, no AMD extension) leaves D3D12
// or the ACO records for what the driver compiles itself. Not without memory, nor for a driver too old, which is told to
// the user.
bool try_safer(const Ctx* c, const char* why) {
    return !c->quit && !d3d_gone(c, why) && !strstr(why, pal::kOldDriver) && memory_first(why).rfind(ONR_RR_OUT_OF_MEMORY, 0) != 0;
}

// the default kernels through the driver's compiler from now on; returns what without format_pipeline_error's header,
// which the menus' short lines have no room for
std::string leave_aco(Ctx* c, const std::string& what, bool vulkan) {
    const size_t p = what.rfind("]: ");
    const std::string why = p == std::string::npos ? what : what.substr(p + 3), first = c->aco ? why : c->compiler_why;
    if (c->aco) c->compiler_choice = ONR_RR_COMPILER_LLPC;
    resolve_compiler(c, vulkan);
    if (!c->aco) c->compiler_why = first;
    return why;
}

void load_vk_utility(Ctx* c, const char* backend, const std::vector<std::string>& names) {
    try {
        load_named(c, c->kern, c->dev, backend, "utility", names);
    } catch (const std::exception& e) {
        if (!c->aco || !try_safer(c, e.what())) throw;
        g_log("the ACO kernels are not usable here, the driver's compiler from now on: %s", e.what());
        c->kern.unload(c->dev);
        leave_aco(c, e.what(), true);
        load_named(c, c->kern, c->dev, backend, "utility", names);
    }
}

void build_network(Ctx* c) {
    try {
        if (!c->weights_ok) {
            auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!build_weights(c->dlssd_path, c->w, err)) throw std::runtime_error("nvngx_dlssd.dll: " + err);
            c->weights_ok = true;
            g_log("weights rebuilt from %s (version %s) in %.0f ms", c->weights_source.c_str(), c->w.version.c_str(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        auto t0 = std::chrono::steady_clock::now();
        auto names = Engine::kernel_names(c->w, true);
        Kernels& k = c->net;
        auto load_d3d_net_all = [&](Kernels& k) {
            load_named(c, k, *c->dx, "d3d12", "base", names);
            // test: the build failure the fallback below answers, with valid kernels only
            if (getenv("ONR_RR_TEST_D3D12_BUILD_FAIL")) throw std::runtime_error("ONR_RR_TEST_D3D12_BUILD_FAIL");
            try {   // optional: the downsample straight into the output texture (without them, d3d_pack)
                load_named(c, k, *c->dx, "d3d12", "direct", {"d3d_downsample", "d3d_downsample_tl"});
            } catch (const std::exception& e) {
                if (c->aco) throw;
                g_log("downsample into the output texture off: %s", e.what());
            }
            try {   // optional: the guides read from the game's textures by the network (without them, the ingest)
                load_named(c, k, *c->dx, "d3d12", "direct", {"d3d_enc0_attr_f", "d3d_ae"});
            } catch (const std::exception& e) {
                if (c->aco) throw;
                g_log("guides through the ingest: %s", e.what());
            }
            load_wide(c, k, *c->dx, "d3d12");
            load_flow(c, k, *c->dx, "d3d12");
        };
        if (c->use_d3d) {
            const uint32_t h0 = c->dx->cache_hits(), m0 = c->dx->cache_misses();
            try {
                bool again = false;
                try {
                    load_d3d_net_all(k);
                } catch (const std::exception& e) {
                    if (!c->aco_strict || c->engine_ready || !try_safer(c, e.what())) throw;
                    std::lock_guard l(c->m);
                    k.unload(*c->dx);
                    g_log("the ACO kernels are not usable here, the driver's compiler from now on: %s", e.what());
                    leave_aco(c, e.what(), false);
                    c->dx->set_llpc_loads(true);
                    again = true;
                }
                if (again) load_d3d_net_all(k);
                g_log("network kernels ready on D3D12 (%zu pipelines: %u ELFs from the cache, %u built%s, compiler=%s) in %.1f s",
                      names.size(), c->dx->cache_hits() - h0, c->dx->cache_misses() - m0,
                      c->dx->plain_psos() ? (", " + std::to_string(c->dx->plain_psos()) + " PSOs without root signature").c_str() : "",
                      c->aco ? "ACO" : "LLPC",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            } catch (const std::exception& e) {
                // the network never ran on D3D12 here: the frames simply go to Vulkan from now on (when !aco_strict)
                const bool to_vk = !c->engine_ready && !c->aco_strict;
                // Create loads these only when it starts on Vulkan; before the switch, which the next frame may see
                if (to_vk) load_named(c, c->kern, c->dev, "vulkan-bridge", "utility", {"ingest", "pack"});
                std::lock_guard l(c->m);
                k.unload(*c->dx);
                if (!to_vk) throw;
                c->use_d3d = false;
                c->sampler_ok = true;
                c->last_fallback_sampler.clear();
                g_log("D3D12 backend off, Vulkan from now on: a network kernel did not build on D3D12: %s", e.what());
                c->d3d_message = leave_aco(c, e.what(), true);
                t0 = std::chrono::steady_clock::now();
            }
        }
        if (!c->use_d3d) {
            try {
                load_vk_net_all(c, k, names);
            } catch (const std::exception& e) {
                {
                    std::lock_guard l(c->m);
                    k.unload(c->dev);
                    if (c->aco && try_safer(c, e.what())) {
                        leave_aco(c, e.what(), true);
                    } else if (radv_aco_set(c)) {
                        c->aco_set = false;
                        c->compiler_why = e.what();
                        c->shader_dir = c->data_dir + L"\\shaders";
                        c->dev.set_radv_aco_set(false);
                    } else throw;
                }
                g_log("the ACO set did not load, the default kernels from now on: %s", e.what());
                load_vk_net_all(c, k, names);
            }
            g_log("network kernels ready (%zu pipelines: %u from .nrb cache, %u built, compiler=%s) in %.1f s",
                  names.size(), c->dev.aco_cache_hits(), c->dev.aco_cache_misses(), active_compiler_label(c),
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        // Legacy keeps 0.1.7's kernels beside the ACO set: the same image, and the ACO set's Legacy costs ~7% more GPU
        // time on RX 9000. Without them (a kernel failed) Legacy runs the ACO set's.
        if (c->aco || radv_aco_set(c)) {
            Gpu& d = c->use_d3d ? static_cast<Gpu&>(*c->dx) : static_cast<Gpu&>(c->dev);
            const std::wstring aco_dir = c->shader_dir;
            c->shader_dir = c->data_dir + L"\\shaders";
            d.set_llpc_loads(true);
            const auto t1 = std::chrono::steady_clock::now();
            try {
                c->use_d3d ? load_d3d_net_all(c->net_legacy) : load_vk_net_all(c, c->net_legacy, names);
                auto a = c->net.names(), b = c->net_legacy.names();
                std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
                if (a != b) throw std::runtime_error("not the same kernels as the ACO set");
                c->legacy_llpc = true;
                g_log("Legacy kernels ready (%zu pipelines, %s) in %.1f s", b.size(), c->aco ? "compiler=LLPC" : "the default set",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
            } catch (const std::exception& e) {
                { std::lock_guard l(c->m); c->net_legacy.unload(d); }
                g_log("Legacy runs the ACO set (the default set did not load: %s)", e.what());
            }
            d.set_llpc_loads(false);
            c->shader_dir = aco_dir;
        }
        if (c->lite_want && !c->lite_started.exchange(true)) build_lite(c);
        c->built = true;
    } catch (const std::exception& e) {
        std::lock_guard l(c->m);
        c->state = ONR_RR_STATE_FAILED;
        c->set_message(std::string("network not built: ") + e.what());
    }
    c->building = false;
}

// Build-declared fast-mode variants matching gpu/fastmode.cmake & asi/build/build_shaders.py (41 _lt, 18 _lx).
static const std::vector<std::string>& declared_core_lt_stems() {
    static const std::vector<std::string> v = {
        "pooled_history2", "enc0_attr_f", "post_f", "downsample", "downsample_tl", "dfn_export", "dfn_import",
        "post_dlt_f", "enc0_stage_32_64_f", "enc0_stage_32_64_k32_f", "enc_stage_64_64_96_f", "enc_stage_96_128_128_f",
        "enc_stage_128_128_160_f", "enc_stage_160_256_160_f", "enc_stage_160_256_0_f",
        "dec_up_160_256_160_f", "dec_dfn_160_256_f", "dec_up_128_128_160_f", "dec_dfn_128_128_f",
        "dec_up_96_128_128_f", "dec_dfn_96_128_f", "dec_up_64_64_96_f", "dec_dfn_64_64_f",
        "dec_up_32_64_64_f", "dec_head_32_64_f",
    };
    return v;
}
static const std::vector<std::string>& declared_wide_lt_stems() {
    static const std::vector<std::string> v = {"enc0_attr_f_w", "enc0_stage_32_64_f_w"};
    return v;
}
static const std::vector<std::string>& declared_direct_lt_stems() {
    static const std::vector<std::string> v = {"d3d_downsample", "d3d_downsample_tl", "d3d_enc0_attr_f", "d3d_enc0_attr_f_w"};
    return v;
}
static const std::vector<std::string>& declared_lx_stems() {
    static const std::vector<std::string> v = {
        "enc0_attr_f", "enc0_attr_f_w", "d3d_enc0_attr_f", "d3d_enc0_attr_f_w",
        "post_f", "post_dlt_f",
        "enc0_stage_32_64_f", "enc0_stage_32_64_k32_f", "dec_up_32_64_64_f", "dec_head_32_64_f", "enc0_stage_32_64_f_w",
        "enc_stage_64_64_96_f", "dec_up_64_64_96_f", "dec_dfn_64_64_f",
        "enc_stage_96_128_128_f", "dec_up_96_128_128_f", "dec_dfn_96_128_f",
        "dec_up_128_128_160_f",
    };
    return v;
}

// the FP8 sets of the default kernels: _l8 where there is one, the mode's kernels for the rest (and the experimental
// level's _lx in front of both)
void build_f8(Ctx* c) {
    Gpu& d = c->use_d3d ? static_cast<Gpu&>(*c->dx) : static_cast<Gpu&>(c->dev);
    auto t0 = std::chrono::steady_clock::now();
    auto each = [&](Kernels& k, const char* sfx) {
        for (const auto& n : c->net.names()) {
            if (c->quit) throw std::runtime_error("destroyed while building");
            k.load_lite(d, utf8(c->shader_dir), {n}, sfx);
        }
    };
    try {
        each(c->net_l8, "_l8");
        const size_t n8 = c->net_l8.names().size();
        if (!n8) throw std::runtime_error("no *_l8 kernels in the shader folder");
        each(c->net_l8, "_lt");
        if (!c->net_lx.names().empty()) {
            each(c->net_lx8, "_lx");
            each(c->net_lx8, "_l8");
            each(c->net_lx8, "_lt");
        }
        g_log("fp8 kernels ready (%zu of their own) in %.2f s", n8,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        c->f8_built = true;
    } catch (const std::exception& e) {
        { std::lock_guard l(c->m); c->net_l8.unload(d); c->net_lx8.unload(d); }
        c->f8_failed = true;
        g_log("fp8 not available: %s", e.what());
    }
}

// the cheaper kernels, beside the running ones; until they are ready the frames stay on the others
void build_lite(Ctx* c) {
    Gpu& d = c->use_d3d ? static_cast<Gpu&>(*c->dx) : static_cast<Gpu&>(c->dev);
    const char* be = c->vk_host ? "vulkan-host" : c->use_d3d ? "d3d12" : "vulkan-bridge";
    auto t0 = std::chrono::steady_clock::now();
    auto collect_lt_stems = [&]() {
        std::vector<std::string> req = declared_core_lt_stems();
        if (!c->aco_set) std::erase(req, std::string("enc0_stage_32_64_k32_f"));   // the ACO set's reset path only
        for (const auto& s : declared_wide_lt_stems()) req.push_back(s);
        if (c->use_d3d || (c->vk_host && c->direct_ok) || c->net.has("d3d_downsample") || c->net.has("d3d_enc0_attr_f")) {
            for (const auto& s : declared_direct_lt_stems()) req.push_back(s);
        }
        if (c->net.has("enc_stage_96_128_128_fl")) {
            for (const auto& s : Engine::flow_kernel_names()) req.push_back(s);
        }
        return req;
    };
    try {
        const uint32_t h0 = c->use_d3d ? c->dx->cache_hits() : c->dev.aco_cache_hits(),
                       m0 = c->use_d3d ? c->dx->cache_misses() : c->dev.aco_cache_misses();
        const std::vector<std::string> lt_req = collect_lt_stems();
        load_named(c, c->net_lite, d, be, "fast_lt", lt_req, "_lt");
        if (c->net_lite.names().size() != lt_req.size())
            throw std::runtime_error(format_pipeline_error(c, be, "fast_lt", "<set>",
                "loaded fast_lt kernel count mismatch (" + std::to_string(c->net_lite.names().size()) + "/" + std::to_string(lt_req.size()) + ")"));
        bool lx_ok = false;
        size_t lx_loaded_count = 0;
        std::string lx_err;
        try {
            const std::unordered_set<std::string> lt_set(lt_req.begin(), lt_req.end());
            std::vector<std::string> lx_req;
            // the default set's experimental level has its own kernels for these four only (as in 0.1.7)
            static const std::unordered_set<std::string> default_lx = {
                "enc0_stage_32_64_f", "dec_up_32_64_64_f", "dec_head_32_64_f", "enc0_stage_32_64_f_w"};
            for (const auto& s : declared_lx_stems()) {
                if (lt_set.count(s) && (c->aco_set || default_lx.count(s))) lx_req.push_back(s);
            }
            load_named(c, c->net_lx, d, be, "fast_lx", lx_req, "_lx");
            if (c->net_lx.names().size() != lx_req.size())
                throw std::runtime_error(format_pipeline_error(c, be, "fast_lx", "<set>",
                    "loaded fast_lx kernel count mismatch (" + std::to_string(c->net_lx.names().size()) + "/" + std::to_string(lx_req.size()) + ")"));
            lx_loaded_count = lx_req.size();
            std::vector<std::string> backfill;
            for (const auto& s : lt_req) {
                if (!c->net_lx.has(s)) backfill.push_back(s);
            }
            load_named(c, c->net_lx, d, be, "fast_lx", backfill, "_lt");
            if (c->net_lx.names().size() != c->net_lite.names().size())
                throw std::runtime_error(format_pipeline_error(c, be, "fast_lx", "<set>",
                    "fast_lx combined kernel count mismatch (" + std::to_string(c->net_lx.names().size()) + "/" + std::to_string(c->net_lite.names().size()) + ")"));
            lx_ok = true;
        } catch (const std::exception& e) {
            c->net_lx.unload(d);
            lx_err = e.what();
        }
        std::string fail_msg;
        {
            std::lock_guard l(c->m);
            if (lx_ok) {
                c->lx_built = true;
                c->lx_failed = false;
                c->lx_error.clear();
            } else {
                c->lx_built = false;
                c->lx_failed = true;
                c->lx_error = lx_err;
                if (c->lx_want) {
                    c->engine.set_lite(nullptr);
                    c->engine.set_lite_on(false);
                    c->engine.set_deep_on(false);
                    if (c->aco_strict && !try_safer(c, lx_err.c_str())) {
                        c->state = ONR_RR_STATE_FAILED;
                        fail_msg = lx_err;
                        c->set_message(fail_msg);
                    }
                }
            }
            if (fail_msg.empty()) c->lite_built = true;
        }
        if (!fail_msg.empty()) {
            g_log("experimental fast mode not available: %s", lx_err.c_str());
            return;
        }
        g_log("experimental level: %zu kernels of its own%s",
              lx_ok ? lx_loaded_count : size_t(0),
              lx_ok ? "" : (std::string(" (unavailable: ") + lx_err + ")").c_str());
        g_log("fast mode kernels ready (%zu pipelines: %u from cache, %u built, compiler=%s) in %.2f s",
              c->net_lite.names().size(),
              (c->use_d3d ? c->dx->cache_hits() : c->dev.aco_cache_hits()) - h0,
              (c->use_d3d ? c->dx->cache_misses() : c->dev.aco_cache_misses()) - m0,
              active_compiler_label(c),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (!c->aco_set && c->f8_host_req && !c->f8_started.exchange(true)) build_f8(c);   // asked with the mode: right after it
    } catch (const std::exception& e) {
        {
            std::lock_guard l(c->m);
            c->engine.set_lite(nullptr);
            c->engine.set_lite_on(false);
            c->engine.set_deep_on(false);
            c->net_lite.unload(d);
            c->net_lx.unload(d);
            c->lite_built = false;
            c->lite_failed = true;
            c->lx_built = false;
            c->lx_failed = true;
            c->lx_error = e.what();
            if (c->aco_strict && !try_safer(c, e.what())) {   // the Legacy kernels go on
                c->state = ONR_RR_STATE_FAILED;
                c->set_message(e.what());
            }
        }
        g_log("fast mode not available: %s", e.what());
    }
}

void start_build(Ctx* c) {
    if (c->building.exchange(true)) return;
    if (c->builder.joinable()) c->builder.join();
    c->builder = std::thread(build_network, c);
}

Buffer make_buffer(Gpu& d, size_t n) {
    Buffer b = d.create_unzeroed(n + 64);
    d.fill(b, 0);
    return b;
}

// the guides in the kernels' formats, on the device that runs the frames (preallocated up to max_render for DRS)
void ensure_guides(Ctx* c, Gpu& d, I2 render) {
    I2 cap{std::max({render.x, c->max_render.x, c->guide_size.x}),
           std::max({render.y, c->max_render.y, c->guide_size.y})};
    if (c->guides_dev == &d && cap.x <= c->guide_size.x && cap.y <= c->guide_size.y) return;
    if (c->guides_dev)
        for (auto& b : c->guides)
            if (b.addr) c->guides_dev->destroy(b);
    c->guide_size = {};
    c->guides_dev = &d;
    size_t px = size_t(cap.x) * cap.y;
    const size_t bpp[G_COUNT] = {8, 4, 4, 8, 2, 4, 4, 2, 0, 8, 4, 4};   // the rest: on their first frame (record_frame)
    const bool skip_prealloc_guides = (c->use_d3d && c->direct_ok) || (c->vk_host && c->vk_direct_in_ok);
    if (!skip_prealloc_guides) {
        struct BatchScope {
            Gpu& dev;
            bool active = true;
            void commit() {
                active = false;
                dev.end_batch();
            }
            ~BatchScope() {
                if (!active) return;
                try { dev.end_batch(); } catch (...) {}
            }
        } batch{d};
        d.begin_batch();
        for (int i = 0; i < G_COUNT; ++i)
            if (bpp[i]) c->guides[i] = make_buffer(d, px * bpp[i]);
        batch.commit();
    }
    c->guide_size = cap;
}

// ingest push constants (gpu/shaders/ingest.comp): every guide in one dispatch
struct IngestPC {
    uint32_t pad[3];
    float depth_sign;
    uint64_t src;
    uint64_t dst[8];
    uint32_t g[8][4];   // offset, pitch, format | kind << 8 | flags << 16 | channel << 24, base x | y << 16
    I2 size;
    float proj[4];
};
static_assert(sizeof(IngestPC) <= 256);
struct PackPC {
    uint64_t src, dst;
    I2 src_size, dst_size;
    uint32_t pitch, fmt;
};

// the projection that turns hardware depth into view depth, and the sign that makes view depth positive ahead
void depth_projection(const OnrRrFrame& f, float proj[4], float& sign) {
    const float persp[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, -0.1f, 0};
    bool zero = true;
    for (int i = 0; i < 16; ++i)
        if (f.view_to_clip[i] != 0.0f) { zero = false; break; }
    const float* m = zero ? persp : f.view_to_clip;
    proj[0] = m[10], proj[1] = m[11], proj[2] = m[14], proj[3] = m[15];
    sign = m[11] < 0 ? -1.0f : 1.0f;
}

// the part of the layer's motion vectors the downsample reads: from the subrect, at most the output size
I2 tlmv_extent(const Ctx* c, const Job& j) {
    const Copy& cp = j.in[G_TLMV];
    if (!cp.present) return {};
    const int64_t w = int64_t(cp.tw) - j.f.transparency_motion.x, h = int64_t(cp.th) - j.f.transparency_motion.y;
    return {int32_t(std::clamp<int64_t>(w, 1, c->out_size.x)), int32_t(std::clamp<int64_t>(h, 1, c->out_size.y))};
}

EngineFrame engine_frame(const Ctx* c, const Job& j) {
    const OnrRrFrame& f = j.f;
    float proj[4], sign;
    depth_projection(f, proj, sign);
    EngineFrame ef;
    ef.render = {int32_t(f.render_width), int32_t(f.render_height)}, ef.output = c->out_size;
    ef.jitter[0] = f.jitter_x, ef.jitter[1] = f.jitter_y;
    ef.mv_scale[0] = f.mv_scale_x, ef.mv_scale[1] = f.mv_scale_y;
    memcpy(ef.world_to_view, f.world_to_view, sizeof ef.world_to_view);
    memcpy(ef.view_to_clip, f.view_to_clip, sizeof ef.view_to_clip);
    ef.depth_sign = sign;
    ef.reset = (f.flags & ONR_RR_FRAME_RESET) != 0;
    ef.mv_jittered = (f.flags & ONR_RR_FRAME_MV_JITTERED) != 0;
    if (j.in[G_TL].present) ef.transparency = c->guides[G_TL].addr;
    if (j.in[G_DM].present) ef.disocclusion = c->guides[G_DM].addr;
    if (j.in[G_SSS].present) ef.sss = c->guides[G_SSS].addr;
    if (j.in[G_RESP].present) ef.responsivity = c->guides[G_RESP].addr;
    if (j.in[G_CBT].present) ef.color_before_transparency = c->guides[G_CBT].addr;
    if (j.in[G_DOF].present) ef.depth_of_field = c->guides[G_DOF].addr;
    if (j.in[G_SMV].present) ef.specular_motion = c->guides[G_SMV].addr;
    if (j.in[G_TL].present && j.in[G_TLO].present) ef.transparency_opacity = c->guides[G_TLO].addr;
    if (j.in[G_TL].present && j.in[G_TLMV].present)
        ef.transparency_motion = c->guides[G_TLMV].addr, ef.transparency_motion_size = tlmv_extent(c, j);
    ef.no_hit = !j.in[G_HIT].present;
    return ef;
}

// where one recording goes: the Vulkan device or the D3D12 one, its ingest / pack kernels, the buffers the guides
// were copied into, the output rows go to and the denoised image goes through, and the network's two queries
struct Rec {
    Gpu& d;
    const Kernels& k;
    uint64_t input, output, image;
    uint32_t* qnet;
    const char* ingest = "ingest";
    const char* pack = "pack";
    uint32_t out_fmt = 0, out_pitch = 0;   // D3D12 straight into the output texture: TF_RGBA16F | 256, x | y << 16
    ID3D12GraphicsCommandList* diagnostic_list = nullptr;
};

template <size_t N> void rr_marker(ID3D12GraphicsCommandList* list, const wchar_t (&label)[N]) {
    if (list) list->SetMarker(0, label, sizeof(label));
}

void record_pack(Ctx* c, Rec& r, Job& j) {
    rr_marker(r.diagnostic_list, L"OpenRR: pack output");
    if (!c->out16.addr) c->out16 = r.d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
    r.d.barrier();
    PackPC pk{c->out16.addr, r.output, c->out_size, c->out_size, r.out_fmt ? r.out_pitch : j.out_pitch, r.out_fmt ? r.out_fmt : uint32_t(j.out_tf)};
    r.d.dispatch(r.k[r.pack], &pk, sizeof pk, div_up(c->out_size.x, 16), div_up(c->out_size.y, 16));
}

// ABI 2, second submit (ABI 4: RecordPost): the host's edit back in, the post, the downsample and the output
void record_post(Ctx* c, Rec& r, Job& j, Tf edited) {
    DfnImport in;
    DfnEdit edit = DfnEdit::none;
    if (edited != TF_NONE) {
        in = DfnImport{r.image, (j.f.render_width * tf_bytes(edited) + 255) & ~255u, uint32_t(edited)};
        edit = j.edit == ONR_RR_EDIT_DISPLAY ? DfnEdit::display : DfnEdit::loop;
    }
    const bool img = r.out_fmt && c->engine.output_image_ok();
    c->engine.set_output_image(img);
    if (!img && !c->out16.addr) c->out16 = r.d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
    r.qnet[0] = r.d.queries();
    r.d.stamp();
    c->engine.record_post(engine_frame(c, j), img ? uint64_t(r.out_pitch) : c->out16.addr, edit, in);
    c->engine.set_output_image(false);
    r.d.stamp();
    r.qnet[1] = r.d.queries();
    if (!img) record_pack(c, r, j);
}

// ONR_RR_DIRECT_GUIDES=0 (measurements): the ingest writes the guides even where the network can read them itself
const bool g_no_direct_guides = getenv("ONR_RR_DIRECT_GUIDES") && !strcmp(getenv("ONR_RR_DIRECT_GUIDES"), "0");

// network: the whole frame, or with split (ABI 2) only up to the denoised image, exported for the host
void record_frame(Ctx* c, Rec& r, Job& j, bool network, bool split = false) {
    Gpu& d = r.d;
    const OnrRrFrame& f = j.f;
    I2 render{int32_t(f.render_width), int32_t(f.render_height)};
    float proj[4], sign;
    depth_projection(f, proj, sign);
    IngestPC ip{{}, sign, r.input, {}, {}, render, {proj[0], proj[1], proj[2], proj[3]}};
    // guide slot from the game's texture src (absent: zeros)
    auto guide = [&](int slot, int src, uint32_t kind, uint32_t flags, uint32_t channel) {
        const Copy& cp = j.in[src];
        ip.dst[slot] = c->guides[slot].addr;
        if (!cp.present) flags = 4, channel = 0;
        if (cp.present && cp.direct) flags |= 8;
        ip.g[slot][0] = cp.direct ? uint32_t(src) : uint32_t(cp.offset), ip.g[slot][1] = cp.pitch;
        ip.g[slot][2] = uint32_t(cp.tf) | kind << 8 | flags << 16 | channel << 24;
        ip.g[slot][3] = cp.x | cp.y << 16;
    };
    const bool packed = (f.flags & ONR_RR_FRAME_ROUGHNESS_PACKED) || !j.in[G_ROUGH].present;
    const bool unpack = (f.flags & ONR_RR_FRAME_NORMALS_UNPACK) || tf_unorm(j.in[G_NORMALS].tf);
    guide(G_COLOR, G_COLOR, 0, 0, 0);
    guide(G_ALBEDO, G_ALBEDO, 1, 0, 0);
    guide(G_SPEC, G_SPEC, 1, 0, 0);
    guide(G_NORMALS, G_NORMALS, 2, unpack ? 1 : 0, 0);
    if (packed) guide(G_ROUGH, G_NORMALS, 3, 0, 3);
    else guide(G_ROUGH, G_ROUGH, 3, 0, 0);
    guide(G_DEPTH, G_DEPTH, 4, (f.flags & ONR_RR_FRAME_HW_DEPTH) ? 2 : 0, 0);
    guide(G_MV, G_MV, 5, 0, 0);
    guide(G_HIT, G_HIT, 3, 0, 0);
    // D3D12: the network reads the guides given as views (and the absent ones) itself, the same words through a table;
    // the ingest runs only for the copied ones
    GuideTable gt{};
    // Vulkan host: with a depth of field guide or a responsivity mask (the 64-byte record) the network's direct reads
    // (d3d_enc0_attr_f_w) hung the GPU beside another feature's work (validator: SECOND + CHURN + DOF); the ingest's
    // copies give the same bits
    const bool wide = j.in[G_DOF].present || j.in[G_RESP].present;
    const bool direct = network && !strcmp(r.ingest, "d3d_ingest") && c->engine.direct_guides_ok() && !g_no_direct_guides && !(c->vk_host && wide);
    bool ingest = true;
    if (direct) {
        memcpy(gt.g, ip.g, sizeof gt.g);
        memcpy(gt.proj, ip.proj, sizeof gt.proj);
        gt.depth_sign = ip.depth_sign;
        ingest = false;
        const size_t bpp8[8] = {8, 4, 4, 8, 2, 4, 4, 2};
        for (int s = 0; s < 8; ++s) {
            gt.buf[s] = ip.dst[s];
            if (((ip.g[s][2] >> 16) & 12u) != 0) {
                ip.dst[s] = 0;
            } else {
                if (!c->guides[s].addr)
                    c->guides[s] = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp8[s] + 64);
                ip.dst[s] = gt.buf[s] = c->guides[s].addr;
                ingest = true;
            }
        }
        // Reclaim the temporary colour buffer lazily created during BUILDING once steady-state direct guides take over.
        if (!ingest && c->vk_host && c->guides[G_COLOR].addr) {
            d.destroy(c->guides[G_COLOR]);
            gt.buf[G_COLOR] = 0;
        }
    }
    if (ingest) {
        rr_marker(r.diagnostic_list, L"OpenRR: ingest inputs");
        const size_t bpp8[8] = {8, 4, 4, 8, 2, 4, 4, 2};
        for (int s = 0; s < 8; ++s) {
            if (!direct && (network || s == G_COLOR) && !c->guides[s].addr)
                c->guides[s] = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp8[s] + 64), ip.dst[s] = c->guides[s].addr;
        }
        d.dispatch(r.k[r.ingest], &ip, sizeof ip, div_up(render.x, 16), div_up(render.y, 16));
    }
    // the layer read by d3d_downsample_tl from the game's texture (the output written in place, no hop): not ingested
    const bool tl_view = network && !split && direct && !c->vk_host && j.in[G_TL].present && j.in[G_TL].direct && r.out_fmt && c->engine.output_image_ok();
    // the SSS guide and the mask (clamped or not; without its diagnostic invert or scale) read by d3d_enc0_attr from the game's views
    const bool sss_pos = j.in[G_SSS].present && (f.flags & ONR_RR_FRAME_SSS_POSITIVE);
    const bool sss_view = direct && !c->vk_host && j.in[G_SSS].present && j.in[G_SSS].direct && !sss_pos;
    const bool dm_view = direct && !c->vk_host && j.in[G_DM].present && j.in[G_DM].direct &&
                         !(f.flags & ONR_RR_FRAME_DM_INVERT) && !(f.disocclusion_mask_scale > 0.0f && f.disocclusion_mask_scale != 1.0f);
    if (network) {
        // the optional guides the game gave, in dispatches of their own (eight slots each, the others without a
        // destination): the transparency layer, ColorBeforeTransparency and the layer's opacity as rgba16f, the
        // disocclusion mask, the SSS guide, the responsivity mask and the depth of field guide as r32f (kind 4 without
        // hardware depth), the reflections' and the layer's motion vectors as rg16f
        const int opt[] = {G_TL, G_DM, G_SSS, G_RESP, G_CBT, G_DOF, G_SMV, G_TLO};
        const uint32_t kind[] = {0, 4, 4, 4, 0, 4, 5, 0};
        const size_t bpp[] = {8, 4, 4, 4, 8, 4, 4, 8};
        IngestPC tp{{}, 1.0f, r.input, {}, {}, render, {}};
        const float dm_scale = f.disocclusion_mask_scale > 0.0f ? f.disocclusion_mask_scale : 1.0f;
        tp.proj[0] = dm_scale;   // read with flag 64 only
        int k = 0;
        for (int o = 0; o < int(std::size(opt)); ++o) {
            const Copy& cp = j.in[opt[o]];
            if (!cp.present || (opt[o] == G_TL && tl_view) || (opt[o] == G_SSS && (sss_view || sss_pos)) || (opt[o] == G_DM && dm_view)) continue;
            Buffer& gb = c->guides[opt[o]];
            if (!gb.addr) gb = d.create(size_t(c->guide_size.x) * c->guide_size.y * bpp[o] + 64);   // fully written below
            tp.dst[k] = gb.addr;
            tp.g[k][0] = cp.direct ? uint32_t(opt[o]) : uint32_t(cp.offset), tp.g[k][1] = cp.pitch;
            const bool invert = opt[o] == G_DM && (f.flags & ONR_RR_FRAME_DM_INVERT);
            const bool clamp01 = (opt[o] == G_DM && (f.flags & ONR_RR_FRAME_DM_CLAMP)) ||
                                 (opt[o] == G_SSS && (f.flags & ONR_RR_FRAME_SSS_CLAMP));
            const bool scale = opt[o] == G_DM && dm_scale != 1.0f;
            tp.g[k][2] = uint32_t(cp.tf) | kind[o] << 8 | (cp.direct ? 8u << 16 : 0u) | (invert ? 16u << 16 : 0u) |
                         (clamp01 ? 32u << 16 : 0u) | (scale ? 64u << 16 : 0u);
            tp.g[k][3] = cp.x | cp.y << 16;
            if (++k == 8) {
                d.dispatch(r.k[r.ingest], &tp, sizeof tp, div_up(render.x, 16), div_up(render.y, 16));
                k = 0;
                memset(tp.dst, 0, sizeof tp.dst);
            }
        }
        if (k) d.dispatch(r.k[r.ingest], &tp, sizeof tp, div_up(render.x, 16), div_up(render.y, 16));
        // diagnostic SSS_POSITIVE: max(x, 0) from the ingest's own steps, x * 2^-16 clamped to 0..1, then * 2^16 in place
        // (exact: the guide's values stay below 2^16 and powers of two scale without rounding)
        if (sss_pos) {
            const Copy& cp = j.in[G_SSS];
            Buffer& gb = c->guides[G_SSS];
            if (!gb.addr) gb = d.create(size_t(c->guide_size.x) * c->guide_size.y * 4 + 64);
            IngestPC sp{{}, 1.0f, r.input, {gb.addr}, {}, render, {1.0f / 65536.0f}};
            sp.g[0][0] = cp.direct ? uint32_t(G_SSS) : uint32_t(cp.offset), sp.g[0][1] = cp.pitch;
            sp.g[0][2] = uint32_t(cp.tf) | 4u << 8 | (cp.direct ? 8u << 16 : 0u) | (32u | 64u) << 16;
            sp.g[0][3] = cp.x | cp.y << 16;
            d.dispatch(r.k[r.ingest], &sp, sizeof sp, div_up(render.x, 16), div_up(render.y, 16));
            d.barrier();
            sp.src = gb.addr, sp.proj[0] = 65536.0f;
            sp.g[0][0] = 0, sp.g[0][1] = uint32_t(render.x) * 4, sp.g[0][2] = TF_R32F | 4u << 8 | 64u << 16, sp.g[0][3] = 0;
            d.dispatch(r.k[r.ingest], &sp, sizeof sp, div_up(render.x, 16), div_up(render.y, 16));
        }
        // the layer's motion vectors: NGX reads them at the output pixel, so they come in up to the output size
        if (const Copy& cp = j.in[G_TLMV]; cp.present && j.in[G_TL].present) {
            const I2 ext = tlmv_extent(c, j);
            Buffer& gb = c->guides[G_TLMV];
            if (!gb.addr) gb = d.create(size_t(c->out_size.x) * c->out_size.y * 4 + 64);
            IngestPC mp{{}, 1.0f, r.input, {}, {}, ext, {}};
            mp.dst[0] = gb.addr;
            mp.g[0][0] = uint32_t(cp.offset), mp.g[0][1] = cp.pitch;   // slot 17: always copied
            mp.g[0][2] = uint32_t(cp.tf) | 5u << 8;
            mp.g[0][3] = cp.x | cp.y << 16;
            d.dispatch(r.k[r.ingest], &mp, sizeof mp, div_up(ext.x, 16), div_up(ext.y, 16));
        }
    }
    if (network) {
        d.barrier();
        const bool flow = flow_env_enabled();
        c->engine.set_flow(flow);
        if (int(flow) != c->logged_flow) {
            g_log("small levels: %s", flow ? "row flags (ONR_RR_FLOW=1)" : "barriers");
            c->logged_flow = int(flow);
        }
        EngineFrame ef = engine_frame(c, j);
        if (tl_view) ef.transparency = 0, ef.transparency_view = G_TL + 1, ef.transparency_origin = j.in[G_TL].x | j.in[G_TL].y << 16;
        auto view = [&](int s) { return 1ull << 63 | uint64_t(j.in[s].x | j.in[s].y << 16) << 8 | uint64_t(s); };
        if (sss_view) ef.sss = view(G_SSS) | uint64_t((f.flags & ONR_RR_FRAME_SSS_CLAMP) != 0) << 40;
        if (dm_view) ef.disocclusion = view(G_DM) | uint64_t((f.flags & ONR_RR_FRAME_DM_CLAMP) != 0) << 40;
        Guides g{c->guides[G_COLOR].addr, c->guides[G_ALBEDO].addr, c->guides[G_SPEC].addr, c->guides[G_NORMALS].addr,
                 c->guides[G_ROUGH].addr, c->guides[G_DEPTH].addr, c->guides[G_MV].addr, c->guides[G_HIT].addr, direct ? &gt : nullptr};
        r.qnet[0] = d.queries();
        d.stamp();
        if (split) {
            c->engine.record_net(ef, g, r.image, j.image_pitch, j.edit == ONR_RR_EDIT_LOOP ? DfnEdit::loop : DfnEdit::display, j.image_half);
            d.stamp();
            r.qnet[1] = d.queries();
            return;
        }
        // straight into the output texture: the downsample writes it, no pack
        const bool img = r.out_fmt && c->engine.output_image_ok();
        c->engine.set_output_image(img);
        if (!img && !c->out16.addr) c->out16 = d.create(size_t(c->out_size.x) * c->out_size.y * 8 + 64);
        rr_marker(r.diagnostic_list, L"OpenRR: network and downsample");
        c->engine.record(ef, g, img ? uint64_t(r.out_pitch) : c->out16.addr);
        c->last_direct_in = direct;
        c->last_direct_out = (r.out_fmt != 0);
        c->last_direct_out_downsample = img;
        if (direct && !ingest && c->last_fallback_in.empty()) {
            // fully direct core guides
        } else if (!direct && c->vk_host && c->last_fallback_in.empty()) {
            if (g_no_direct_guides) c->last_fallback_in = "ONR_RR_DIRECT_GUIDES=0";
            else if (wide) c->last_fallback_in = "wide path (DOF/RESP) gated to copy";
            else if (!c->engine.direct_guides_ok()) c->last_fallback_in = "d3d_enc0_attr_f/d3d_ae unavailable";
            else c->last_fallback_in = "ingest kernel is copy path";
        }
        const bool actual_sampler=EngineRuntimeTraceAccess::sampled(c->engine);
        const bool actual_flow=EngineRuntimeTraceAccess::flow(c->engine);
        const int paths=int(direct) | int(img)<<1 | int(actual_sampler)<<2 | int(actual_flow)<<3;
        if((c->use_d3d || c->vk_host) && paths!=c->logged_paths) {
            g_log("runtime paths (%s): direct_guides=%u direct_output=%u sampler=%u flow=%u",
                  c->vk_host ? "vulkan-host" : "d3d12",
                  unsigned(direct),unsigned(img),unsigned(actual_sampler),unsigned(actual_flow));
            c->logged_paths=paths;
        }
        c->engine.set_output_image(false);
        d.stamp();
        r.qnet[1] = d.queries();
        if (!img) record_pack(c, r, j);
    } else {
        c->last_direct_in = false;
        c->last_direct_out = (r.out_fmt != 0);
        c->last_direct_out_downsample = false;
        d.barrier();
        PackPC pk{c->guides[G_COLOR].addr, r.output, render, c->out_size, r.out_fmt ? r.out_pitch : j.out_pitch, r.out_fmt ? r.out_fmt : uint32_t(j.out_tf)};
        d.dispatch(r.k[r.pack], &pk, sizeof pk, div_up(c->out_size.x, 16), div_up(c->out_size.y, 16));
    }
}

// ONR_RR_STAMPS (measurements): a timestamp around every dispatch, the intervals summed for the log
const bool g_stamps = getenv("ONR_RR_STAMPS") != nullptr;
// ONR_RR_GUIDE_STATS (diagnostics): the disocclusion mask and the SSS guide summed up in the log every 3 s
const bool g_guide_stats = getenv("ONR_RR_GUIDE_STATS") != nullptr;
void add_gaps(Ctx* c, const std::vector<uint64_t>& ts, double ms) {
    if (!g_stamps || ts.size() < 2) return;
    if (c->gaps.size() != ts.size() - 1) c->gaps.assign(ts.size() - 1, 0.0), c->gaps_n = 0;
    for (size_t i = 0; i + 1 < ts.size(); ++i) c->gaps[i] += double(ts[i + 1] - ts[i]) * ms;
    ++c->gaps_n;
}

// the GPU time of a submit whose work finished (0 when it was not timed); part adds its ingest / network / pack
float harvest(Ctx* c, int s, float part[3]) {
    if (!c->timed[s] || c->nq[s] < 2) return 0;
    c->timed[s] = false;
    std::vector<uint64_t> ts(c->nq[s]);
    if (vkGetQueryPoolResults(c->dev.vk(), c->qp[s], 0, c->nq[s], ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    c->span[s][0] = ts.front(), c->span[s][1] = ts.back();
    const double ms = c->dev.timestamp_period_ns() * 1e-6;
    add_gaps(c, ts, ms);
    const uint32_t a = c->qnet[s][0], b = c->qnet[s][1];
    if (b > a && b <= c->nq[s]) {
        part[0] += float(double(ts[a] - ts.front()) * ms);
        part[1] += float(double(ts[b - 1] - ts[a]) * ms);
        part[2] += float(double(ts.back() - ts[b - 1]) * ms);
    }
    return float(double(ts.back() - ts.front()) * ms);
}

// a hop's two submits, harvested, in QueryPerformanceCounter ticks (GetHopTiming)
void keep_hop_timing(Ctx* c, int s) {
    const uint64_t hop = c->hop_of[s];
    c->hop_of[s] = c->hop_of[s + kSlots] = 0;
    uint64_t gpu = 0, qpc = 0;
    LARGE_INTEGER fq;
    // a whole frame timed through ONR_RR_TIME_ALL: the post span is the network's end
    if (hop && c->span[s][1] && !c->span[s + kSlots][1]) c->span[s + kSlots][0] = c->span[s + kSlots][1] = c->span[s][1];
    if (!hop || !c->span[s][1] || !c->span[s + kSlots][1] || !c->dev.calibrate(gpu, qpc) || !QueryPerformanceFrequency(&fq)) return;
    const double k = c->dev.timestamp_period_ns() * 1e-9 * double(fq.QuadPart);
    auto at = [&](uint64_t t) { return uint64_t(int64_t(qpc) + int64_t(double(int64_t(t - gpu)) * k)); };
    c->hop_ring[hop % 16] = OnrRrHopTiming{sizeof(OnrRrHopTiming), 0, hop, at(c->span[s][0]), at(c->span[s][1]), at(c->span[s + kSlots][0]),
                                           at(c->span[s + kSlots][1])};
}

uint32_t timing_key(const Ctx* c) {
    if (!c->engine_ready) return 0;
    const I2 r = c->engine.render();
    const uint32_t tiles = uint32_t(((r.x + 31) >> 5) * ((r.y + 31) >> 5));
    uint32_t k = (tiles << 1) | uint32_t(c->engine.lite_active() ? 1u : 0u);
    k ^= uint32_t((c->logged_tl + 1) & 3) << 18;
    k ^= uint32_t((c->logged_opt + 1) & 15) << 20;
    k ^= uint32_t((c->logged_more + 1) & 255) << 24;
    return k;
}

// Filters out wall-clock timestamp inflation caused by concurrent game async-compute queues preempting between
// the start and end timestamp queries of a frame at the same grid resolution and mode, while keeping the raw
// sample and raw history alongside it.
void record_gpu_sample(Ctx* c, float raw_ms, float part[3], bool has_parts) {
    if (raw_ms <= 0) return;
    c->gpu_raw_last = raw_ms;
    c->gpu_raw_hist.push_back(raw_ms);
    if (c->gpu_raw_hist.size() > 64) c->gpu_raw_hist.erase(c->gpu_raw_hist.begin());
    float clean_ms = raw_ms;
    const uint32_t key = timing_key(c);
    if (key && raw_ms >= 1.0f) {
        if (c->gpu_timing_key != key || c->gpu_base_ms <= 0.0f) {
            c->gpu_timing_key = key;
            c->gpu_base_ms = raw_ms;
            c->gpu_clean_ms = raw_ms;
        } else if (raw_ms < c->gpu_base_ms) {
            c->gpu_base_ms = raw_ms < c->gpu_base_ms * 0.94f ? raw_ms : (c->gpu_base_ms * 0.2f + raw_ms * 0.8f);
            c->gpu_clean_ms = raw_ms < c->gpu_clean_ms * 0.94f ? raw_ms : (c->gpu_clean_ms * 0.7f + raw_ms * 0.3f);
        } else if (raw_ms <= c->gpu_base_ms * 1.06f) {
            c->gpu_base_ms = c->gpu_base_ms * 0.99f + raw_ms * 0.01f;
            c->gpu_clean_ms = c->gpu_clean_ms * 0.85f + raw_ms * 0.15f;
        } else {
            c->gpu_base_ms += 0.002f;
            clean_ms = c->gpu_clean_ms;
        }
    }
    if (has_parts) {
        const float excess = raw_ms - clean_ms;
        if (excess > 0.0f && part[1] > excess) part[1] -= excess;
        for (int i = 0; i < 3; ++i) c->split[i] += part[i];
        ++c->split_n;
    }
    c->gpu_last = clean_ms;
    c->gpu_hist.push_back(clean_ms);
    if (c->gpu_hist.size() > 64) c->gpu_hist.erase(c->gpu_hist.begin());
}

void gpu_raw_percentiles(const std::vector<float>& hist, float& p50, float& p95) {
    if (hist.empty()) {
        p50 = p95 = 0.0f;
        return;
    }
    std::vector<float> s = hist;
    std::sort(s.begin(), s.end());
    p50 = s[(s.size() - 1) * 50 / 100];
    p95 = s[(s.size() - 1) * 95 / 100];
}

// waits for a frame slot's submits (network and post, the host's hop between them not counted) and keeps its time
void retire_slot(Ctx* c, int s) {
    float ms = 0, part[3] = {};
    for (int k : {s, s + kSlots}) {
        c->span[k][0] = c->span[k][1] = 0;
        if (!c->inflight[k]) continue;
        VkResult r = vkWaitForFences(c->dev.vk(), 1, &c->done[k], VK_TRUE, 5ull * 1000 * 1000 * 1000);
        if (r != VK_SUCCESS) throw std::runtime_error("the network's earlier frame did not finish (" + std::to_string(int(r)) + ")");
        vkResetFences(c->dev.vk(), 1, &c->done[k]);
        c->inflight[k] = false;
        ms += harvest(c, k, part);
    }
    keep_hop_timing(c, s);
    record_gpu_sample(c, ms, part, ms > 0);
}

// the game queue signals, the Vulkan submit k runs behind that and signals back, the game queue waits for it
void submit(Ctx* c, int k, ID3D12CommandQueue* q) {
    const uint64_t v = ++c->value;
    HRESULT hr = q->Signal(c->toVk.fence, v);
    if (FAILED(hr)) throw std::runtime_error("game queue Signal failed");
    VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tl.waitSemaphoreValueCount = 1;
    tl.pWaitSemaphoreValues = &v;
    tl.signalSemaphoreValueCount = 1;
    tl.pSignalSemaphoreValues = &v;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tl};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &c->toVk.sem;
    si.pWaitDstStageMask = &stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->cmd[k];
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &c->fromVk.sem;
    VkResult r = vkQueueSubmit(c->dev.queue(), 1, &si, c->done[k]);
    if (r != VK_SUCCESS) throw std::runtime_error("vkQueueSubmit failed (" + std::to_string(int(r)) + ")");
    c->inflight[k] = true;
    hr = q->Wait(c->fromVk.fence, v);
    if (FAILED(hr)) throw std::runtime_error("game queue Wait failed");
}

template <class F>
void record_submit(Ctx* c, int k, bool timed, F&& record) {
    VkCommandBuffer cb = c->cmd[k];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    c->dev.bind(cb, c->qp[k]);
    c->dev.stamp();
    try {
        record();
    } catch (...) {
        c->dev.unbind();
        vkEndCommandBuffer(cb);
        throw;
    }
    c->dev.stamp();
    c->nq[k] = c->dev.queries();
    c->timed[k] = timed;
    c->dev.barrier();
    c->dev.unbind();
    vkEndCommandBuffer(cb);
}

void log_vram(Ctx* c);
size_t retired_count();

// the network for a frame on device d: weights and kernels built in the background, the engine set up here (it
// uploads) and sized; idle() makes sure nothing of ours still runs before buffers change. Whether the network runs.
template <class F>
bool prepare_network(Ctx* c, Gpu& d, I2 render, bool colour_only, F&& idle) {
    if (colour_only) {
        idle();
        ensure_guides(c, d, render);
        return false;
    }
    if (c->state != ONR_RR_STATE_FAILED && c->built && !c->engine_ready) {
        c->engine.set_aco_layout(c->aco_set);
        c->engine.init(d, c->net, c->w, c->dev.info().fp8_coopmat);
        c->engine.set_legacy(c->legacy_llpc ? &c->net_legacy : nullptr);
        c->engine.set_fp8_ok(c->dev.info().fp8_coopmat);
        if (getenv("ONR_RR_NO_SAMPLER")) c->engine.set_history_sampler(false);   // measurements
        c->engine_ready = true;
        c->gpu_hist.clear();
        c->gpu_raw_hist.clear();
        c->gpu_raw_last = 0;
        c->gpu_timing_key = 0;
        c->gpu_base_ms = 0;
        c->gpu_clean_ms = 0;
        c->state = ONR_RR_STATE_READY;
        c->set_message("ready");
    } else if (c->state != ONR_RR_STATE_FAILED && !c->building && !c->built && !c->small_view) {
        start_build(c);
    }
    // At 16 pixels or fewer on an axis the padded grid's mirrored rows fold below zero in enc0_attr and the encoder's
    // embed (a single fold), so those frames get the scaled colour, as while building.
    const bool tiny = render.x <= 16 || render.y <= 16;
    if (tiny != c->tiny_logged) {
        c->tiny_logged = tiny;
        g_log(tiny ? "render %dx%d: 16 pixels or fewer on an axis, the scaled colour until it grows" : "render %dx%d: the network again", render.x, render.y);
    }
    const bool network = c->engine_ready && c->state == ONR_RR_STATE_READY && c->engine.kernels() != nullptr && !tiny;
    if (network && c->lite_want && !c->lite_started.exchange(true)) c->lite_builder = std::thread(build_lite, c);
    // after the mode's build, never beside it
    if (network && !c->aco_set && c->lite_built && c->f8_host_req && !c->f8_started.exchange(true)) c->f8_builder = std::thread(build_f8, c);
    if (network && c->lx_want && c->lx_failed) {
        c->engine.set_lite(nullptr);
        c->engine.set_lite_on(false);
        c->engine.set_deep_on(false);
        if (c->aco_strict) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(c->lx_error);
            return false;
        }
    }
    if (network && c->lite_built) {
        const bool lx = c->lx_want && c->lx_built && !c->net_lx.names().empty();
        const bool use_lite = c->lite_want && (!c->lx_want || lx);
        const bool f8 = !c->aco_set && c->f8_host_req && c->f8_built;
        c->engine.set_lite(lx ? (f8 ? &c->net_lx8 : &c->net_lx) : (use_lite ? (f8 ? &c->net_l8 : &c->net_lite) : nullptr));
        if (!c->aco_set && c->lite_want && c->f8_logged != int(f8)) {
            c->f8_logged = f8;
            g_log("fp8 %s at frame %llu", f8 ? "on" : "off", (unsigned long long)c->frames);
        }
        c->engine.set_deep_on(lx);
        c->engine.set_lite_on(use_lite);
        if (c->lite_want && c->lx_logged != int(lx)) {
            c->lx_logged = lx;
            g_log("experimental level %s at frame %llu", lx ? "on" : "off", (unsigned long long)c->frames);
        }
        if (c->lite_logged != c->lite_want) {
            c->lite_logged = c->lite_want;
            g_log("fast mode %s at frame %llu", c->lite_logged ? "on" : "off", (unsigned long long)c->frames);
        }
    }
    if (network && (c->engine.render().x != render.x || c->engine.render().y != render.y || c->engine.output().x != c->out_size.x ||
                    c->engine.output().y != c->out_size.y)) {
        idle();
        // past the create's render size (dynamic resolution): room to go on, so that the next steps do not reallocate too
        if (render.x > c->max_render.x || render.y > c->max_render.y)
            c->max_render = {std::max(c->max_render.x, std::min(c->out_size.x, render.x * 5 / 4)),
                             std::max(c->max_render.y, std::min(c->out_size.y, render.y * 5 / 4))};
        c->engine.resize(render, c->out_size, {std::max(render.x, c->max_render.x), std::max(render.y, c->max_render.y)});
        const bool skip_prealloc_out16 = ((c->use_d3d && c->direct_ok) || (c->vk_host && c->vk_direct_out_ok)) &&
                                         c->engine.output_image_ok();
        bool out16_alloc = false;
        if (!skip_prealloc_out16 && !c->out16.addr) {
            c->out16 = make_buffer(d, size_t(c->out_size.x) * c->out_size.y * 8);
            out16_alloc = true;
        }
        const char* drs_vram_env = getenv("ONR_RR_LOG_DRS_VRAM");
        const bool log_drs_vram = drs_vram_env && drs_vram_env[0] && drs_vram_env[0] != '0';
        if (c->engine.last_resize_allocated() || out16_alloc || log_drs_vram) {
            g_log("network sized: render %dx%d (grid %dx%d), output %dx%d, internal %dx%d", render.x, render.y, (render.x + 31) & ~31,
                  (render.y + 31) & ~31, c->out_size.x, c->out_size.y, c->out_size.x * 3 / 2, c->out_size.y * 3 / 2);
            if (c->vk_host || c->use_d3d) log_vram(c);
        }
    }
    ensure_guides(c, d, render);
    return network;
}

// the runtime's buffers on the game's device and the process's VRAM against its budget
void log_vram(Ctx* c) {
    uint64_t used = 0, budget = 0;
    const double mb = 1.0 / (1 << 20);
    const double self_bytes = double(c->use_d3d && c->dx ? c->dx->bytes() : c->dev.bytes());
    const bool has_vram = c->use_d3d && c->dx ? c->dx->vram(used, budget) : c->dev.vram(used, budget);
    const size_t retired = retired_count();
    if (has_vram)
        g_log("VRAM: this feature %.0f MB (%d features alive, %zu destroyed awaiting release); the game's process %.0f MB of a %.0f MB budget%s",
              self_bytes * mb, g_live.load(), retired, double(used) * mb, double(budget) * mb,
              used > budget ? " (over it: the driver pages, frames slow down)" : "");
    else
        g_log("VRAM: this feature %.0f MB (%d features alive, %zu destroyed awaiting release)", self_bytes * mb, g_live.load(), retired);
}

void log_frame(Ctx* c, I2 render) {
    ++c->frames;
    if (c->frames != 1 && c->frames % 600 != 0) return;
    float avg = 0;
    for (float x : c->gpu_hist) avg += x;
    avg = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    float raw_p50 = 0, raw_p95 = 0;
    gpu_raw_percentiles(c->gpu_raw_hist, raw_p50, raw_p95);
    g_log("frame %llu: render %dx%d -> %dx%d, %s, %s, GPU raw %.2f ms (p50 %.2f, p95 %.2f of %zu), clean %.2f ms (average %.2f ms; mean since the last line: ingest %.3f, network %.2f, "
          "pack %.3f)",
          (unsigned long long)c->frames, render.x, render.y, c->out_size.x, c->out_size.y, c->engine.lite_active() ? "fast mode on" : "fast mode off",
          c->vk_host ? "Vulkan (the game's device)" : c->use_d3d ? "D3D12" : "Vulkan", c->gpu_raw_last, raw_p50, raw_p95, c->gpu_raw_hist.size(),
          c->gpu_last, avg, c->split[0] / std::max(c->split_n, 1u),
          c->split[1] / std::max(c->split_n, 1u), c->split[2] / std::max(c->split_n, 1u));
    c->split[0] = c->split[1] = c->split[2] = 0, c->split_n = 0;
    if (c->gaps_n) {
        std::string g;
        char b[24];
        for (double x : c->gaps) snprintf(b, sizeof b, " %.4f", x / c->gaps_n), g += b;
        g_log("timestamp intervals, mean of %u (ms):%s", c->gaps_n, g.c_str());
        if (!c->stamp_names.empty()) {
            g.clear();
            for (auto& n : c->stamp_names) g += " " + n;
            g_log("stamped dispatches:%s", g.c_str());
        }
        c->gaps.assign(c->gaps.size(), 0.0), c->gaps_n = 0;
    }
}

// a prepared job (ABI 2): the network stops at the denoised image and exports it; exported says whether it did
int32_t enqueue(Ctx* c, Job& j, ID3D12CommandQueue* q, uint32_t* exported = nullptr) {
    I2 render{int32_t(j.f.render_width), int32_t(j.f.render_height)};
    const int s = int(j.seq % kSlots);
    retire_slot(c, s);
    j.input->import(c->dev, c->fn, c->d3d);
    j.output->import(c->dev, c->fn, c->d3d);
    // nothing of ours may run while the buffers change
    const bool network = prepare_network(c, c->dev, render, j.colour_only, [&] {
        for (int k = 0; k < kSlots; ++k) retire_slot(c, k);
    });

    const bool split = network && exported && j.edit != ONR_RR_EDIT_OFF && j.image;
    if (split) {
        j.image->import(c->dev, c->fn, c->d3d);
        j.post_pending = true;
        *exported = 1;
    }
    // the display's own history lives only while display is asked for (a frame the host could not edit keeps it)
    if (network && c->engine.display_history() && !(split && j.edit == ONR_RR_EDIT_DISPLAY)) {
        for (int k = 0; k < kSlots; ++k) retire_slot(c, k);
        c->engine.drop_display_history();
    }
    if (network && (split ? j.edit : uint32_t(ONR_RR_EDIT_OFF)) != c->logged_edit) {
        c->logged_edit = split ? j.edit : uint32_t(ONR_RR_EDIT_OFF);
        g_log("denoised image hop: %s", c->logged_edit == ONR_RR_EDIT_LOOP ? "loop" : c->logged_edit == ONR_RR_EDIT_DISPLAY ? "display" : "off");
    }

    Rec r{c->dev, c->kern, j.input->addr, j.output->addr, j.image ? j.image->addr : 0, c->qnet[s]};
    record_submit(c, s, network, [&] { record_frame(c, r, j, network, split); });
    // validation only: whole frames numbered like hops, so GetHopTiming covers the path without the hop too
    static const bool time_all = getenv("ONR_RR_TIME_ALL") != nullptr;
    if (time_all && network && !split) c->hop_of[s] = ++c->hops;
    submit(c, s, q);
    if (network) log_frame(c, render);
    return ONR_RR_OK;
}

void stop_ctx_threads(Ctx* c) {
    c->quit = true; // Stop builders before retiring resources or returning the game device.
    if (c->builder.joinable()) c->builder.join();
    if (c->lite_builder.joinable()) c->lite_builder.join();
    if (c->f8_builder.joinable()) c->f8_builder.join();
    if (c->stats_thread.joinable()) c->stats_thread.join();
}

void teardown_ctx_resources(Ctx* c) {
    stop_ctx_threads(c);
    if (c->dev.vk() && !c->vk_host) vkDeviceWaitIdle(c->dev.vk());
    c->engine.destroy();
    if (c->dx || c->dev.vk()) {
        Gpu& net = c->use_d3d ? static_cast<Gpu&>(*c->dx) : c->dev;
        c->net_lite.unload(net);
        c->net_lx.unload(net);
        c->net_l8.unload(net);
        c->net_lx8.unload(net);
        c->net_legacy.unload(net);
        c->net.unload(net);
        if (c->out16.addr) net.destroy(c->out16);
    }
    if (c->dev.vk()) c->kern.unload(c->dev);
    VkDevice v = c->dev.vk();
    for (auto& b : c->guides)
        if (b.addr && c->guides_dev) c->guides_dev->destroy(b);
    if (c->dx) {
        c->dkern.unload(*c->dx);
        for (Buffer* b : {&c->dinput, &c->doutput, &c->dimage})
            if (b->addr) c->dx->destroy(*b);
        for (int k = 0; k < 2; ++k)
            if (c->stats[k].rb) {
                c->dx->destroy_raw(c->stats[k].rb);
                c->stats[k].rb = nullptr;
            }
    }
    if (c->dev.vk()) {
        c->vhq_seq_map = nullptr;
        for (Buffer* b : {&c->vinput, &c->voutput, &c->vhq_seq})
            if (b->addr) c->dev.destroy(*b);
    }
}

// false: left as it is on a removed device, whose releases wait for the GPU reset (TdrDelay) on the game's thread and
// free work that never finished. ponytail: the context leaks; a game that recreates its device keeps those MB.
bool free_ctx(Ctx* c) {
    if (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) {
        g_log("context %p left as it is: the D3D12 device was removed", static_cast<void*>(c));
        return false;
    }
    teardown_ctx_resources(c);
    c->dx.reset();
    VkDevice v = c->dev.vk();
    for (VkQueryPool q : c->hqp)
        if (q) vkDestroyQueryPool(v, q, nullptr);
    for (int s = 0; s < kSubmits; ++s) {
        if (c->done[s]) vkDestroyFence(v, c->done[s], nullptr);
        if (c->qp[s]) vkDestroyQueryPool(v, c->qp[s], nullptr);
    }
    if (c->pool) vkDestroyCommandPool(v, c->pool, nullptr);
    if (c->input) c->input->release(v);
    if (c->output) c->output->release(v);
    if (c->image) c->image->release(v);
    if (c->zeros) c->zeros->release(v);
    for (auto& b : c->retired) b->release(v);
    c->toVk.release(v);
    c->fromVk.release(v);
    for (int k = 0; k < 2; ++k)
        if (c->stats[k].rb) {
            c->stats[k].rb->Release();
            c->stats[k].rb = nullptr;
        }
    if (c->d3d) c->d3d->Release();
    delete c;
    return true;
}

bool ctx_retired(Ctx* c) {
    if (c->stats_busy && c->stats_busy->load()) return false;
    if (c->d3d && FAILED(c->d3d->GetDeviceRemovedReason())) return true;
    if (c->dx && !c->dx->all_retired()) return false;   // after the switch to Vulkan too: its first frames
    if (c->vk_host && c->dev.vk()) {
        if (onr::vk_device_is_destroyed(c->dev.vk())) return true;
        if (!c->dev.all_retired()) return false;
        for (size_t s = 0; s < Ctx::kHostSlots; ++s) {
            if (!c->hq[s] || !c->hqp[s]) continue;
            if (!c->dev.pool_retired(c->hqp[s])) return false;
            c->hq[s] = 0;
            c->hq_expect[s] = 0;
        }
    }
    return true;
}

struct RetiredCtx {
    Ctx* c = nullptr;
    ULONGLONG tick = 0;
    uint32_t sweeps = 0;
    bool warned = false;
};
std::mutex g_retired_m;
std::vector<RetiredCtx> g_retired;

// A host without the lifecycle calls (our OptiScaler, OptiScaler's NGX path, 0.1.7 hosts) gives no proof, and a
// destroyed context records nothing more, so its own slots never age: it goes 2 s after Destroy, as 0.1.7 freed its
// D3D12 device.
bool untracked_host(const Ctx* c) {
    return c->dx ? !onr::d3d12_host_tracked() : c->vk_host && !onr::vk_host_tracked();
}

size_t retired_count() {
    std::lock_guard l(g_retired_m);
    return g_retired.size();
}

void sweep_retired(VkDevice destroyed_vk = VK_NULL_HANDLE) {
    if (destroyed_vk != VK_NULL_HANDLE) onr::vk_note_device_destroyed(destroyed_vk);
    std::vector<Ctx*> go;
    {
        std::lock_guard l(g_retired_m);
        size_t keep = 0;
        for (auto& r : g_retired) {
            ++r.sweeps;
            if (ctx_retired(r.c)) {
                go.push_back(r.c);
            } else if (untracked_host(r.c) && GetTickCount64() - r.tick >= 2000) {
                g_log("retired context %p released by age (%llu ms after Destroy)", static_cast<void*>(r.c), (unsigned long long)(GetTickCount64() - r.tick));
                go.push_back(r.c);
            } else {
                if (r.sweeps >= 64 && !r.warned && !untracked_host(r.c)) {
                    r.warned = true;
                    g_log("sweep_retired: retired context %p still awaiting GPU completion proof after %u sweeps", static_cast<void*>(r.c), r.sweeps);
                }
                g_retired[keep++] = r;
            }
        }
        g_retired.resize(keep);
    }
    for (Ctx* c : go) {
        const auto t0 = std::chrono::steady_clock::now();
        if (free_ctx(c)) g_log("retired context %p freed in %.1f ms", static_cast<void*>(c), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
}

void destroy_ctx(Ctx* c) {
    --g_live;
    stop_ctx_threads(c);
    sweep_retired();
    if (!ctx_retired(c)) {
        {
            std::lock_guard l(g_retired_m);
            g_retired.push_back({c, GetTickCount64(), 0});
        }
        // without proof it goes by age even when nothing records any more (the module pinned meanwhile)
        HMODULE self = nullptr;
        if (untracked_host(c) &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&destroy_ctx), &self)) {
            HANDLE t = CreateThread(nullptr, 0, [](LPVOID m) -> DWORD {
                Sleep(2100);
                sweep_retired();
                FreeLibraryAndExitThread(static_cast<HMODULE>(m), 0);
            }, self, 0, nullptr);
            if (t) CloseHandle(t);
            else FreeLibrary(self);
        }
        return;
    }
    free_ctx(c);
}

// RX 7000 / RDNA 3.5 (AMD, cooperative matrices without FP8), experimental: the kernels built for RDNA3's fragment layout
// (ONR_GFX11) in shaders-gfx11 beside shaders
bool rdna3(const Device& d, const std::wstring& shaders) {
    const auto& i = d.info();
    std::error_code ec;
    const bool is_rdna3 = i.arch == onr::arch::GpuArch::Rdna3 || (i.vendor == 0x1002 && i.coopmat && !i.fp8_coopmat);
    return is_rdna3 && std::filesystem::is_directory(shaders + L"-gfx11", ec);
}

std::string gpu_reason(const Device& d, const std::wstring& shaders) {
    const auto& i = d.info();
    if (!i.coopmat) return i.name + ": no cooperative matrices (needs an RDNA4 or RDNA3 GPU)";
    if (!i.fp8_coopmat && !rdna3(d, shaders)) return i.name + ": not an RDNA4 GPU, and no RDNA3 kernels (opennr-rr\\shaders-gfx11)";
    return {};
}

void pick_kernels(Ctx* c) {
    if (!rdna3(c->dev, c->shader_dir)) return;
    c->shader_dir += L"-gfx11";
    g_log("RDNA3 GPU (experimental): kernels from %s", utf8(c->shader_dir).c_str());
}

void resolve_compiler(Ctx* c, bool vulkan_backend) {
    c->dev.set_compiler_log([](const std::string& line) { g_log("%s", line.c_str()); });
    const auto& info = c->dev.info();
    if (vulkan_backend && info.is_radv) {
        // Linux Wine/Proton + Mesa RADV compiles SPIR-V directly through native ACO (with SPIR-V
        // NoContraction precision hardening in vk.cpp) rather than Windows PAL .nrp records. RX 9000: the ACO set's
        // kernels there too (shaders-radv, gpu/shaders-aco built with ONR_RADV); ONR_RR_COMPILER=llpc keeps the default set.
        const std::wstring radv_dir = c->data_dir + L"\\shaders-radv";
        std::error_code ec;
        std::string why;
        if (c->compiler_choice == ONR_RR_COMPILER_LLPC) why = "the default set asked for";
        else if (!info.fp8_coopmat) why = "RX 9000 only";
        else if (!std::filesystem::exists(radv_dir + L"\\enc0_stage_32_64_k32_f_lt.spv", ec)) why = "no shaders-radv folder";
        if (why.empty()) c->shader_dir = radv_dir;
        c->aco_set = why.empty();
        // RX 7000: the same kernels as shaders-gfx11 in the forms ACO compiles well (gpu: ONR_GFX11_RADV)
        const std::wstring g11 = c->data_dir + L"\\shaders-gfx11-radv";
        if (c->compiler_choice != ONR_RR_COMPILER_LLPC && !info.fp8_coopmat && c->shader_dir.ends_with(L"-gfx11") &&
            std::filesystem::exists(g11 + L"\\dec_head_32_64_f_lt.spv", ec))
            c->shader_dir = g11, why = "shaders-gfx11-radv";
        c->compiler_why = why;
        c->dev.set_radv_aco_set(c->aco_set);
        c->aco = false;
        c->aco_strict = false;
        c->dev.set_compiler(false, false, utf8(c->cache_dir), utf8(c->shader_dir));
        g_log("compiler resolved: RADV native ACO (%s, %s), %s%s", info.name.c_str(), info.driver_info.c_str(),
              c->aco_set ? "the ACO set, shaders-radv" : "the default set: ", why.c_str());
        return;
    }
    const char* aco_target = onr::arch::aco_target_for_mach(info.elf_mach);
    // RX 9000: the ACO set (TheAutomatic's kernels with offline records, opennr-rr\shaders-aco + aco\<target>) when both
    // folders are there: on D3D12 unless the host asks for LLPC, on Vulkan only when it asks for ACO (not tried in games
    // there). Inside the set every kernel needs its record (his kernels are slow on LLPC). Otherwise the default set
    // through the driver (LLPC), as in 0.1.7. RX 7000 has no ACO target and runs shaders-gfx11.
    const uint32_t choice = c->compiler_choice;
    const bool asked = choice == ONR_RR_COMPILER_ACO || (choice == ONR_RR_COMPILER_DEFAULT && !vulkan_backend);
    const std::wstring aco_dir = c->data_dir + L"\\shaders-aco";
    std::error_code ec;
    std::string why;
    if (choice == ONR_RR_COMPILER_LLPC) why = "LLPC asked for";
    else if (!asked) why = "on Vulkan only when ACO is asked for";
    else if (!aco_target) why = "no offline ACO target for this GPU (RX 9000 only)";
    else if (!std::filesystem::exists(aco_dir + L"\\clear_range.spv", ec)) why = "no shaders-aco folder";
    else if (!std::filesystem::exists(std::filesystem::path(c->data_dir) / L"aco" / aco_target / L"openrr-d3d12-v1" / L"manifest.msgpack", ec))
        why = std::string("no ACO records (aco\\") + aco_target + "\\openrr-d3d12-v1)";
    c->aco = c->aco_strict = why.empty();
    c->shader_dir = c->aco ? aco_dir : (c->shader_dir == aco_dir ? c->data_dir + L"\\shaders" : c->shader_dir);
    c->dev.set_compiler(c->aco, vulkan_backend && c->aco, utf8(c->cache_dir), utf8(c->shader_dir));
    if (c->aco && vulkan_backend && !c->dev.aco_ready()) {
        why = c->dev.aco_reason();
        c->aco = c->aco_strict = false;
        c->shader_dir = c->data_dir + L"\\shaders";
        c->dev.set_compiler(false, false, utf8(c->cache_dir), utf8(c->shader_dir));
    }
    // which set the folder holds (its own reset kernel says so), not which compiler builds it: a -DONR_ACO_SET=ON
    // stage has the ACO set in shaders and runs it through LLPC
    c->aco_set = std::filesystem::exists(std::filesystem::path(c->shader_dir) / L"enc0_stage_32_64_k32_f_lt.spv", ec);
    c->compiler_why = c->aco ? std::string() : why;
    g_log("compiler resolved (%s): %s (target=%s, arch=%s, mach=0x%x)%s%s%s", vulkan_backend ? "Vulkan" : "D3D12",
          c->aco ? "ACO, shaders-aco" : "LLPC", aco_target ? aco_target : "none", onr::arch::arch_name(info.arch), info.elf_mach,
          c->aco ? "" : " (ACO not used: ", c->aco ? "" : why.c_str(), c->aco ? "" : ")");
}

std::wstring default_data_dir(const std::wstring& dir) {
    std::error_code ec;
    const std::filesystem::path md(dir);
    if (std::filesystem::exists(md / L"opennr-rr" / L"shaders", ec)) return (md / L"opennr-rr").wstring();
    if (std::filesystem::exists(md / L"openrr-amd" / L"shaders", ec)) return (md / L"openrr-amd").wstring();
    if (std::filesystem::exists(md.parent_path() / L"openrr-amd" / L"shaders", ec)) return (md.parent_path() / L"openrr-amd").wstring();
    if (md.has_parent_path() && md.parent_path().has_parent_path() &&
        std::filesystem::exists(md.parent_path().parent_path() / L"openrr-amd" / L"shaders", ec))
        return (md.parent_path().parent_path() / L"openrr-amd").wstring();
    return dir + L"\\opennr-rr";
}

// ------------------------------------------------------------------------------------------------ API

void d3d_setup(Ctx* c);

int32_t Check(const void* luid, const wchar_t* dlssd) {
    try {
        Device d;
        std::string err;
        DeviceOptions o;
        o.luid = static_cast<const uint8_t*>(luid);
        o.interop = true;
        if (!d.init(err, o)) {
            Device d_radv;
            std::string err_radv;
            DeviceOptions o_radv;
            o_radv.luid = static_cast<const uint8_t*>(luid);
            o_radv.interop = false;
            if (err.find("VK_KHR_external_") != std::string::npos && d_radv.init(err_radv, o_radv) &&
                d_radv.info().is_radv) {
                std::string why = gpu_reason(d_radv, default_data_dir(module_dir()) + L"\\shaders");
                if (!why.empty()) return fail(ONR_RR_UNSUPPORTED, why);
                if (dlssd) {
                    Weights w;
                    if (!build_weights(dlssd, w, err)) return fail(ONR_RR_UNSUPPORTED, "nvngx_dlssd.dll: " + err);
                }
                return ONR_RR_OK;
            }
            return fail(ONR_RR_UNSUPPORTED, "Vulkan: " + err);
        }
        std::string why = gpu_reason(d, default_data_dir(module_dir()) + L"\\shaders");
        if (!why.empty()) return fail(ONR_RR_UNSUPPORTED, why);
        if (dlssd) {
            Weights w;
            if (!build_weights(dlssd, w, err)) return fail(ONR_RR_UNSUPPORTED, "nvngx_dlssd.dll: " + err);
        }
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        return fail(ONR_RR_FAILED, e.what());
    }
}

// what PrepareVkDevice / FinishVkDevice did at the game's vkCreateDevice, for the log Create opens
std::mutex g_vk_setup_m;
std::string g_vk_setup;

void vk_selftest(Ctx* c);
struct VkDirectCheck {
    bool in_ok = false;
    bool out_ok = false;
    std::string why_in;
    std::string why_out;
};
VkDirectCheck vk_check_direct(Ctx* c, bool check_in, bool check_out);

void parse_vk_direct_env(bool& want_in, bool& want_out, std::string& label) {
    // Default is both-direct after real-game validation (MC RTX + Portal RTX);
    // ONR_RR_DIRECT=0|off|copy|full-copy disables it, and in|out selects half-direct.
    want_in = want_out = true;
    label = "both-direct (default)";
    const char* e = getenv("ONR_RR_DIRECT");
    if (!e || !*e) return;
    if (!_stricmp(e, "0") || !_stricmp(e, "off") || !_stricmp(e, "copy") || !_stricmp(e, "full-copy")) {
        want_in = want_out = false;
        label = "full-copy (ONR_RR_DIRECT=0)";
    } else if (!_stricmp(e, "in") || !_stricmp(e, "input") || !_stricmp(e, "input-only")) {
        want_in = true;
        want_out = false;
        label = "input-only";
    } else if (!_stricmp(e, "out") || !_stricmp(e, "output") || !_stricmp(e, "output-only")) {
        want_in = false;
        want_out = true;
        label = "output-only";
    } else if (!_stricmp(e, "1") || !_stricmp(e, "on") || !_stricmp(e, "both") || !_stricmp(e, "both-direct")) {
        want_in = want_out = true;
        label = "both-direct";
    } else {
        want_in = want_out = false;
        label = std::string("full-copy (unrecognized ONR_RR_DIRECT=") + e + ")";
    }
}

// Vulkan host backend: the game's device adopted, ingest and pack on it (and the self-test), the network built in the
// background
void create_vk_host(Ctx* c, const HostDevice& h) {
    if (!c->vkd3d) {
        std::lock_guard l(g_vk_setup_m);
        g_log("Vulkan device setup at the game's vkCreateDevice: %s", g_vk_setup.empty() ? "not seen (the device may lack what the kernels need)" : g_vk_setup.c_str());
    }
    std::string err;
    if (!c->dev.adopt(h, err)) throw std::runtime_error("Vulkan host device: " + err);
    c->vk_host = true;
    c->lite_has_fp8 = c->dev.info().fp8_coopmat;
    c->dev.set_stamps(g_stamps);
    g_log("Vulkan host device: %s, driver %s; the runtime's queue: family %u, index %u%s", c->dev.info().name.c_str(),
          c->dev.info().driver_info.c_str(), h.queue_family, h.queue_index, c->vkd3d ? " (a D3D12 queue of ours, under vkd3d-proton's lock)" : "");
    if (std::string why = gpu_reason(c->dev, c->shader_dir); !why.empty()) throw std::runtime_error(why);
    pick_kernels(c);
    resolve_compiler(c, true);
    std::string direct_label;
    parse_vk_direct_env(c->vk_direct_in_req, c->vk_direct_out_req, direct_label);
    const bool try_direct_vk = c->vk_direct_in_req || c->vk_direct_out_req;
    load_vk_utility(c, "vulkan-host", {"ingest", "pack", "selftest", "selftest_tex"});
    try {
        vk_selftest(c);
    } catch (const std::exception& e) {
        throw std::runtime_error(format_pipeline_error(c, "vulkan-host", "selftest", "selftest", e.what()));
    }
    // Direct view path (d3d_ kernels, set 0 = per-recording retired views): enabled per ONR_RR_DIRECT after self-test.
    if (!try_direct_vk) {
        c->last_fallback_in = direct_label;
        c->last_fallback_out = direct_label;
        g_log("Vulkan host backend: %s (guides and output copied; ONR_RR_DIRECT=1|in|out enables direct views)", direct_label.c_str());
    } else {
        bool loaded = false;
        try {
            load_named(c, c->kern, c->dev, "vulkan-host", "direct", {"d3d_ingest", "d3d_pack"});
            loaded = true;
        } catch (const std::exception& e) {
            if (c->aco) throw;
            c->last_fallback_in = std::string("direct kernels unavailable: ") + e.what();
            c->last_fallback_out = c->last_fallback_in;
            g_log("Vulkan host backend: guides and output copied (%s)", e.what());
        }
        if (loaded) {
            // Throws on GPU submission/fence timeout or device loss (do not swallow hung queue into copy fallback);
            // returns non-empty why_* only on pre-submit setup refusal or bit-mismatch.
            const VkDirectCheck chk = vk_check_direct(c, c->vk_direct_in_req, c->vk_direct_out_req);
            c->vk_direct_in_ok = c->vk_direct_in_req && chk.in_ok;
            c->vk_direct_out_ok = c->vk_direct_out_req && chk.out_ok;
            c->direct_ok = c->vk_direct_in_ok || c->vk_direct_out_ok;
            if (!c->vk_direct_in_req) c->last_fallback_in = "disabled (output-only mode)";
            else if (!c->vk_direct_in_ok) c->last_fallback_in = "vk_check_direct failed: " + chk.why_in;
            if (!c->vk_direct_out_req) c->last_fallback_out = "disabled (input-only mode)";
            else if (!c->vk_direct_out_ok) c->last_fallback_out = "vk_check_direct failed: " + chk.why_out;
            if (c->direct_ok) {
                const char* active_desc = (c->vk_direct_in_ok && c->vk_direct_out_ok)
                                              ? "inputs+output"
                                              : (c->vk_direct_in_ok ? "inputs-only" : "output-only");
                g_log("Vulkan host backend: direct mode=%s enabled (%s; in=%s, out=%s; ONR_RR_DIRECT=0 disables)",
                      direct_label.c_str(), active_desc,
                      c->last_fallback_in.empty() ? "ok" : c->last_fallback_in.c_str(),
                      c->last_fallback_out.empty() ? "ok" : c->last_fallback_out.c_str());
            } else {
                const std::string why = (!chk.why_in.empty() && !chk.why_out.empty() && chk.why_in != chk.why_out)
                                            ? ("in: " + chk.why_in + "; out: " + chk.why_out)
                                            : (!chk.why_in.empty() ? chk.why_in : chk.why_out);
                g_log("Vulkan host backend: direct mode=%s rejected by self-test (%s); falling back to copy", direct_label.c_str(), why.c_str());
            }
        }
    }
    for (uint32_t s = 0; s < 8; ++s) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kMaxQueries;
        if (vkCreateQueryPool(c->dev.vk(), &qi, nullptr, &c->hqp[s]) != VK_SUCCESS) throw std::runtime_error("vkCreateQueryPool");
    }
    c->vhq_seq = c->dev.create_host_coherent(Ctx::kHostSlots * sizeof(uint64_t), reinterpret_cast<void**>(&c->vhq_seq_map));
    if (c->vhq_seq_map) memset(c->vhq_seq_map, 0, Ctx::kHostSlots * sizeof(uint64_t));
    g_log("backend: Vulkan host (the game's device), kernels recorded into the game's command buffer");
    c->state = ONR_RR_STATE_BUILDING;
    // A feature for a small secondary view (Indiana Jones makes one at 640x360 or less beside the main one): its
    // network beside the main one on another queue is where the GPU timeouts came from, so it shows the scaled colour.
    // ONR_RR_SMALL_VIEWS=1 runs the network there too.
    if (c->out_size.x < 960 && !getenv("ONR_RR_SMALL_VIEWS")) {
        c->small_view = true;
        c->state = ONR_RR_STATE_READY;
        c->message = "small secondary view: colour scaled without the network";
        g_log("output %dx%d: a small secondary view, the colour is scaled without the network (ONR_RR_SMALL_VIEWS=1 runs it)", c->out_size.x,
              c->out_size.y);
        return;
    }
    c->message = "building the network";
    start_build(c);
}

// Proton: when the game's D3D12 device is vkd3d-proton's, its own VkDevice is the Vulkan host's (a device of our own
// cannot import vkd3d-proton's shared buffers, and there is no AMD D3D12 driver for the D3D12 backend). The approach of
// TheAutomatic's OpenRR-ASI Linux port (OpenRR d23944a), here behind Record so a D3D12 host needs nothing new.
bool vkd3d_open(Ctx* c, HostDevice& h) {
    ID3D12DXVKInteropDevice1* vi = nullptr;
    if (FAILED(c->d3d->QueryInterface(__uuidof(ID3D12DXVKInteropDevice1), reinterpret_cast<void**>(&vi))) || !vi) {
        ID3D12DXVKInteropDevice* old = nullptr;
        if (SUCCEEDED(c->d3d->QueryInterface(__uuidof(ID3D12DXVKInteropDevice), reinterpret_cast<void**>(&old))) && old) {
            old->Release();
            throw std::runtime_error("vkd3d-proton without ID3D12DXVKInteropDevice1 (too old: use a current Proton)");
        }
        return false;
    }
    c->vkd3d = std::make_unique<Vkd3d>();
    Vkd3d& x = *c->vkd3d;
    x.vi = vi;
    auto hcheck = [](HRESULT r, const char* what) {
        if (FAILED(r)) throw std::runtime_error(std::string("vkd3d-proton ") + what + " failed");
    };
    hcheck(vi->GetVulkanHandles(&h.instance, &h.physical, &h.device), "GetVulkanHandles");
    if (!h.instance || !h.physical || !h.device) throw std::runtime_error("vkd3d-proton GetVulkanHandles gave no device");
    // what vkd3d-proton enabled on its device
    UINT ne = 0;
    hcheck(vi->GetDeviceExtensions(&ne, nullptr), "GetDeviceExtensions");
    std::vector<const char*> exts(ne);
    hcheck(vi->GetDeviceExtensions(&ne, exts.data()), "GetDeviceExtensions");
    const VkPhysicalDeviceFeatures2* f2 = nullptr;
    hcheck(vi->GetDeviceFeatures(&f2), "GetDeviceFeatures");
    const VkPhysicalDeviceVulkan12Features* v12 = nullptr;
    const VkPhysicalDeviceVulkan13Features* v13 = nullptr;
    for (auto* s = f2 ? static_cast<const VkBaseInStructure*>(f2->pNext) : nullptr; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) v12 = reinterpret_cast<decltype(v12)>(s);
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) v13 = reinterpret_cast<decltype(v13)>(s);
    }
    if (!v12 || !v13 || !v12->bufferDeviceAddress || !v12->hostQueryReset || !v12->shaderFloat16 || !f2->features.shaderInt64 ||
        !v13->subgroupSizeControl || !v13->synchronization2)
        throw std::runtime_error("vkd3d-proton's Vulkan device lacks buffer addresses / query reset / float16 / int64 / subgroup size control / synchronization2");
    vk_set_device_compute_full_subgroups(h.device, v13->computeFullSubgroups != VK_FALSE);
    // the kernels are built against what the GPU has; vkd3d-proton enables no workgroup memory explicit layout, and on
    // Windows' AMD driver the kernels built and ran the same without it (OpenSR's vkd3d-proton check, the RX 9000 set)
    std::string off;
    for (const char* e : {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME})
        if (std::none_of(exts.begin(), exts.end(), [&](const char* v) { return v && !strcmp(v, e); })) off += (off.empty() ? "" : ", ") + std::string(e);
    // our one-shot submits (uploads, fills, the self-test): the Vulkan queue of a D3D12 queue of ours, under its lock
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    hcheck(c->d3d->CreateCommandQueue(&qd, IID_PPV_ARGS(&x.q)), "CreateCommandQueue");
    UINT32 fam = 0;
    hcheck(vi->GetVulkanQueueInfo(x.q, &h.queue, &fam), "GetVulkanQueueInfo");
    if (!h.queue) throw std::runtime_error("vkd3d-proton GetVulkanQueueInfo gave no queue");
    h.queue_family = fam;
    uint32_t nf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &nf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nf);
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &nf, qf.data());
    for (uint32_t i = 0; fam < nf && i < qf[fam].queueCount; ++i)
        if (VkQueue q = VK_NULL_HANDLE; vkGetDeviceQueue(h.device, fam, i, &q), q == h.queue) h.queue_index = i;
    h.queue_lock = [vi, q = x.q] { vi->LockCommandQueue(q); };
    h.queue_unlock = [vi, q = x.q] { vi->UnlockCommandQueue(q); };
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(h.physical, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
    x.d24s8 = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    g_log("vkd3d-proton interop: its own Vulkan device, no shared handles%s%s%s", off.empty() ? "" : " (not enabled there: ", off.c_str(),
          off.empty() ? "" : "; the kernels are built for what the GPU has)");
    return true;
}

int32_t Create(const OnrRrCreateInfo* in, void** out) {
    const OnrRrVkDevice* vkd = in && in->size >= ONR_RR_CREATE_INFO_SIZE_V3 ? in->vk_device : nullptr;
    if (!in || !out || in->size < ONR_RR_CREATE_INFO_SIZE_V1 || (!in->d3d12_device && !vkd) || !in->output_width || !in->output_height ||
        (vkd && (vkd->size < sizeof(OnrRrVkDevice) || !vkd->device || !vkd->physical_device)))
        return fail(ONR_RR_INVALID_ARGUMENT, "Create: missing arguments");
    sweep_retired();
    auto* c = new Ctx;
    try {
        const uint32_t compiler = in->size >= offsetof(OnrRrCreateInfo, compiler) + sizeof(in->compiler) ? in->compiler : 0;
        if (compiler > ONR_RR_COMPILER_LLPC) throw std::runtime_error("Create: compiler is 0 (default), 1 (ACO) or 2 (LLPC)");
        const char* ce = getenv("ONR_RR_COMPILER");
        c->compiler_choice = ce && !_stricmp(ce, "aco") ? ONR_RR_COMPILER_ACO : ce && !_stricmp(ce, "llpc") ? ONR_RR_COMPILER_LLPC : compiler;
        uint32_t choice = in->size >= offsetof(OnrRrCreateInfo, backend) + sizeof(in->backend) ? in->backend : uint32_t(ONR_RR_BACKEND_CHOICE_VULKAN);
        if (choice > ONR_RR_BACKEND_CHOICE_VULKAN && !vkd) throw std::runtime_error("Create: unsupported backend choice");
        if (choice == ONR_RR_BACKEND_CHOICE_AUTO) {
            if (const char* e = getenv("ONR_RR_BACKEND"))
                choice = !_stricmp(e, "vulkan") ? ONR_RR_BACKEND_CHOICE_VULKAN : !_stricmp(e, "d3d12") ? ONR_RR_BACKEND_CHOICE_D3D12 : choice;
        }
        if (driver_path("safe")) {
            choice = ONR_RR_BACKEND_CHOICE_VULKAN, c->compiler_choice = ONR_RR_COMPILER_LLPC;
            c->d3d_message = "OPENNR_DRIVER_PATH=safe";
        }
        std::wstring dir = module_dir();
        g_log.open(in->log_path ? std::wstring(in->log_path) : dir + L"\\opennr_rr.log", g_live.load() == 1);
        if (!vkd) {
            c->d3d = onr::unwrap_d3d12_device(static_cast<ID3D12Device*>(in->d3d12_device), /*allow_heap_fallback=*/true);
            if (!c->d3d) throw std::runtime_error("Create: null D3D12 device");
        }
        std::wstring data = in->data_dir ? std::wstring(in->data_dir) : default_data_dir(dir);
        c->data_dir = data;
        c->shader_dir = data + L"\\shaders";
        c->dlssd_path = in->dlssd_path ? in->dlssd_path : L"";
        c->weights_source = utf8(c->dlssd_path);
        wchar_t local[MAX_PATH] = {};
        c->cache_dir = in->cache_dir ? std::wstring(in->cache_dir)
                       : GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH) ? std::wstring(local) + L"\\OpenNR\\rr"
                                                                                 : std::wstring();
        c->out_size = {int32_t(in->output_width), int32_t(in->output_height)};
        c->max_render = {int32_t(in->max_render_width), int32_t(in->max_render_height)};
        g_log("OpenRR " ONR_RR_RUNTIME_VERSION " runtime: create, output %dx%d, render up to %dx%d, shaders %s, weights from %s", c->out_size.x,
              c->out_size.y, c->max_render.x, c->max_render.y, utf8(c->shader_dir).c_str(), c->weights_source.c_str());
        if (in->mode == ONR_RR_MODE_FAITHFUL) g_log("faithful mode asked for: this runtime has only the _f kernels, those it is");
        if (g_guide_stats) g_log("guide statistics on (ONR_RR_GUIDE_STATS): the disocclusion mask and the SSS guide are read back every 3 s");
        if (vkd) {
            if (vkd->api_version < VK_API_VERSION_1_3) throw std::runtime_error("the game's Vulkan instance is older than 1.3");
            create_vk_host(c, HostDevice{static_cast<VkInstance>(vkd->instance), static_cast<VkPhysicalDevice>(vkd->physical_device),
                                         static_cast<VkDevice>(vkd->device), vkd->queue_family, vkd->queue_index});
            *out = c;
            return ONR_RR_OK;
        }
        // Proton: vkd3d-proton's device runs the kernels as the Vulkan host backend, recorded into the game's list
        if (HostDevice h; vkd3d_open(c, h)) {
            create_vk_host(c, h);
            g_log("backend: vkd3d-proton interop, the Vulkan host backend on its device, recorded into the game's list through Record");
            *out = c;
            return ONR_RR_OK;
        }
        LUID luid = c->d3d->GetAdapterLuid();
        DeviceOptions o;
        o.luid = reinterpret_cast<const uint8_t*>(&luid);
        o.interop = true;
        o.descriptors = true;
        std::string err;
        if (!c->dev.init(err, o)) throw std::runtime_error("Vulkan: " + err);
        c->lite_has_fp8 = c->dev.info().fp8_coopmat;
        // timestamps only at the submit's boundaries: one around every dispatch serialises the ones without a barrier
        c->dev.set_stamps(g_stamps);
        g_log("Vulkan device: %s, driver %s%s", c->dev.info().name.c_str(), c->dev.info().driver_info.c_str(),
              c->dev.info().luid_fallback ? " (matched via unique discrete AMD GPU fallback after LUID mismatch)" : "");
        std::string why = gpu_reason(c->dev, c->shader_dir);
        if (!why.empty()) {
            destroy_ctx(c);
            return fail(ONR_RR_UNSUPPORTED, why);
        }
        pick_kernels(c);
        c->fn.memProps = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(vkGetDeviceProcAddr(c->dev.vk(), "vkGetMemoryWin32HandlePropertiesKHR"));
        c->fn.importSem = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(c->dev.vk(), "vkImportSemaphoreWin32HandleKHR"));
        if (!c->fn.memProps || !c->fn.importSem) throw std::runtime_error("Win32 interop entry points missing");
        resolve_compiler(c, choice == ONR_RR_BACKEND_CHOICE_VULKAN);
        // D3D12 backend: only for a host that knows Record (ABI 4 sets the choice), and only after its self-test
        if (choice != ONR_RR_BACKEND_CHOICE_VULKAN) {
            try {
                try {
                    d3d_setup(c);
                } catch (const std::exception& e) {
                    if (!c->aco_strict || !strstr(e.what(), "required ACO") || !try_safer(c, e.what())) throw;
                    g_log("the ACO kernels are not usable here: %s", e.what());
                    leave_aco(c, e.what(), false);
                    d3d_setup(c);
                }
                c->use_d3d = true;
                g_log("backend: D3D12 (%s), kernels recorded into the game's command list; ELF cache %s", choice == ONR_RR_BACKEND_CHOICE_D3D12 ? "asked for" : "auto",
                      utf8(c->cache_dir).c_str());
            } catch (const std::exception& e) {
                if ((c->aco_strict && !try_safer(c, e.what())) || choice == ONR_RR_BACKEND_CHOICE_D3D12) throw;
                c->sampler_ok = true;
                c->last_fallback_sampler.clear();
                g_log("backend: Vulkan, slower, the D3D12 path is not usable here: %s", e.what());
                c->d3d_message = leave_aco(c, e.what(), true);
            }
        } else {
            g_log("backend: Vulkan (%s)", in->size > ONR_RR_CREATE_INFO_SIZE_V1 ? "asked for" : "host without the backend choice");
        }
        if (!c->use_d3d) {
            load_vk_utility(c, "vulkan-bridge", {"ingest", "pack"});
        }
        c->toVk.create(c->d3d, c->dev, c->fn);
        c->fromVk.create(c->d3d, c->dev, c->fn);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = c->dev.family();
        if (vkCreateCommandPool(c->dev.vk(), &pci, nullptr, &c->pool) != VK_SUCCESS) throw std::runtime_error("vkCreateCommandPool");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = c->pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = kSubmits;
        if (vkAllocateCommandBuffers(c->dev.vk(), &cai, c->cmd) != VK_SUCCESS) throw std::runtime_error("vkAllocateCommandBuffers");
        for (int s = 0; s < kSubmits; ++s) {
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            vkCreateFence(c->dev.vk(), &fci, nullptr, &c->done[s]);
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            q.queryType = VK_QUERY_TYPE_TIMESTAMP;
            q.queryCount = kMaxQueries;
            vkCreateQueryPool(c->dev.vk(), &q, nullptr, &c->qp[s]);
        }
        c->state = ONR_RR_STATE_BUILDING;
        c->message = "building the network";
        start_build(c);
        *out = c;
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        g_log("create failed: %s", e.what());
        const std::string driver = c->dev.info().driver_info;
        destroy_ctx(c);
        if (strstr(e.what(), pal::kOldDriver)) {
            char b[200];
            snprintf(b, sizeof b, ONR_RR_OLD_DRIVER, driver.substr(0, driver.find(" (")).c_str());
            return fail(ONR_RR_UNSUPPORTED, b);
        }
        return fail(ONR_RR_FAILED, e.what());
    }
}

int32_t Destroy(void* ctx) {
    if (!ctx) return ONR_RR_OK;
    auto* c = static_cast<Ctx*>(ctx);
    g_log("destroy after %llu network frames", (unsigned long long)c->frames);
    destroy_ctx(c);
    g_log.flush();
    return ONR_RR_OK;
}

int32_t SetMode(void* ctx, uint32_t mode) {
    if (!ctx) return fail(ONR_RR_INVALID_ARGUMENT, "SetMode: no context");
    // only the fast mode is built; a host that still asks for faithful keeps fast
    static std::atomic<bool> logged{false};
    if (mode == ONR_RR_MODE_FAITHFUL && !logged.exchange(true))
        g_log("faithful mode asked for: this runtime has only the _f kernels, those it is");
    return ONR_RR_OK;
}

// ------------------------------------------------------------------------------------------------ guide stats

// bytes per texel of the formats a mask or a guide comes in (their first channel is read), 0 for others
UINT stats_texel_bytes(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return 1;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM: return 2;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return 4;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT: return 8;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return 16;
    default: return 0;
    }
}

float stats_texel(const uint8_t* p, DXGI_FORMAT f) {
    uint16_t h;
    float v;
    switch (f) {
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM:
        return float(*p) / 255.0f;
    case DXGI_FORMAT_R16_UNORM: memcpy(&h, p, 2); return float(h) / 65535.0f;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT:
        memcpy(&v, p, 4);
        return v;
    default: {   // half
        memcpy(&h, p, 2);
        const uint32_t e = (h >> 10) & 31, m = h & 1023;
        v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
        return h >> 15 ? -v : v;
    }
    }
}

// What the game puts in the disocclusion mask and the SSS guide (diagnostics, ONR_RR_GUIDE_STATS=1): every 3 s both
// are copied on the frame's list into readback buffers of ours and summed up in the log 8 frames later (the copies
// have run by then), on a thread of its own so the game's thread does not wait for the sums.
void stats_sum(GuideStats s, int k, uint64_t seq) {
    const char* name[2] = {"disocclusion mask", "SSS guide"};
    const UINT tb = stats_texel_bytes(s.format);
    if (!tb) {
        g_log("frame %llu: %s in DXGI format %d: no statistics for it", (unsigned long long)seq, name[k], int(s.format));
        return;
    }
    uint8_t* p = nullptr;
    D3D12_RANGE rr{0, SIZE_T(s.bytes)}, none{0, 0};
    if (FAILED(s.rb->Map(0, &rr, reinterpret_cast<void**>(&p)))) return;
    float mn = INFINITY, mx = -INFINITY;
    double sum = 0;
    uint64_t n = 0, half = 0, nonzero = 0, neg = 0, bad = 0;
    uint64_t hist[5] = {};   // positive values in (0,1], (1,10], (10,100], (100,1000], > 1000
    const uint32_t x1 = std::min(s.tw, s.x + s.w), y1 = std::min(s.th, s.y + s.h);
    for (uint32_t y = s.y; y < y1; ++y)
        for (uint32_t x = s.x; x < x1; ++x) {
            const float v = stats_texel(p + s.fp.Offset + UINT64(y) * s.fp.Footprint.RowPitch + UINT64(x) * tb, s.format);
            if (!std::isfinite(v)) {
                ++bad;
                continue;
            }
            mn = std::min(mn, v), mx = std::max(mx, v), sum += v, ++n;
            half += v > 0.5f, nonzero += v != 0.0f, neg += v < 0.0f;
            if (v > 0.0f) ++hist[v <= 1.0f ? 0 : v <= 10.0f ? 1 : v <= 100.0f ? 2 : v <= 1000.0f ? 3 : 4];
        }
    s.rb->Unmap(0, &none);
    const double pc = n ? 100.0 / double(n) : 0.0;
    char hs[160] = "";
    if (k == 0)
        snprintf(hs, sizeof hs, "; positive in (0,1] %llu, (1,10] %llu, (10,100] %llu, (100,1000] %llu, > 1000 %llu",
                 (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2],
                 (unsigned long long)hist[3], (unsigned long long)hist[4]);
    g_log("frame %llu: %s (%ux%u at %u,%u of a %ux%u texture, DXGI format %d): min %g, max %g, mean %g, > 0.5 in %.2f%%, "
          "non-zero in %.2f%%, negative in %.2f%%, NaN/inf %llu%s",
          (unsigned long long)seq, name[k], x1 > s.x ? x1 - s.x : 0, y1 > s.y ? y1 - s.y : 0, s.x, s.y, s.tw, s.th,
          int(s.format), n ? mn : 0.0f, n ? mx : 0.0f, n ? sum / double(n) : 0.0, double(half) * pc, double(nonzero) * pc,
          double(neg) * pc, (unsigned long long)bad, hs);
}

void stats_read(Ctx* c, uint64_t seq) {
    if (!(c->stats[0].pending || c->stats[1].pending) || seq < c->stats_seq + 8) return;
    GuideStats g[2] = {c->stats[0], c->stats[1]};
    for (int k = 0; k < 2; ++k)
        if (g[k].pending) g[k].rb->AddRef();
    c->stats[0].pending = c->stats[1].pending = false;
    if (c->stats_thread.joinable()) c->stats_thread.join();
    c->stats_busy->store(true);
    c->stats_thread = std::thread([g0 = g[0], g1 = g[1], seq = c->stats_seq, busy = c->stats_busy] {
        const GuideStats g[2] = {g0, g1};
        for (int k = 0; k < 2; ++k)
            if (g[k].pending) stats_sum(g[k], k, seq), g[k].rb->Release();
        busy->store(false);
    });
}

void stats_record(Ctx* c, const Job& j, ID3D12GraphicsCommandList* cl) {
    const ULONGLONG now = GetTickCount64();
    if (!g_guide_stats || c->stats[0].pending || c->stats[1].pending || c->stats_busy->load() || now - c->stats_tick < 3000) return;
    const OnrRrTexture* tex[2] = {&j.f.disocclusion_mask, &j.f.sss_guide};
    const int slot[2] = {G_DM, G_SSS};
    for (int k = 0; k < 2; ++k) {
        if (!j.in[slot[k]].present) continue;
        auto* r = static_cast<ID3D12Resource*>(tex[k]->resource);
        D3D12_RESOURCE_DESC rd = r->GetDesc();
        rd.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
        GuideStats& s = c->stats[k];
        UINT64 total = 0;
        c->d3d->GetCopyableFootprints(&rd, 0, 1, 0, &s.fp, nullptr, nullptr, &total);
        if (!s.rb || s.bytes < total) {
            if (s.rb) s.rb->Release();   // idle: its last copy was read back
            s.rb = nullptr, s.bytes = 0;
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, total, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            if (FAILED(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                       IID_PPV_ARGS(&s.rb))))
                continue;
            s.bytes = total;
        }
        s.format = rd.Format, s.tw = uint32_t(rd.Width), s.th = rd.Height;
        s.x = tex[k]->x, s.y = tex[k]->y, s.w = j.f.render_width, s.h = j.f.render_height;
        const auto st = D3D12_RESOURCE_STATES(tex[k]->state);
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_COPY_SOURCE};
        if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) cl->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{s.rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dst.PlacedFootprint = s.fp;
        D3D12_TEXTURE_COPY_LOCATION src{r, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        src.SubresourceIndex = 0;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) cl->ResourceBarrier(1, &b);
        s.pending = true;
        c->stats_seq = j.seq, c->stats_tick = now;
    }
}

int32_t check_output_rect(const Ctx& c, const OnrRrTexture& output, uint64_t width, uint32_t height) {
    const auto output_width = uint32_t(c.out_size.x);
    const auto output_height = uint32_t(c.out_size.y);
    if (uint64_t(output.x) + output_width <= width && uint64_t(output.y) + output_height <= height)
        return ONR_RR_OK;
    return fail(ONR_RR_INVALID_ARGUMENT,
                "output rectangle at (" + std::to_string(output.x) + ", " + std::to_string(output.y) + ") of size " +
                    std::to_string(output_width) + "x" + std::to_string(output_height) +
                    " exceeds output texture " + std::to_string(width) + "x" + std::to_string(height));
}

// colour, depth and motion vectors left out would give black or garbage frames, the albedos and normals read as zeros a
// badly degraded one: the frame is refused instead
const char* required_guide(int i) {
    return i == G_COLOR ? "colour" : i == G_DEPTH ? "depth" : i == G_MV ? "motion vectors" : i == G_ALBEDO ? "diffuse albedo"
         : i == G_SPEC ? "specular albedo" : i == G_NORMALS ? "normals" : nullptr;
}

int32_t refuse_guide(const char* name, const char* kind, uint32_t format) {
    g_log("%s has %s %u, which is not read; the frame is refused", name, kind, format);
    return fail(ONR_RR_UNSUPPORTED, std::string(name) + " has " + kind + " " + std::to_string(format) + ", which is not read");
}

// the output's rows (out_bytes)
int32_t plan_output(Ctx* c, const OnrRrFrame* f, Job& j, UINT64& obytes) {
    if (c->vk_host) {
        auto* oi = static_cast<const OnrRrVkImage*>(f->output.resource);
        j.out_tf = tf_of_vk(VkFormat(oi->format));
        if (!tf_writable(j.out_tf) || !oi->image)
            return fail(ONR_RR_UNSUPPORTED, "output VkFormat " + std::to_string(oi->format) +
                                                " is not written (written: RGBA16F/32F, B10G11R11, A2B10G10R10, RGBA8/BGRA8 (sRGB too), RGBA16, E5B9G9R9)");
        if (int32_t rc = check_output_rect(*c, f->output, oi->width, oi->height)) return rc;
        j.out_pitch = (uint32_t(c->out_size.x) * tf_bytes(j.out_tf) + 255) & ~255u;
        j.out_bytes = obytes = UINT64(j.out_pitch) * uint32_t(c->out_size.y);
        return ONR_RR_OK;
    }
    auto* outr = static_cast<ID3D12Resource*>(f->output.resource);
    D3D12_RESOURCE_DESC od = outr->GetDesc();
    j.out_tf = tf_of(od.Format);
    if (!tf_writable(j.out_tf))
        return fail(ONR_RR_UNSUPPORTED, "output texture format " + std::to_string(int(od.Format)) +
                                            " is not written (written: RGBA16F/32F, R11G11B10F, RGB10A2, RGBA8/BGRA8 (sRGB too), RGBA16, R9G9B9E5)");
    if (int32_t rc = check_output_rect(*c, f->output, od.Width, od.Height)) return rc;
    D3D12_RESOURCE_DESC box = od;
    box.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
    box.Width = UINT64(c->out_size.x), box.Height = UINT(c->out_size.y);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT ofp{};
    c->d3d->GetCopyableFootprints(&box, 0, 1, 0, &ofp, nullptr, nullptr, &obytes);
    j.out_bytes = obytes;
    j.out_pitch = ofp.Footprint.RowPitch;
    return ONR_RR_OK;
}

// a frame's job: the guides laid out as placed footprints of one buffer from offset 0 (in_bytes in all) and the
// output's rows (out_bytes); ONR_RR_UNSUPPORTED for an output format that is not written or a required guide that is not
// read
int32_t plan_job(Ctx* c, const OnrRrFrame* f, std::unique_ptr<Job>& j, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* fp, UINT64& off, UINT64& obytes) {
    j = std::make_unique<Job>();
    j->seq = ++c->seq;
    c->reset_lost |= (f->flags & ONR_RR_FRAME_RESET) != 0;   // taken below: a frame refused here leaves it
    memcpy(&j->f, f, std::min<size_t>(f->size, sizeof(OnrRrFrame)));
    j->f.size = sizeof(OnrRrFrame);
    // a host from before the V4 tail gave the layer's opacity knowing it was not read: it stays unread
    if (f->size <= ONR_RR_FRAME_SIZE_V4) j->f.transparency_opacity = {};
    if (!j->f.transparency_layer.resource) j->f.transparency_opacity = {}, j->f.transparency_motion = {};
    if (j->f.flags & ONR_RR_FRAME_ROUGHNESS_PACKED) j->f.roughness = {};
    // rr2 has no input for the ray direction + hit distance (nvngx_dlssd.dll binds only DLSSD.SpecularHitDistance)
    if (j->f.specular_ray_direction_hit_distance.resource && !c->logged_ray) {
        c->logged_ray = true;
        g_log("specular ray direction + hit distance given: not read (rr2 takes only the specular hit distance)");
    }
    j->f.specular_ray_direction_hit_distance = {};
    if ((!j->f.render_width || !j->f.render_height) && c->vk_host) {
        auto* ci = static_cast<const OnrRrVkImage*>(f->color.resource);
        j->f.render_width = ci->width, j->f.render_height = ci->height;
    } else if (!j->f.render_width || !j->f.render_height) {
        D3D12_RESOURCE_DESC cd = static_cast<ID3D12Resource*>(f->color.resource)->GetDesc();
        j->f.render_width = uint32_t(cd.Width), j->f.render_height = cd.Height;
    }
    const OnrRrFrame* g = &j->f;
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(*g, tex);
    off = 0;
    // The render extent is read from a guide's subrect on (of the layer's motion vectors what there is, at least a texel).
    // Past a smaller texture a view gives zeros; a copy, read by address, gets those texels as zeros too.
    auto place = [&](int i, Tf tf, UINT64 at, UINT pitch, uint32_t w, uint32_t h, uint32_t fmt) {
        Copy cp{true, tf, at, pitch, std::min(tex[i]->x, w), std::min(tex[i]->y, h)};
        cp.tw = w, cp.th = cp.rows = h, cp.fmt = fmt;
        const uint32_t rw = i == G_TLMV ? 1u : j->f.render_width, rh = i == G_TLMV ? 1u : j->f.render_height;
        if (cp.x + rw <= w && cp.y + rh <= h) return cp;
        cp.padded = true;
        cp.pitch = std::max(pitch, ((cp.x + rw) * tf_bytes(tf) + 255) & ~255u);
        cp.rows = std::max(h, cp.y + rh);
        if (!(c->logged_small >> i & 1)) {
            c->logged_small |= 1u << i;
            const char* name = required_guide(i);
            g_log("guide %d%s%s%s subrect at (%u, %u) of size %ux%u exceeds texture %ux%u: zeros past it", i, name ? " (" : "", name ? name : "",
                  name ? ")" : "", tex[i]->x, tex[i]->y, rw, rh, w, h);
        }
        return cp;
    };
    for (int i = 0; i < G_COUNT; ++i) {
        if (tex[i]->resource && c->vk_host) {
            // Vulkan: the mip level's rows at 256-byte pitch, as the D3D12 footprints
            auto* im = static_cast<const OnrRrVkImage*>(tex[i]->resource);
            const Tf tf = tf_of_vk(VkFormat(im->format));
            if (tf == TF_NONE || !im->image || !im->width || !im->height) {
                if (const char* name = required_guide(i)) return refuse_guide(name, "VkFormat", im->format);
                if (c->last_logged_error.find("vk" + std::to_string(im->format)) == std::string::npos) {
                    c->last_logged_error += " vk" + std::to_string(im->format);
                    g_log("guide %d has VkFormat %u (%ux%u), which is not read; it is left out", i, im->format, im->width, im->height);
                }
                continue;
            }
            j->in[i] = place(i, tf, off, (im->width * tf_bytes(tf) + 255) & ~255u, im->width, im->height, im->format);
            off = (off + UINT64(j->in[i].pitch) * j->in[i].rows + 511) & ~UINT64(511);
            continue;
        }
        auto* r = static_cast<ID3D12Resource*>(tex[i]->resource);
        if (!r) continue;
        D3D12_RESOURCE_DESC rd = r->GetDesc();
        rd.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
        Tf tf = tf_of(rd.Format);
        if (tf == TF_NONE) {
            if (const char* name = required_guide(i)) return refuse_guide(name, "DXGI format", uint32_t(rd.Format));
            if (c->last_logged_error.find(std::to_string(int(rd.Format))) == std::string::npos) {
                c->last_logged_error += " " + std::to_string(int(rd.Format));
                g_log("guide %d has DXGI format %d, which is not read; it is left out", i, int(rd.Format));
            }
            continue;
        }
        auto& fc = c->fps[i];
        if (fc.off != off || memcmp(&fc.desc, &rd, sizeof rd)) {
            fc.desc = rd, fc.off = off;
            c->d3d->GetCopyableFootprints(&rd, 0, 1, off, &fc.fp, nullptr, nullptr, &fc.total);
        }
        fp[i] = fc.fp;
        // a planar depth-stencil copies its depth plane alone: R32G8X24 gives R32 rows, not 8-byte texels
        if (Tf plane = tf_of(fp[i].Footprint.Format)) tf = plane;
        const Copy& cp = j->in[i] = place(i, tf, fp[i].Offset, fp[i].Footprint.RowPitch, uint32_t(rd.Width), rd.Height, uint32_t(rd.Format));
        fp[i].Footprint.RowPitch = cp.pitch;
        const UINT64 total = cp.padded ? UINT64(cp.pitch) * cp.rows : fc.total;
        off = (fp[i].Offset + total + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) & ~UINT64(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
    }
    if (int(j->in[G_TL].present) != c->logged_tl) {
        c->logged_tl = int(j->in[G_TL].present);
        if (j->in[G_TL].present) {
            const Copy& tl = j->in[G_TL];
            g_log("frame %llu: transparency layer given (%ux%u, %s %u, subrect %u,%u): composited over the output",
                  (unsigned long long)j->seq, tl.tw, tl.th, c->vk_host ? "VkFormat" : "DXGI format", tl.fmt, g->transparency_layer.x,
                  g->transparency_layer.y);
        } else {
            g_log("frame %llu: no transparency layer", (unsigned long long)j->seq);
        }
    }
    const bool dm_invert = j->in[G_DM].present && (g->flags & ONR_RR_FRAME_DM_INVERT);
    const bool dm_clamp = j->in[G_DM].present && (g->flags & ONR_RR_FRAME_DM_CLAMP);
    const float dm_scale = j->in[G_DM].present && g->disocclusion_mask_scale > 0.0f ? g->disocclusion_mask_scale : 1.0f;
    const int sss_mode = !j->in[G_SSS].present ? 0 : (g->flags & ONR_RR_FRAME_SSS_POSITIVE) ? 2 : (g->flags & ONR_RR_FRAME_SSS_CLAMP) ? 1 : 0;
    if (const int opt = int(j->in[G_DM].present) | int(j->in[G_SSS].present) << 1 | int(dm_invert) << 2 | int(dm_clamp) << 3 | sss_mode << 4;
        opt != c->logged_opt || dm_scale != c->logged_dm_scale) {
        c->logged_opt = opt, c->logged_dm_scale = dm_scale;
        char sc[48] = "";
        if (dm_scale != 1.0f) snprintf(sc, sizeof sc, ", scaled by %g", dm_scale);
        g_log("frame %llu: disocclusion mask %s%s%s, SSS guide %s (both go into the first encoder)", (unsigned long long)j->seq,
              opt & 4 ? "given, read as 1 - mask (diagnostic)" : opt & 1 ? "given" : "absent", sc,
              opt & 8 ? ", clamped to 0..1" : "", !(opt & 2) ? "absent" : sss_mode == 2 ? "given, read as max(x, 0) (diagnostic)" :
              sss_mode == 1 ? "given, clamped to 0..1 (diagnostic)" : "given");
    }
    if (const int more = int(j->in[G_RESP].present) | int(j->in[G_CBT].present) << 1 | int(j->in[G_DOF].present) << 2 |
                         int(j->in[G_SMV].present) << 3 | int(j->in[G_TLO].present) << 4 | int(j->in[G_TLMV].present) << 5 |
                         int(!j->in[G_HIT].present) << 6;
        more != c->logged_more) {
        c->logged_more = more;
        const bool narrow = (more & 5) && c->engine_ready && c->engine.fast() && !c->engine.wide_attr_ok();
        g_log("frame %llu: responsivity mask %s, ColorBeforeTransparency %s, depth of field guide %s, reflection motion "
              "vectors %s (first encoder); transparency opacity %s, its motion vectors %s (downsample, with the layer); "
              "specular hit distance %s%s",
              (unsigned long long)j->seq, more & 1 ? "given" : "absent", more & 2 ? "given" : "absent", more & 4 ? "given" : "absent",
              more & 8 ? "given" : "absent", more & 16 ? "given" : "absent", more & 32 ? "given" : "absent",
              more & 64 ? "absent (the reflections take the pixel's motion vector)" : "given",
              narrow ? "; the 64-byte record kernels are missing, the mask and the depth of field guide are left out" : "");
    }
    if (int32_t rc = plan_output(c, f, *j, obytes)) return rc;
    if (std::exchange(c->reset_lost, false)) j->f.flags |= ONR_RR_FRAME_RESET;
    if (j->f.flags & ONR_RR_FRAME_RESET) c->reset_seq = j->seq;
    return ONR_RR_OK;
}

// a frame that goes unfinished, its network or its post not run (each has a history): its reset is the next frame's, unless
// one after it asked again
void lose_reset(Ctx* c, const Job& j) {
    if ((j.f.flags & ONR_RR_FRAME_RESET) && !j.enqueued && j.seq >= c->reset_seq) c->reset_lost = true;
}

// the job into the context's map. Past 64 the oldest go: jobs the host neither finished nor cancelled (they own no GPU
// memory the context does not keep itself: input, output, image, retired)
Job* keep_job(Ctx* c, std::unique_ptr<Job> j) {
    Job* p = j.get();
    c->jobs[p] = std::move(j);
    while (c->jobs.size() > 64) {
        auto old = std::min_element(c->jobs.begin(), c->jobs.end(), [](auto& a, auto& b) { return a.second->seq < b.second->seq; });
        lose_reset(c, *old->second);
        c->jobs.erase(old);
    }
    return p;
}

int32_t RecordInputs(void* ctx, const OnrRrFrame* f, void* list, void** job) {
    if (!ctx || !f || !list || !job || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource)
        return fail(ONR_RR_INVALID_ARGUMENT, "RecordInputs: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    if (c->use_d3d) return fail(ONR_RR_UNSUPPORTED, "RecordInputs: the D3D12 backend runs, use Record");
    if (c->vk_host) return fail(ONR_RR_UNSUPPORTED, c->vkd3d ? "RecordInputs: vkd3d-proton interop runs, use Record" : "RecordInputs: the Vulkan host backend runs, use RecordVk");
    std::lock_guard l(c->m);
    std::unique_ptr<Job> j;
    try {
        if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
        UINT64 off = 0, obytes = 0;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[G_COUNT]{};
        if (int32_t rc = plan_job(c, f, j, fp, off, obytes)) return rc;
        stats_read(c, j->seq);
        stats_record(c, *j, cl);
        const OnrRrFrame* g = &j->f;
        const OnrRrTexture* tex[G_COUNT];
        frame_textures(*g, tex);
        if (!c->input || c->input->size < off) {
            if (c->input) c->retired.push_back(c->input);
            c->input = std::make_shared<SharedBuffer>();
            c->input->create_d3d(c->d3d, off);
            g_log("input buffer: %llu MB", (unsigned long long)(c->input->size >> 20));
        }
        if (!c->output || c->output->size < obytes) {
            if (c->output) c->retired.push_back(c->output);
            c->output = std::make_shared<SharedBuffer>();
            c->output->create_d3d(c->d3d, obytes);
        }
        j->input = c->input, j->output = c->output;
        // all transitions in one barrier each way, so the copies overlap (a texture given twice is moved once)
        auto* in = c->input->res;
        D3D12_RESOURCE_BARRIER bar[G_COUNT + 1];
        UINT nb = 0;
        auto add = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
            if (a == b) return;
            for (UINT k = 0; k < nb; ++k)
                if (bar[k].Transition.pResource == r) return;
            bar[nb] = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            bar[nb++].Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        };
        add(in, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        for (int i = 0; i < G_COUNT; ++i)
            if (j->in[i].present) add(static_cast<ID3D12Resource*>(tex[i]->resource), D3D12_RESOURCE_STATES(tex[i]->state), D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (nb) cl->ResourceBarrier(nb, bar);
        UINT64 zero = 0;
        for (auto& cp : j->in)
            if (cp.padded) zero = std::max(zero, UINT64(cp.pitch) * cp.rows);
        if (zero) {
            if (!c->zeros || c->zeros->size < zero) {
                if (c->zeros) c->retired.push_back(c->zeros);
                c->zeros = std::make_shared<SharedBuffer>();
                c->zeros->create_d3d(c->d3d, zero);   // never written: a committed resource starts as zeros
            }
            for (auto& cp : j->in)
                if (cp.padded) cl->CopyBufferRegion(in, cp.offset, c->zeros->res, 0, UINT64(cp.pitch) * cp.rows);
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {in, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            cl->ResourceBarrier(1, &b);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            cl->ResourceBarrier(1, &b);
        }
        for (int i = 0; i < G_COUNT; ++i) {
            if (!j->in[i].present) continue;
            D3D12_TEXTURE_COPY_LOCATION dst{in, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst.PlacedFootprint = fp[i];
            D3D12_TEXTURE_COPY_LOCATION src{static_cast<ID3D12Resource*>(tex[i]->resource), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        for (UINT k = 0; k < nb; ++k) std::swap(bar[k].Transition.StateBefore, bar[k].Transition.StateAfter);
        if (nb) cl->ResourceBarrier(nb, bar);
        *job = keep_job(c, std::move(j));
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        g_log("RecordInputs: %s", e.what());
        if (j) lose_reset(c, *j);
        return fail(ONR_RR_FAILED, e.what());
    }
}

// ------------------------------------------------------------------------------------------------ D3D12 backend

constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// selftest.comp: dst, k, mid[57], last (61 dwords, the most the root signature carries)
struct SelfTestPC {
    uint32_t dst[2];   // the address as two dwords: 244 bytes without tail padding
    uint32_t k, mid[57], last;
};
static_assert(sizeof(SelfTestPC) == kMaxPushBytes);

// Vulkan host backend, at Create on the runtime's queue of the game's device: selftest.comp in a direct and an
// indirect dispatch, every value checked (the device has what the kernels need, push constants and addresses reach
// them). Throws why not.
void vk_selftest(Ctx* c) {
    Device& d = c->dev;
    Buffer out[2] = {d.create(256 * 4), d.create(256 * 4)}, args = d.create(16);
    std::vector<uint32_t> got[2] = {std::vector<uint32_t>(256), std::vector<uint32_t>(256)};
    SelfTestPC p[2]{};
    const uint32_t groups[2] = {4, 3};
    auto drop = [&] {
        for (auto& b : out) d.destroy(b);
        d.destroy(args);
    };
    try {
        const uint32_t a[4] = {groups[1], 1, 1, 0};
        d.upload(args, a, 16);
        for (int t = 0; t < 2; ++t) {
            p[t].dst[0] = uint32_t(out[t].addr), p[t].dst[1] = uint32_t(out[t].addr >> 32), p[t].k = 3 + 7 * t, p[t].last = 0x5000000u + t;
            for (uint32_t i = 0; i < 57; ++i) p[t].mid[i] = 1000u * i + 11 * t;
        }
        d.begin();
        d.dispatch(c->kern["selftest"], &p[0], sizeof p[0], groups[0]);
        d.dispatch_indirect(c->kern["selftest"], &p[1], sizeof p[1], args);
        d.submit();
        for (int t = 0; t < 2; ++t) d.download(out[t], got[t].data(), 256 * 4);
    } catch (...) {
        // Hosted Device::destroy() buries buffers under wait_own_fence when submit timed out.
        drop();
        throw;
    }
    drop();
    for (int t = 0; t < 2; ++t)
        for (uint32_t i = 0; i < groups[t] * 64; ++i) {
            const uint32_t want = p[t].k * i + p[t].mid[i % 57] + p[t].last + groups[t] * 65536u;
            if (got[t][i] != want) {
                char b[160];
                snprintf(b, sizeof b, "self-test: %s dispatch, element %u is %08x, %08x expected", t ? "indirect" : "direct", i, got[t][i], want);
                throw std::runtime_error(b);
            }
        }
    g_log("Vulkan host backend: self-test passed on the game's device (push constants, addresses, workgroup count, indirect dispatch)");
    if (c->kern.has("selftest_tex")) {
        constexpr uint32_t W = 64, H = 8;
        std::vector<uint16_t> h1(W * H * 4), h2(W * H * 4), got(W * H * 4);
        for (size_t i = 0; i < h1.size(); ++i) {
            uint16_t v = uint16_t(i * 2654435761u >> 9);
            h1[i] = (v & 0x7c00) == 0x7c00 ? uint16_t(v & 0xbfff) : v;
        }
        for (uint32_t p = 0; p < W * H; ++p) {
            h2[4 * p + 0] = ((p % W) & 1u) ? 0x4200 : 0x3c00;   // 3.0 or 1.0
            h2[4 * p + 1] = 0x0000;
            h2[4 * p + 2] = 0x0000;
            h2[4 * p + 3] = 0x3c00;   // 1.0
        }
        Buffer s1 = d.create(W * H * 8), s2 = d.create(W * H * 8), dst = d.create(W * H * 8);
        Image im1, im2;
        VkSampler smp = VK_NULL_HANDLE;
        auto cleanup_tex = [&] {
            if (smp) d.destroy(smp);
            if (im1.img) d.destroy(im1);
            if (im2.img) d.destroy(im2);
            d.reset_textures();
            d.destroy(s1), d.destroy(s2), d.destroy(dst);
        };
        try {
            d.upload(s1, h1.data(), W * H * 8);
            d.upload(s2, h2.data(), W * H * 8);
            im1 = d.create_image(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, s1);
            im2 = d.create_image(W, H, VK_FORMAT_R16G16B16A16_SFLOAT, s2);
            smp = d.sampler(true, true);
            d.set_texture(1, im1, smp);
            d.set_texture(2, im2, smp);
            struct { uint64_t dst; I2 size; uint32_t slot; } pc1{dst.addr, {int32_t(W), int32_t(H)}, 1u},
                                                                pc2{dst.addr, {int32_t(W), int32_t(H)}, 2u | 0x100u};
            d.begin();
            d.dispatch(c->kern["selftest_tex"], &pc1, sizeof pc1, W * H / 64);
            d.barrier();
            d.submit();
            d.download(dst, got.data(), W * H * 8);
            if (got != h1) throw std::runtime_error("self-test: separated texture binding slot 1 mismatch");

            d.begin();
            d.dispatch(c->kern["selftest_tex"], &pc2, sizeof pc2, W * H / 64);
            d.barrier();
            d.submit();
            d.download(dst, got.data(), W * H * 8);
            for (uint32_t p = 0; p < W * H; ++p) {
                const uint16_t want_r = ((p % W) + 1u < W) ? 0x4000 : 0x4200;   // linear midpoint 2.0, clamped 3.0 at right edge
                if (got[4 * p + 0] != want_r || got[4 * p + 3] != 0x3c00)
                    throw std::runtime_error("self-test: separated sampler linear interpolation mismatch");
            }
        } catch (...) {
            cleanup_tex();
            throw;
        }
        cleanup_tex();
        g_log("Vulkan host backend: separated texture+sampler probe passed (2 slots + linear midpoint)");
    }
}

bool vk_format_can_write_without_format(VkPhysicalDevice pd, VkFormat fmt) {
    if (!pd) return false;
    VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &fp3};
    vkGetPhysicalDeviceFormatProperties2(pd, fmt, &fp2);
    const VkFormatFeatureFlags2 need =
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    return (fp3.optimalTilingFeatures & need) == need;
}

// Mirrors d3d_check_direct on the adopted Vulkan host device: independently verifies d3d_ingest (SAMPLED_IMAGE views
// at binding 0) when check_in=true, and d3d_pack (formatless STORAGE_IMAGE view at binding 1) when check_out=true.
VkDirectCheck vk_check_direct(Ctx* c, bool check_in, bool check_out) {
    Device& d = c->dev;
    VkDirectCheck res{};
    bool run_in = check_in;
    bool run_out = check_out;

    if (run_in) {
        VkFormatProperties fp16{}, fp8{};
        vkGetPhysicalDeviceFormatProperties(d.physical(), VK_FORMAT_R16G16B16A16_SFLOAT, &fp16);
        vkGetPhysicalDeviceFormatProperties(d.physical(), VK_FORMAT_R8G8B8A8_UNORM, &fp8);
        if ((fp16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0 ||
            (fp8.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
            run_in = false;
            res.why_in = "VK_FORMAT_R16G16B16A16_SFLOAT/R8G8B8A8_UNORM lacks SAMPLED_IMAGE optimal tiling feature";
        }
    }
    if (run_out && !vk_format_can_write_without_format(d.physical(), VK_FORMAT_R16G16B16A16_SFLOAT)) {
        run_out = false;
        res.why_out = "VK_FORMAT_R16G16B16A16_SFLOAT lacks STORAGE_IMAGE/STORAGE_WRITE_WITHOUT_FORMAT optimal tiling features";
    }
    if (!run_in && !run_out) return res;

    constexpr uint32_t W = 16, H = 4;
    std::vector<uint16_t> half(W * H * 4);
    std::vector<uint8_t> bytes(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 7);
        if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;   // no inf / NaN
        half[i] = i < 8 ? uint16_t(i + 1) : h;      // denormals first
        bytes[i] = uint8_t(i);
    }

    Image imgs[3]{};
    auto destroy_temp = [&](Image& t) {
        if (t.img || t.view || t.mem) d.destroy(t);
    };
    auto make_temp = [&](VkFormat fmt, VkImageUsageFlags usage) -> Image {
        Image t;
        t.w = W, t.h = H;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {W, H, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check_vk(vkCreateImage(d.vk(), &ici, nullptr, &t.img), "vkCreateImage");
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(d.vk(), t.img, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = d.mem_type_index(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (const VkResult r = vkAllocateMemory(d.vk(), &mai, nullptr, &t.mem); r != VK_SUCCESS) {
            destroy_temp(t);
            check_vk(r, "vkAllocateMemory");
        }
        if (vkBindImageMemory(d.vk(), t.img, t.mem, 0) != VK_SUCCESS) {
            destroy_temp(t);
            throw std::runtime_error("vkBindImageMemory");
        }
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = t.img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(d.vk(), &vci, nullptr, &t.view) != VK_SUCCESS) {
            destroy_temp(t);
            throw std::runtime_error("vkCreateImageView");
        }
        return t;
    };

    Buffer src_h, src_b, out_h, out_b, rb_t;
    bool in_flight = false;
    auto cleanup_all = [&] {
        // Hosted Device::destroy() defers destruction into Grave under wait_own_fence when submit_own() timed out,
        // and all_retired() keeps the context in g_retired until the fence completes or the VkDevice is destroyed.
        for (auto& t : imgs) destroy_temp(t);
        for (Buffer* b : {&src_h, &src_b, &out_h, &out_b, &rb_t})
            if (b->addr) d.destroy(*b);
    };
    try {
        src_h = d.create(W * H * 8);
        if (run_in) {
            src_b = d.create(W * H * 4);
            out_h = d.create(W * H * 8);
            out_b = d.create(W * H * 4);
        }
        if (run_out) rb_t = d.create(W * H * 8);

        in_flight = true;
        d.upload(src_h, half.data(), W * H * 8);
        if (run_in) d.upload(src_b, bytes.data(), W * H * 4);
        in_flight = false;

        if (run_in) {
            imgs[0] = make_temp(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            imgs[1] = make_temp(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        }
        if (run_out) {
            imgs[2] = make_temp(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        }

        d.begin();
        VkCommandBuffer cb = d.active_cmd();
        auto img_bar = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                           VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = ss, b.srcAccessMask = sa, b.dstStageMask = ds, b.dstAccessMask = da;
            b.oldLayout = oldL, b.newLayout = newL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return b;
        };
        std::vector<VkImageMemoryBarrier2> b0;
        if (run_in) {
            b0.push_back(img_bar(imgs[0].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
            b0.push_back(img_bar(imgs[1].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
        }
        if (run_out) {
            b0.push_back(img_bar(imgs[2].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT));
        }
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = uint32_t(b0.size());
        di.pImageMemoryBarriers = b0.data();
        vkCmdPipelineBarrier2(cb, &di);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {W, H, 1};
        if (run_in) {
            vkCmdCopyBufferToImage(cb, src_h.buf, imgs[0].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            vkCmdCopyBufferToImage(cb, src_b.buf, imgs[1].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);

            VkImageMemoryBarrier2 b1[2] = {
                img_bar(imgs[0].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT),
                img_bar(imgs[1].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT),
            };
            di.imageMemoryBarrierCount = 2;
            di.pImageMemoryBarriers = b1;
            vkCmdPipelineBarrier2(cb, &di);
        }

        d.use_views(0);
        if (run_in) {
            d.set_view(G_COLOR, imgs[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            d.set_view(G_ALBEDO, imgs[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        if (run_out) {
            d.set_view(16, imgs[2].view, VK_IMAGE_LAYOUT_GENERAL);
        }

        if (run_in) {
            IngestPC ip{{}, 1.0f, 0, {}, {}, I2{int32_t(W), int32_t(H)}, {}};
            ip.dst[G_COLOR] = out_h.addr, ip.dst[G_ALBEDO] = out_b.addr;
            ip.g[G_COLOR][0] = G_COLOR, ip.g[G_COLOR][2] = TF_RGBA16F | 0u << 8 | 8u << 16;
            ip.g[G_ALBEDO][0] = G_ALBEDO, ip.g[G_ALBEDO][2] = TF_RGBA8 | 1u << 8 | 8u << 16;
            d.dispatch(c->kern["d3d_ingest"], &ip, sizeof ip, 1, 1);
        }
        if (run_out) {
            PackPC pk{src_h.addr, 0, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, 0, TF_RGBA16F | 256u};
            d.dispatch(c->kern["d3d_pack"], &pk, sizeof pk, 1, 1);

            VkImageMemoryBarrier2 b2 = img_bar(imgs[2].img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b2;
            vkCmdPipelineBarrier2(cb, &di);
            vkCmdCopyImageToBuffer(cb, imgs[2].img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_t.buf, 1, &bic);
        }
        in_flight = true;
        d.submit();

        if (run_in) {
            std::vector<uint16_t> got_h(W * H * 4);
            std::vector<uint8_t> got_b(W * H * 4);
            d.download(out_h, got_h.data(), W * H * 8);
            d.download(out_b, got_b.data(), W * H * 4);
            if (got_h != half) res.why_in = "rgba16f texel read through Vulkan view differs from bits";
            else if (got_b != bytes) res.why_in = "rgba8 texel read through Vulkan view does not pack back to bytes";
            else res.in_ok = true;
        }
        if (run_out) {
            std::vector<uint16_t> got_t(W * H * 4);
            d.download(rb_t, got_t.data(), W * H * 8);
            if (got_t != half) res.why_out = "rgba16f store through Vulkan storage image view changed bits";
            else res.out_ok = true;
        }
        in_flight = false;
    } catch (const std::exception& e) {
        cleanup_all();
        if (in_flight) throw;
        if (run_in && !res.in_ok && res.why_in.empty()) res.why_in = e.what();
        if (run_out && !res.out_ok && res.why_out.empty()) res.why_out = e.what();
    }
    cleanup_all();
    return res;
}

// The kernels' push constants must fit the root constants of the D3D12 path.
static_assert(sizeof(IngestPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(PackPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(Enc0AttrPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(Enc0StagePC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(EncStagePC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DecUpPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DecDfnPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(PostDltPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DownsampleTlPC) <= kMaxPushBytes, "push constants past the root constants");
static_assert(sizeof(DfnImportPC) <= kMaxPushBytes, "push constants past the root constants");

// The texture paths of d3d_ingest and d3d_pack on known data, on the device's own queue: an rgba16f texture (finite
// halves, denormals included) and an rgba8 one (every byte value) read as the colour and the albedo, and the colour
// stored into an rgba16f UAV; each must come out with the bits the buffer paths give. Empty when they do.
std::string d3d_check_direct(Ctx* c, D3dDevice& dx) {
    constexpr UINT W = 16, H = 4;
    std::vector<uint16_t> half(W * H * 4);
    std::vector<uint8_t> bytes(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 7);
        if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;   // no inf / NaN
        half[i] = i < 8 ? uint16_t(i + 1) : h;      // a few denormals first
        bytes[i] = uint8_t(i);
    }
    ID3D12Device* dev = c->d3d;
    std::vector<ID3D12Resource*> own;
    auto tex = [&](DXGI_FORMAT f, bool uav) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                               uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r))))
            throw std::runtime_error("texture");
        own.push_back(r);
        return r;
    };
    auto buf = [&](UINT64 n, D3D12_HEAP_TYPE t) {
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&r))))
            throw std::runtime_error("buffer");
        own.push_back(r);
        return r;
    };
    Buffer out[2] = {dx.create(W * H * 8), dx.create(W * H * 4)};
    std::string why;
    try {
        ID3D12Resource *colour = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, false), *albedo = tex(DXGI_FORMAT_R8G8B8A8_UNORM, false),
                       *target = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, true), *up = buf(512 * H * 2, D3D12_HEAP_TYPE_UPLOAD),
                       *rb = buf(256 * H, D3D12_HEAP_TYPE_READBACK);
        uint8_t* m = nullptr;
        up->Map(0, nullptr, reinterpret_cast<void**>(&m));
        for (UINT y = 0; y < H; ++y) {
            memcpy(m + y * 256, half.data() + y * W * 4, W * 8);
            memcpy(m + 256 * H + y * 256, bytes.data() + y * W * 4, W * 4);
        }
        up->Unmap(0, nullptr);
        dx.begin_own();
        ID3D12GraphicsCommandList* l = dx.list();
        auto put = [&](ID3D12Resource* t, DXGI_FORMAT f, UINT64 off) {
            D3D12_TEXTURE_COPY_LOCATION to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            from.PlacedFootprint = {off, {f, W, H, 1, 256}};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        };
        put(colour, DXGI_FORMAT_R16G16B16A16_FLOAT, 0);
        put(albedo, DXGI_FORMAT_R8G8B8A8_UNORM, 256 * H);
        D3D12_RESOURCE_BARRIER b[3] = {};
        ID3D12Resource* rs[3] = {colour, albedo, target};
        for (int i = 0; i < 3; ++i) {
            b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[i].Transition = {rs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
                               i < 2 ? kRead : D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        }
        l->ResourceBarrier(3, b);
        dx.srv(colour, G_COLOR, DXGI_FORMAT_R16G16B16A16_FLOAT);
        dx.srv(albedo, G_ALBEDO, DXGI_FORMAT_R8G8B8A8_UNORM);
        dx.uav(target, 16, DXGI_FORMAT_R16G16B16A16_FLOAT);
        IngestPC ip{{}, 1.0f, 0, {}, {}, I2{int32_t(W), int32_t(H)}, {}};
        ip.dst[G_COLOR] = out[0].addr, ip.dst[G_ALBEDO] = out[1].addr;
        ip.g[G_COLOR][0] = G_COLOR, ip.g[G_COLOR][2] = TF_RGBA16F | 0u << 8 | 8u << 16;
        ip.g[G_ALBEDO][0] = G_ALBEDO, ip.g[G_ALBEDO][2] = TF_RGBA8 | 1u << 8 | 8u << 16;
        dx.dispatch(c->dkern["d3d_ingest"], &ip, sizeof ip, 1, 1);
        dx.barrier();
        PackPC pk{out[0].addr, 0, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, 0, TF_RGBA16F | 256u};
        dx.dispatch(c->dkern["d3d_pack"], &pk, sizeof pk, 1, 1);
        dx.barrier();
        b[2].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, b[2].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        l->ResourceBarrier(1, &b[2]);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.PlacedFootprint = {0, {DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 256}};
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        dx.submit_own();
        std::vector<uint16_t> got_h(W * H * 4), got_t(W * H * 4);
        std::vector<uint8_t> got_b(W * H * 4);
        dx.download(out[0], got_h.data(), W * H * 8);
        dx.download(out[1], got_b.data(), W * H * 4);
        rb->Map(0, nullptr, reinterpret_cast<void**>(&m));
        for (UINT y = 0; y < H; ++y) memcpy(got_t.data() + y * W * 4, m + y * 256, W * 8);
        rb->Unmap(0, nullptr);
        if (got_h != half) why = "an rgba16f texel read through the view differs from its bits";
        else if (got_b != bytes) why = "an rgba8 texel read through the view does not pack back to its byte";
        else if (got_t != half) why = "an rgba16f store through the UAV changed the bits";
    } catch (const std::exception& e) {
        why = e.what();
    }
    for (auto& b : out) dx.destroy(b);
    for (auto* r : own) r->Release();   // the own queue is idle
    return why;
}

// The sampled-image table on known data: an rgba16f buffer seen as a linear image (alias_image / set_texture, slot
// 1), sampled at every texel centre by selftest_tex, must give its texels back. Empty when it does.
std::string d3d_check_sampler(Ctx* c, D3dDevice& dx) {
    constexpr uint32_t W = 64, H = 8;
    std::vector<uint16_t> half(W * H * 4), half2(W * H * 4), got(W * H * 4);
    for (size_t i = 0; i < half.size(); ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 9);
        half[i] = (h & 0x7c00) == 0x7c00 ? uint16_t(h & 0xbfff) : h;
    }
    for (uint32_t p = 0; p < W * H; ++p) {
        half2[4 * p + 0] = ((p % W) & 1u) ? 0x4200 : 0x3c00;   // 3.0 or 1.0
        half2[4 * p + 1] = 0x0000;
        half2[4 * p + 2] = 0x0000;
        half2[4 * p + 3] = 0x3c00;   // 1.0
    }
    Buffer src = dx.create(W * H * 8 + 65536), src2 = dx.create(W * H * 8 + 65536), dst = dx.create(W * H * 8);
    Image im, im2;
    std::string why;
    try {
        dx.upload(src, half.data(), W * H * 8);
        dx.upload(src2, half2.data(), W * H * 8);
        im = dx.alias_image(src, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
        im2 = dx.alias_image(src2, W, H, VK_FORMAT_R16G16B16A16_SFLOAT, 8);
        if (!im.img || !im2.img) throw std::runtime_error("no linear image");
        VkSampler smp = dx.sampler(true, true);
        dx.set_texture(1, im, smp);
        dx.set_texture(2, im2, smp);
        struct { uint64_t dst; I2 size; uint32_t slot; } pc1{dst.addr, I2{int32_t(W), int32_t(H)}, 1},
                                                            pc2{dst.addr, I2{int32_t(W), int32_t(H)}, 2 | 0x100u};
        dx.begin_own();
        dx.dispatch(c->dkern["selftest_tex"], &pc1, sizeof pc1, W * H / 64);
        dx.barrier();
        dx.submit_own();
        dx.download(dst, got.data(), W * H * 8);
        if (got != half) why = "a texel sampled through the table differs from the buffer";
        if (why.empty()) {
            dx.begin_own();
            dx.dispatch(c->dkern["selftest_tex"], &pc2, sizeof pc2, W * H / 64);
            dx.barrier();
            dx.submit_own();
            dx.download(dst, got.data(), W * H * 8);
            for (uint32_t p = 0; p < W * H; ++p) {
                const uint16_t want_r = ((p % W) + 1u < W) ? 0x4000 : 0x4200;
                if (got[4 * p + 0] != want_r || got[4 * p + 3] != 0x3c00) {
                    why = "separated sampler linear midpoint mismatch";
                    break;
                }
            }
        }
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (im.img) dx.destroy(im);
    if (im2.img) dx.destroy(im2);
    dx.destroy(src), dx.destroy(src2), dx.destroy(dst);
    return why;
}

// float -> R9G9B9E5_SHAREDEXP in plain double arithmetic (rgb9e5_of in onr_texel.glsl does it in integers): clamp to
// [0, 65408], shared exponent from the largest, mantissas rounded toward zero
uint32_t rgb9e5_ref(const float c[3]) {
    double v[3], mx = 0;
    for (int i = 0; i < 3; ++i) v[i] = c[i] > 0 ? std::min(double(c[i]), 65408.0) : 0.0, mx = std::max(mx, v[i]);
    int k = 0;
    std::frexp(mx, &k);   // mx = f * 2^k, f in [0.5, 1): floor(log2(mx)) = k - 1
    const int e = std::max(-16, mx > 0 ? k - 1 : -16) + 16;
    uint32_t r = uint32_t(e) << 27;
    for (int i = 0; i < 3; ++i) r |= uint32_t(std::floor(v[i] / std::ldexp(1.0, e - 24))) << (9 * i);
    return r;
}

// ONR_RR_E5_PROBE (measurement): the R9G9B9E5 encode of the pack kernel's buffer path against rgb9e5_ref and against
// the GPU's own typed UAV store of that format, on every fp16 value in each channel (ties, exponent carries, clamps)
std::string d3d_probe_e5(Ctx* c, D3dDevice& dx) {
    constexpr UINT W = 256, H = 256, N = W * H;
    std::vector<uint16_t> half(N * 4);
    for (uint32_t i = 0; i < N; ++i)
        half[4 * i] = uint16_t(i), half[4 * i + 1] = uint16_t(i * 40503u + 7), half[4 * i + 2] = uint16_t(i * 7919u + 12345u), half[4 * i + 3] = 0;
    auto h2f = [](uint16_t h) {
        uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
        float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), int(e) - 25);
        return s ? -v : v;
    };
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
    const bool uav = c->direct_ok && SUCCEEDED(c->d3d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) &&
                     (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
    Buffer src = dx.create(N * 8), dst = dx.create(N * 4);
    ID3D12Resource *tex = nullptr, *rb = nullptr;
    std::vector<uint32_t> ours(N), hw(N);
    std::string out;
    try {
        dx.upload(src, half.data(), N * 8);
        if (uav) {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT}, hr{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, N * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            if (FAILED(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tex))) ||
                FAILED(c->d3d->CreateCommittedResource(&hr, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
                throw std::runtime_error("probe resources");
        }
        dx.begin_own();
        PackPC pk{src.addr, dst.addr, I2{int32_t(W), int32_t(H)}, I2{int32_t(W), int32_t(H)}, W * 4, TF_RGB9E5};
        dx.dispatch(c->dkern["pack"], &pk, sizeof pk, W / 16, H / 16);
        if (uav) {
            dx.uav(tex, 16, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
            pk.pitch = 0, pk.fmt = 256u;
            dx.dispatch(c->dkern["d3d_pack"], &pk, sizeof pk, W / 16, H / 16);
            dx.barrier();
            transition(dx.list(), tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            to.PlacedFootprint = {0, {DXGI_FORMAT_R9G9B9E5_SHAREDEXP, W, H, 1, W * 4}};
            dx.list()->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        }
        dx.barrier();
        dx.submit_own();
        dx.download(dst, ours.data(), N * 4);
        if (uav) {
            void* m = nullptr;
            rb->Map(0, nullptr, &m);
            memcpy(hw.data(), m, N * 4);
            rb->Unmap(0, nullptr);
        }
        uint32_t bad_ref = 0, bad_hw = 0, bad_hw_finite = 0;
        std::string first_ref, first_hw;
        for (uint32_t i = 0; i < N; ++i) {
            const float f[3] = {h2f(half[4 * i]), h2f(half[4 * i + 1]), h2f(half[4 * i + 2])};
            char b[160];
            snprintf(b, sizeof b, "(%g, %g, %g): ours %08x, reference %08x, GPU store %08x", f[0], f[1], f[2], ours[i], rgb9e5_ref(f), hw[i]);
            if (ours[i] != rgb9e5_ref(f) && !bad_ref++) first_ref = b;
            if (uav && ours[i] != hw[i]) {
                const bool finite = std::isfinite(f[0]) && std::isfinite(f[1]) && std::isfinite(f[2]);
                bad_hw_finite += finite;
                if (!bad_hw++ || (finite && bad_hw_finite == 1)) first_hw = b;
            }
        }
        char b[640];
        snprintf(b, sizeof b, "R9G9B9E5 probe, %u texels: pack vs reference %u differ%s%s; %s", N, bad_ref, bad_ref ? ", first " : "",
                 first_ref.c_str(),
                 uav ? ("pack vs the GPU's typed UAV store " + std::to_string(bad_hw) + " differ (" + std::to_string(bad_hw_finite) +
                        " with finite inputs)" + (bad_hw ? ", e.g. " + first_hw : std::string()))
                           .c_str()
                     : "no typed UAV store of R9G9B9E5 here (or the direct paths are off)");
        out = b;
    } catch (const std::exception& e) {
        out = std::string("R9G9B9E5 probe: ") + e.what();
    }
    dx.destroy(src), dx.destroy(dst);
    if (tex) tex->Release();
    if (rb) rb->Release();
    return out;
}

// ingest / pack / selftest built through dx and the self-test run on its own queue: a direct dispatch and an indirect
// one of selftest.comp, every value checked; throws why not. direct: why d3d_ingest / d3d_pack did not load (optional).
void self_test(Ctx* c, D3dDevice& dx, std::string& direct) {
    load_named(c, c->dkern, dx, "d3d12", "utility", {"ingest", "pack", "selftest", "clear_range"});
    try {   // the texture paths are optional: without them the guides and the output are copied
        load_named(c, c->dkern, dx, "d3d12", "direct", {"d3d_ingest", "d3d_pack"});
    } catch (const std::exception& e) {
        if (c->aco) throw;
        direct = e.what();
    }
    Buffer out[2] = {dx.create(256 * 4), dx.create(256 * 4)}, args = dx.create(16);
    std::vector<uint32_t> got[2] = {std::vector<uint32_t>(256), std::vector<uint32_t>(256)};
    SelfTestPC p[2]{};
    const uint32_t groups[2] = {4, 3};
    try {
        const uint32_t a[4] = {groups[1], 1, 1, 0};
        dx.upload(args, a, 16);
        for (int t = 0; t < 2; ++t) {
            p[t].dst[0] = uint32_t(out[t].addr), p[t].dst[1] = uint32_t(out[t].addr >> 32), p[t].k = 3 + 7 * t, p[t].last = 0x5000000u + t;
            for (uint32_t i = 0; i < 57; ++i) p[t].mid[i] = 1000u * i + 11 * t;
        }
        dx.begin_own();
        dx.dispatch(c->dkern["selftest"], &p[0], sizeof p[0], groups[0]);
        dx.dispatch_indirect(c->dkern["selftest"], &p[1], sizeof p[1], args);
        dx.barrier();
        dx.submit_own();
        for (int t = 0; t < 2; ++t) dx.download(out[t], got[t].data(), 256 * 4);
    } catch (const std::exception& e) {
        for (auto& b : out) dx.destroy(b);
        dx.destroy(args);
        throw std::runtime_error(format_pipeline_error(c, "d3d12", "selftest", "selftest", e.what()));
    }
    for (auto& b : out) dx.destroy(b);
    dx.destroy(args);
    for (int t = 0; t < 2; ++t)
        for (uint32_t i = 0; i < groups[t] * 64; ++i) {
            const uint32_t want = p[t].k * i + p[t].mid[i % 57] + p[t].last + groups[t] * 65536u;
            if (got[t][i] != want) {
                char b[160];
                snprintf(b, sizeof b, "self-test: %s dispatch, element %u is %08x, %08x expected", t ? "indirect" : "direct", i, got[t][i], want);
                throw std::runtime_error(format_pipeline_error(c, "d3d12", "selftest", "selftest", b));
            }
        }
}

// The D3D12 device on the game's device, checked by self_test. Throws why it is not usable.
void d3d_setup(Ctx* c) {
    auto t0 = std::chrono::steady_clock::now();
    auto dx = std::make_unique<D3dDevice>();
    std::string err;
    if (!dx->init(c->d3d, &c->dev, c->cache_dir, err)) throw std::runtime_error(err);
    dx->set_compiler(c->aco, c->aco_strict);
    dx->set_compiler_log([](const std::string& line) { g_log("%s", line.c_str()); });
    dx->set_stamps(g_stamps);
    struct Unload {   // the kernels go with the device when the check fails
        Ctx* c; D3dDevice* d;
        ~Unload() { if (d) c->dkern.unload(*d); }
    } unload{c, dx.get()};
    // the PSOs with our root signature (D3dDevice::load) when the self-test passes that way, else all of them again without
    dx->set_rs_pso(!getenv("ONR_ELF_ONLY"));   // tests, A/B
    std::string plain = dx->rs_pso() ? "" : "ONR_ELF_ONLY", direct;
    SelfTestMark mark(dx->cache_dir(), c->d3d);
    if (mark.left) {
        g_log("to try the D3D12 self-test again delete %s", utf8(mark.run.wstring()).c_str());
        throw std::runtime_error("the D3D12 self-test never ended on this driver");
    }
    for (;;) try {
        direct.clear();
        self_test(c, *dx, direct);
        break;
    } catch (const std::exception& e) {
        mark.stuck = d3d_gone(c, e.what());
        if (mark.stuck || !dx->rs_pso()) throw;
        plain = e.what();
        c->dkern.unload(*dx);
        dx->set_rs_pso(false);
    }
    g_log("D3D12 backend: self-test passed (root constants, spill table, workgroup count, indirect dispatch); %u ELFs from the cache, "
          "%u built, in %.0f ms%s",
          dx->cache_hits(), dx->cache_misses(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
          plain.empty() ? "" : ("; PSOs without root signature (" + plain + ")").c_str());
    if (const char* e = getenv("ONR_RR_DIRECT"); e && !strcmp(e, "0")) direct = "turned off (ONR_RR_DIRECT=0)";   // measurements
    std::string why = !direct.empty() ? direct : !dx->views() ? std::string("the D3D12 descriptor size is not 32 bytes") : d3d_check_direct(c, *dx);
    c->direct_ok = why.empty();
    if (c->direct_ok) g_log("D3D12 backend: the guides are read from the game's textures and the output written in place (check passed)");
    else g_log("D3D12 backend: guides copied, output copied (%s)", why.c_str());
    if (getenv("ONR_RR_E5_PROBE")) g_log("D3D12 backend: %s", d3d_probe_e5(c, *dx).c_str());   // measurements
    why.clear();
    if (const char* e = getenv("ONR_RR_NO_SAMPLER")) why = "turned off (ONR_RR_NO_SAMPLER)";   // measurements
    else if (dx->init_sampler(why)) {
        try {
            load_named(c, c->dkern, *dx, "d3d12", "sampler", {"selftest_tex"});
            why = d3d_check_sampler(c, *dx);
        } catch (const std::exception& e) {
            if (c->aco) throw;
            why = e.what();
        }
    }
    if (!why.empty()) dx->sampler_off();
    c->sampler_ok = dx->sampler_ready();
    c->last_fallback_sampler = c->sampler_ok ? std::string{} : why;
    if (c->sampler_ok) g_log("D3D12 backend: the post samples its history through the sampler, as on Vulkan (check passed)");
    else g_log("D3D12 backend: the post blends its history by hand (%s)", why.c_str());
    unload.d = nullptr;
    mark.passed = true;
    c->dx = std::move(dx);
}

// a D3D12 recording's times once its slot retired: the network's span and the parts around it
void d3d_harvest(Ctx* c) {
    const double ms = 1000.0 / double(c->dx->timestamp_frequency());
    for (uint32_t slot = 0; slot < D3dDevice::kSlots; ++slot) {
        const uint32_t n = c->dq[slot];
        if (n < 2) continue;
        std::vector<uint64_t> ts(n);
        if (!c->dx->read_stamps(slot, ts)) continue;
        c->dq[slot] = 0;
        const bool hop = std::exchange(c->dqhop[slot], false);
        add_gaps(c, ts, ms);
        const float span = float(double(ts.back() - ts.front()) * ms);
        if (hop) {
            c->dhop_ms = span;
            continue;
        }
        const uint32_t a = c->dqnet[slot][0], b = c->dqnet[slot][1];
        float part[3] = {};
        const bool has_parts = b > a && b <= n;
        if (has_parts) {
            part[0] = float(double(ts[a] - ts.front()) * ms);
            part[1] = float(double(ts[b - 1] - ts[a]) * ms);
            part[2] = float(double(ts.back() - ts[b - 1]) * ms);
        }
        record_gpu_sample(c, span + std::exchange(c->dhop_ms, 0.0f), part, has_parts);
    }
}

// a D3D12 buffer of at least n bytes, kept for larger frames
void d3d_ensure(Ctx* c, Buffer& b, UINT64 n) {
    if (b.addr && b.size >= n) return;
    if (b.addr) c->dx->destroy(b);
    b = c->dx->create(n);
}

// The typed SRV format d3d_ingest / direct guides read a guide through, or UNKNOWN when a resource must be copied
// (e.g. non-typeless D16/D24 depth formats that D3D12 forbids SRVs on). Hardware SHADER_LOAD support is also checked
// in d3d_plan_direct().
DXGI_FORMAT direct_view(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return DXGI_FORMAT_R11G11B10_FLOAT;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM: return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return DXGI_FORMAT_R16G16B16A16_UNORM;
    case DXGI_FORMAT_R8G8B8A8_SNORM: return DXGI_FORMAT_R8G8B8A8_SNORM;
    case DXGI_FORMAT_R16G16B16A16_SNORM: return DXGI_FORMAT_R16G16B16A16_SNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R8G8_UNORM: return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R16G16_UNORM: return DXGI_FORMAT_R16G16_UNORM;
    case DXGI_FORMAT_R16G16_SNORM: return DXGI_FORMAT_R16G16_SNORM;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: return DXGI_FORMAT_R16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: return DXGI_FORMAT_R8_UNORM;
    case DXGI_FORMAT_R16_UNORM: return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

// The guides d3d_ingest reads from the game's textures (a view each in the bound recording's table, at the guide's
// slot), moved into a readable state; back: the moves to undo after the frame. A texture any guide must copy is
// copied for all of them.
void d3d_plan_direct(Ctx* c, Job& j, std::vector<D3D12_RESOURCE_BARRIER>& back) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    DXGI_FORMAT view[G_COUNT] = {};
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || i >= 16) continue;   // views 0..15 only
        D3D12_RESOURCE_DESC rd = static_cast<ID3D12Resource*>(tex[i]->resource)->GetDesc();
        if (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && rd.SampleDesc.Count == 1 &&
            !(rd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) {
            const DXGI_FORMAT vf = direct_view(rd.Format);
            if (vf != DXGI_FORMAT_UNKNOWN) {
                D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{vf};
                if (SUCCEEDED(c->d3d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) &&
                    (fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD))
                    view[i] = vf;
            }
        }
    }
    for (int i = 0; i < G_COUNT; ++i)
        for (int k = 0; k < G_COUNT; ++k)
            if (j.in[i].present && j.in[k].present && tex[i]->resource == tex[k]->resource && !view[k]) view[i] = DXGI_FORMAT_UNKNOWN;
    std::vector<D3D12_RESOURCE_BARRIER> to;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!view[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(tex[i]->resource);
        j.in[i].direct = true;
        c->dx->srv(r, uint32_t(i), uint32_t(view[i]));
        const auto st = D3D12_RESOURCE_STATES(tex[i]->state);
        if (st & kRead) continue;
        bool seen = false;
        for (auto& b : to) seen |= b.Transition.pResource == r;
        if (seen) continue;
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, kRead};
        to.push_back(b);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        back.push_back(b);
    }
    if (!to.empty()) c->dx->list()->ResourceBarrier(UINT(to.size()), to.data());
    else c->dx->barrier();
}

// the job's guides that are not read directly, copied into dinput (one barrier each way), on the bound list
void d3d_copy_inputs(Ctx* c, Job& j) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    D3dDevice::TexCopy cp[G_COUNT];
    uint32_t n = 0;
    uint64_t compact_off = 0;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        j.in[i].offset = compact_off;
        cp[n++] = {static_cast<ID3D12Resource*>(tex[i]->resource), tex[i]->state, compact_off, j.in[i].pitch, 0, 0};
        compact_off = (compact_off + uint64_t(j.in[i].pitch) * j.in[i].rows + 511) & ~uint64_t(511);
    }
    if (n) {
        d3d_ensure(c, c->dinput, compact_off);
        for (auto& in : j.in)
            if (in.padded && !in.direct) c->dx->fill(c->dinput, in.offset, uint64_t(in.pitch) * in.rows, 0);
        c->dx->copy_textures_to_buffer(cp, n, c->dinput);
    }
}

// d3d_downsample / d3d_pack straight into the output: any linear colour texture that takes a typed UAV store
// (sRGB stays on the software pack path because hardware UAV stores do not encode it; R9G9B9E5 is enabled when the
// device reports TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE); r set up, the texture moved into UNORDERED_ACCESS
// (back: the move to undo). False: the rows go through doutput and a copy.
DXGI_FORMAT direct_uav_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return DXGI_FORMAT_R11G11B10_FLOAT;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return DXGI_FORMAT_R16G16B16A16_UNORM;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

bool d3d_direct_output(Ctx* c, const Job& j, Rec& r, std::vector<D3D12_RESOURCE_BARRIER>& back, bool check_input_alias = true) {
    auto* out = static_cast<ID3D12Resource*>(j.f.output.resource);
    D3D12_RESOURCE_DESC od = out->GetDesc();
    const DXGI_FORMAT uav_fmt = direct_uav_format(od.Format);
    if (!c->direct_ok || uav_fmt == DXGI_FORMAT_UNKNOWN || !(od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
        od.SampleDesc.Count != 1 || j.f.output.x > 65535 || j.f.output.y > 65535)
        return false;
    if (check_input_alias) {
        const OnrRrTexture* tex[G_COUNT];
        frame_textures(j.f, tex);
        for (int i = 0; i < G_COUNT; ++i)
            if (j.in[i].present && j.in[i].direct && tex[i]->resource == out) return false;
    }
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{uav_fmt};
    if (FAILED(c->d3d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) ||
        !(fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) ||
        !(fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
        return false;
    c->dx->uav(out, 16, uav_fmt);
    r.out_fmt = uint32_t(j.out_tf) | 256u, r.out_pitch = j.f.output.x | j.f.output.y << 16;
    const auto st = D3D12_RESOURCE_STATES(j.f.output.state);
    if (st != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        b.Transition = {out, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        c->dx->list()->ResourceBarrier(1, &b);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        back.push_back(b);
    }
    return true;
}

void d3d_copy_output(Ctx* c, const Job& j) {
    c->dx->copy_buffer_to_texture(c->doutput, j.out_pitch, static_cast<ID3D12Resource*>(j.f.output.resource), j.f.output.state, j.f.output.x,
                                  j.f.output.y, UINT(c->out_size.x), UINT(c->out_size.y));
}

int32_t GetBackend(void* ctx, uint32_t* backend) {
    if (!ctx || !backend) return fail(ONR_RR_INVALID_ARGUMENT, "GetBackend: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    // vkd3d-proton: the host records through Record as on the D3D12 backend
    *backend = c->vkd3d ? ONR_RR_BACKEND_D3D12 : c->vk_host ? ONR_RR_BACKEND_VULKAN_HOST : c->use_d3d ? ONR_RR_BACKEND_D3D12 : ONR_RR_BACKEND_VULKAN;
    return ONR_RR_OK;
}

int32_t record_d3d12_frame(void* ctx, const OnrRrFrame* f, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job,
                           bool& host_bound, bool trace) {
    host_bound = false;
    if (!ctx || !f || !list || !job || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource ||
        (image && image->size < sizeof(OnrRrDenoisedImage)))
        return fail(ONR_RR_INVALID_ARGUMENT, "Record: missing arguments");
    *job = nullptr;
    if (image) image->buffer = nullptr;
    auto* c = static_cast<Ctx*>(ctx);
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    sweep_retired();
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    // the backend may have gone to Vulkan since the host asked for it: that frame is the scaled colour from here
    if (!c->use_d3d && (!c->dx || c->guides_dev == &c->dev))
        return fail(ONR_RR_UNSUPPORTED, c->vk_host ? "Record: the Vulkan host backend runs, use RecordVk" : "Record: the Vulkan backend runs");
    D3dDevice& d = *c->dx;
    try {
        std::unique_ptr<Job> j;
        UINT64 in_bytes = 0, out_bytes = 0;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[G_COUNT]{};
        if (int32_t rc = plan_job(c, f, j, fp, in_bytes, out_bytes)) return rc;
        j->colour_only |= !c->use_d3d;
        stats_read(c, j->seq);
        stats_record(c, *j, cl);
        I2 render{int32_t(j->f.render_width), int32_t(j->f.render_height)};
        // as PrepareDenoised: no hop on the frame that finds the network ready
        const bool was_ready = c->state == ONR_RR_STATE_READY;
        // our buffers outlive the lists that use them by D3dDevice's deferred release, so nothing waits here
        if (trace) {
            g_log("[d3d12 diag] frame %llu list=%p prepare_network built=%d engine_ready=%d",
                  static_cast<unsigned long long>(j->seq), static_cast<void*>(cl), int(c->built.load()), int(c->engine_ready));
            g_log.flush();
        }
        const bool network = prepare_network(c, d, render, j->colour_only, [] {});
#ifdef ONR_RR_STATIC
        trace = trace || (network && !was_ready && openrr::pe::d3d12_diagnostics_enabled());
#endif
        // dinput and doutput are allocated on demand below only when a texture is not read/written directly.
        (void)out_bytes;
        const bool hop = network && was_ready && image && (edit == ONR_RR_EDIT_LOOP || edit == ONR_RR_EDIT_DISPLAY);
        if (hop) {
            j->edit = edit;
            j->image_half = image->format == DXGI_FORMAT_R16G16B16A16_FLOAT;
            j->image_pitch = (j->f.render_width * (j->image_half ? 8 : 16) + 255) & ~255u;
            d3d_ensure(c, c->dimage, UINT64(j->image_pitch) * j->f.render_height);
        }
        if (network && c->engine.display_history() && !(hop && edit == ONR_RR_EDIT_DISPLAY)) c->engine.drop_display_history();
        if (network && (hop ? edit : uint32_t(ONR_RR_EDIT_OFF)) != c->logged_edit) {
            c->logged_edit = hop ? edit : uint32_t(ONR_RR_EDIT_OFF);
            g_log("denoised image hop: %s", c->logged_edit == ONR_RR_EDIT_LOOP ? "loop" : c->logged_edit == ONR_RR_EDIT_DISPLAY ? "display" : "off");
        }

        const uint32_t hint = uint32_t(c->drecords++ % D3dDevice::kGameSlots);
        d3d_harvest(c);
        if (!d.bind(cl, hint)) {
            static std::atomic<bool> said_full{false};
            if (!said_full.exchange(true, std::memory_order_relaxed))
                g_log("Record: all D3D12 recording slots (63 primary + 64 overflow) are in flight; skipping this frame (output not written)");
            lose_reset(c, *j);
            return ONR_RR_BUSY;
        }
        host_bound = true;
        const uint32_t slot = d.bound_slot();
        const bool overflow = d.using_overflow();
        uint32_t dummy_qnet[2] = {};
        Rec r{d, c->dkern, c->dinput.addr, c->doutput.addr, c->dimage.addr, overflow ? dummy_qnet : c->dqnet[slot]};
        if (trace) r.diagnostic_list = cl;
        std::vector<D3D12_RESOURCE_BARRIER> back;
        try {
            rr_marker(r.diagnostic_list, L"OpenRR: input texture preparation");
            d.stamp();
            if (c->direct_ok) {
                r.ingest = "d3d_ingest", r.pack = "d3d_pack";
                d3d_plan_direct(c, *j, back);
            }
            d3d_copy_inputs(c, *j);
            r.input = c->dinput.addr;
            const bool direct_out = !hop && d3d_direct_output(c, *j, r, back);
            if (!direct_out && !hop) {
                d3d_ensure(c, c->doutput, out_bytes);
                r.output = c->doutput.addr;
            }
            if (network && !hop) {
                char trace_path[32768]{};
                if (GetEnvironmentVariableA("ONR_RR_TRACE_PATH",trace_path,sizeof trace_path)) {
                    if (!c->trace.path.empty()) throw std::runtime_error("runtime trace: previous frame not consumed after fence");
                    c->trace.path = onr::u8_to_path(trace_path);
                    c->trace.begin(d, c->engine);
                    for(auto b:c->guides)if(b.res)c->trace.roots.push_back(b);
                    if(c->dinput.res)c->trace.roots.push_back(c->dinput);
                    auto& m=c->trace.meta;const auto ef=engine_frame(c,*j);
                    m<<"frame engine="<<EngineRuntimeTraceAccess::phase(c->engine)<<" phase8="<<(EngineRuntimeTraceAccess::phase(c->engine)%8)
                     <<" runtime="<<c->frames<<" seq="<<j->seq<<" fresh="<<EngineRuntimeTraceAccess::fresh(c->engine)
                     <<" reset="<<ef.reset<<" lite="<<c->engine.lite_active()<<" render="<<render.x<<","<<render.y
                     <<" jitter="<<ef.jitter[0]<<","<<ef.jitter[1]<<" motion-scale="<<ef.mv_scale[0]<<","<<ef.mv_scale[1]
                     <<" depth-sign="<<ef.depth_sign<<"\nview-to-clip=";
                    m.precision(9);for(auto v:ef.view_to_clip)m<<v<<',';m<<"\nworld-to-view=";for(auto v:ef.world_to_view)m<<v<<',';m<<'\n';
                    const OnrRrTexture* textures[G_COUNT];frame_textures(j->f,textures);
                    for(int s=0;s<G_COUNT;++s) {
                        const auto& cp=j->in[s];
                        m<<"guide "<<s<<" present="<<cp.present<<" direct="<<cp.direct<<" format="<<cp.tf<<" pitch="<<cp.pitch
                         <<" origin="<<cp.x<<","<<cp.y<<" copied-offset="<<cp.offset<<" buffer="<<c->guides[s].addr
                         <<" resource="<<textures[s]->resource<<" texture-size="<<cp.tw<<","<<cp.th<<" view-format="<<cp.fmt<<'\n';
                        if(cp.present && cp.direct)c->trace.texture(d,"input-guide-"+std::to_string(s),
                            static_cast<ID3D12Resource*>(textures[s]->resource),
                            (textures[s]->state&kRead)?textures[s]->state:uint32_t(kRead),cp.x,cp.y,render.x,render.y);
                    }
                    if(c->dinput.addr)c->trace.snapshot(d,"input-copied-textures",c->dinput);
                }
            }
            if (trace) {
                g_log("[d3d12 diag] frame %llu list=%p network=%d slot=%u overflow=%d ingest=%s pack=%s color=%s output=%s",
                      static_cast<unsigned long long>(j->seq), static_cast<void*>(cl), int(network), slot, int(overflow),
                      r.ingest, r.pack, j->in[G_COLOR].direct ? "view" : "copy",
                      hop ? "deferred" : direct_out ? "view" : "copy");
                g_log.flush();
            }
            record_frame(c, r, *j, network, hop);
            D3dRuntimeTraceAccess::hook(d) = {};
            if(!c->trace.path.empty() && direct_out)c->trace.texture(d,"output",static_cast<ID3D12Resource*>(j->f.output.resource),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,j->f.output.x,j->f.output.y,c->out_size.x,c->out_size.y);
            if (!hop) {
                if (direct_out) {
                    d.barrier();
                    d.stamp();
                    if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
                } else {
                    if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
                    rr_marker(r.diagnostic_list, L"OpenRR: copy output texture");
                    d3d_copy_output(c, *j);
                    d.stamp();
                }
            } else {
                d.stamp();
                if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
            }
            rr_marker(r.diagnostic_list, L"OpenRR: recording complete");
        } catch (...) {
            D3dRuntimeTraceAccess::hook(d) = {};
            if (!overflow) c->dq[slot] = 0;
            d.unbind();
            throw;
        }
        // a hop's first half is timed here and added to its RecordPost's
        if (!overflow) {
            c->dq[slot] = d.queries();
            c->dqhop[slot] = hop;
        }
        if (g_stamps && !hop && !overflow && network) c->stamp_names = d.stamp_names;
        d.unbind();
        if (network) log_frame(c, render);
        if (!hop) return ONR_RR_OK;
        j->d3d = true;
        j->post_pending = true;
        image->buffer = c->dimage.res;
        image->format = j->image_half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
        image->width = j->f.render_width, image->height = j->f.render_height;
        image->row_pitch = j->image_pitch;
        *job = keep_job(c, std::move(j));
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + e.what());
        }
        return fail(ONR_RR_FAILED, e.what());
    }
}

// vkd3d-proton: the Vulkan format a D3D12 texture is read as (typeless ones by their usual view; the depth formats by
// what vkd3d-proton made them), as TheAutomatic's OpenRR-ASI port maps them. UNDEFINED: the format vkd3d-proton made.
VkFormat vkd3d_format(DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, bool d24s8) {
    const bool ds = (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    switch (f) {
    case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        return d24s8 ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
    case DXGI_FORMAT_D32_FLOAT: return VK_FORMAT_D32_SFLOAT;
    case DXGI_FORMAT_R32_TYPELESS: return ds ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R32_SFLOAT;
    case DXGI_FORMAT_D16_UNORM: return VK_FORMAT_D16_UNORM;
    case DXGI_FORMAT_R16_TYPELESS: return ds ? VK_FORMAT_D16_UNORM : VK_FORMAT_R16_SFLOAT;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case DXGI_FORMAT_R16G16B16A16_UNORM: return VK_FORMAT_R16G16B16A16_UNORM;
    case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32A32_TYPELESS: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_TYPELESS: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_TYPELESS: return VK_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return VK_FORMAT_R8G8B8A8_SRGB;
    case DXGI_FORMAT_R8G8B8A8_SNORM: return VK_FORMAT_R8G8B8A8_SNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_TYPELESS:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return VK_FORMAT_B8G8R8A8_SRGB;
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_TYPELESS: return VK_FORMAT_R16G16_SFLOAT;
    case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
    case DXGI_FORMAT_R16G16_UNORM: return VK_FORMAT_R16G16_UNORM;
    case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS: return VK_FORMAT_R32G32_SFLOAT;
    case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
    case DXGI_FORMAT_R16_FLOAT: return VK_FORMAT_R16_SFLOAT;
    case DXGI_FORMAT_R16_UNORM: return VK_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_TYPELESS: return VK_FORMAT_R8_UNORM;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    default: return VK_FORMAT_UNDEFINED;
    }
}

int32_t record_vk(Ctx* c, const OnrRrFrame* f, VkCommandBuffer cb, uint32_t edit, OnrRrDenoisedImage* image, void** job,
                  std::unique_ptr<OnrRrVkImage[]>* vk);

// vkd3d-proton: a D3D12 frame as a Vulkan one (vkd3d-proton's images, their layouts for the given states), recorded by
// the Vulkan host backend straight into the game's list between two full barriers. A hop stops at the denoised image
// (a D3D12 buffer of vkd3d-proton's, written by address); RecordPost records the rest into the second list.
int32_t record_vkd3d(Ctx* c, const OnrRrFrame* f, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job) {
    static constexpr OnrRrTexture OnrRrFrame::* kTextures[] = {
        &OnrRrFrame::color, &OnrRrFrame::diffuse_albedo, &OnrRrFrame::specular_albedo, &OnrRrFrame::normals, &OnrRrFrame::roughness,
        &OnrRrFrame::depth, &OnrRrFrame::motion, &OnrRrFrame::specular_hit_distance, &OnrRrFrame::specular_ray_direction_hit_distance,
        &OnrRrFrame::output, &OnrRrFrame::transparency_layer, &OnrRrFrame::transparency_opacity, &OnrRrFrame::disocclusion_mask,
        &OnrRrFrame::sss_guide, &OnrRrFrame::responsivity_mask, &OnrRrFrame::color_before_transparency, &OnrRrFrame::depth_of_field_guide,
        &OnrRrFrame::specular_motion, &OnrRrFrame::transparency_motion};
    if (!f || !list || !job || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource)
        return fail(ONR_RR_INVALID_ARGUMENT, "Record: missing arguments");
    *job = nullptr;
    Vkd3d& x = *c->vkd3d;
    OnrRrFrame vf{};
    memcpy(&vf, f, std::min<size_t>(f->size, sizeof vf));
    auto img = std::make_unique<OnrRrVkImage[]>(std::size(kTextures));
    for (size_t i = 0; i < std::size(kTextures); ++i) {
        OnrRrTexture& t = vf.*kTextures[i];
        if (!t.resource) continue;
        auto* res = static_cast<ID3D12Resource*>(t.resource);
        UINT64 handle = 0, off = 0;
        VkFormat made = VK_FORMAT_UNDEFINED;
        if (FAILED(x.vi->GetVulkanResourceInfo1(res, &handle, &off, &made)) || !handle)
            return fail(ONR_RR_INVALID_ARGUMENT, "Record: vkd3d-proton gave no Vulkan image for texture " + std::to_string(i));
        VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
        x.vi->GetVulkanImageLayout(res, D3D12_RESOURCE_STATES(t.state), &layout);
        const D3D12_RESOURCE_DESC d = res->GetDesc();
        VkFormat fmt = vkd3d_format(d.Format, d.Flags, x.d24s8);
        if (fmt == VK_FORMAT_UNDEFINED) fmt = made;
        uint32_t usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!(d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        // no view of ours unless it has the image's own format (vkd3d-proton makes R32 / R16 typeless as UINT, and lets
        // the float view) and one sample of a 2D texture: the copies then
        if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 ||
            (fmt != made && d.Format != DXGI_FORMAT_R32_TYPELESS && d.Format != DXGI_FORMAT_R16_TYPELESS))
            usage &= ~uint32_t(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
        img[i] = {handle, 0, uint32_t(fmt), uint32_t(d.Width), d.Height, 0, 0, usage};
        t.resource = &img[i];
        t.state = uint32_t(layout);
    }
    auto* cl = onr::unwrap_d3d12_command_list(static_cast<ID3D12GraphicsCommandList*>(list));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (FAILED(x.vi->BeginVkCommandBufferInterop(cl, &cb)) || !cb) {
        cl->Release();
        return fail(ONR_RR_FAILED, "Record: vkd3d-proton BeginVkCommandBufferInterop failed");
    }
    // everything of the game's before in the list done and seen, and ours before what comes after
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const int32_t rc = record_vk(c, &vf, cb, edit, image, job, &img);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    x.vi->EndVkCommandBufferInterop(cl);
    cl->Release();
    return rc;
}

int32_t Record(void* ctx, const OnrRrFrame* f, void* list, uint32_t edit, OnrRrDenoisedImage* image, void** job) {
    if (ctx && static_cast<Ctx*>(ctx)->vkd3d) {
        if (image && image->size < sizeof(OnrRrDenoisedImage)) return fail(ONR_RR_INVALID_ARGUMENT, "Record: missing arguments");
        if (image) image->buffer = nullptr;
        return record_vkd3d(static_cast<Ctx*>(ctx), f, list, edit, image, job);
    }
    bool host_bound;
    return record_d3d12_frame(ctx, f, list, edit, image, job, host_bound, false);
}

int32_t record_post_vkd3d(Ctx* c, Job& j, void* list, Tf tf);

int32_t RecordPost(void* ctx, void* job, void* list, uint32_t format) {
    if (!ctx || !job || !list) return fail(ONR_RR_INVALID_ARGUMENT, "RecordPost: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end() || !it->second->d3d || !it->second->post_pending) return fail(ONR_RR_INVALID_ARGUMENT, "RecordPost: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    int32_t rc = ONR_RR_OK;
    try {
        Tf tf = format ? tf_of(DXGI_FORMAT(format)) : TF_NONE;
        if (format && (tf == TF_NONE || tf_bytes(tf) > 16)) {
            static bool said = false;
            if (!std::exchange(said, true)) g_log("RecordPost: edit format %u is not read; the network's image is used", format);
            tf = TF_NONE;
        }
        if (c->vkd3d) {
            rc = record_post_vkd3d(c, j, list, tf);
            if (rc) lose_reset(c, j);
            c->jobs.erase(it);
            return rc;
        }
        D3dDevice& d = *c->dx;
        const uint32_t hint = uint32_t(c->drecords++ % D3dDevice::kGameSlots);
        d3d_harvest(c);
        if (!d.bind(static_cast<ID3D12GraphicsCommandList*>(list), hint)) {
            static std::atomic<bool> said_post_full{false};
            if (!said_post_full.exchange(true, std::memory_order_relaxed))
                g_log("RecordPost: all D3D12 recording slots are in flight; skipping this frame (output not written)");
            lose_reset(c, j);
            c->jobs.erase(it);
            return ONR_RR_BUSY;
        }
        const uint32_t slot = d.bound_slot();
        const bool overflow = d.using_overflow();
        uint32_t dummy_qnet[2] = {};
        Rec r{d, c->dkern, c->dinput.addr, c->doutput.addr, c->dimage.addr, overflow ? dummy_qnet : c->dqnet[slot]};
        std::vector<D3D12_RESOURCE_BARRIER> back;
        try {
            d.stamp();
            if (c->direct_ok) r.pack = "d3d_pack";
            const bool direct_out = d3d_direct_output(c, j, r, back, /*check_input_alias=*/false);
            if (!direct_out) {
                d3d_ensure(c, c->doutput, j.out_bytes);
                r.output = c->doutput.addr;
            }
            record_post(c, r, j, tf);
            if (direct_out) d.barrier();
            else d3d_copy_output(c, j);
            d.stamp();
            if (!back.empty()) d.list()->ResourceBarrier(UINT(back.size()), back.data());
        } catch (...) {
            if (!overflow) c->dq[slot] = 0;
            d.unbind();
            throw;
        }
        if (!overflow) c->dq[slot] = d.queries();
        d.unbind();
    } catch (const std::exception& e) {
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + e.what());
        }
        rc = fail(ONR_RR_FAILED, e.what());
    }
    c->jobs.erase(it);
    return rc;
}

int32_t PrepareDenoised(void* ctx, void* job, uint32_t edit, OnrRrDenoisedImage* image) {
    if (!ctx || !job || !image || image->size < sizeof(OnrRrDenoisedImage))
        return fail(ONR_RR_INVALID_ARGUMENT, "PrepareDenoised: missing arguments");
    image->buffer = nullptr;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "PrepareDenoised: unknown job");
    Job& j = *it->second;
    j.edit = ONR_RR_EDIT_OFF;
    if ((edit != ONR_RR_EDIT_LOOP && edit != ONR_RR_EDIT_DISPLAY) || c->state != ONR_RR_STATE_READY || j.colour_only) return ONR_RR_OK;
    try {
        // rgba32f (rgba16f when asked for) rows in a buffer shared like the input and output, kept for larger frames
        j.image_half = image->format == DXGI_FORMAT_R16G16B16A16_FLOAT;
        j.image_pitch = (j.f.render_width * (j.image_half ? 8 : 16) + 255) & ~255u;
        const UINT64 bytes = UINT64(j.image_pitch) * j.f.render_height;
        if (!c->image || c->image->size < bytes) {
            if (c->image) c->retired.push_back(c->image);
            c->image = std::make_shared<SharedBuffer>();
            c->image->create_d3d(c->d3d, bytes);
            g_log("denoised image buffer: %llu MB", (unsigned long long)(c->image->size >> 20));
        }
    } catch (const std::exception& e) {
        g_log("PrepareDenoised: %s", e.what());
        return fail(ONR_RR_FAILED, e.what());
    }
    j.image = c->image;
    j.edit = edit;
    image->buffer = j.image->res;
    image->format = j.image_half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
    image->width = j.f.render_width, image->height = j.f.render_height;
    image->row_pitch = j.image_pitch;
    return ONR_RR_OK;
}

int32_t EnqueueNetwork(void* ctx, void* job, void* queue, uint32_t* exported) {
    if (!ctx || !job || !queue) return fail(ONR_RR_INVALID_ARGUMENT, "Enqueue: missing arguments");
    if (exported) *exported = 0;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "Enqueue: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    if (j.enqueued || j.post_pending) return ONR_RR_OK;
    int32_t rc;
    try {
        rc = enqueue(c, j, static_cast<ID3D12CommandQueue*>(queue), exported);
    } catch (const std::exception& e) {
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + e.what());
        }
        rc = fail(ONR_RR_FAILED, e.what());
        j.post_pending = false;
        if (exported) *exported = 0;
    }
    j.enqueued = !j.post_pending;
    if (j.enqueued && j.output_recorded) c->jobs.erase(it);
    return rc;
}

int32_t Enqueue(void* ctx, void* job, void* queue) { return EnqueueNetwork(ctx, job, queue, nullptr); }

int32_t EnqueuePost(void* ctx, void* job, void* queue, uint32_t format) {
    if (!ctx || !job || !queue) return fail(ONR_RR_INVALID_ARGUMENT, "EnqueuePost: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    // a job EnqueueNetwork ran whole is gone once its output was recorded
    if (it == c->jobs.end()) return ONR_RR_OK;
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    if (!j.post_pending) return ONR_RR_OK;
    j.post_pending = false;
    j.enqueued = true;
    int32_t rc = ONR_RR_OK;
    try {
        Tf tf = format ? tf_of(DXGI_FORMAT(format)) : TF_NONE;
        if (format && (tf == TF_NONE || tf_bytes(tf) > 16)) {
            static bool said = false;
            if (!std::exchange(said, true)) g_log("EnqueuePost: edit format %u is not read; the network's image is used", format);
            tf = TF_NONE;
        }
        const int s = int(j.seq % kSlots);
        Rec r{c->dev, c->kern, j.input->addr, j.output->addr, j.image->addr, c->qnet[s + kSlots]};
        record_submit(c, s + kSlots, true, [&] { record_post(c, r, j, tf); });
        c->hop_of[s] = c->hop_of[s + kSlots] = ++c->hops;
        submit(c, int(j.seq % kSlots) + kSlots, static_cast<ID3D12CommandQueue*>(queue));
    } catch (const std::exception& e) {
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + e.what());
        }
        rc = fail(ONR_RR_FAILED, e.what());
    }
    if (j.output_recorded) c->jobs.erase(it);
    return rc;
}

int32_t RecordOutput(void* ctx, void* job, void* list) {
    if (!ctx || !job || !list) return fail(ONR_RR_INVALID_ARGUMENT, "RecordOutput: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    auto it = c->jobs.find(static_cast<Job*>(job));
    if (it == c->jobs.end()) return fail(ONR_RR_INVALID_ARGUMENT, "RecordOutput: unknown job");
    if (c->state == ONR_RR_STATE_FAILED) {
        c->jobs.erase(it);
        return fail(ONR_RR_FAILED, c->message);
    }
    Job& j = *it->second;
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    auto* out = static_cast<ID3D12Resource*>(j.f.output.resource);
    auto st = D3D12_RESOURCE_STATES(j.f.output.state);
    D3D12_RESOURCE_DESC od = out->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    fp.Footprint = {od.Format, UINT(c->out_size.x), UINT(c->out_size.y), 1, j.out_pitch};
    transition(cl, j.output->res, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cl, out, st, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION src{j.output->res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    src.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION dst{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    dst.SubresourceIndex = 0;
    D3D12_BOX box{0, 0, 0, UINT(c->out_size.x), UINT(c->out_size.y), 1};
    cl->CopyTextureRegion(&dst, j.f.output.x, j.f.output.y, 0, &src, &box);
    transition(cl, out, D3D12_RESOURCE_STATE_COPY_DEST, st);
    transition(cl, j.output->res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    j.output_recorded = true;
    if (j.enqueued) c->jobs.erase(it);
    return ONR_RR_OK;
}

// ------------------------------------------------------------------------------------------------ Vulkan host backend

// a slot's timestamps once its command buffer actually executed on the GPU; nothing if reset/discarded without submit
void vk_harvest(Ctx* c) {
    const double ms = c->dev.timestamp_period_ns() * 1e-6;
    for (uint32_t slot = 0; slot < Ctx::kHostSlots; ++slot) {
        const uint32_t n = c->hq[slot];
        if (n < 2 || !c->hqp[slot] || !c->dev.pool_retired(c->hqp[slot])) continue;
        c->hq[slot] = 0;
        const uint64_t expect = std::exchange(c->hq_expect[slot], 0);
        if (!expect || !c->vhq_seq_map || c->vhq_seq_map[slot] != expect) continue;
        std::vector<uint64_t> raw(size_t(n) * 2);
        if (vkGetQueryPoolResults(c->dev.vk(), c->hqp[slot], 0, n, raw.size() * 8, raw.data(), 16,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS)
            continue;
        std::vector<uint64_t> ts(n);
        bool avail = true;
        for (uint32_t i = 0; i < n; ++i) {
            if (raw[size_t(i) * 2 + 1] == 0) {
                avail = false;
                break;
            }
            ts[i] = raw[size_t(i) * 2];
        }
        if (!avail) continue;
        add_gaps(c, ts, ms);
        if (std::exchange(c->hqhop[slot], false)) {
            c->hhop_ms = float(double(ts.back() - ts.front()) * ms);
            continue;
        }
        const uint32_t a = c->hqnet[slot][0], b = c->hqnet[slot][1];
        float part[3] = {};
        const bool has_parts = b > a && b <= n;
        if (has_parts) {
            part[0] = float(double(ts[a] - ts.front()) * ms);
            part[1] = float(double(ts[b - 1] - ts[a]) * ms);
            part[2] = float(double(ts.back() - ts[b - 1]) * ms);
        }
        record_gpu_sample(c, float(double(ts.back() - ts.front()) * ms) + std::exchange(c->hhop_ms, 0.0f), part, has_parts);
    }
}

void vk_ensure(Ctx* c, Buffer& b, UINT64 n) {
    if (b.addr && b.size >= n) return;
    if (b.addr) c->dev.destroy(b);
    b = c->dev.create(n);
}

// the layout a texture is in: the frame's, UNDEFINED read as GENERAL (a host that does not know); logged once per slot
VkImageLayout vk_layout(Ctx* c, int slot, uint32_t state) {
    const VkImageLayout l = state ? VkImageLayout(state) : VK_IMAGE_LAYOUT_GENERAL;
    if (c->logged_layout[slot] != l + 1) {
        c->logged_layout[slot] = VkImageLayout(l + 1);
        g_log("%s %d: layout %u%s", slot == G_COUNT ? "output" : "guide", slot == G_COUNT ? 0 : slot, unsigned(l), state ? "" : " (none given, GENERAL assumed)");
    }
    return l;
}

VkImageMemoryBarrier2 vk_image_barrier(const OnrRrVkImage& im, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                                       VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = ss, b.srcAccessMask = sa, b.dstStageMask = ds, b.dstAccessMask = da;
    b.oldLayout = from, b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = reinterpret_cast<VkImage>(im.image);
    b.subresourceRange = {vk_aspects(VkFormat(im.format)), im.mip, 1, im.layer, 1};
    return b;
}

void vk_barrier(VkCommandBuffer cb, const VkMemoryBarrier2& mb, const std::vector<VkImageMemoryBarrier2>& ib) {
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    di.imageMemoryBarrierCount = uint32_t(ib.size());
    di.pImageMemoryBarriers = ib.data();
    vkCmdPipelineBarrier2(cb, &di);
}

// as direct_view: any linear float / SNORM / UNORM / sRGB format whose hardware texelFetch matches tf_read
bool vk_direct_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R8_UNORM: case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_D16_UNORM: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default: return false;
    }
}

bool vk_direct_output_tf(Tf t) {
    return t == TF_RGBA16F || t == TF_RGBA32F || t == TF_R11G11B10F || t == TF_RGB9E5 ||
           t == TF_RGB10A2 || t == TF_RGBA8 || t == TF_BGRA8 || t == TF_RGBA16;
}

bool vk_sampled_layout(VkImageLayout l, VkFormat f) {
    if (l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL)
        return true;
    if (vk_depth(f)) {
        return l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
               l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
    }
    return false;
}

struct VkSubresKey {
    uint64_t image = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    bool operator==(const VkSubresKey& o) const { return image == o.image && mip == o.mip && layer == o.layer; }
};

VkSubresKey vk_subres_of(const OnrRrVkImage& im) { return {im.image, im.mip, im.layer}; }

// vkd3d-proton gives images, not views: ours for this recording (record_vkd3d left SAMPLED / STORAGE in usage only where
// a view is valid). Made every frame, the game may destroy a texture and get its handle back for another one.
void vkd3d_views(Ctx* c, Job& j) {
    if (j.in[G_DOF].present || j.in[G_RESP].present) return;   // the copy path (vk_plan_direct)
    auto make = [&](const OnrRrTexture* t, VkImageUsageFlags use) {
        auto& im = *static_cast<OnrRrVkImage*>(const_cast<void*>(static_cast<const void*>(t->resource)));
        const VkFormat f = VkFormat(im.format);
        if (im.usage & use)
            im.view = reinterpret_cast<uint64_t>(c->dev.recording_view(reinterpret_cast<VkImage>(im.image), f,
                vk_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, im.mip, im.layer, use));
    };
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    for (int i = 0; c->vk_direct_in_ok && i < 16; ++i)
        if (j.in[i].present && vk_direct_format(VkFormat(j.in[i].fmt))) make(tex[i], VK_IMAGE_USAGE_SAMPLED_BIT);
    const auto& out = *static_cast<const OnrRrVkImage*>(j.f.output.resource);
    if (c->vk_direct_out_ok && vk_direct_output_tf(j.out_tf) && vk_format_can_write_without_format(c->dev.physical(), VkFormat(out.format)))
        make(&j.f.output, VK_IMAGE_USAGE_STORAGE_BIT);
}

// the guides d3d_ingest (and the network) read through the game's views, at their slots of the recording's set; a
// subresource any guide must copy is copied for all of them. Returns bitmask of directly bound input slots (0..15).
uint32_t vk_plan_direct(Ctx* c, Job& j, bool allow_direct_in, std::string& fallback_reason) {
    fallback_reason.clear();
    if (!allow_direct_in) {
        fallback_reason = c->vk_direct_in_req ? "direct input self-test unavailable" : "disabled (mode)";
        return 0;
    }
    // Narrow-path gate: wide guides (DOF / Responsivity) stay on safe copy path until separately proven.
    if (j.in[G_DOF].present || j.in[G_RESP].present) {
        fallback_reason = "wide path (DOF/RESP) gated to copy";
        return 0;
    }
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    bool ok[G_COUNT] = {};
    for (int i = 0; i < 16; ++i) {
        if (!j.in[i].present) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImageLayout lay = vk_layout(c, i, tex[i]->state);
        const VkFormat fmt = VkFormat(im.format);
        const bool view_ok = im.view != 0;
        const bool usage_ok = (im.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
        const bool lay_ok = vk_sampled_layout(lay, fmt);
        bool fmt_ok = vk_direct_format(fmt);
        if (fmt_ok && c->dev.physical()) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(c->dev.physical(), fmt, &fp);
            fmt_ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        }
        const bool rect_ok = tex[i]->x <= 65535 && tex[i]->y <= 65535 &&
                             uint64_t(tex[i]->x) + j.f.render_width <= im.width &&
                             uint64_t(tex[i]->y) + j.f.render_height <= im.height;
        ok[i] = view_ok && usage_ok && lay_ok && fmt_ok && rect_ok;
        if (!ok[i] && i < 8 && fallback_reason.empty()) {
            if (!view_ok) fallback_reason = "guide " + std::to_string(i) + ": null VkImageView";
            else if (!usage_ok) fallback_reason = "guide " + std::to_string(i) + ": missing SAMPLED_BIT";
            else if (!lay_ok) fallback_reason = "guide " + std::to_string(i) + ": incompatible layout " + std::to_string(unsigned(lay));
            else if (!fmt_ok) fallback_reason = "guide " + std::to_string(i) + ": format " + std::to_string(im.format) + " needs copy";
            else fallback_reason = "guide " + std::to_string(i) + ": subrect exceeds image or 16-bit origin";
        }
    }
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || !tex[i]->resource) continue;
        const VkSubresKey ki = vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[i]->resource));
        for (int k = 0; k < G_COUNT; ++k) {
            if (!j.in[k].present || !tex[k]->resource || ok[k]) continue;
            if (ki == vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[k]->resource))) {
                if (ok[i] && i < 8 && fallback_reason.empty())
                    fallback_reason = "guide " + std::to_string(i) + ": aliases copied subresource (slot " + std::to_string(k) + ")";
                ok[i] = false;
            }
        }
    }
    uint32_t mask = 0;
    for (int i = 0; i < 16; ++i) {
        if (!ok[i]) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        j.in[i].direct = true;
        mask |= (1u << uint32_t(i));
        c->dev.set_view(uint32_t(i), reinterpret_cast<VkImageView>(im.view), vk_layout(c, i, tex[i]->state));
    }
    return mask;
}

// pack / downsample straight into the output: a supported linear image with a storage view in GENERAL (formatless
// storage write supported) and no input/output subresource alias; r set up. False: the rows go through voutput and a copy.
bool vk_direct_output(Ctx* c, const Job& j, Rec& r, bool allow_direct_out, std::string& fallback_reason) {
    fallback_reason.clear();
    if (!allow_direct_out) {
        fallback_reason = c->vk_direct_out_req ? "direct output self-test unavailable" : "disabled (mode)";
        return false;
    }
    // Narrow-path gate: wide guides (DOF / Responsivity) stay on safe copy path for both input and output.
    if (j.in[G_DOF].present || j.in[G_RESP].present) {
        fallback_reason = "wide path (DOF/RESP) gated to copy";
        return false;
    }
    auto& im = *static_cast<const OnrRrVkImage*>(j.f.output.resource);
    const VkImageLayout lay = vk_layout(c, G_COUNT, j.f.output.state);
    if (!vk_direct_output_tf(j.out_tf)) { fallback_reason = "output format needs software pack (" + std::to_string(im.format) + ")"; return false; }
    if (!vk_format_can_write_without_format(c->dev.physical(), VkFormat(im.format))) {
        fallback_reason = "output format lacks formatless storage write (" + std::to_string(im.format) + ")";
        return false;
    }
    if (!im.view) { fallback_reason = "output null VkImageView"; return false; }
    if (!(im.usage & VK_IMAGE_USAGE_STORAGE_BIT)) { fallback_reason = "output missing STORAGE_BIT"; return false; }
    if (lay != VK_IMAGE_LAYOUT_GENERAL) { fallback_reason = "output layout != GENERAL (" + std::to_string(unsigned(lay)) + ")"; return false; }
    if (j.f.output.x > 65535 || j.f.output.y > 65535) { fallback_reason = "output subrect origin > 65535"; return false; }
    // Never write output directly in-place if it aliases any input subresource.
    const VkSubresKey ok_out = vk_subres_of(im);
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || !tex[i]->resource) continue;
        if (ok_out == vk_subres_of(*static_cast<const OnrRrVkImage*>(tex[i]->resource))) {
            fallback_reason = "output aliases input subresource (slot " + std::to_string(i) + ")";
            return false;
        }
    }
    c->dev.set_view(16, reinterpret_cast<VkImageView>(im.view), VK_IMAGE_LAYOUT_GENERAL);
    r.out_fmt = uint32_t(j.out_tf) | 256u, r.out_pitch = j.f.output.x | j.f.output.y << 16;
    return true;
}

// the guides not read directly into vinput: every subresource to TRANSFER_SRC in one barrier (a subresource given twice
// moves once), the copies, and back; GENERAL ones are copied where they are. The first barrier also orders the game's
// work before our reads of its textures and our write of the output.
void vk_copy_inputs(Ctx* c, Job& j, VkCommandBuffer cb) {
    const OnrRrTexture* tex[G_COUNT];
    frame_textures(j.f, tex);
    uint64_t compact_off = 0;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        j.in[i].offset = compact_off;
        compact_off = (compact_off + uint64_t(j.in[i].pitch) * j.in[i].rows + 511) & ~uint64_t(511);
    }
    if (compact_off) vk_ensure(c, c->vinput, compact_off);
    std::vector<VkImageMemoryBarrier2> to, back;
    std::vector<VkSubresKey> moved;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    // the transfer stages: also the fills and updates of the frame (clear stage), after the last frame's reads
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    for (int i = 0; i < G_COUNT; ++i) {
        if (!j.in[i].present || j.in[i].direct) continue;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImageLayout l = vk_layout(c, i, tex[i]->state);
        const VkSubresKey key = vk_subres_of(im);
        if (l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || std::find(moved.begin(), moved.end(), key) != moved.end()) continue;
        moved.push_back(key);
        to.push_back(vk_image_barrier(im, l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
        back.push_back(vk_image_barrier(im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
    }
    vk_barrier(cb, mb, to);
    bool zeroed = false;
    for (auto& cp : j.in) {
        if (!cp.padded || cp.direct) continue;
        vkCmdFillBuffer(cb, c->vinput.buf, cp.offset, VkDeviceSize(cp.pitch) * cp.rows, 0);
        zeroed = true;
    }
    if (zeroed) {
        VkMemoryBarrier2 zb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        zb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT, zb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        zb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, zb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        vk_barrier(cb, zb, {});
    }
    bool any_copy = false;
    for (int i = 0; i < G_COUNT; ++i) {
        const Copy& cp = j.in[i];
        if (!cp.present || cp.direct) continue;
        any_copy = true;
        auto& im = *static_cast<const OnrRrVkImage*>(tex[i]->resource);
        const VkImage img = reinterpret_cast<VkImage>(im.image);
        const VkSubresKey key = vk_subres_of(im);
        const bool here = std::find(moved.begin(), moved.end(), key) == moved.end();
        VkBufferImageCopy r{};
        r.bufferOffset = cp.offset;
        r.bufferRowLength = cp.pitch / tf_bytes(cp.tf);
        r.imageSubresource = {vk_depth(VkFormat(im.format)) ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
                              im.mip, im.layer, 1};
        r.imageExtent = {im.width, im.height, 1};
        // Only copy the part the kernels read (render size from the guide's origin, tlmv_extent for layer MVs).
        // Past the image the zeros above stay.
        const I2 tl_ext = i == G_TLMV ? tlmv_extent(c, j) : I2{int32_t(j.f.render_width), int32_t(j.f.render_height)};
        const uint32_t nw = std::min(uint32_t(tl_ext.x), im.width - cp.x), nh = std::min(uint32_t(tl_ext.y), im.height - cp.y);
        if (!nw || !nh) continue;
        const UINT64 at = cp.offset + UINT64(cp.y) * cp.pitch + UINT64(cp.x) * tf_bytes(cp.tf);
        if (at % 4 == 0) {
            r.bufferOffset = at;
            r.imageOffset = {int32_t(cp.x), int32_t(cp.y), 0};
            r.imageExtent = {nw, nh, 1};
        }
        vkCmdCopyImageToBuffer(cb, img, here ? vk_layout(c, i, tex[i]->state) : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c->vinput.buf, 1, &r);
    }
    if (any_copy || !back.empty()) {
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        vk_barrier(cb, mb, back);
    }
}

// voutput's rows into the output image (to TRANSFER_DST and back, or where it is when GENERAL)
void vk_copy_output(Ctx* c, const Job& j, VkCommandBuffer cb) {
    auto& im = *static_cast<const OnrRrVkImage*>(j.f.output.resource);
    const VkImageLayout l = vk_layout(c, G_COUNT, j.f.output.state);
    const bool here = l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    std::vector<VkImageMemoryBarrier2> ib;
    if (here) {
        // the game's own reads and writes of the image before ours
        mb.srcStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask |= VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    } else {
        ib.push_back(vk_image_barrier(im, l, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    }
    vk_barrier(cb, mb, ib);
    VkBufferImageCopy r{};
    r.bufferRowLength = j.out_pitch / tf_bytes(j.out_tf);
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, im.mip, im.layer, 1};
    r.imageOffset = {int32_t(j.f.output.x), int32_t(j.f.output.y), 0};
    r.imageExtent = {uint32_t(c->out_size.x), uint32_t(c->out_size.y), 1};
    vkCmdCopyBufferToImage(cb, c->voutput.buf, reinterpret_cast<VkImage>(im.image), here ? l : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    for (auto& b : ib) {
        std::swap(b.oldLayout, b.newLayout);
        b.srcStageMask = mb.srcStageMask, b.srcAccessMask = mb.srcAccessMask, b.dstStageMask = mb.dstStageMask, b.dstAccessMask = mb.dstAccessMask;
    }
    vk_barrier(cb, mb, ib);
}

// after the output was written in place: our stores before the game's next use of it
void vk_output_written(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    vk_barrier(cb, mb, {});
}

// vkd3d-proton hop: the denoised image's buffer, a D3D12 one of vkd3d-proton's (the host reads it) at its Vulkan address
void vkd3d_image(Ctx* c, UINT64 n) {
    Vkd3d& x = *c->vkd3d;
    if (x.image && x.image_bytes >= n) return;
    // once for the largest render (rgba32f), so the render scale does not make another one
    n = std::max<UINT64>(n, UINT64((uint32_t(c->max_render.x) * 16 + 255) & ~255u) * uint32_t(c->max_render.y));
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource* r = nullptr;
    check_hr(c->d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)),
             "vkd3d-proton: the denoised image's buffer");
    UINT64 handle = 0, off = 0;
    if (FAILED(x.vi->GetVulkanResourceInfo1(r, &handle, &off, nullptr)) || !handle) {
        r->Release();
        throw std::runtime_error("vkd3d-proton gave no Vulkan buffer for the denoised image");
    }
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = reinterpret_cast<VkBuffer>(handle);
    x.image_addr = vkGetBufferDeviceAddress(c->dev.vk(), &da) + off;
    if (x.image) x.old.push_back(x.image);
    x.image = r, x.image_bytes = n;
}

int32_t RecordVk(void* ctx, const OnrRrFrame* f, void* cmd) {
    if (!ctx || !cmd) return fail(ONR_RR_INVALID_ARGUMENT, "RecordVk: missing arguments");
    return record_vk(static_cast<Ctx*>(ctx), f, static_cast<VkCommandBuffer>(cmd), ONR_RR_EDIT_OFF, nullptr, nullptr, nullptr);
}

// a free host recording slot (its query pool made), UINT32_MAX when all are in flight
uint32_t vk_slot(Ctx* c, const char* who) {
    const uint32_t hint = uint32_t(c->hrecords++ % Ctx::kHostSlots);
    for (uint32_t i = 0; i < Ctx::kHostSlots; ++i) {
        const uint32_t cand = (hint + i) % Ctx::kHostSlots;
        if (!c->hqp[cand] || c->dev.pool_retired(c->hqp[cand])) {
            if (!c->hqp[cand]) {
                VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qi.queryCount = kMaxQueries;
                if (vkCreateQueryPool(c->dev.vk(), &qi, nullptr, &c->hqp[cand]) != VK_SUCCESS) throw std::runtime_error("vkCreateQueryPool");
            }
            return cand;
        }
    }
    static std::atomic<bool> said_vk_full{false};
    if (!said_vk_full.exchange(true, std::memory_order_relaxed))
        g_log("%s: all 64 Vulkan host recording slots are in flight; skipping this frame (output not written)", who);
    return UINT32_MAX;
}

// the end of a slot's recording: the sequence the harvest reads back
void vk_slot_seq(Ctx* c, VkCommandBuffer cb, uint32_t slot, uint64_t seq) {
    if (!c->vhq_seq.buf) return;
    vkCmdUpdateBuffer(cb, c->vhq_seq.buf, VkDeviceSize(slot) * sizeof(uint64_t), sizeof(uint64_t), &seq);
    VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = c->vhq_seq.buf;
    bb.offset = VkDeviceSize(slot) * sizeof(uint64_t);
    bb.size = sizeof(uint64_t);
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.bufferMemoryBarrierCount = 1;
    di.pBufferMemoryBarriers = &bb;
    vkCmdPipelineBarrier2(cb, &di);
}

int32_t record_vk(Ctx* c, const OnrRrFrame* f, VkCommandBuffer cb, uint32_t edit, OnrRrDenoisedImage* image, void** job,
                  std::unique_ptr<OnrRrVkImage[]>* vk) {
    if (!f || f->size < ONR_RR_FRAME_SIZE_V1 || !f->color.resource || !f->output.resource)
        return fail(ONR_RR_INVALID_ARGUMENT, "RecordVk: missing arguments");
    if (job) *job = nullptr;
    if (c->vk_host) sweep_retired();
    std::lock_guard l(c->m);
    if (c->state == ONR_RR_STATE_FAILED) return fail(ONR_RR_FAILED, c->message);
    if (!c->vk_host) return fail(ONR_RR_UNSUPPORTED, "RecordVk: the runtime was not created on a Vulkan device");
    Device& d = c->dev;
    try {
        std::unique_ptr<Job> j;
        UINT64 in_bytes = 0, out_bytes = 0;
        if (int32_t rc = plan_job(c, f, j, nullptr, in_bytes, out_bytes)) return rc;
        I2 render{int32_t(j->f.render_width), int32_t(j->f.render_height)};
        // as on D3D12: no hop on the frame that finds the network ready
        const bool was_ready = c->state == ONR_RR_STATE_READY;
        // buffers replaced here outlive the recordings that use them (the device's grave), so nothing waits
        const bool network = prepare_network(c, d, render, j->colour_only, [] {});
        // vinput and voutput are allocated on demand below only when a texture is not read/written directly.
        (void)in_bytes;
        const bool hop = c->vkd3d && vk && network && was_ready && image && (edit == ONR_RR_EDIT_LOOP || edit == ONR_RR_EDIT_DISPLAY);
        if (hop) {
            j->edit = edit;
            j->image_half = image->format == DXGI_FORMAT_R16G16B16A16_FLOAT;
            j->image_pitch = (j->f.render_width * (j->image_half ? 8 : 16) + 255) & ~255u;
            vkd3d_image(c, UINT64(j->image_pitch) * j->f.render_height);
        }
        if (c->vkd3d && network) {
            if (c->engine.display_history() && !(hop && edit == ONR_RR_EDIT_DISPLAY)) c->engine.drop_display_history();
            if ((hop ? edit : uint32_t(ONR_RR_EDIT_OFF)) != c->logged_edit) {
                c->logged_edit = hop ? edit : uint32_t(ONR_RR_EDIT_OFF);
                g_log("denoised image hop: %s", c->logged_edit == ONR_RR_EDIT_LOOP ? "loop" : c->logged_edit == ONR_RR_EDIT_DISPLAY ? "display" : "off");
            }
        }
        vk_harvest(c);
        const uint32_t slot = vk_slot(c, "RecordVk");
        if (slot == UINT32_MAX) {
            lose_reset(c, *j);
            return ONR_RR_BUSY;
        }
        const uint64_t seq = ++c->hq_seq_gen;
        if (slot < Ctx::kHostSlots) c->hq_expect[slot] = seq;
        bool bound = false;
        try {
            d.bind(cb, c->hqp[slot]);
            bound = true;
            if (c->vk_direct_in_ok || c->vk_direct_out_ok) d.use_views(slot);
            Rec r{d, c->kern, c->vinput.addr, c->voutput.addr, hop ? c->vkd3d->image_addr : 0, c->hqnet[slot]};
            d.stamp();
            std::string fb_in, fb_out;
            if (c->vkd3d) vkd3d_views(c, *j);
            const uint32_t direct_in_mask = vk_plan_direct(c, *j, c->vk_direct_in_ok, fb_in);
            if (direct_in_mask != 0) r.ingest = "d3d_ingest";
            const bool direct_out = !hop && vk_direct_output(c, *j, r, c->vk_direct_out_ok, fb_out);
            if (direct_out) r.pack = "d3d_pack";
            c->last_direct_in_mask = direct_in_mask;
            c->last_fallback_in = fb_in;
            c->last_fallback_out = fb_out;
            vk_copy_inputs(c, *j, cb);
            r.input = c->vinput.addr;
            if (!direct_out && !hop) {
                vk_ensure(c, c->voutput, out_bytes);
                r.output = c->voutput.addr;
            }
            record_frame(c, r, *j, network, hop);
            if (network && !hop) {
                // how the game's textures are read and written, once per change
                char head[64];
                snprintf(head, sizeof head, "guides %s (mask 0x%x", c->last_direct_in ? "direct" : "through the ingest", direct_in_mask);
                std::string path = head + (c->last_fallback_in.empty() ? ")" : "; " + c->last_fallback_in + ")");
                path += direct_out ? ", output direct" : ", output copied (" + c->last_fallback_out + ")";
                if (path != c->logged_direct) g_log("frame %llu: %s", (unsigned long long)c->frames, (c->logged_direct = path).c_str());
            }
            if (direct_out) vk_output_written(cb);
            else if (!hop) vk_copy_output(c, *j, cb);
            d.stamp();
            vk_slot_seq(c, cb, slot, seq);
        } catch (...) {
            if (slot < Ctx::kHostSlots) {
                c->hq[slot] = 0;
                c->hq_expect[slot] = 0;
            }
            if (bound) d.unbind();
            throw;
        }
        if (slot < Ctx::kHostSlots) c->hq[slot] = d.queries(), c->hqhop[slot] = hop;
        d.unbind();
        if (network) log_frame(c, render);
        if (!hop) return ONR_RR_OK;
        j->vk = std::move(*vk);
        j->d3d = true;
        j->post_pending = true;
        image->buffer = c->vkd3d->image;
        image->format = j->image_half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
        image->width = j->f.render_width, image->height = j->f.render_height;
        image->row_pitch = j->image_pitch;
        *job = keep_job(c, std::move(j));
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        if (c->state != ONR_RR_STATE_FAILED) {
            c->state = ONR_RR_STATE_FAILED;
            c->set_message(std::string("frame failed: ") + e.what());
        }
        return fail(ONR_RR_FAILED, e.what());
    }
}

// vkd3d-proton: the rest of a hop (the edit back in, the post, the output) into the second list, as record_vkd3d
int32_t record_post_vkd3d(Ctx* c, Job& j, void* list, Tf tf) {
    Vkd3d& x = *c->vkd3d;
    Device& d = c->dev;
    vk_harvest(c);
    const uint32_t slot = vk_slot(c, "RecordPost");
    if (slot == UINT32_MAX) return ONR_RR_BUSY;
    auto* cl = onr::unwrap_d3d12_command_list(static_cast<ID3D12GraphicsCommandList*>(list));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (FAILED(x.vi->BeginVkCommandBufferInterop(cl, &cb)) || !cb) {
        cl->Release();
        return fail(ONR_RR_FAILED, "RecordPost: vkd3d-proton BeginVkCommandBufferInterop failed");
    }
    // the host's edit (and everything before in the list) done and seen, and ours before what comes after
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    auto full = [&] { vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); };
    full();
    const uint64_t seq = ++c->hq_seq_gen;
    c->hq_expect[slot] = seq;
    bool bound = false;
    try {
        d.bind(cb, c->hqp[slot]);
        bound = true;
        if (c->vk_direct_in_ok || c->vk_direct_out_ok) d.use_views(slot);
        Rec r{d, c->kern, c->vinput.addr, c->voutput.addr, x.image_addr, c->hqnet[slot]};
        d.stamp();
        vkd3d_views(c, j);
        std::string fb_out;
        const bool direct_out = vk_direct_output(c, j, r, c->vk_direct_out_ok, fb_out);
        if (direct_out) r.pack = "d3d_pack";
        else {
            vk_ensure(c, c->voutput, j.out_bytes);
            r.output = c->voutput.addr;
        }
        record_post(c, r, j, tf);
        if (direct_out) vk_output_written(cb);
        else vk_copy_output(c, j, cb);
        d.stamp();
        vk_slot_seq(c, cb, slot, seq);
    } catch (...) {
        c->hq[slot] = 0;
        c->hq_expect[slot] = 0;
        if (bound) d.unbind();
        full();
        x.vi->EndVkCommandBufferInterop(cl);
        cl->Release();
        throw;
    }
    c->hq[slot] = d.queries();
    d.unbind();
    full();
    x.vi->EndVkCommandBufferInterop(cl);
    cl->Release();
    return ONR_RR_OK;
}

int32_t PrepareVkDevice(void* phys, const void* info, void* out, void** setup) {
    if (!phys || !info || !out || !setup) return fail(ONR_RR_INVALID_ARGUMENT, "PrepareVkDevice: missing arguments");
    *setup = nullptr;
    try {
        std::string why;
        if (onr_host::prepare(static_cast<VkPhysicalDevice>(phys), static_cast<const VkDeviceCreateInfo*>(info), static_cast<VkDeviceCreateInfo*>(out), setup,
                              why)) {
            std::lock_guard l(g_vk_setup_m);
            g_vk_setup = "not offered: " + why;
            return fail(ONR_RR_UNSUPPORTED, why);
        }
        return ONR_RR_OK;
    } catch (const std::exception& e) {
        *static_cast<VkDeviceCreateInfo*>(out) = *static_cast<const VkDeviceCreateInfo*>(info);
        return fail(ONR_RR_FAILED, e.what());
    }
}

int32_t FinishVkDevice(void* setup, void* device, uint32_t* family, uint32_t* index) {
    if (!setup) return fail(ONR_RR_INVALID_ARGUMENT, "FinishVkDevice: no setup");
    std::string added;
    uint32_t f = 0, i = 0;
    const int r = onr_host::finish(setup, static_cast<VkDevice>(device), &f, &i, &added);
    if (family) *family = f;
    if (index) *index = i;
    std::lock_guard l(g_vk_setup_m);
    g_vk_setup = r ? std::string("the device was not created with it") :
                     "added " + (added.empty() ? std::string("nothing (the game had it all)") : added) + "; the runtime's queue: family " + std::to_string(f) +
                         ", index " + std::to_string(i);
    return r ? fail(ONR_RR_FAILED, "the device was not created") : ONR_RR_OK;
}

int32_t Cancel(void* ctx, void* job) {
    if (!ctx || !job) return ONR_RR_OK;
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    if (auto it = c->jobs.find(static_cast<Job*>(job)); it != c->jobs.end()) {
        lose_reset(c, *it->second);
        c->jobs.erase(it);
    }
    return ONR_RR_OK;
}

int32_t GetInfo(void* ctx, OnrRrInfo* info) {
    if (!ctx || !info || info->size < ONR_RR_INFO_SIZE_V1) return fail(ONR_RR_INVALID_ARGUMENT, "GetInfo: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    info->state = c->state;
    info->mode = ONR_RR_MODE_FAST;
    info->frames = uint32_t(c->frames);
    info->gpu_ms_last = c->gpu_last;
    float avg = 0;
    for (float x : c->gpu_hist) avg += x;
    info->gpu_ms_average = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    info->render_width = uint32_t(c->engine.render().x), info->render_height = uint32_t(c->engine.render().y);
    info->output_width = uint32_t(c->out_size.x), info->output_height = uint32_t(c->out_size.y);
    copy_str(info->weights_source, sizeof info->weights_source,
             c->weights_ok ? c->weights_source + " (" + c->w.version + ")" : c->weights_source);
    std::string msg = c->message;
    if (c->state == ONR_RR_STATE_BUILDING) msg = c->building ? "building the network (frames show the colour until it is ready)" : msg;
    copy_str(info->message, sizeof info->message, msg);
    if (info->size >= sizeof(OnrRrInfo)) {
        const bool aco = c->aco || radv_aco_set(c);
        info->compiler = aco ? (c->legacy_llpc ? 2 : 1) : 0;
        copy_str(info->compiler_message, sizeof info->compiler_message, aco ? std::string() : c->compiler_why);
    }
    if (info->size >= ONR_RR_INFO_SIZE_V2) {
        info->backend = c->vkd3d ? ONR_RR_BACKEND_D3D12 : c->vk_host ? ONR_RR_BACKEND_VULKAN_HOST : c->use_d3d ? ONR_RR_BACKEND_D3D12 : ONR_RR_BACKEND_VULKAN;
        copy_str(info->backend_message, sizeof info->backend_message, c->use_d3d ? std::string() : c->d3d_message);
    }
    return ONR_RR_OK;
}

int32_t GetHopTiming(void* ctx, uint64_t hop, OnrRrHopTiming* t) {
    if (!ctx || !t || t->size < sizeof(OnrRrHopTiming)) return fail(ONR_RR_INVALID_ARGUMENT, "GetHopTiming: missing arguments");
    auto* c = static_cast<Ctx*>(ctx);
    std::lock_guard l(c->m);
    const OnrRrHopTiming& h = c->hop_ring[hop % 16];
    if (!hop || h.hop != hop) return fail(ONR_RR_FAILED, "GetHopTiming: not known");
    *t = h;
    return ONR_RR_OK;
}

int32_t GetLastErrorText(char* buf, uint32_t n) {
    if (buf && n) copy_str(buf, n, t_error);
    return ONR_RR_OK;
}

}  // namespace

#ifdef ONR_RR_STATIC
int32_t openrr::pe::record_d3d12(void* context, const OnrRrFrame* frame, ID3D12GraphicsCommandList* list,
                                bool& host_bound, bool trace) {
    void* job = nullptr;
    return record_d3d12_frame(context, frame, list, ONR_RR_EDIT_OFF, nullptr, &job, host_bound, trace);
}
#endif

// the user's "Fast mode" (docs/FASE24-FASTMODE.md), outside the ABI as OnrRrSetDeltaRate: a DLL without it has no such mode.
// Safe every frame; the first frame asked starts the kernels' build, and the next recorded frame after it uses them.
extern "C" int32_t OnrRrSetFastMode(void* context, int32_t on) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    const bool lite = on != 0;
    const bool lx = on == 2;
    c->lite_want = lite;
    c->lx_want = lx;   // 2: the experimental level on top of the mode
    if (lx && c->lx_failed) {
        std::lock_guard l(c->m);
        if (c->lx_want && c->lx_failed) {
            c->engine.set_lite(nullptr);
            c->engine.set_lite_on(false);
            c->engine.set_deep_on(false);
            if (c->aco_strict && !try_safer(c, c->lx_error.c_str()) && c->state != ONR_RR_STATE_FAILED) {
                c->state = ONR_RR_STATE_FAILED;
                c->set_message(c->lx_error);
            }
        }
    }
    return ONR_RR_OK;
}

// 0 off, 1 on, 2 asked and its kernels still building, 3 asked and not available, 4 on at the experimental level
extern "C" int32_t OnrRrGetFastMode(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    if (!c->lite_want) return 0;
    if (c->lite_failed) return 3;
    if (c->lx_want && c->lx_failed) return 3;
    if (!c->lite_built) return 2;
    if (c->lx_want) return c->lx_built ? 4 : 2;
    return 1;
}

extern "C" int32_t OnrRrSetFp8(void* context, int32_t on) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    static_cast<Ctx*>(context)->f8_host_req = on != 0;
    return ONR_RR_OK;
}

// 0 off, 1 on (RDNA4 Fast/New uses 16-stage ACO FP8 _lt/_lx), 2 building, 3 asked and not available, 4 Legacy does not use it
extern "C" int32_t OnrRrGetFp8(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    if (!c->aco_set) {   // the default set, as 0.1.7
        if (!c->f8_host_req) return 0;
        if (c->f8_failed || c->lite_failed) return 3;
        if (!c->lite_want) return 4;
        return c->f8_built ? 1 : 2;
    }
    if (!c->lite_has_fp8) return c->f8_host_req ? 3 : 0;
    if (!c->lite_want) return c->f8_host_req ? 4 : 0;
    if (c->lite_failed || (c->lx_want && c->lx_failed)) return 3;
    if (!c->lite_built || (c->lx_want && !c->lx_built)) return 2;
    return 1;
}

extern "C" int32_t OnrRrGetGpuTiming(void* context, float* raw_last, float* raw_p50, float* raw_p95, float* clean_last, float* clean_avg) {
    if (!context) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    float p50 = 0, p95 = 0;
    gpu_raw_percentiles(c->gpu_raw_hist, p50, p95);
    if (raw_last) *raw_last = c->gpu_raw_last;
    if (raw_p50) *raw_p50 = p50;
    if (raw_p95) *raw_p95 = p95;
    if (clean_last) *clean_last = c->gpu_last;
    if (clean_avg) {
        float avg = 0;
        for (float x : c->gpu_hist) avg += x;
        *clean_avg = c->gpu_hist.empty() ? 0 : avg / float(c->gpu_hist.size());
    }
    return ONR_RR_OK;
}

extern "C" int32_t OnrRrGetDirectStatus(void* context, OnrRrDirectStatus* out) {
    if (!context || !out || out->size < ONR_RR_DIRECT_STATUS_SIZE_V1) return ONR_RR_INVALID_ARGUMENT;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    const uint32_t sz = out->size;
    const uint32_t clear_sz = sz < sizeof(OnrRrDirectStatus) ? sz : uint32_t(sizeof(OnrRrDirectStatus));
    std::memset(out, 0, clear_sz);
    out->size = sz;
    out->direct_ok = c->direct_ok ? 1u : 0u;
    out->direct_in_active = c->last_direct_in ? 1u : 0u;
    out->direct_out_active = c->last_direct_out ? 1u : 0u;
    out->direct_in_views_mask = c->last_direct_in_mask;
    out->direct_out_downsample = c->last_direct_out_downsample ? 1u : 0u;
    if (c->use_d3d && c->dx) {
        out->self_vram_bytes = c->dx->bytes();
        out->peak_self_vram_bytes = c->dx->peak_bytes();
        out->vinput_bytes = c->dinput.addr ? c->dinput.size : 0;
        out->voutput_bytes = c->doutput.addr ? c->doutput.size : 0;
    } else {
        out->self_vram_bytes = c->dev.bytes();
        out->peak_self_vram_bytes = c->dev.peak_bytes();
        out->vinput_bytes = c->vinput.addr ? c->vinput.size : 0;
        out->voutput_bytes = c->voutput.addr ? c->voutput.size : 0;
    }
    uint64_t gb = 0;
    for (const auto& b : c->guides)
        if (b.addr) gb += b.size;
    out->guides_bytes = gb;
    out->out16_bytes = c->out16.addr ? c->out16.size : 0;
    copy_str(out->fallback_in, sizeof(out->fallback_in), c->last_fallback_in);
    copy_str(out->fallback_out, sizeof(out->fallback_out), c->last_fallback_out);
    if (sz >= sizeof(OnrRrDirectStatus)) {
        bool sampler_ok = c->sampler_ok;
        std::string sampler_reason = c->last_fallback_sampler;
        if (sampler_ok && c->engine_ready && c->engine.history_sized() && !c->engine.history_sampler_active()) {
            sampler_ok = false;
            if (getenv("ONR_RR_NO_SAMPLER")) {
                sampler_reason = "turned off (ONR_RR_NO_SAMPLER)";
            } else {
                const I2 hi = c->engine.internal();
                char buf[128];
                snprintf(buf, sizeof buf, "history image alias unavailable for %dx%d", hi.x, hi.y);
                sampler_reason = buf;
            }
        }
        out->sampler_ok = sampler_ok ? 1u : 0u;
        copy_str(out->fallback_sampler, sizeof(out->fallback_sampler), sampler_reason);
    }
    return ONR_RR_OK;
}

extern "C" void OnrRrNotifyD3d12ListReset(void* list, void* allocator) {
    onr::d3d12_note_list_reset(static_cast<ID3D12GraphicsCommandList*>(list), static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyD3d12ListReleased(void* list) {
    onr::d3d12_note_list_released(static_cast<ID3D12GraphicsCommandList*>(list));
}

extern "C" void OnrRrNotifyD3d12AllocatorReset(void* allocator) {
    onr::d3d12_note_allocator_reset(static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyD3d12AllocatorReleased(void* allocator) {
    onr::d3d12_note_allocator_released(static_cast<ID3D12CommandAllocator*>(allocator));
}

extern "C" void OnrRrNotifyVkCommandBuffersAllocated(void* device, void* pool, uint32_t count, void* const* cmds) {
    onr::vk_note_command_buffers_allocated(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool), count,
                                           reinterpret_cast<const VkCommandBuffer*>(cmds));
}

extern "C" void OnrRrNotifyVkCommandBufferReset(void* cmd) {
    onr::vk_note_command_buffer_reset(static_cast<VkCommandBuffer>(cmd));
}

extern "C" void OnrRrNotifyVkCommandBuffersFreed(void* device, void* pool, uint32_t count, void* const* cmds) {
    onr::vk_note_command_buffers_freed(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool), count,
                                       reinterpret_cast<const VkCommandBuffer*>(cmds));
}

extern "C" void OnrRrNotifyVkCommandPoolReset(void* device, void* pool) {
    onr::vk_note_command_pool_reset(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool));
}

extern "C" void OnrRrNotifyVkCommandPoolDestroyed(void* device, void* pool) {
    onr::vk_note_command_pool_destroyed(static_cast<VkDevice>(device), reinterpret_cast<VkCommandPool>(pool));
}

extern "C" void OnrRrNotifyVkDeviceDestroyed(void* device) {
    sweep_retired(static_cast<VkDevice>(device));
}

// Optional benchmark-only export. The caller must wait for the host list's fence
// before consuming readbacks or changing the diagnostic phase.
extern "C" int32_t OnrRrDiagnostic(void* context, uint32_t action, uint64_t* phase) {
    if(!context)return ONR_RR_INVALID_ARGUMENT;
    auto* c=static_cast<Ctx*>(context);std::lock_guard l(c->m);
    try {
        if(action==1)c->trace.finish();
        else if(action==2)EngineRuntimeTraceAccess::align_phase(c->engine);
        else if(action!=0)return ONR_RR_INVALID_ARGUMENT;
        if(phase)*phase=EngineRuntimeTraceAccess::phase(c->engine);
        return ONR_RR_OK;
    } catch(const std::exception& e){return fail(ONR_RR_FAILED,e.what());}
}

extern "C" int32_t OnrRrSetDeltaRate(void* context, float rate) {
    if (!context || !(rate > 0.0f)) return ONR_RR_INVALID_ARGUMENT;
    static_cast<Ctx*>(context)->engine.set_delta_alpha(std::min(rate, 1.0f));
    return ONR_RR_OK;
}

#ifdef OPENRR_TEST_HOOKS
extern "C" size_t onr_test_gpu_sample_count(void* context) {
    if (!context) return 0;
    auto* c = static_cast<Ctx*>(context);
    std::lock_guard l(c->m);
    return c->gpu_raw_hist.size();
}
#endif

extern "C" int32_t OnrRrGetApi(uint32_t abi, OnrRrApi* api) {
    if (abi < ONR_RR_ABI_VERSION || abi > ONR_RR_ABI_VERSION_5 || !api) return ONR_RR_INVALID_ARGUMENT;
#ifdef ONR_RR_STATIC
    rr_vk_load();
#endif
    if (abi >= ONR_RR_ABI_VERSION_5) {
        auto* a5 = reinterpret_cast<OnrRrApi5*>(api);
        a5->PrepareVkDevice = PrepareVkDevice;
        a5->FinishVkDevice = FinishVkDevice;
        a5->RecordVk = RecordVk;
    }
    if (abi >= ONR_RR_ABI_VERSION_4) {
        auto* a4 = reinterpret_cast<OnrRrApi4*>(api);
        a4->GetBackend = GetBackend;
        a4->Record = Record;
        a4->RecordPost = RecordPost;
    }
    if (abi >= ONR_RR_ABI_VERSION_3) reinterpret_cast<OnrRrApi3*>(api)->GetHopTiming = GetHopTiming;
    if (abi >= ONR_RR_ABI_VERSION_2) {
        auto* a2 = reinterpret_cast<OnrRrApi2*>(api);
        a2->PrepareDenoised = PrepareDenoised;
        a2->EnqueueNetwork = EnqueueNetwork;
        a2->EnqueuePost = EnqueuePost;
    }
    api->abi_version = abi;
    api->Check = Check;
    api->Create = Create;
    api->Destroy = Destroy;
    api->SetMode = SetMode;
    api->RecordInputs = RecordInputs;
    api->Enqueue = Enqueue;
    api->RecordOutput = RecordOutput;
    api->Cancel = Cancel;
    api->GetInfo = GetInfo;
    api->GetLastError = GetLastErrorText;
    return ONR_RR_OK;
}
