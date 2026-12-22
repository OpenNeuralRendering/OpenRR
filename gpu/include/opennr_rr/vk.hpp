// SPDX-License-Identifier: GPL-3.0-or-later
// Minimal Vulkan 1.3 compute context: one queue, device-address buffers, push-constant-only kernels.
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "opennr_rr/gpu_arch.hpp"

namespace onr {

class PipelineBinaryLoader;

std::filesystem::path u8_to_path(const std::string& s);
std::string path_to_u8(const std::filesystem::path& p);

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress addr = 0;   // device address (Vulkan) or GPU virtual address (D3D12)
    void* res = nullptr;        // ID3D12Resource* on the D3D12 device
};

// Sampled image (only for probes and, later, game inputs). Shaders see binding 0 of set 0 as
// `sampler2D tex[kTexSlots]`.
struct Image {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
};
constexpr uint32_t kTexSlots = 8;
constexpr uint32_t kMaxQueries = 256;   // timestamps per recording

struct Kernel {
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::string name;
    void* pso = nullptr;   // ID3D12PipelineState* on the D3D12 device
    bool views = false;    // D3D12: set 0 is the recording's views (d3d_ kernels), not the sampled-image table
    bool aco = false;      // D3D12: linear push ABI (entry 4), from a validated ACO record
    bool no_ds2 = false;   // enc0_attr variant compiled with LT_ATTR_NODS2 (does not read pc.ds2)
    uint32_t local_size_x = 0;   // SPIR-V OpExecutionMode LocalSize.x (0 = unknown)
};

struct DeviceInfo {
    std::string name;
    uint32_t vendor = 0;
    uint32_t device = 0;
    uint32_t driver_version = 0;
    std::string driver_info;
    bool fp8_coopmat = false;
    bool coopmat = false;
    bool fp64 = false;
    bool int64_atomics = false;
    onr::arch::GpuArch arch = onr::arch::GpuArch::Unknown;
    uint32_t elf_mach = 0;
    uint32_t driver_id = 0;
    bool is_radv = false;
    bool luid_fallback = false;
};

// luid: pick the adapter with this LUID (8 bytes) instead of the first discrete AMD GPU. interop: also enable the
// Win32 external memory / semaphore extensions (D3D12 shared buffers and fences).
struct DeviceOptions {
    const uint8_t* luid = nullptr;
    bool interop = false;
    bool descriptors = false;   // VK_EXT_descriptor_buffer: combined_descriptor() (the D3D12 path's history sampler)
};

// A device someone else made (a Vulkan game's, FASE23): adopted, never destroyed or waited on here. queue_family /
// queue_index: a queue of it left to us for the one-shot work (uploads, fills); the buffers are shared by every
// queue family. Objects destroyed while it is bound go some recordings later (the game may still run them).
struct HostDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0, queue_index = 0;
    VkQueue queue = VK_NULL_HANDLE;   // that queue when the host gives the handle itself (vkd3d-proton's), else by index
    std::function<void()> queue_lock;
    std::function<void()> queue_unlock;
};

// What the engine and the kernels record through: the Vulkan device below, or the D3D12 one (d3d12.hpp) that records
// into a game's command list. Buffers are reached by address in both.
class Gpu {
public:
    virtual ~Gpu() = default;
    virtual Buffer create(VkDeviceSize size) = 0;
    virtual Buffer create_unzeroed(VkDeviceSize size) { return create(size); }
    virtual void destroy(Buffer& b) = 0;
    virtual Buffer create_readback(VkDeviceSize size, void** map) = 0;
    virtual void destroy_readback(Buffer& b) = 0;
    virtual void upload(const Buffer& b, const void* src, VkDeviceSize size, VkDeviceSize off = 0) = 0;
    virtual void download(const Buffer& b, void* dst, VkDeviceSize size, VkDeviceSize off = 0) = 0;
    virtual void fill(const Buffer& b, uint32_t value) = 0;
    virtual void begin_batch() {}
    virtual void end_batch() {}
    virtual Kernel load(const std::string& spv_path, uint32_t subgroup = 0) = 0;
    virtual void destroy(Kernel& k) = 0;
    // recorded
    virtual void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) = 0;
    virtual void dispatch_indirect(const Kernel& k, const void* push, uint32_t push_size, const Buffer& args, VkDeviceSize off = 0) = 0;
    virtual void fill(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) = 0;
    virtual void update(const Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) = 0;
    virtual void copy_recorded(const Buffer& src, VkDeviceSize src_off, const Buffer& dst, VkDeviceSize dst_off, VkDeviceSize size) = 0;
    virtual void flush_readback_host() {}
    virtual uint64_t recording_serial() const { return 0; }
    virtual bool recording_tracked(uint64_t /*serial*/) { return false; }
    virtual bool recording_retired(uint64_t /*serial*/) { return true; }
    virtual bool device_lost() const { return false; }
    virtual void barrier() = 0;
    virtual void barrier_wide() = 0;
    virtual void stamp() = 0;
    virtual uint32_t queries() const = 0;
    // sampled images over buffers (the fast post's history taps); a device without them returns an empty image
    virtual Image alias_image(const Buffer& b, uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp) = 0;
    virtual void destroy(Image& i) = 0;
    virtual VkSampler sampler(bool linear, bool unnormalized) = 0;
    virtual void destroy(VkSampler s) = 0;
    virtual void set_texture(uint32_t slot, const Image& i, VkSampler s) = 0;
    // while on, load() compiles through the driver (LLPC) also on a device set to ACO: Legacy keeps the default set
    void set_llpc_loads(bool on) { llpc_loads_ = on; }

protected:
    bool llpc_loads_ = false;
};

class Device : public Gpu {
public:
    Device();
    ~Device() override;
    bool init(std::string& err, const DeviceOptions& opt = {});
    bool adopt(const HostDevice& h, std::string& err);
    bool hosted() const { return hosted_; }
    VkInstance instance() const { return inst_; }
    VkPhysicalDevice physical() const { return phys_; }
    VkDevice vk() const { return dev_; }
    VkQueue queue() const { return queue_; }
    VkCommandBuffer active_cmd() const { return cmd_; }
    uint32_t family() const { return qfam_; }
    double timestamp_period_ns() const { return ts_period_ns_; }
    // a timestamp of this device's queue and the QueryPerformanceCounter at the same moment (VK_EXT_calibrated_timestamps)
    bool calibrate(uint64_t& gpu, uint64_t& qpc) const;
    uint32_t mem_type_index(uint32_t bits, VkMemoryPropertyFlags want) { return mem_type(bits, want); }
    // dispatches, fills and barriers go to c (owned by the caller) until unbind(); timestamps to q (reset here)
    void bind(VkCommandBuffer c, VkQueryPool q);
    void unbind();
    uint32_t queries() const override { return nquery_; }
    // per_dispatch false: dispatches write no timestamps, only stamp() does (the runtime's boundaries)
    void set_stamps(bool per_dispatch) { per_dispatch_ = per_dispatch; }
    void stamp() override;
    void update(const Buffer& b, VkDeviceSize off, VkDeviceSize size, const void* data) override;   // recorded
    const DeviceInfo& info() const { return info_; }
    // bytes in this device's live buffers (requested sizes)
    uint64_t bytes() const { return bytes_; }
    uint64_t peak_bytes() const { return peak_bytes_; }
    // device-local heaps: what the process uses and its budget (VK_EXT_memory_budget); false without the extension
    bool vram(uint64_t& used, uint64_t& budget) const;

    Buffer create(VkDeviceSize size) override;
    Buffer create_host_coherent(VkDeviceSize size, void** map = nullptr);
    void destroy(Buffer& b) override;
    Buffer create_readback(VkDeviceSize size, void** map) override;
    void destroy_readback(Buffer& b) override;
    void upload(const Buffer& b, const void* src, VkDeviceSize size, VkDeviceSize off = 0) override;
    void download(const Buffer& b, void* dst, VkDeviceSize size, VkDeviceSize off = 0) override;
    void fill(const Buffer& b, uint32_t value) override;
    void begin_batch() override;
    void end_batch() override;

    // w x h image filled from a buffer of tightly packed texels; left in GENERAL layout.
    Image create_image(uint32_t w, uint32_t h, VkFormat fmt, const Buffer& src);
    // linear image over a buffer's memory (rows of w * bpp bytes from offset 0), left in GENERAL; empty if the driver lays it out
    // otherwise. destroy() leaves the buffer's memory alone (mem stays null).
    Image alias_image(const Buffer& b, uint32_t w, uint32_t h, VkFormat fmt, uint32_t bpp) override;
    void destroy(Image& i) override;
    VkSampler sampler(bool linear, bool unnormalized) override;
    void destroy(VkSampler s) override;
    void set_texture(uint32_t slot, const Image& i, VkSampler s) override;   // call outside begin()/submit()
    void reset_textures();
    // hosted: set 0 of the d3d_ kernels (16 sampled images, then 2 storage images) for the bound recording;
    // each recording acquires a provably retired descriptor set (never mutated while bound/executable/pending).
    static constexpr uint32_t kViewSlots = 64;
    void use_views(uint32_t slot = 0);
    void set_view(uint32_t index, VkImageView view, VkImageLayout layout);
    // a view of one mip and layer for the bound recording, destroyed once the recording retires; null when refused
    VkImageView recording_view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect, uint32_t mip, uint32_t layer, VkImageUsageFlags usage);
    bool pool_retired(VkQueryPool q);
    bool all_retired();
    size_t view_pool_count() const { return vpools_.size(); }
    size_t view_inflight_count() const { return vset_inflight_.size(); }

    // Native Vulkan ACO compiler selection (VK_KHR_pipeline_binary)
    void set_compiler(bool aco, bool strict = false, const std::string& cache_dir = {}, const std::string& shader_dir = {});
    // RADV: load() gives every kernel the wave width of its offline ACO record (the ACO set), except under set_llpc_loads
    void set_radv_aco_set(bool on) { radv_aco_set_ = on; }
    void set_compiler_log(std::function<void(const std::string&)> log);
    bool aco() const { return aco_; }
    bool aco_ready() const;
    const std::string& aco_reason() const { return aco_reason_; }
    uint32_t aco_cache_hits() const;
    uint32_t aco_cache_misses() const;
    // Direct test hook access (defined only in unit tests compiled with OPENRR_TEST_HOOKS).
    friend struct VkTestAccess;

    // SPIR-V file -> compute pipeline. All kernels share one layout: 256 bytes of push constants.
    Kernel load(const std::string& spv_path, uint32_t subgroup = 0) override;   // subgroup: required size, 0 = any
    VkPipelineCreateFlags pipeline_flags = 0;   // added to every pipeline load() makes (rr_probe)
    void destroy(Kernel& k) override;
    std::string stats(const Kernel& k);   // compiler statistics (registers, spills), if the driver exposes them
    // the 48 bytes of a combined image sampler descriptor (DeviceOptions::descriptors); false without the extension
    bool has_descriptors() const { return get_descriptor_ != nullptr; }
    bool combined_descriptor(const Image& im, VkSampler s, uint8_t out[48]);
    // the pipeline ELF the driver builds for this SPIR-V (its "ELF" internal representation); empty when not exposed
    std::vector<uint8_t> pipeline_elf(const std::string& spv_path, uint32_t subgroup);

    // Recording: begin(), any number of dispatch()/barrier(), then submit() which waits and returns
    // the GPU time of each timed dispatch in ms (timestamps around each dispatch).
    void begin();
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) override;
    void dispatch_indirect(const Kernel& k, const void* push, uint32_t push_size, const Buffer& args, VkDeviceSize off = 0) override;
    void fill(const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t value) override;   // recorded, no barrier
    void copy_recorded(const Buffer& src, VkDeviceSize src_off, const Buffer& dst, VkDeviceSize dst_off, VkDeviceSize size) override;
    void flush_readback_host() override;
    uint64_t recording_serial() const override { return current_serial_; }
    bool recording_tracked(uint64_t serial) override;
    bool recording_retired(uint64_t serial) override;
    bool device_lost() const override;
    void barrier() override;        // compute -> compute (wide after a fill / update)
    void barrier_wide() override;   // compute and transfer -> compute, transfer and indirect
    std::vector<double> submit();
    double span() const { return span_ms_; }   // first dispatch start to last dispatch end of the last submit, ms
    // whole-buffer copy, submitted and waited for (outside begin()/submit())
    void copy(const Buffer& src, const Buffer& dst, VkDeviceSize size) { one_shot_copy(src.buf, dst.buf, 0, 0, size); }

private:
    void setup_common();
    struct QueryProof {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t query = 0;
        uint64_t serial = 0;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t cmd_epoch = 0;
        VkCommandPool cmd_pool = VK_NULL_HANDLE;
        uint64_t pool_epoch = 0;
        bool has_query = false;
        bool warned = false;
    };
    struct PoolSet {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };
    struct RetiredViewSet {
        uint64_t serial = 0;
        PoolSet ps{};
    };
    // hosted: destroyed only after all in-flight query proofs (and any pending one-shot own fence) complete on the GPU
    struct Grave {
        std::vector<uint64_t> wait_serials;
        bool wait_own_fence = false;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImage img = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkShaderModule module = VK_NULL_HANDLE;
        VkDescriptorPool set_pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkQueryPool qpool = VK_NULL_HANDLE;
    };
    PoolSet alloc_dset();
    PoolSet alloc_vset();
    void bury(const Grave& g);
    void sweep(bool all);
    void poll_own_fence();
    void ensure_own_cmd_idle();
    void submit_own();
    void one_shot_copy(VkBuffer src, VkBuffer dst, VkDeviceSize src_off, VkDeviceSize dst_off, VkDeviceSize size);
    uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want);
    Buffer create_ex(VkDeviceSize size, VkMemoryPropertyFlags props, void** map);

    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfam_ = 0;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    // d3d_ kernels (pipeline_elf only): set 0 = 16 sampled images, then 2 storage images, as a D3D12 descriptor table
    VkPipelineLayout d3d_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout d3d_set_layout_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> dpools_;
    VkDescriptorPool set_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    VkCommandBuffer own_cmd_ = VK_NULL_HANDLE;
    VkQueryPool own_qpool_ = VK_NULL_HANDLE;
    uint32_t nquery_ = 0;
    bool per_dispatch_ = true;
    bool shader_ = false, transfer_ = false;   // recorded since the last barrier
    double span_ms_ = 0;
    double ts_period_ns_ = 1.0;
    VkPhysicalDeviceMemoryProperties memp_{};
    Buffer staging_;
    void* staging_map_ = nullptr;
    DeviceInfo info_;
    bool stats_ = false;
    PFN_vkGetCalibratedTimestampsEXT calibrated_ = nullptr;
    PFN_vkGetDescriptorEXT get_descriptor_ = nullptr;
    bool hosted_ = false;
    bool host_query_reset_ = false;
    bool compute_full_subgroups_ = false;
    bool own_fence_pending_ = false;
    std::vector<uint32_t> families_;          // hosted: the buffers' and images' concurrent queue families
    std::vector<QueryProof> active_queries_;
    std::vector<Grave> grave_;
    uint64_t binds_ = 0;
    uint64_t current_serial_ = 0;
    uint64_t bytes_ = 0;
    uint64_t peak_bytes_ = 0;
    bool budget_ = false;                     // the GPU offers VK_EXT_memory_budget
    bool set_bound_ = false;                  // hosted: set_ was bound by a dispatch since it was written
    VkDescriptorImageInfo slots_[kTexSlots] = {};   // hosted: what set_ holds, to write a fresh set
    VkSampler tex_smp_ = VK_NULL_HANDLE;            // separated binding 1 sampler for fresh sets
    bool aco_ = false;
    bool aco_strict_ = false;
    bool radv_aco_set_ = false;
    std::string cache_dir_, shader_dir_, aco_reason_;
    std::function<void(const std::string&)> aco_log_;
    std::unique_ptr<PipelineBinaryLoader> aco_state_;
    std::vector<VkDescriptorPool> vpools_;
    std::vector<PoolSet> vset_free_;
    std::vector<RetiredViewSet> vset_inflight_;
    PoolSet own_vset_{};
    VkDescriptorSet views_ = VK_NULL_HANDLE;
    bool views_bound_ = false;
    std::vector<std::pair<VkDeviceMemory, uint32_t>> mem_types_;
    uint64_t bound_cmd_epoch_ = 0;
    VkCommandPool bound_cmd_pool_ = VK_NULL_HANDLE;
    uint64_t bound_pool_epoch_ = 0;
    bool batch_ = false;
    bool batch_dirty_ = false;
    std::function<void()> host_queue_lock_;
    std::function<void()> host_queue_unlock_;
};

// Game-side Vulkan command buffer / pool reset retirement tracking
void vk_note_command_buffers_allocated(VkDevice dev, VkCommandPool pool, uint32_t count, const VkCommandBuffer* cmds);
void vk_note_command_buffer_reset(VkCommandBuffer cmd);
void vk_note_command_buffers_freed(VkDevice dev, VkCommandPool pool, uint32_t count, const VkCommandBuffer* cmds);
void vk_note_command_pool_reset(VkDevice dev, VkCommandPool pool);
void vk_note_command_pool_destroyed(VkDevice dev, VkCommandPool pool);
void vk_note_device_destroyed(VkDevice dev);
void vk_forget_device(VkDevice dev);
bool vk_device_is_destroyed(VkDevice dev);
bool vk_host_tracked();
void vk_set_device_pipeline_binary(VkDevice dev, bool enabled);
bool vk_device_has_pipeline_binary(VkDevice dev);
void vk_set_device_compute_full_subgroups(VkDevice dev, bool enabled);
bool vk_device_has_compute_full_subgroups(VkDevice dev);

struct TrustedVkIdentity {
    std::string name;
    uint32_t vendor = 0;
    uint32_t device = 0;
    uint32_t driver_version = 0;
    std::string driver_info;
    uint32_t elf_mach = 0;
    onr::arch::GpuArch arch = onr::arch::GpuArch::Unknown;
    uint32_t driver_id = 0;
    bool is_radv = false;
    bool verified_icd = false;
};

TrustedVkIdentity identify_vk_physical_device(VkPhysicalDevice pd, bool* out_luid_valid = nullptr,
                                                uint8_t out_luid[VK_LUID_SIZE] = nullptr);

// Query physical device properties and driver properties, bypassing loader-level GPU spoofing
// (e.g. OptiScaler [Spoofing] Vulkan=true rewriting vendorID/name/driverID to NVIDIA) by asking
// loaded amdvlk*.dll ICDs directly via vk_icdGetInstanceProcAddr matched by device LUID.
bool query_real_vk_props(VkPhysicalDevice pd, VkPhysicalDeviceProperties& out_props,
                         VkPhysicalDeviceDriverProperties& out_drv,
                         VkPhysicalDeviceIDProperties* out_id = nullptr);
struct DxgiAdapterIdentity {
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    bool is_software = false;
    bool valid = false;
};

struct VkDeviceCandidate {
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    std::string name;
    uint32_t api_version = 0;
    uint32_t vendor = 0;
    uint32_t device = 0;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    bool luid_valid = false;
    bool luid_match = false;
    bool is_amd = false;
    bool is_radv = false;
    bool has_cm = false;
    bool has_f8_cm = false;
    onr::arch::GpuArch arch = onr::arch::GpuArch::Unknown;
};

// Pure candidate selector shared by pick_vk_physical_device() and unit tests.
const VkDeviceCandidate* select_vk_device_candidate(const std::vector<VkDeviceCandidate>& cands, bool has_luid,
                                                    const std::string& want_name,
                                                    const DxgiAdapterIdentity* dxgi_luid_id = nullptr,
                                                    bool* out_luid_fallback = nullptr);

// Shared physical device selector used by both cheap capability checks and Device::init.
VkPhysicalDevice pick_vk_physical_device(const std::vector<VkPhysicalDevice>& devs, const uint8_t* luid,
                                         std::string* out_name = nullptr, uint32_t* out_api_version = nullptr,
                                         bool* out_is_amd = nullptr, bool* out_luid_fallback = nullptr);

}  // namespace onr
