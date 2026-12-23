// SPDX-License-Identifier: GPL-3.0-or-later
// Drives OpenNrRrRuntime.dll through its Vulkan host path (ABI 5) as a Vulkan game would: a device of its own made
// through PrepareVkDevice / FinishVkDevice, the scene's guides as images, RecordVk on the "game's" command buffer, and
// each frame's output compared with NGX's for the same frame (hashes as opennr_rr_validate prints them).
//
// usage: opennr_rr_validate_vk <runtime.dll> <data dir> <nvngx_dlssd.dll> <scene dir> <capture frames dir> <WxH> [frames]
// ONR_VALIDATE_TL=1: the colour also as the transparency layer. ONR_VALIDATE_VK_GENERAL=1: the guides in GENERAL
// (copied where they are) instead of SHADER_READ_ONLY_OPTIMAL. ONR_VALIDATE_VK_DEPTH=1: depth in a D32_SFLOAT depth
// image (DEPTH_STENCIL_READ_ONLY_OPTIMAL), =2 in D32_SFLOAT_S8_UINT. ONR_VALIDATE_VK_CHAIN=split: the game's features
// in the extension structures, not in VkPhysicalDeviceVulkan1xFeatures. ONR_VALIDATE_VK_MAINT1=1: the game's chain starts
// with VK_EXT_cooperative_matrix_maintenance1's features, the ones the GPU has on (as OptiScaler's device hook puts them,
// a structure newer than the headers). ONR_VALIDATE_LOOP=n: the last frame n more
// times without new guides (timing: the runtime's GPU time, and the host's timestamps around RecordVk).
// ONR_VALIDATE_VK_NOVIEWS=1: no views given (everything copied). ONR_VALIDATE_LOAD=n: n copies of 256 MB in the command buffer before the evaluate.
// ONR_VALIDATE_RENDER=WxH: the first feature renders at WxH (the guides' top left corner).
// ONR_VALIDATE_DRS=n: every other n frames at 85% of that size (DRS within the size given at Create).
// ONR_VALIDATE_POISON=1: the guides' top quarter as a sky (depth 0, zero normals and albedos) plus inf / NaN texels
// in the colour and the motion.
// ONR_VALIDATE_VK_SECOND=1: a second feature as Indiana Jones makes one (426x240 -> 640x360, the scene's top left corner),
// created on another thread while the first one renders, its frames recorded into a command buffer of the game's
// compute queue and submitted beside the first one's, so the two networks run at the same time on two queues.
// ONR_VALIDATE_VK_CHURN=n (with SECOND): then n times both features released (the small one with its last frame
// recorded and not yet submitted) and made again at the other size (1129x635 / 376x211 and back), 120 network frames each.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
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

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

std::vector<uint8_t> read_file(const std::wstring& p) {
    std::ifstream f(std::filesystem::path(p), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read a scene file");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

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

struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, bpp = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;   // all aspects (barriers)
    VkImageAspectFlags copy_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;          // where it rests between frames
    OnrRrVkImage desc{};
};

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
};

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
        swprintf_s(tag, L"openrr_val_vk_stage_%lu_%llu", GetCurrentProcessId(), GetTickCount64());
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
        printf("usage: opennr_rr_validate_vk <runtime.dll> <data dir> <nvngx_dlssd.dll> <scene dir> <capture frames dir> <WxH> [frames]\n");
        return 2;
    }
    try {
        UINT OW = 0, OH = 0;
        swscanf_s(argv[6], L"%ux%u", &OW, &OH);
        const int nframes = argc > 7 ? _wtoi(argv[7]) : 12;
        std::wstring scene = argv[4], frames = argv[5];
        std::string js;
        {
            auto b = read_file(scene + L"\\sequence.json");
            js.assign(b.begin(), b.end());
        }
        auto rs = json_list(js, 0, "render_size");
        const uint32_t RW = uint32_t(rs[0]), RH = uint32_t(rs[1]);
        const size_t fr0 = js.find("\"frames\"");
        const bool general = getenv("ONR_VALIDATE_VK_GENERAL") != nullptr;
        const int depth_kind = getenv("ONR_VALIDATE_VK_DEPTH") ? atoi(getenv("ONR_VALIDATE_VK_DEPTH")) : 0;
        const bool split_chain = getenv("ONR_VALIDATE_VK_CHAIN") && !strcmp(getenv("ONR_VALIDATE_VK_CHAIN"), "split");
        const int load = getenv("ONR_VALIDATE_LOAD") ? std::max(0, atoi(getenv("ONR_VALIDATE_LOAD"))) : 0;
        const bool no_views = getenv("ONR_VALIDATE_VK_NOVIEWS") != nullptr;
        const bool poison = getenv("ONR_VALIDATE_POISON") != nullptr;

        HMODULE dll = LoadLibraryW(argv[1]);
        if (!dll) throw std::runtime_error("cannot load the runtime DLL");
        if (auto vk_load = reinterpret_cast<void(*)()>(GetProcAddress(dll, "rr_vk_load"))) vk_load();
        auto get = reinterpret_cast<PFN_OnrRrGetApi>(GetProcAddress(dll, "OnrRrGetApi"));
        OnrRrApi5 a5{};
        OnrRrApi& api = a5.v4.v3.v2.v1;
        if (!get || get(ONR_RR_ABI_VERSION_5, &api) || !a5.PrepareVkDevice || !a5.FinishVkDevice || !a5.RecordVk)
            throw std::runtime_error("the runtime has no ABI 5");
        // ONR_VALIDATE_NO_NOTIFY=1: a host without the lifecycle calls (our OptiScaler, 0.1.7 hosts)
        auto sym = [&](const char* n) { return getenv("ONR_VALIDATE_NO_NOTIFY") ? FARPROC(nullptr) : GetProcAddress(dll, n); };
        auto note_vk_alloc = reinterpret_cast<void (*)(void*, void*, uint32_t, void* const*)>(sym("OnrRrNotifyVkCommandBuffersAllocated"));
        auto note_vk_reset = reinterpret_cast<void (*)(void*)>(sym("OnrRrNotifyVkCommandBufferReset"));
        auto note_vk_pool_destroyed = reinterpret_cast<void (*)(void*, void*)>(sym("OnrRrNotifyVkCommandPoolDestroyed"));
        auto note_vk_dev_destroyed = reinterpret_cast<void (*)(void*)>(sym("OnrRrNotifyVkDeviceDestroyed"));
        char err[512] = {};

        // the "game": a Vulkan 1.3 instance and device of its own, as a game makes them
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "opennr-rr-validate-vk";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        vk_check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(inst, &n, pds.data());
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        const char* want_gpu = getenv("ONR_GPU_NAME");
        auto icontains = [](const char* hay, const char* needle) {
            if (!needle || !*needle) return true;
            for (const char* p = hay; *p; ++p) {
                const char* a = p;
                const char* b = needle;
                while (*a && *b && tolower(static_cast<unsigned char>(*a)) == tolower(static_cast<unsigned char>(*b))) ++a, ++b;
                if (!*b) return true;
            }
            return false;
        };
        for (int pass = 0; pass < 3 && !pd; ++pass) {
            for (auto p : pds) {
                VkPhysicalDeviceProperties pp;
                vkGetPhysicalDeviceProperties(p, &pp);
                if (want_gpu && *want_gpu) {
                    if (pass == 0 && icontains(pp.deviceName, want_gpu)) {
                        pd = p;
                        printf("Vulkan device: %s\n", pp.deviceName);
                        break;
                    }
                    continue;
                }
                if ((pass == 0 && pp.vendorID == 0x1002 && pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ||
                    (pass == 1 && pp.vendorID == 0x1002)) {
                    pd = p;
                    printf("Vulkan device: %s\n", pp.deviceName);
                    break;
                }
            }
        }
        if (!pd) throw std::runtime_error("no matching AMD GPU");
        VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
        vkGetPhysicalDeviceProperties2(pd, &pp2);
        const double ts_ns = pp2.properties.limits.timestampPeriod;
        if (api.Check(idp.deviceLUIDValid ? idp.deviceLUID : nullptr, argv[3])) {
            api.GetLastError(err, sizeof err);
            printf("Check: unsupported: %s\n", err);
            return 1;
        }
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        uint32_t gfx = UINT32_MAX, comp = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfx == UINT32_MAX) gfx = i;
            else if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && comp == UINT32_MAX) comp = i;
        }
        // what a game asks for: its own features and queues (graphics + one async compute)
        float prio[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
        qci[0].queueFamilyIndex = gfx, qci[0].queueCount = 1, qci[0].pQueuePriorities = prio;
        qci[1].queueFamilyIndex = comp, qci[1].queueCount = 1, qci[1].pQueuePriorities = prio + 1;
        VkPhysicalDeviceVulkan13Features g13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        g13.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceVulkan12Features g12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &g13};
        g12.timelineSemaphore = VK_TRUE;
        g12.descriptorIndexing = VK_TRUE;
        VkPhysicalDeviceTimelineSemaphoreFeatures gts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
        gts.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceDynamicRenderingFeatures gdr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, &gts};
        gdr.dynamicRendering = VK_TRUE;
        VkPhysicalDeviceFeatures gcore{};
        gcore.samplerAnisotropy = VK_TRUE;
        VkDeviceCreateInfo game{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, split_chain ? static_cast<void*>(&gdr) : static_cast<void*>(&g12)};
        game.queueCreateInfoCount = comp == UINT32_MAX ? 1 : 2;
        game.pQueueCreateInfos = qci;
        game.pEnabledFeatures = &gcore;
        struct {
            VkStructureType sType;
            void* pNext;
            VkBool32 v[5];
        } maint1{static_cast<VkStructureType>(1000659000)};
        const char* maint1_ext = "VK_EXT_cooperative_matrix_maintenance1";
        if (getenv("ONR_VALIDATE_VK_MAINT1")) {
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maint1};
            vkGetPhysicalDeviceFeatures2(pd, &f2);
            maint1.pNext = const_cast<void*>(game.pNext);
            game.pNext = &maint1;
            game.enabledExtensionCount = 1;
            game.ppEnabledExtensionNames = &maint1_ext;
            printf("game chain: VK_EXT_cooperative_matrix_maintenance1 first (%u %u %u %u %u)\n", maint1.v[0], maint1.v[1], maint1.v[2],
                   maint1.v[3], maint1.v[4]);
        }
        VkDeviceCreateInfo mine{};
        void* setup = nullptr;
        const int32_t prc = a5.PrepareVkDevice(pd, &game, &mine, &setup);
        if (prc) {
            api.GetLastError(err, sizeof err);
            throw std::runtime_error(std::string("PrepareVkDevice: ") + err);
        }
        VkDevice dev = VK_NULL_HANDLE;
        const VkResult cr = vkCreateDevice(pd, &mine, nullptr, &dev);
        uint32_t rfam = 0, ridx = 0;
        a5.FinishVkDevice(setup, cr == VK_SUCCESS ? dev : nullptr, &rfam, &ridx);
        vk_check(cr, "vkCreateDevice (with the runtime's setup)");
        if (g12.storageBuffer8BitAccess || gdr.pNext != &gts || gcore.shaderInt64) throw std::runtime_error("FinishVkDevice left the game's structures changed");
        printf("device: %u queue families asked, the runtime's queue: family %u index %u, %u extensions\n", mine.queueCreateInfoCount, rfam, ridx,
               mine.enabledExtensionCount);
        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, gfx, 0, &q);
        VkPhysicalDeviceMemoryProperties memp;
        vkGetPhysicalDeviceMemoryProperties(pd, &memp);
        auto mem_type = [&](uint32_t bits, VkMemoryPropertyFlags want) {
            for (uint32_t i = 0; i < memp.memoryTypeCount; ++i)
                if ((bits & (1u << i)) && (memp.memoryTypes[i].propertyFlags & want) == want) return i;
            throw std::runtime_error("no memory type");
        };
        auto make_buf = [&](VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
            Buf b;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = size;
            bci.usage = usage;
            vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(dev, b.buf, &req);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = mem_type(req.memoryTypeBits, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                                    : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
            vkBindBufferMemory(dev, b.buf, b.mem, 0);
            if (host) vk_check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
            return b;
        };
        const uint32_t both[2] = {gfx, comp};
        bool shared_imgs = false;   // the second feature's images: both queues use them
        auto make_img = [&](uint32_t w, uint32_t h, VkFormat f, uint32_t bpp, VkImageUsageFlags usage, VkImageLayout rest) {
            Img im;
            im.fmt = f, im.w = w, im.h = h, im.bpp = bpp, im.layout = rest;
            if (f == VK_FORMAT_D32_SFLOAT) im.aspect = im.copy_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) im.aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, im.copy_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = f;
            ci.extent = {w, h, 1};
            ci.mipLevels = ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (shared_imgs) ci.sharingMode = VK_SHARING_MODE_CONCURRENT, ci.queueFamilyIndexCount = 2, ci.pQueueFamilyIndices = both;
            vk_check(vkCreateImage(dev, &ci, nullptr, &im.img), "vkCreateImage");
            VkMemoryRequirements req;
            vkGetImageMemoryRequirements(dev, im.img, &req);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vk_check(vkAllocateMemory(dev, &mai, nullptr, &im.mem), "vkAllocateMemory");
            vkBindImageMemory(dev, im.img, im.mem, 0);
            // the view a game hands NGX: its format, the depth aspect of a depth format
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.image = im.img;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = f;
            vci.subresourceRange = {im.copy_aspect, 0, 1, 0, 1};
            vk_check(vkCreateImageView(dev, &vci, nullptr, &im.view), "vkCreateImageView");
            im.desc = OnrRrVkImage{reinterpret_cast<uint64_t>(im.img), no_views ? 0 : reinterpret_cast<uint64_t>(im.view), uint32_t(f), w, h, 0, 0,
                                   uint32_t(ci.usage)};
            return im;
        };
        auto barrier = [&](VkCommandBuffer cb, const Img& im, VkImageLayout from, VkImageLayout to) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.oldLayout = from, b.newLayout = to;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = im.img;
            b.subresourceRange = {im.aspect, 0, 1, 0, 1};
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cb, &di);
        };

        const wchar_t* dirs[8] = {L"color", L"diffuse_albedo", L"specular_albedo", L"normals", L"roughness", L"depth", L"motion_vectors",
                                  L"specular_hit_distance"};
        VkFormat fmts[8] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_FORMAT_R16_SFLOAT,          VK_FORMAT_R32_SFLOAT,     VK_FORMAT_R16G16_SFLOAT,  VK_FORMAT_R16_SFLOAT};
        const uint32_t bpps[8] = {8, 4, 4, 8, 2, 4, 4, 2};
        const VkImageLayout read = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        const GuideCase gc(RW, RH);
        Img tex[8];
        for (int i = 0; i < 8; ++i) {
            VkFormat f = fmts[i];
            VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT;
            VkImageLayout rest = read;
            if (i == 5 && depth_kind) {
                f = depth_kind == 2 ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT;
                u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                rest = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            }
            tex[i] = make_img(gc.tw(i, RW), gc.th(i, RH), f, bpps[i], u, rest);
        }
        Img out = make_img(OW, OH, VK_FORMAT_R16G16B16A16_SFLOAT, 8, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL);
        // ONR_VALIDATE_SMALL=1 / 0: as opennr_rr_validate, black optional guides of 1x1 / of the render size
        const int tiny = getenv("ONR_VALIDATE_SMALL") ? atoi(getenv("ONR_VALIDATE_SMALL")) : -1;
        const int small_at = getenv("ONR_VALIDATE_SMALL_AT") ? atoi(getenv("ONR_VALIDATE_SMALL_AT")) : -1;
        int bad_guide = -1;
        bool dots_clear = false;
        Img dot[3];
        if (tiny >= 0 || small_at >= 0) {
            const VkFormat df[3] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT};
            for (int i = 0; i < 3; ++i) dot[i] = make_img(tiny ? 1 : RW, tiny ? 1 : RH, df[i], 8, VK_IMAGE_USAGE_SAMPLED_BIT, read);
        }
        const VkDeviceSize up_stride = VkDeviceSize(RW) * RH * 8;
        Buf up = make_buf(up_stride * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        Buf rb = make_buf(VkDeviceSize(OW) * OH * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        Buf lsrc, ldst;
        if (load) {
            lsrc = make_buf(256ull << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
            ldst = make_buf(256ull << 20, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
        }

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = gfx;
        VkCommandPool pool;
        vk_check(vkCreateCommandPool(dev, &pci, nullptr, &pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vk_check(vkAllocateCommandBuffers(dev, &cai, &cb), "vkAllocateCommandBuffers");
        if (note_vk_alloc) {
            void* cb_v = cb;
            note_vk_alloc(dev, reinterpret_cast<void*>(pool), 1, &cb_v);
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        vk_check(vkCreateFence(dev, &fci, nullptr, &fence), "vkCreateFence");
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        VkQueryPool qp;
        vk_check(vkCreateQueryPool(dev, &qpi, nullptr, &qp), "vkCreateQueryPool");
        auto submit_wait = [&] {
            vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            vk_check(vkQueueSubmit(q, 1, &si, fence), "vkQueueSubmit");
            vk_check(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences");
            vkResetFences(dev, 1, &fence);
        };
        auto begin = [&] {
            vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer");
            if (note_vk_reset) note_vk_reset(cb);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
        };
        // the images into their resting layouts
        begin();
        for (auto& t : tex) barrier(cb, t, VK_IMAGE_LAYOUT_UNDEFINED, t.layout);
        for (auto& t : dot)
            if (t.img) barrier(cb, t, VK_IMAGE_LAYOUT_UNDEFINED, t.layout);
        barrier(cb, out, VK_IMAGE_LAYOUT_UNDEFINED, out.layout);
        submit_wait();

        OnrRrVkDevice vd{sizeof vd, VK_API_VERSION_1_3, inst, pd, dev, rfam, ridx};
        const StagedDataDir staged(argv[2], _wgetenv(L"ONR_CACHE_DIR"), getenv("ONR_ACO_DIR"));
        const wchar_t* log_path_env = _wgetenv(L"ONR_LOG_PATH");
        OnrRrCreateInfo ci{sizeof ci, ONR_RR_MODE_FAST, nullptr, RW, RH, OW, OH, argv[3],
                           staged.cache_dir.empty() ? nullptr : staged.cache_dir.c_str(), staged.data_dir.c_str(), log_path_env, ONR_RR_BACKEND_CHOICE_AUTO, &vd};
        if (const char* e = getenv("ONR_VALIDATE_RENDER")) {   // WxH: a smaller render size, the guides' top left corner
            UINT w = 0, h = 0;
            if (sscanf_s(e, "%ux%u", &w, &h) == 2 && w && h && w <= RW && h <= RH) ci.max_render_width = w, ci.max_render_height = h;
        }
        void* ctx = nullptr;
        if (api.Create(&ci, &ctx)) {
            api.GetLastError(err, sizeof err);
            throw std::runtime_error(std::string("Create: ") + err);
        }
        uint32_t backend = 0;
        a5.v4.GetBackend(ctx, &backend);
        // ONR_VALIDATE_CFMT / ONR_VALIDATE_DFMT / ONR_VALIDATE_MVFMT / ONR_VALIDATE_AFMT / ONR_VALIDATE_NFMT=<VkFormat>: colour /
        // depth / motion vectors / diffuse albedo / normals described in a format the runtime does not read (58, A2R10G10B10, for example; only the descriptor changes); RecordVk must
        // refuse the frame with ONR_RR_UNSUPPORTED. The command buffer is ended and never submitted.
        if (const char* fe[5] = {getenv("ONR_VALIDATE_CFMT"), getenv("ONR_VALIDATE_DFMT"), getenv("ONR_VALIDATE_MVFMT"), getenv("ONR_VALIDATE_AFMT"),
                                getenv("ONR_VALIDATE_NFMT")}; fe[0] || fe[1] || fe[2] || fe[3] || fe[4]) {
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            fr.render_width = ci.max_render_width, fr.render_height = ci.max_render_height;
            OnrRrTexture* t[5] = {&fr.color, &fr.depth, &fr.motion, &fr.diffuse_albedo, &fr.normals};
            const int slot[5] = {0, 5, 6, 1, 3};
            OnrRrVkImage d[5];
            for (int i = 0; i < 5; ++i) {
                d[i] = tex[slot[i]].desc;
                if (fe[i]) d[i].format = uint32_t(atoi(fe[i]));
                *t[i] = OnrRrTexture{&d[i], uint32_t(tex[slot[i]].layout), 0, 0};
            }
            fr.output = OnrRrTexture{&out.desc, uint32_t(out.layout), 0, 0};
            begin();
            const int32_t rc = a5.RecordVk(ctx, &fr, cb);
            vkEndCommandBuffer(cb);
            api.GetLastError(err, sizeof err);
            const bool ok = rc == ONR_RR_UNSUPPORTED && strstr(err, "which is not read");
            printf("format refusal (colour %s, depth %s, motion vectors %s, diffuse albedo %s, normals %s): rc %d, %s -> %s\n", fe[0] ? fe[0] : "-", fe[1] ? fe[1] : "-",
                   fe[2] ? fe[2] : "-", fe[3] ? fe[3] : "-", fe[4] ? fe[4] : "-", rc, err, ok ? "OK" : "FAIL");
            api.Destroy(ctx);
            return ok ? 0 : 1;
        }
        // ONR_VALIDATE_FAST=1: the runtime's fast mode from the start; ONR_VALIDATE_FAST_FLIP=n: flipped every n frames
        auto set_fast = reinterpret_cast<int32_t (*)(void*, int32_t)>(GetProcAddress(dll, "OnrRrSetFastMode"));
        // ONR_VALIDATE_FAST_AT=n: asked at frame n and waited for there, so the frames after it do not depend on how long
        // the kernels take to build (with ONR_VALIDATE_FAST the switch lands on whatever frame finds them built)
        auto get_fast = reinterpret_cast<int32_t (*)(void*)>(GetProcAddress(dll, "OnrRrGetFastMode"));
        const int fast_flip = getenv("ONR_VALIDATE_FAST_FLIP") ? atoi(getenv("ONR_VALIDATE_FAST_FLIP")) : 0;
        const int fast_at = getenv("ONR_VALIDATE_FAST_AT") ? atoi(getenv("ONR_VALIDATE_FAST_AT")) : -1;
        // ONR_VALIDATE_FAST_LEVEL=2: the level FAST_AT and FAST_FLIP ask for (2 is the experimental one); ONR_VALIDATE_FAST=2 too
        const int fast_level = getenv("ONR_VALIDATE_FAST_LEVEL") ? atoi(getenv("ONR_VALIDATE_FAST_LEVEL"))
                               : getenv("ONR_VALIDATE_FAST") && atoi(getenv("ONR_VALIDATE_FAST")) == 2 ? 2 : 1;
        if (getenv("ONR_VALIDATE_FAST") && set_fast) set_fast(ctx, fast_level);
        printf("render %ux%u -> %ux%u, %d frames, _f, backend %s, guides %s, depth %s\n", RW, RH, OW, OH, nframes,
               backend == ONR_RR_BACKEND_VULKAN_HOST ? "Vulkan host" : "other", general ? "GENERAL" : "SHADER_READ_ONLY_OPTIMAL",
               depth_kind == 2 ? "D32_SFLOAT_S8_UINT" : depth_kind ? "D32_SFLOAT" : "R32_SFLOAT");
        if (backend != ONR_RR_BACKEND_VULKAN_HOST) throw std::runtime_error("not the Vulkan host backend");

        // the second feature (ONR_VALIDATE_VK_SECOND)
        const bool second = getenv("ONR_VALIDATE_VK_SECOND") && comp != UINT32_MAX;
        uint32_t OW2 = 640, OH2 = 360;
        if (const char* so = getenv("ONR_VALIDATE_VK_SECOND_OUT")) {
            UINT w2 = 0, h2 = 0;
            if (sscanf_s(so, "%ux%u", &w2, &h2) == 2 && w2 && h2) OW2 = w2, OH2 = h2;
        }
        const uint32_t RW2 = std::min(RW, OW2 * 2 / 3), RH2 = std::min(RH, OH2 * 2 / 3);
        const bool expect_second_network = OW2 >= 960 || getenv("ONR_RR_SMALL_VIEWS") != nullptr;
        uint32_t cw = ci.max_render_width, chh = ci.max_render_height, sw2 = RW2, sh2 = RH2;   // the render sizes recorded (CHURN changes them)
        Img tex2[8], out2;
        VkQueue qc = VK_NULL_HANDLE;
        VkCommandPool pool2 = VK_NULL_HANDLE;
        VkCommandBuffer cb2 = VK_NULL_HANDLE;
        VkFence fence2 = VK_NULL_HANDLE;
        void* ctx2 = nullptr;
        std::thread maker;
        struct Joined {
            std::thread& t;
            ~Joined() { if (t.joinable()) t.join(); }
        } joined{maker};   // an error while it runs is reported, not std::terminate
        std::atomic<int> made{0};   // 1 created, -1 failed
        std::string made_err;
        int frames2 = 0;
        if (second) {
            shared_imgs = true;
            for (int i = 0; i < 8; ++i) tex2[i] = make_img(RW2, RH2, fmts[i], bpps[i], VK_IMAGE_USAGE_SAMPLED_BIT, read);
            out2 = make_img(OW2, OH2, VK_FORMAT_R16G16B16A16_SFLOAT, 8, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_LAYOUT_GENERAL);
            shared_imgs = false;
            vkGetDeviceQueue(dev, comp, 0, &qc);
            VkCommandPoolCreateInfo p2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            p2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            p2.queueFamilyIndex = comp;
            vk_check(vkCreateCommandPool(dev, &p2, nullptr, &pool2), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo a2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            a2.commandPool = pool2;
            a2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            a2.commandBufferCount = 1;
            vk_check(vkAllocateCommandBuffers(dev, &a2, &cb2), "vkAllocateCommandBuffers");
            if (note_vk_alloc) {
                void* cb2_v = cb2;
                note_vk_alloc(dev, reinterpret_cast<void*>(pool2), 1, &cb2_v);
            }
            vk_check(vkCreateFence(dev, &fci, nullptr, &fence2), "vkCreateFence");
            // frame 0's guides, the top left corner, into the second feature's images (in their layouts)
            begin();
            for (int i = 0; i < 8; ++i) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\%s\\%04d.raw", scene.c_str(), dirs[i], 0);
                auto d = read_file(p);
                memcpy(static_cast<uint8_t*>(up.map) + up_stride * i, d.data(), std::min<size_t>(d.size(), size_t(up_stride)));
                barrier(cb, tex2[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy r{};
                r.bufferOffset = up_stride * i;
                r.bufferRowLength = RW;
                r.imageSubresource = {tex2[i].copy_aspect, 0, 0, 1};
                r.imageExtent = {RW2, RH2, 1};
                vkCmdCopyBufferToImage(cb, up.buf, tex2[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                barrier(cb, tex2[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, tex2[i].layout);
            }
            barrier(cb, out2, VK_IMAGE_LAYOUT_UNDEFINED, out2.layout);
            submit_wait();
        }
        auto record_second = [&](int f) {
            vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer");
            if (note_vk_reset) note_vk_reset(cb2);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cb2, &bi), "vkBeginCommandBuffer");
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            fr.render_width = sw2, fr.render_height = sh2;
            fr.jitter_x = (f & 1) ? 0.25f : -0.25f, fr.jitter_y = (f & 2) ? 0.25f : -0.25f;
            fr.mv_scale_x = float(RW2), fr.mv_scale_y = float(RH2);
            for (int i = 0; i < 16; ++i) fr.world_to_view[i] = fr.view_to_clip[i] = (i % 5 == 0) ? 1.0f : 0.0f;
            OnrRrTexture* t[8] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.roughness, &fr.depth, &fr.motion,
                                  &fr.specular_hit_distance};
            for (int i = 0; i < 8; ++i) *t[i] = OnrRrTexture{&tex2[i].desc, uint32_t(tex2[i].layout), 0, 0};
            fr.output = OnrRrTexture{&out2.desc, uint32_t(out2.layout), 0, 0};
            if (a5.RecordVk(ctx2, &fr, cb2)) {
                api.GetLastError(err, sizeof err);
                vkEndCommandBuffer(cb2);
                throw std::runtime_error(std::string("RecordVk (second feature): ") + err);
            }
            vk_check(vkEndCommandBuffer(cb2), "vkEndCommandBuffer");
        };

        double rec_ms = 0;
        int rec_n = 0;
        auto run_frame = [&](int f, bool upload_guides) {
            begin();
            if (load) {
                VkBufferCopy bc{0, 0, 256ull << 20};
                for (int i = 0; i < load; ++i) vkCmdCopyBuffer(cb, lsrc.buf, ldst.buf, 1, &bc);
            }
            if (dot[0].img && !std::exchange(dots_clear, true))
                for (auto& t : dot) {
                    const VkClearColorValue black{};
                    const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    barrier(cb, t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    vkCmdClearColorImage(cb, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
                    barrier(cb, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.layout);
                }
            for (int i = 0; i < 8 && upload_guides; ++i) {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\%s\\%04d.raw", scene.c_str(), dirs[i], f);
                auto d = read_file(p);
                const uint32_t tw = gc.tw(i, RW), th = gc.th(i, RH);
                if (!gc.on) memcpy(static_cast<uint8_t*>(up.map) + up_stride * i, d.data(), std::min<size_t>(d.size(), size_t(up_stride)));
                else
                    for (uint32_t y = 0; y < th; ++y)
                        for (uint32_t x = 0; x < tw; ++x)
                            gc.texel(i, x, y, reinterpret_cast<const uint8_t*>(d.data()), RW, bpps[i], static_cast<uint8_t*>(up.map) + up_stride * i + (size_t(y) * tw + x) * bpps[i]);
                if (poison) {
                    // the top quarter as a sky a game may hand over: depth 0 (reversed-Z far), zero normals and
                    // albedos, and a sprinkle of inf / NaN in the colour and the motion
                    uint8_t* b = static_cast<uint8_t*>(up.map) + up_stride * i;
                    const size_t n = size_t(RW) * (RH / 4);
                    if (i == 1 || i == 2 || i == 3 || i == 5) memset(b, 0, n * bpps[i]);
                    if (i == 0 || i == 6) {
                        uint16_t* h = reinterpret_cast<uint16_t*>(b);
                        const size_t ch = bpps[i] / 2;
                        for (size_t k = 0; k < size_t(RW) * RH; k += 997) h[k * ch] = (k / 997) & 1 ? 0x7C00 : 0x7E00;
                    }
                }
                barrier(cb, tex[i], tex[i].layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy r{};
                r.bufferOffset = up_stride * i;
                r.imageSubresource = {tex[i].copy_aspect, 0, 0, 1};
                r.imageExtent = {tw, th, 1};
                vkCmdCopyBufferToImage(cb, up.buf, tex[i].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                barrier(cb, tex[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, tex[i].layout);
            }
            size_t at = fr0;
            for (int k = 0; k <= f; ++k) at = js.find("\"jitter\"", at + 1);
            OnrRrFrame fr{};
            fr.size = sizeof fr;
            auto jit = json_list(js, at, "jitter"), mvs = json_list(js, at, "mv_scale"), rst = json_list(js, at, "reset");
            auto w2v = json_list(js, at, "world_to_view"), v2c = json_list(js, at, "view_to_clip");
            fr.render_width = cw, fr.render_height = chh;
            // ONR_VALIDATE_DRS=n: every other n frames at 85% of the render size, the guides' top-left corner (DRS within max_render)
            if (const char* drs = getenv("ONR_VALIDATE_DRS"); drs && (f / std::max(atoi(drs), 1)) & 1)
                fr.render_width = (cw * 85 / 100) & ~1u, fr.render_height = (chh * 85 / 100) & ~1u;
            fr.jitter_x = float(jit[0]), fr.jitter_y = float(jit[1]);
            fr.mv_scale_x = float(mvs[0]), fr.mv_scale_y = float(mvs[1]);
            for (int i = 0; i < 16; ++i) fr.world_to_view[i] = float(w2v[i]), fr.view_to_clip[i] = float(v2c[i]);
            if (!rst.empty() && rst[0] != 0) fr.flags |= ONR_RR_FRAME_RESET;
            OnrRrTexture* t[8] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.roughness, &fr.depth, &fr.motion,
                                  &fr.specular_hit_distance};
            for (int i = 0; i < 8; ++i) *t[i] = OnrRrTexture{&tex[i].desc, uint32_t(tex[i].layout), gc.ox(i), gc.oy(i)};
            fr.output = OnrRrTexture{&out.desc, uint32_t(out.layout), 0, 0};
            if (getenv("ONR_VALIDATE_TL")) fr.transparency_layer = fr.color;
            // the extra guides as opennr_rr_validate gives them (SSS, reflection MVs, colour before transparency, DoF)
            if (getenv("ONR_VALIDATE_SSS")) fr.sss_guide = *t[4];
            if (getenv("ONR_VALIDATE_SMV")) fr.specular_motion = fr.motion;
            if (getenv("ONR_VALIDATE_CBT")) fr.color_before_transparency = fr.color;
            if (getenv("ONR_VALIDATE_DOF")) fr.depth_of_field_guide = *t[4];
            if (tiny >= 0) {
                const std::pair<OnrRrTexture*, int> o[] = {{&fr.roughness, 1}, {&fr.specular_hit_distance, 1}, {&fr.disocclusion_mask, 1},
                    {&fr.sss_guide, 1}, {&fr.responsivity_mask, 1}, {&fr.color_before_transparency, 0}, {&fr.depth_of_field_guide, 1},
                    {&fr.specular_motion, 2}, {&fr.transparency_opacity, 0}, {&fr.transparency_layer, 0}};
                for (auto& [g, d] : o)
                    if (g != &fr.transparency_layer || !getenv("ONR_VALIDATE_TL"))
                        *g = OnrRrTexture{&dot[d].desc, uint32_t(dot[d].layout), 0, 0};
            }
            if (const int k = bad_guide; k >= 0) {
                OnrRrTexture* r6[6] = {&fr.color, &fr.diffuse_albedo, &fr.specular_albedo, &fr.normals, &fr.depth, &fr.motion};
                if (k < 6) r6[k]->resource = &dot[k == 4 ? 1 : k == 5 ? 2 : 0].desc;
                else k & 1 ? r6[k - 6]->x = 1 : r6[k - 6]->y = 1;
            }
            // ONR_VALIDATE_LOST_BUSY=n: every recording slot taken by lists that never run, then frame n asks for a reset and gets
            // ONR_RR_BUSY; the next output must be that of =-n, where frame n does not ask and frame n + 1 does
            const int lost = getenv("ONR_VALIDATE_LOST_BUSY") ? atoi(getenv("ONR_VALIDATE_LOST_BUSY")) : 0;
            if (lost && f == std::abs(lost)) {
                for (int k = 0; k < 64; ++k)
                    if (a5.RecordVk(ctx, &fr, cb)) throw std::runtime_error("RecordVk (slots)");
                if (lost > 0) fr.flags |= ONR_RR_FRAME_RESET;
                const int32_t rc = a5.RecordVk(ctx, &fr, cb);
                if (rc != ONR_RR_BUSY) throw std::runtime_error("the 65th list got " + std::to_string(rc) + ", not BUSY");
                vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
                printf("frame %d: BUSY\n", f);
                return;
            }
            if (lost < 0 && f == 1 - lost) fr.flags |= ONR_RR_FRAME_RESET;
            vkCmdResetQueryPool(cb, qp, 0, 2);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
            if (a5.RecordVk(ctx, &fr, cb)) {
                api.GetLastError(err, sizeof err);
                vkEndCommandBuffer(cb);
                throw std::runtime_error(std::string("RecordVk: ") + err);
            }
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
            // the output into the readback buffer
            barrier(cb, out, out.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {OW, OH, 1};
            vkCmdCopyImageToBuffer(cb, out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &r);
            barrier(cb, out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.layout);
            // the second feature's frame on the compute queue, running beside this one
            const bool two = second && made.load() == 1;
            if (two) {
                record_second(f);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cb2;
                vk_check(vkQueueSubmit(qc, 1, &si, fence2), "vkQueueSubmit (compute)");
            }
            submit_wait();
            if (two) {
                vk_check(vkWaitForFences(dev, 1, &fence2, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences (second feature)");
                vkResetFences(dev, 1, &fence2);
                ++frames2;
            }
            uint64_t ts[2] = {};
            if (vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                rec_ms += double(ts[1] - ts[0]) * ts_ns * 1e-6, ++rec_n;
        };

        OnrRrInfo info{sizeof info};
        auto t0 = std::chrono::steady_clock::now();
        if (second) {
            // created on another thread while the first feature renders, as the game does
            maker = std::thread([&] {
                OnrRrCreateInfo c2 = ci;
                c2.max_render_width = RW2, c2.max_render_height = RH2, c2.output_width = OW2, c2.output_height = OH2;
                if (api.Create(&c2, &ctx2)) {
                    char e2[512] = {};
                    api.GetLastError(e2, sizeof e2);
                    made_err = e2;
                    made = -1;
                } else {
                    made = 1;
                }
            });
        }
        // the readback's hash, and whether every channel is finite
        auto out_hash = [&](bool& finite) {
            const uint16_t* m = static_cast<const uint16_t*>(rb.map);
            uint64_t h = 1469598103934665603ull;
            finite = true;
            for (size_t i = 0; i < size_t(OW) * OH * 4; ++i) h = (h ^ m[i]) * 1099511628211ull, finite = finite && (m[i] & 0x7C00) != 0x7C00;
            return h;
        };
        for (;;) {
            run_frame(0, true);
            api.GetInfo(ctx, &info);
            if (info.frames > 0) break;
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(5)) throw std::runtime_error("network not ready after 5 minutes");
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        printf("network ready after %.1f s (weights: %s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               info.weights_source);
        if (second) {
            maker.join();
            if (made.load() < 0) throw std::runtime_error("Create (second feature): " + made_err);
            printf("second feature created (%ux%u -> %ux%u, compute queue, %s)\n", RW2, RH2, OW2, OH2,
                   expect_second_network ? "network" : "scaled colour");
        }
        if (tiny == 1) {
            bool ok = true;
            for (bad_guide = 0; bad_guide < 12; ++bad_guide) {
                const uint32_t before = info.frames;
                run_frame(0, true);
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
        if (tiny >= 0) for (int k = 0; k < (tiny ? 1 : 13); ++k) run_frame(0, true);
        printf("frame  PSNR dB  equal %%   GPU ms (ingest + network + pack)  output hash\n");
        const bool no_ref = (frames == L"-");
        int bad = 0;
        double lo = 1e9, hi = 0;
        for (int f = 0; f < nframes; ++f) {
            if (fast_flip && set_fast && f % fast_flip == 0) set_fast(ctx, (f / fast_flip) % 2 == 0 ? fast_level : 0);
            if (f == fast_at && set_fast) set_fast(ctx, fast_level);
            bad_guide = f == small_at ? 5 : -1;
            if (f) run_frame(f, true);
            if (f == fast_at && get_fast) {
                const auto w0 = std::chrono::steady_clock::now();
                while (get_fast(ctx) == 2) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                printf("fast mode ready %.2f s after it was asked for (state %d)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                       get_fast(ctx));
            }
            api.GetInfo(ctx, &info);
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (getenv("ONR_VALIDATE_FAST") && get_fast && get_fast(ctx) == 3)
                throw std::runtime_error("fast mode failed (GetFastMode=3)");
            const uint16_t* m = static_cast<const uint16_t*>(rb.map);
            double db = 0.0;
            size_t cnt = 0, eq = 0, non_finite = 0;
            uint64_t hash = 1469598103934665603ull;
            if (no_ref) {
                for (size_t i = 0; i < size_t(OW) * OH * 4; ++i) {
                    hash = (hash ^ m[i]) * 1099511628211ull;
                    if (i % 4 == 3) continue;
                    if (!std::isfinite(h2f(m[i]))) non_finite++;
                }
                printf("%5d        -        -  %7.2f  %016llx\n", f, info.gpu_ms_last, (unsigned long long)hash);
                bad += non_finite > 0;
            } else {
                wchar_t p[MAX_PATH];
                swprintf_s(p, L"%s\\f%04d_output.raw", frames.c_str(), f);
                auto ref = read_file(p);
                const uint16_t* r = reinterpret_cast<const uint16_t*>(ref.data());
                double se = 0, peak = 0;
                for (size_t i = 0; i < size_t(OW) * OH * 4; ++i) {
                    hash = (hash ^ m[i]) * 1099511628211ull;
                    if (i % 4 == 3) continue;
                    double u = h2f(m[i]), v = h2f(r[i]);
                    if (!std::isfinite(u) || !std::isfinite(v)) non_finite++;
                    else se += (u - v) * (u - v), peak = std::max(peak, std::fabs(v)), ++cnt, eq += m[i] == r[i];
                }
                db = (non_finite == 0 && cnt > 0 && std::isfinite(se) && std::isfinite(peak) && se >= 0.0)
                         ? (se > 0.0 ? (peak > 0.0 ? 10 * std::log10(peak * peak / (se / double(cnt))) : 0.0) : 999.0)
                         : 0.0;
                if (!std::isfinite(db)) db = 0.0;
                lo = std::min(lo, db), hi = std::max(hi, db);
                printf("%5d  %7.2f  %7.3f  %7.2f  %016llx\n", f, db, cnt ? 100.0 * double(eq) / double(cnt) : 0.0, info.gpu_ms_last, (unsigned long long)hash);
                bad += !(db >= 45.0) || non_finite > 0;
            }
            // ONR_VALIDATE_DUMP=<prefix>: every frame's output, rgba16f rows, as <prefix><frame>.raw (as the D3D12 validator)
            if (const char* dp = getenv("ONR_VALIDATE_DUMP")) {
                char fn[512];
                snprintf(fn, sizeof fn, "%s%04d.raw", dp, f);
                if (FILE* df = fopen(fn, "wb")) fwrite(m, 2, size_t(OW) * OH * 4, df), fclose(df);
            }
        }
        if (no_ref) {
            printf("validated %d frames without reference (%s)\n", nframes, bad ? "non-finite detected" : "all finite");
        } else {
            printf("PSNR %.2f .. %.2f dB over %d frames%s\n", lo, hi, nframes, bad ? " (some below 45 dB)" : "");
        }
        if (const char* lp = getenv("ONR_VALIDATE_LOOP")) {
            rec_ms = 0, rec_n = 0;
            for (int i = 0, k = atoi(lp); i < k; ++i) run_frame(nframes - 1, false);
            api.GetInfo(ctx, &info);
            if (info.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("runtime failed: ") + info.message);
            if (getenv("ONR_VALIDATE_FAST") && get_fast && get_fast(ctx) == 3)
                throw std::runtime_error("fast mode failed (GetFastMode=3)");
            printf("loop of %s frames: GPU %.2f ms (average of the last 64: %.2f ms); RecordVk on the command buffer, host timestamps: %.3f ms mean\n",
                   lp, info.gpu_ms_last, info.gpu_ms_average, rec_n ? rec_ms / rec_n : 0.0);
        }
        if (const char* churn = getenv("ONR_VALIDATE_VK_CHURN"); churn && second && made.load() == 1) {
            for (int k = 0, n = atoi(churn); k < n; ++k) {
                // the small feature released with its last frame recorded, submitted after the release
                record_second(0);
                api.Destroy(ctx2);
                ctx2 = nullptr;
                made = 0;
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cb2;
                vk_check(vkQueueSubmit(qc, 1, &si, fence2), "vkQueueSubmit (compute)");
                vk_check(vkWaitForFences(dev, 1, &fence2, VK_TRUE, 30ull * 1000 * 1000 * 1000), "vkWaitForFences (released feature)");
                vkResetFences(dev, 1, &fence2);
                vkDeviceWaitIdle(dev);
                vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer");
                if (note_vk_reset) note_vk_reset(cb2);
                vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer");
                if (note_vk_reset) note_vk_reset(cb);
                api.Destroy(ctx);
                ctx = nullptr;
                const bool alt = (k & 1) == 0;
                cw = alt ? 1129 : RW, chh = alt ? 635 : RH;
                if (OW2 < 960) {
                    sw2 = alt ? 376 : RW2, sh2 = alt ? 211 : RH2;
                } else {
                    sw2 = alt ? ((RW2 * 85 / 100) & ~1u) : RW2, sh2 = alt ? ((RH2 * 85 / 100) & ~1u) : RH2;
                }
                const uint32_t out2_w = (OW2 >= 960) ? OW2 : (sw2 * 3 / 2);
                const uint32_t out2_h = (OW2 >= 960) ? OH2 : (sh2 * 3 / 2);
                OnrRrCreateInfo c1 = ci;
                c1.max_render_width = cw, c1.max_render_height = chh;
                if (api.Create(&c1, &ctx)) {
                    api.GetLastError(err, sizeof err);
                    throw std::runtime_error(std::string("Create (churn): ") + err);
                }
                maker = std::thread([&] {
                    OnrRrCreateInfo c2 = ci;
                    c2.max_render_width = sw2, c2.max_render_height = sh2, c2.output_width = out2_w, c2.output_height = out2_h;
                    if (api.Create(&c2, &ctx2)) {
                        char e2[512] = {};
                        api.GetLastError(e2, sizeof e2);
                        made_err = e2;
                        made = -1;
                    } else {
                        made = 1;
                    }
                });
                const int f0 = frames2;
                const auto c0 = std::chrono::steady_clock::now();
                OnrRrInfo a{sizeof a}, b{sizeof b};
                for (int i = 0;; ++i) {
                    run_frame(i % nframes, false);
                    if (made.load() < 0) break;
                    if (made.load() == 1) {
                        api.GetInfo(ctx, &a);
                        api.GetInfo(ctx2, &b);
                        if (a.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("churn: primary runtime failed: ") + a.message);
                        if (b.state == ONR_RR_STATE_FAILED) throw std::runtime_error(std::string("churn: secondary runtime failed: ") + b.message);
                        const bool small = !expect_second_network;
                        if (a.frames >= 120 && (small ? frames2 - f0 >= 120 : b.frames >= 120)) break;
                    }
                    if (std::chrono::steady_clock::now() - c0 > std::chrono::minutes(2)) throw std::runtime_error("churn: networks not running after 2 minutes");
                }
                maker.join();
                if (made.load() < 0) throw std::runtime_error("Create (churn, second feature): " + made_err);
                printf("churn %d: %ux%u and %ux%u -> %ux%u, %d frames of both, network frames %u / %u, GPU %.2f / %.2f ms\n",
                       k + 1, cw, chh, sw2, sh2, out2_w, out2_h, frames2 - f0, a.frames, b.frames, a.gpu_ms_last, b.gpu_ms_last);
            }
        }
        if (second) {
            OnrRrInfo i2{sizeof i2};
            api.GetInfo(ctx2, &i2);
            printf("second feature: %d frames recorded beside the first, %u network frames, state %u, GPU %.2f ms\n", frames2, i2.frames, i2.state,
                   i2.gpu_ms_last);
        }
        // the device idle before Destroy, as the host promises
        vkDeviceWaitIdle(dev);
        vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer");
        if (note_vk_reset) note_vk_reset(cb);
        if (second) {
            vk_check(vkResetCommandBuffer(cb2, 0), "vkResetCommandBuffer");
            if (note_vk_reset) note_vk_reset(cb2);
        }
        api.Destroy(ctx);
        if (ctx2) api.Destroy(ctx2);
        if (second) {
            vkDestroyFence(dev, fence2, nullptr);
            if (note_vk_pool_destroyed) note_vk_pool_destroyed(dev, reinterpret_cast<void*>(pool2));
            vkDestroyCommandPool(dev, pool2, nullptr);
            for (auto& t : tex2) vkDestroyImageView(dev, t.view, nullptr), vkDestroyImage(dev, t.img, nullptr), vkFreeMemory(dev, t.mem, nullptr);
            vkDestroyImageView(dev, out2.view, nullptr), vkDestroyImage(dev, out2.img, nullptr), vkFreeMemory(dev, out2.mem, nullptr);
        }
        vkDestroyQueryPool(dev, qp, nullptr);
        vkDestroyFence(dev, fence, nullptr);
        if (note_vk_pool_destroyed) note_vk_pool_destroyed(dev, reinterpret_cast<void*>(pool));
        vkDestroyCommandPool(dev, pool, nullptr);
        for (auto* b : {&up, &rb, &lsrc, &ldst})
            if (b->buf) vkDestroyBuffer(dev, b->buf, nullptr), vkFreeMemory(dev, b->mem, nullptr);
        for (auto& t : tex) vkDestroyImageView(dev, t.view, nullptr), vkDestroyImage(dev, t.img, nullptr), vkFreeMemory(dev, t.mem, nullptr);
        vkDestroyImageView(dev, out.view, nullptr), vkDestroyImage(dev, out.img, nullptr), vkFreeMemory(dev, out.mem, nullptr);
        if (note_vk_dev_destroyed) note_vk_dev_destroyed(dev);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        printf("ERROR: %s\n", e.what());
        return 1;
    }
}
