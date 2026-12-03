// SPDX-License-Identifier: GPL-3.0-or-later
// What the plugin needs of the NGX calling convention, written from the values and layouts a host passes at run time:
// result codes, the feature ids, the few structs the entry points receive, and the parameter block (a vtable of 17
// setters and getters, see rr_ngx_slots.hpp). Only the members the plugin reads or writes are named; the rest is
// padding of the right size. Parameter keys are the strings games pass. The parameter table layout is the one
// TheAutomatic's OpenRR-ASI and DLSSNR-AMD use (MIT, THIRD_PARTY.md).
#pragma once

#if defined(__GNUC__) && defined(__x86_64__)
#define RR_NGX_MSABI __attribute__((ms_abi))
#else
#define RR_NGX_MSABI
#endif

#include <cstddef>
#include <cstdint>

struct ID3D11Device;
struct ID3D11DeviceContext;
struct ID3D11Resource;
struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;
struct IDXGIAdapter;

using RrVkInstance = void*;
using RrVkPhysicalDevice = void*;
using RrVkDevice = void*;
using RrVkCommandBuffer = void*;

// result codes: 1 is success, failures carry 0xBAD in the top bits and a reason below
enum NgxResult : uint32_t {
    kNgxOk = 0x1,
    kNgxFail = 0xBAD00000,
    kNgxFailFeatureNotSupported = kNgxFail | 1,
    kNgxFailFeatureNotFound = kNgxFail | 4,
    kNgxFailInvalidParameter = kNgxFail | 5,
    kNgxFailNotInitialized = kNgxFail | 7,
    kNgxFailUnableToInitializeFeature = kNgxFail | 11,
    kNgxFailUnsupportedParameter = kNgxFail | 16,
};
constexpr bool ngx_failed(uint32_t r) { return (r & 0xFFF00000u) == kNgxFail; }
constexpr bool ngx_ok(uint32_t r) { return !ngx_failed(r); }

enum NgxFeature : int32_t {
    kNgxFeatureSuperSampling = 1,
    kNgxFeatureFrameGeneration = 11,
    kNgxFeatureRayReconstruction = 13,
};

using NgxVersion = uint32_t;
constexpr NgxVersion kNgxApiVersion = 0x15;

enum NgxEngine : int32_t { kNgxEngineUnreal = 1 };

// the quality the game asks the optimal-settings callback for
enum NgxQuality : int32_t {
    kNgxQualityMaxPerf = 0,
    kNgxQualityBalanced = 1,
    kNgxQualityMaxQuality = 2,
    kNgxQualityUltraPerformance = 3,
    kNgxQualityUltraQuality = 4,
    kNgxQualityDlaa = 5,
};

enum : int32_t { kNgxDlssModeDlssDlisp = 1 };
// creation flags the plugin looks at (bit 2: motion vectors include the jitter, bit 3: depth inverted)
enum : uint32_t { kNgxFlagMvJittered = 1u << 2, kNgxFlagDepthInverted = 1u << 3 };
enum : int32_t { kNgxRoughnessPacked = 1, kNgxDepthHw = 1 };

enum NgxSupport : int32_t { kNgxSupportSupported = 0, kNgxSupportAdapterUnsupported = 4, kNgxSupportNotImplemented = 16 };

struct NgxPaths {
    const wchar_t* const* list;
    uint32_t count;
};
// Init's common info: the DLL search paths first
struct NgxCommonInfo {
    NgxPaths paths;
    void* reserved;
    void* log_callback;
    int32_t log_level;
    bool log_only_callback;
};
struct NgxDiscoveryInfo {
    NgxVersion version;
    NgxFeature feature;
    alignas(8) uint8_t identifier[32];   // application id or project description, not read
    const wchar_t* data_path;
    const NgxCommonInfo* common;
};
static_assert(offsetof(NgxDiscoveryInfo, data_path) == 40 && offsetof(NgxDiscoveryInfo, common) == 48, "discovery layout");
struct NgxRequirement {
    NgxSupport supported;
    uint32_t min_arch;
    char min_os[255];
};

struct NgxHandle {
    uint32_t id;
};

struct NgxParams;

// the parameter block's table: MSVC lays out the overloaded Set / Get members in this order
struct NgxParamsVtbl {
    void (RR_NGX_MSABI* SetVoidPtr)(NgxParams*, const char*, void*);
    void (RR_NGX_MSABI* SetD3D12Resource)(NgxParams*, const char*, ID3D12Resource*);
    void (RR_NGX_MSABI* SetD3D11Resource)(NgxParams*, const char*, ID3D11Resource*);
    void (RR_NGX_MSABI* SetInt)(NgxParams*, const char*, int);
    void (RR_NGX_MSABI* SetUInt)(NgxParams*, const char*, unsigned int);
    void (RR_NGX_MSABI* SetDouble)(NgxParams*, const char*, double);
    void (RR_NGX_MSABI* SetFloat)(NgxParams*, const char*, float);
    void (RR_NGX_MSABI* SetULL)(NgxParams*, const char*, unsigned long long);
    NgxResult (RR_NGX_MSABI* GetVoidPtr)(const NgxParams*, const char*, void**);
    NgxResult (RR_NGX_MSABI* GetD3D12Resource)(const NgxParams*, const char*, ID3D12Resource**);
    NgxResult (RR_NGX_MSABI* GetD3D11Resource)(const NgxParams*, const char*, ID3D11Resource**);
    NgxResult (RR_NGX_MSABI* GetInt)(const NgxParams*, const char*, int*);
    NgxResult (RR_NGX_MSABI* GetUInt)(const NgxParams*, const char*, unsigned int*);
    NgxResult (RR_NGX_MSABI* GetDouble)(const NgxParams*, const char*, double*);
    NgxResult (RR_NGX_MSABI* GetFloat)(const NgxParams*, const char*, float*);
    NgxResult (RR_NGX_MSABI* GetULL)(const NgxParams*, const char*, unsigned long long*);
    void (RR_NGX_MSABI* Reset)(NgxParams*);
};

struct NgxParams {
    const NgxParamsVtbl* vtbl;

    void Set(const char* n, void* v)                { vtbl->SetVoidPtr(this, n, v); }
    void Set(const char* n, ID3D12Resource* v)      { vtbl->SetD3D12Resource(this, n, v); }
    void Set(const char* n, ID3D11Resource* v)      { vtbl->SetD3D11Resource(this, n, v); }
    void Set(const char* n, int v)                  { vtbl->SetInt(this, n, v); }
    void Set(const char* n, unsigned int v)         { vtbl->SetUInt(this, n, v); }
    void Set(const char* n, double v)               { vtbl->SetDouble(this, n, v); }
    void Set(const char* n, float v)                { vtbl->SetFloat(this, n, v); }
    void Set(const char* n, unsigned long long v)   { vtbl->SetULL(this, n, v); }

    NgxResult Get(const char* n, void** v) const               { return vtbl->GetVoidPtr(this, n, v); }
    NgxResult Get(const char* n, ID3D12Resource** v) const     { return vtbl->GetD3D12Resource(this, n, v); }
    NgxResult Get(const char* n, ID3D11Resource** v) const     { return vtbl->GetD3D11Resource(this, n, v); }
    NgxResult Get(const char* n, int* v) const                 { return vtbl->GetInt(this, n, v); }
    NgxResult Get(const char* n, unsigned int* v) const        { return vtbl->GetUInt(this, n, v); }
    NgxResult Get(const char* n, double* v) const              { return vtbl->GetDouble(this, n, v); }
    NgxResult Get(const char* n, float* v) const               { return vtbl->GetFloat(this, n, v); }
    NgxResult Get(const char* n, unsigned long long* v) const  { return vtbl->GetULL(this, n, v); }

    void Reset() { vtbl->Reset(this); }
};
static_assert(sizeof(NgxParams) == sizeof(void*), "the parameter block is a table pointer");
static_assert(sizeof(NgxParamsVtbl) == 17 * sizeof(void*), "eight setters, eight getters, Reset");

// a Vulkan resource as a Vulkan game passes it: an image view (kind 0) or a buffer (kind 1)
enum NgxVkKind : int32_t { kNgxVkImageView = 0, kNgxVkBuffer = 1 };
struct NgxVkView {
    void* view;
    void* image;
    struct { uint32_t aspect, base_mip, mips, base_layer, layers; } range;
    uint32_t format, width, height;
};
struct NgxVkResource {
    union {
        NgxVkView view;
        struct { void* buffer; uint32_t bytes; } buffer;
    } res;
    NgxVkKind kind;
    bool rw;
};
static_assert(sizeof(NgxVkView) == 48 && offsetof(NgxVkResource, kind) == 48, "Vulkan resource layout");

// parameter keys (the strings games pass)
namespace ngxkey {
constexpr const char width[] = "Width", height[] = "Height", outWidth[] = "OutWidth", outHeight[] = "OutHeight";
constexpr const char scale[] = "Scale", ssScaleFactor[] = "SuperSampling.ScaleFactor", perfQuality[] = "PerfQualityValue";
constexpr const char sizeInBytes[] = "SizeInBytes", dlssMode[] = "DLSSMode", reset[] = "Reset";
constexpr const char color[] = "Color", output[] = "Output", depth[] = "Depth", motionVectors[] = "MotionVectors";
constexpr const char jitterX[] = "Jitter.Offset.X", jitterY[] = "Jitter.Offset.Y", mvScaleX[] = "MV.Scale.X", mvScaleY[] = "MV.Scale.Y";
constexpr const char createFlags[] = "DLSS.Feature.Create.Flags";
constexpr const char normals[] = "GBuffer.Normals", roughness[] = "GBuffer.Roughness", specularMvec[] = "GBuffer.SpecularMvec";
constexpr const char diffuseAlbedo[] = "DLSS.Input.DiffuseAlbedo", specularAlbedo[] = "DLSS.Input.SpecularAlbedo";
constexpr const char colorX[] = "DLSS.Input.Color.Subrect.Base.X", colorY[] = "DLSS.Input.Color.Subrect.Base.Y";
constexpr const char outputX[] = "DLSS.Output.Subrect.Base.X", outputY[] = "DLSS.Output.Subrect.Base.Y";
constexpr const char depthX[] = "DLSS.Input.Depth.Subrect.Base.X", depthY[] = "DLSS.Input.Depth.Subrect.Base.Y";
constexpr const char mvX[] = "DLSS.Input.MV.Subrect.Base.X", mvY[] = "DLSS.Input.MV.Subrect.Base.Y";
constexpr const char diffuseAlbedoX[] = "DLSS.Input.DiffuseAlbedo.Subrect.Base.X", diffuseAlbedoY[] = "DLSS.Input.DiffuseAlbedo.Subrect.Base.Y";
constexpr const char specularAlbedoX[] = "DLSS.Input.SpecularAlbedo.Subrect.Base.X", specularAlbedoY[] = "DLSS.Input.SpecularAlbedo.Subrect.Base.Y";
constexpr const char normalsX[] = "DLSS.Input.Normals.Subrect.Base.X", normalsY[] = "DLSS.Input.Normals.Subrect.Base.Y";
constexpr const char roughnessX[] = "DLSS.Input.Roughness.Subrect.Base.X", roughnessY[] = "DLSS.Input.Roughness.Subrect.Base.Y";
constexpr const char renderW[] = "DLSS.Render.Subrect.Dimensions.Width", renderH[] = "DLSS.Render.Subrect.Dimensions.Height";
constexpr const char dynMaxW[] = "DLSS.Get.Dynamic.Max.Render.Width", dynMaxH[] = "DLSS.Get.Dynamic.Max.Render.Height";
constexpr const char dynMinW[] = "DLSS.Get.Dynamic.Min.Render.Width", dynMinH[] = "DLSS.Get.Dynamic.Min.Render.Height";
constexpr const char roughnessMode[] = "DLSS.Roughness.Mode", hwDepth[] = "DLSS.Use.HW.Depth";
constexpr const char worldToView[] = "WorldToViewMatrix", viewToClip[] = "ViewToClipMatrix";
constexpr const char specHitDist[] = "DLSSD.SpecularHitDistance";
constexpr const char specHitDistX[] = "DLSSD.SpecularHitDistance.Subrect.Base.X", specHitDistY[] = "DLSSD.SpecularHitDistance.Subrect.Base.Y";
constexpr const char specRayHit[] = "DLSSD.SpecularRayDirectionHitDistance";
constexpr const char specRayHitX[] = "DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.X";
constexpr const char specRayHitY[] = "DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.Y";
constexpr const char beforeParticles[] = "DLSSD.ColorBeforeParticles", beforeTransparency[] = "DLSSD.ColorBeforeTransparency";
constexpr const char beforeFog[] = "DLSSD.ColorBeforeFog", sssGuide[] = "DLSSD.ScreenSpaceSubsurfaceScatteringGuide";
constexpr const char dofGuide[] = "DLSSD.DepthOfFieldGuide";
constexpr const char rrAvailable[] = "SuperSamplingDenoising.Available";
constexpr const char rrNeedsDriver[] = "SuperSamplingDenoising.NeedsUpdatedDriver";
constexpr const char rrDriverMajor[] = "SuperSamplingDenoising.MinDriverVersionMajor";
constexpr const char rrDriverMinor[] = "SuperSamplingDenoising.MinDriverVersionMinor";
constexpr const char rrInitResult[] = "SuperSamplingDenoising.FeatureInitResult";
constexpr const char rrOptimalCallback[] = "DLSSDOptimalSettingsCallback", rrStatsCallback[] = "DLSSDGetStatsCallback";
// the short keys some builds use: '#' and the parameter's index
constexpr const char shortScale[] = "#\x0f", shortOutWidth[] = "#\x12", shortOutHeight[] = "#\x13";
constexpr const char shortSizeInBytes[] = "#\x30", shortDlssMode[] = "#\x41";
}  // namespace ngxkey
