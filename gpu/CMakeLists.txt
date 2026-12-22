# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.24)
project(opennr_rr LANGUAGES CXX)
# A game may load its own older msvcp140.dll first (Alan Wake 2 ships 14.34): without this, std::mutex from a newer
# toolset faults in mtx_do_lock on its first lock. OptiScaler builds with the same define.
add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
find_package(Vulkan REQUIRED)

find_program(GLSLANG glslangValidator HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
# ONR_ACO_SET: TheAutomatic's kernels (gpu/shaders-aco, his fastmode-aco.cmake) for the offline ACO records on RX 9000; the
# stage of that build ships as opennr-rr\shaders-aco. Off: the default set (gpu/shaders), compiled by the driver (LLPC).
option(ONR_ACO_SET "build the ACO kernel set (gpu/shaders-aco)" OFF)
# ONR_RADV: the same set for Linux, compiled from its SPIR-V by RADV; its stage ships as opennr-rr\shaders-radv.
option(ONR_RADV "build the ACO kernel set for RADV (shaders-radv)" OFF)
if(ONR_RADV)
    set(ONR_ACO_SET ON)
endif()
if(ONR_ACO_SET)
    set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders-aco)
else()
    set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
endif()
file(GLOB SHADERS CONFIGURE_DEPENDS ${SHADER_SRC}/*.comp)
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS ${SHADER_SRC}/include/*.glsl)
set(SPV_DIR ${CMAKE_BINARY_DIR}/shaders)
set(SPVS)
# what OpenNrRrRuntime.dll loads (fast mode only); the other kernels (k8, _x, _e, probes) stay for the harness
file(STRINGS ${SHADER_SRC}.list PLAIN_RUNTIME_SHADERS REGEX "^[A-Za-z0-9_]+$")
set(RUNTIME_SPVS)
foreach(n ${PLAIN_RUNTIME_SHADERS})
    list(APPEND RUNTIME_SPVS ${SPV_DIR}/${n}.spv)
endforeach()
set(FLOW_KERNELS enc_stage_96_128_128 enc_stage_128_128_160 enc_stage_160_256_160 enc_stage_160_256_0 dec_up_160_256_160
    dec_dfn_160_256 dec_up_128_128_160 dec_dfn_128_128 dec_up_96_128_128 dec_dfn_96_128)
# the user's "Fast mode" (docs/FASE24-FASTMODE.md): each listed kernel again with these defines, suffix _lt beside the file
# it replaces. Engine::set_lite loads whichever exist, so removing a file from the stage stops the ladder at that cut.
if(ONR_ACO_SET)
    include(${CMAKE_CURRENT_SOURCE_DIR}/fastmode-aco.cmake)
else()
    include(${CMAKE_CURRENT_SOURCE_DIR}/fastmode.cmake)
endif()
# every kernel without FP8 products (RX 7000 probe, tools/rdna3probe): FP8QV off, LT_UP8 / LT_MI8 left out of the modes
option(ONR_FP16_ONLY "kernels without FP8 cooperative matrices" OFF)
# RX 7000 / RDNA 3.5 (shaders/include/onr_frag.glsl): single fragment elements moved in RDNA3's register layout
# (ONR_GFX11), or through the LDS on any layout (ONR_LDS_COPY, the reference); both FP16 only
option(ONR_GFX11 "kernels for RDNA3's fragment layout" OFF)
# the same for Mesa's RADV (include/onr_aco.glsl), same products and order; its stage ships as opennr-rr\shaders-gfx11-radv
option(ONR_GFX11_RADV "the RDNA3 kernels for RADV" OFF)
if(ONR_GFX11_RADV)
    set(ONR_GFX11 ON)
endif()
option(ONR_LDS_COPY "kernels that move single fragment elements through the LDS" OFF)
set(GLSL_EXTRA)
# ONR_RADV in the kernels: the sigmoid clamp, the per-row history bounds, the SG_SYNC and the constant-index selftest.
# On D3D12 too since the records were captured again from this form (asi/build/mesa/WSL.md)
if(ONR_ACO_SET)
    list(APPEND GLSL_EXTRA -DONR_RADV=1)
endif()
if(ONR_GFX11)
    set(ONR_FP16_ONLY ON)
    list(APPEND GLSL_EXTRA -DONR_GFX11=1)
    if(ONR_GFX11_RADV)
        list(APPEND GLSL_EXTRA -DONR_ACO_LD=1)
    endif()
elseif(ONR_LDS_COPY)
    set(ONR_FP16_ONLY ON)
    list(APPEND GLSL_EXTRA -DLDS_COPY=1)
endif()
# RX 7000 sets: two subgroups per row tile from this C up (onr_block.glsl SPLIT_C, 160 when empty)
set(ONR_SPLIT_C "" CACHE STRING "first C with two subgroups per row tile")
if(ONR_SPLIT_C)
    list(APPEND GLSL_EXTRA -DSPLIT_C=${ONR_SPLIT_C})
endif()
if(ONR_FP16_ONLY)
    list(APPEND GLSL_EXTRA -DFP8QV=0)
    get_cmake_property(vars VARIABLES)
    foreach(v ${vars})
        if(v MATCHES "^L[TX]_DEFS_")
            list(REMOVE_ITEM ${v} LT_UP8=1 LT_MI8=1 LT_MLP8=1 LT_MRG8=1 LT_EMB8=1 LT_QV8=1 LT_DFN8=1 LT_E8RAW=1 LT_VO8=1 LT_W1A8=1 LT_PV8=1 FP8QV=1 LT_W2_QK8=1 LT_W2_SYM=2 LT_W2_WOUT8=1 LT_W4_WOUT8=1 LT_XOUT_F32=1 W2_96UP=1 LT_ATTR_RCP=1 LT_POST_EXPO=1 LT_ATTR_E8=1 LT_ATTR_K32=1 LT_EMB_K32=1)
        endif()
    endforeach()
endif()
option(ONR_F_SYM "LT_SYM in the Legacy C = 32 kernels: the same output bits with fewer products" ON)
function(lite_spv out_name src)
    set(spvl ${SPV_DIR}/${out_name}${LITE_SUFFIX}.spv)
    add_custom_command(OUTPUT ${spvl}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
        COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} ${ARGN} -I${SHADER_SRC}/include -o ${spvl} ${src}
        DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
    set(LITE_SPVS ${LITE_SPVS} ${spvl} PARENT_SCOPE)
endfunction()
set(LITE_SUFFIX _lt)
foreach(src ${SHADERS})
    get_filename_component(name ${src} NAME_WE)
    if(DEFINED LX_DEFS_${name})
        set(lxd)
        foreach(x ${LX_DEFS_${name}})
            list(APPEND lxd -D${x})
        endforeach()
        set(LITE_SUFFIX _lx)
        if(name STREQUAL "enc0_attr")
            lite_spv(enc0_attr_f ${src} -DENC_F32=1 ${lxd})
            lite_spv(enc0_attr_f_w ${src} -DENC_F32=1 -DATTR_WIDE=1 ${lxd})
            lite_spv(d3d_enc0_attr_f ${src} -DD3D_GUIDES=1 -DENC_F32=1 ${lxd})
            lite_spv(d3d_enc0_attr_f_w ${src} -DD3D_GUIDES=1 -DENC_F32=1 -DATTR_WIDE=1 ${lxd})
        else()
            lite_spv(${name}_f ${src} -DENC_F32=1 ${lxd})
            if(name STREQUAL "enc0_stage_32_64")
                lite_spv(${name}_f_w ${src} -DENC_F32=1 -DATTR_WIDE=1 ${lxd})
                if(ONR_ACO_SET)   # the K = 32 reset path belongs to the ACO set
                    lite_spv(${name}_k32_f ${src} -DENC_F32=1 ${lxd} -DLT_EMB_K32=1)
                endif()
            endif()
        endif()
        set(LITE_SUFFIX _lt)
    endif()
    if(DEFINED LT_DEFS_${name})
        set(ltd)
        foreach(x ${LT_DEFS_${name}})
            list(APPEND ltd -D${x})
        endforeach()
        if(name STREQUAL "enc0_attr")
            lite_spv(enc0_attr_f ${src} -DENC_F32=1 ${ltd})
            lite_spv(enc0_attr_f_w ${src} -DENC_F32=1 -DATTR_WIDE=1 ${ltd})
            lite_spv(d3d_enc0_attr_f ${src} -DD3D_GUIDES=1 -DENC_F32=1 ${ltd})
            lite_spv(d3d_enc0_attr_f_w ${src} -DD3D_GUIDES=1 -DENC_F32=1 -DATTR_WIDE=1 ${ltd})
        elseif(name STREQUAL "dfn_export" OR name STREQUAL "dfn_import")
            lite_spv(${name} ${src} ${ltd})
        elseif(name STREQUAL "pooled_history2")
            lite_spv(pooled_history2 ${src} ${ltd})
        elseif(name STREQUAL "downsample")
            lite_spv(downsample ${src} ${ltd})
            lite_spv(d3d_downsample ${src} -DD3D_TEX=1 -DD3D_UAV=1 ${ltd})
        elseif(name STREQUAL "downsample_tl")
            lite_spv(downsample_tl ${src} ${ltd})
            lite_spv(d3d_downsample_tl ${src} -DD3D_TEX=1 -DD3D_UAV=1 ${ltd})
        else()
            lite_spv(${name}_f ${src} -DENC_F32=1 ${ltd})
            if(name STREQUAL "enc0_stage_32_64")
                lite_spv(${name}_f_w ${src} -DENC_F32=1 -DATTR_WIDE=1 ${ltd})
                if(ONR_ACO_SET)   # the K = 32 reset path belongs to the ACO set
                    lite_spv(${name}_k32_f ${src} -DENC_F32=1 ${ltd} -DLT_EMB_K32=1)
                endif()
            endif()
            if(name IN_LIST F8_KERNELS AND NOT ONR_GFX11)
                set(LITE_SUFFIX _l8)
                lite_spv(${name}_f ${src} -DENC_F32=1 ${ltd} -DLT_F8MLP=1 -DLT_F8G16=1)
                set(LITE_SUFFIX _lt)
            endif()
            list(FIND FLOW_KERNELS ${name} slot)
            if(slot GREATER_EQUAL 0)
                if(slot GREATER 0)
                    set(fw 1)
                else()
                    set(fw 0)
                endif()
                lite_spv(${name}_fl ${src} -DENC_F32=1 -DFLOW=1 -DFLOW_SLOT=${slot} -DFLOW_WAIT=${fw} ${ltd})
            endif()
        endif()
    endif()
    set(spv ${SPV_DIR}/${name}.spv)
    add_custom_command(OUTPUT ${spv}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
        COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -I${SHADER_SRC}/include -o ${spv} ${src}
        DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
    list(APPEND SPVS ${spv})
    # k8 network kernels also built with the exact scalar P.V chain (ENC_PVX), suffix _x
    if(name MATCHES "^(enc_block_.*_k8|enc_stage_|enc0_stage_|dec_)")
        set(spvx ${SPV_DIR}/${name}_x.spv)
        add_custom_command(OUTPUT ${spvx}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_PVX=1 -I${SHADER_SRC}/include -o ${spvx} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvx})
        # and with every product as the exact scalar HMMA chain (ENC_EXACT, validation only), suffix _e
        set(spve ${SPV_DIR}/${name}_e.spv)
        add_custom_command(OUTPUT ${spve}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_EXACT=1 -I${SHADER_SRC}/include -o ${spve} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spve})
        # and the fast variant: fp32 accumulation over the whole K of each product (ENC_F32), suffix _f
        # ONR_F_SYM: LT_SYM in the Legacy kernels of the C = 32 levels too (onr_w1_head.glsl). Same output bits (72 of 72
        # frames against 0.1.4), fewer products: 0.02 ms off the frame at Performance 1080p, 0.055 at Quality, 0.10 at 1440p
        set(fsym)
        if(ONR_F_SYM AND name MATCHES "^(enc0_stage_32_64|dec_up_32_64_64|dec_head_32_64)$")
            set(fsym -DLT_SYM=1)
        endif()
        set(spvf ${SPV_DIR}/${name}_f.spv)
        add_custom_command(OUTPUT ${spvf}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_F32=1 ${fsym} -I${SHADER_SRC}/include -o ${spvf} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvf})
        if(NOT name MATCHES "^enc_block_")
            list(APPEND RUNTIME_SPVS ${spvf})
        endif()
        # the small levels in order (enc2 .. dec2_1): the fast variant without barriers between them, row flags (FLOW,
        # onr_flow.glsl), slot = position, every one but enc2 waits on the previous; suffix _fl
        list(FIND FLOW_KERNELS ${name} slot)
        if(slot GREATER_EQUAL 0)
            if(slot GREATER 0)
                set(fw 1)
            else()
                set(fw 0)
            endif()
            set(spvl ${SPV_DIR}/${name}_fl.spv)
            add_custom_command(OUTPUT ${spvl}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
                COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_F32=1 -DFLOW=1 -DFLOW_SLOT=${slot} -DFLOW_WAIT=${fw} -I${SHADER_SRC}/include -o ${spvl} ${src}
                DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
            list(APPEND SPVS ${spvl})
            list(APPEND RUNTIME_SPVS ${spvl})
        endif()
    endif()
    # the D3D12 path's ingest / pack / downsample, reading and writing the game's textures through set 0 (d3d_ prefix: built
    # with the descriptor layout of Device::pipeline_elf)
    if(name MATCHES "^(ingest|pack|downsample|downsample_tl)$")
        set(spvd ${SPV_DIR}/d3d_${name}.spv)
        add_custom_command(OUTPUT ${spvd}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DD3D_TEX=1 -DD3D_UAV=1 -I${SHADER_SRC}/include -o ${spvd} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvd})
        list(APPEND RUNTIME_SPVS ${spvd})
    endif()
    # the D3D12 path's exposure and fast enc0_attr reading the game's guides through set 0 (no ingest for them)
    if(name STREQUAL "ae" OR name STREQUAL "enc0_attr")
        if(name STREQUAL "ae")
            set(spvd ${SPV_DIR}/d3d_ae.spv)
        else()
            set(spvd ${SPV_DIR}/d3d_enc0_attr_f.spv)
        endif()
        add_custom_command(OUTPUT ${spvd}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DD3D_GUIDES=1 -DENC_F32=1 -I${SHADER_SRC}/include -o ${spvd} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvd})
        list(APPEND RUNTIME_SPVS ${spvd})
    endif()
    # kernels outside the network with a fast variant too (_f: not bit-exact to the reference filtering)
    if(name MATCHES "^(enc0_attr|post|post_dlt)$")
        set(spvf ${SPV_DIR}/${name}_f.spv)
        add_custom_command(OUTPUT ${spvf}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_F32=1 -I${SHADER_SRC}/include -o ${spvf} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvf})
        list(APPEND RUNTIME_SPVS ${spvf})
    endif()
    # the fast enc0 halves with the 64-byte attribute record (ATTR_WIDE, suffix _f_w): a frame with a depth of field
    # guide or a responsivity mask, whose attributes 32 / 33 the 48-byte record has no room for
    if(name MATCHES "^(enc0_attr|enc0_stage_32_64)$")
        set(fsymw)
        if(ONR_F_SYM AND name STREQUAL "enc0_stage_32_64")
            set(fsymw -DLT_SYM=1)
        endif()
        set(spvw ${SPV_DIR}/${name}_f_w.spv)
        add_custom_command(OUTPUT ${spvw}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
            COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DENC_F32=1 -DATTR_WIDE=1 ${fsymw} -I${SHADER_SRC}/include -o ${spvw} ${src}
            DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
        list(APPEND SPVS ${spvw})
        list(APPEND RUNTIME_SPVS ${spvw})
        if(name STREQUAL "enc0_attr")
            set(spvw ${SPV_DIR}/d3d_enc0_attr_f_w.spv)
            add_custom_command(OUTPUT ${spvw}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_DIR}
                COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${GLSL_EXTRA} -DD3D_GUIDES=1 -DENC_F32=1 -DATTR_WIDE=1 -I${SHADER_SRC}/include -o ${spvw} ${src}
                DEPENDS ${src} ${SHADER_INCLUDES} VERBATIM)
            list(APPEND SPVS ${spvw})
            list(APPEND RUNTIME_SPVS ${spvw})
        endif()
    endif()
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPVS} ${LITE_SPVS})
# no kernel may mix saturating and plain FP8 conversions: LLPC misplaces the MODE.FP16_OVFL writes of such a kernel
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_command(TARGET shaders POST_BUILD
    COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/../tools/fp8_mix_check.py ${SPV_DIR} VERBATIM)

# the DXIL half of every ELF pipeline (src/d3d12.cpp), built into the library
find_program(DXC dxc HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(NOP_INC ${CMAKE_BINARY_DIR}/gen/nop_cs.inc)
add_custom_command(OUTPUT ${NOP_INC}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/gen
    COMMAND ${DXC} -T cs_6_0 -E main -Qstrip_reflect -Qstrip_debug -Fo ${CMAKE_BINARY_DIR}/gen/nop_cs.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/nop.hlsl
    COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_BINARY_DIR}/gen/nop_cs.cso -DOUT=${NOP_INC} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin2inc.cmake
    DEPENDS shaders/nop.hlsl cmake/bin2inc.cmake VERBATIM)
add_custom_target(rt_nop DEPENDS ${NOP_INC})

add_library(opennr_rr STATIC src/vk.cpp src/d3d12.cpp src/kernels.cpp src/weights.cpp src/engine.cpp)
target_include_directories(opennr_rr PUBLIC include PRIVATE ${CMAKE_BINARY_DIR}/gen)
if(LT_ENGINE_DEEP)
    target_compile_definitions(opennr_rr PRIVATE ONR_LT_DEEP="${LT_ENGINE_DEEP}")
endif()
target_link_libraries(opennr_rr PUBLIC Vulkan::Vulkan d3d12 dxgi gdi32)
add_dependencies(opennr_rr shaders rt_nop)

file(GLOB HARNESS_SRC CONFIGURE_DEPENDS harness/*.cpp)
if(HARNESS_SRC)
    add_executable(opennr_rr_harness ${HARNESS_SRC})
    target_link_libraries(opennr_rr_harness PRIVATE opennr_rr d3d12 dxgi)
    target_compile_definitions(opennr_rr_harness PRIVATE ONR_SPV_DIR="${SPV_DIR}")
    if(MSVC)
        target_compile_options(opennr_rr_harness PRIVATE /W4 /permissive-)
    endif()
endif()

if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    target_compile_options(opennr_rr PRIVATE /W4 /permissive-)
endif()

# runtime DLL (opennr_rr_api.h) and its D3D12 validation driver
add_library(OpenNrRrRuntime SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/src/runtime.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/src/vk_host.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/src/version.rc)
target_include_directories(OpenNrRrRuntime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include)
target_link_libraries(OpenNrRrRuntime PRIVATE opennr_rr d3d12)
if(MSVC)
    target_compile_options(OpenNrRrRuntime PRIVATE /W4 /permissive-)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/validate/main.cpp")
    add_executable(opennr_rr_validate ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/validate/main.cpp)
    target_include_directories(opennr_rr_validate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include)
    target_link_libraries(opennr_rr_validate PRIVATE d3d12 dxgi)
    if(MSVC)
        target_compile_options(opennr_rr_validate PRIVATE /W4 /permissive-)
    endif()
endif()
# and its Vulkan host driver (ABI 5): a device of its own made as a Vulkan game's, RecordVk on its command buffer
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/validate/vk_main.cpp")
    add_executable(opennr_rr_validate_vk ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/validate/vk_main.cpp)
    target_include_directories(opennr_rr_validate_vk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include)
    target_link_libraries(opennr_rr_validate_vk PRIVATE Vulkan::Vulkan)
    if(MSVC)
        target_compile_options(opennr_rr_validate_vk PRIVATE /W4 /permissive-)
    endif()
endif()

# what ships: the DLL and the kernels it loads, in <build>/stage (OpenNrRrRuntime.dll, opennr-rr/shaders/*.spv)
set(STAGE_DIR ${CMAKE_BINARY_DIR}/stage)
# the FLOW kernels (_fl, _fl_lt) stay in the build for ONR_RR_FLOW=1 measurements, out of the package
set(STAGE_SPVS ${RUNTIME_SPVS} ${LITE_SPVS})
list(FILTER STAGE_SPVS EXCLUDE REGEX "_fl(_lt)?\\.spv$")
add_custom_target(runtime_stage
    COMMAND ${CMAKE_COMMAND} -E rm -rf ${STAGE_DIR}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${STAGE_DIR}/opennr-rr/shaders
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:OpenNrRrRuntime> ${STAGE_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy ${STAGE_SPVS} ${STAGE_DIR}/opennr-rr/shaders
    DEPENDS OpenNrRrRuntime shaders VERBATIM)

# the OptiScaler plugin (any OptiScaler): openrr-amd.asi, MSVC build of asi/
option(ONR_ASI "build openrr-amd.asi" OFF)
if(ONR_ASI)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../asi/CMakeLists.txt)
endif()
