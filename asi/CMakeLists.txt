# SPDX-License-Identifier: GPL-3.0-or-later
# openrr-amd.asi with MSVC: TheAutomatic's OptiScaler plugin (asi/src) with the runtime and the GPU engine built in
# (ONR_RR_STATIC). Added by gpu/CMakeLists.txt with -DONR_ASI=ON; output <build>/stage-asi, to copy beside OptiScaler.dll:
# plugins/openrr-amd.asi, openrr-amd.ini and openrr-amd/ (kernels, menu texts).
# asi/build/build_asi.sh is the MinGW build of the same plugin.
set(ASI ${CMAKE_CURRENT_LIST_DIR})
set(RT ${CMAKE_CURRENT_LIST_DIR}/../runtime)
set(GPU ${CMAKE_CURRENT_LIST_DIR}/../gpu)
set(ASI_STAGE ${CMAKE_BINARY_DIR}/stage-asi)
enable_language(C RC)

set(MINHOOK ${ASI}/third_party/minhook)
add_library(asi_deps STATIC ${MINHOOK}/src/hook.c ${MINHOOK}/src/trampoline.c ${MINHOOK}/src/buffer.c ${MINHOOK}/src/hde/hde64.c)
target_include_directories(asi_deps PUBLIC ${MINHOOK}/include PRIVATE ${MINHOOK}/src)
target_link_libraries(asi_deps PUBLIC Vulkan::Headers)

set(ASI_SRC ${ASI}/src/rr_asi_main.cpp ${ASI}/src/rr_opti_plugin.cpp ${ASI}/src/rr_pe_control.cpp ${ASI}/src/rr_pe_config.cpp
    ${ASI}/src/rr_pe_vkdevice.cpp ${ASI}/src/rr_pe_d3d12split.cpp ${ASI}/src/rr_pe_log.cpp ${ASI}/src/rr_pe_crash.cpp
    ${ASI}/src/rr_vk_delayload.cpp ${ASI}/src/version.rc)
set(ASI_RT ${RT}/src/runtime.cpp ${RT}/src/vk_host.cpp
    ${GPU}/src/vk.cpp ${GPU}/src/d3d12.cpp ${GPU}/src/kernels.cpp ${GPU}/src/weights.cpp ${GPU}/src/engine.cpp)
add_library(openrr_asi SHARED ${ASI_SRC} ${ASI_RT} ${ASI}/openrr-amd.def)
target_include_directories(openrr_asi PRIVATE ${GPU}/include ${GPU}/src ${RT}/include ${RT}/src ${ASI}/src
    ${CMAKE_BINARY_DIR}/gen)
target_compile_definitions(openrr_asi PRIVATE ONR_RR_BUILDING ONR_RR_STATIC
    OPENRR_BUILD_STAMP="msvc" ONR_LT_DEEP="2,4,2,4" NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(openrr_asi PRIVATE $<$<COMPILE_LANGUAGE:CXX,C>:/W3 /permissive- /utf-8 /bigobj>)
target_link_libraries(openrr_asi PRIVATE asi_deps Vulkan::Vulkan d3d12 dxgi gdi32 ole32 bcrypt version shell32 delayimp)
target_link_options(openrr_asi PRIVATE /DELAYLOAD:vulkan-1.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll)
add_dependencies(openrr_asi rt_nop)
set_target_properties(openrr_asi PROPERTIES OUTPUT_NAME openrr-amd SUFFIX ".asi"
    RUNTIME_OUTPUT_DIRECTORY ${ASI_STAGE}/plugins RUNTIME_OUTPUT_DIRECTORY_RELEASE ${ASI_STAGE}/plugins
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib-asi)

# the plugin's folder beside OptiScaler: the default kernels (and, from an ONR_ACO_SET build, shaders-aco), the menu texts
add_custom_target(asi_stage
    COMMAND ${CMAKE_COMMAND} -E make_directory ${ASI_STAGE}/openrr-amd/shaders ${ASI_STAGE}/openrr-amd/lang/fonts
    COMMAND ${CMAKE_COMMAND} -E copy ${RUNTIME_SPVS} ${LITE_SPVS} ${ASI_STAGE}/openrr-amd/shaders
    COMMAND ${CMAKE_COMMAND} -E copy ${ASI}/openrr-amd.ini ${ASI_STAGE}
    COMMAND ${CMAKE_COMMAND} -E copy ${ASI}/lang/zh-CN.txt ${ASI}/lang/ja.txt ${ASI}/lang/ko.txt ${ASI}/lang/English.txt ${ASI_STAGE}/openrr-amd/lang
    COMMAND ${CMAKE_COMMAND} -E copy ${ASI}/lang/fonts/README.txt ${ASI}/lang/fonts/Noto-CJK-LICENSE.txt ${ASI_STAGE}/openrr-amd/lang/fonts
    DEPENDS openrr_asi shaders VERBATIM)

# the plugin's unit test that needs no game (test_asi_units.cpp needs the MinGW build's objects)
add_executable(asi_test_pal_binary ${ASI}/tests/test_pal_binary.cpp)
target_include_directories(asi_test_pal_binary PRIVATE ${ASI}/src ${GPU}/include ${GPU}/src ${RT}/include ${MINHOOK}/include)
target_compile_definitions(asi_test_pal_binary PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(asi_test_pal_binary PRIVATE /permissive- /utf-8)
target_link_libraries(asi_test_pal_binary PRIVATE asi_deps d3d12 dxgi ole32)
set_target_properties(asi_test_pal_binary PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/asi-tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/asi-tests)
# test_config_reload: openrr-amd.ini edited with the game open
add_executable(asi_test_config_reload ${ASI}/tests/test_config_reload.cpp ${ASI}/src/rr_pe_config.cpp)
target_include_directories(asi_test_config_reload PRIVATE ${ASI}/src)
target_compile_definitions(asi_test_config_reload PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(asi_test_config_reload PRIVATE /permissive- /utf-8)
set_target_properties(asi_test_config_reload PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/asi-tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/asi-tests)
# test_provider: openrr-amd.asi driven as OptiScaler's provider (needs the stage folder and nvngx_dlssd.dll, see the file)
add_executable(asi_test_provider ${ASI}/tests/test_provider.cpp)
target_include_directories(asi_test_provider PRIVATE ${ASI}/src)
target_compile_definitions(asi_test_provider PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(asi_test_provider PRIVATE /permissive- /utf-8)
target_link_libraries(asi_test_provider PRIVATE d3d12 dxgi)
set_target_properties(asi_test_provider PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/asi-tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/asi-tests)
# test_mochi_hook: the legacy path's hook through dlssnr-amd.asi's MinHook relay, with a second module (TEST_NR_DLL)
add_executable(asi_test_mochi_hook ${ASI}/tests/test_mochi_hook.cpp)
target_include_directories(asi_test_mochi_hook PRIVATE ${ASI}/src ${MINHOOK}/include)
target_compile_options(asi_test_mochi_hook PRIVATE /permissive- /utf-8)
target_link_libraries(asi_test_mochi_hook PRIVATE asi_deps)
set_target_properties(asi_test_mochi_hook PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/asi-tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/asi-tests)
add_library(asi_test_nr_hook SHARED ${ASI}/tests/test_mochi_hook.cpp ${MINHOOK}/src/hook.c ${MINHOOK}/src/trampoline.c
    ${MINHOOK}/src/buffer.c ${MINHOOK}/src/hde/hde64.c)
target_include_directories(asi_test_nr_hook PRIVATE ${ASI}/src ${MINHOOK}/include ${MINHOOK}/src)
target_compile_definitions(asi_test_nr_hook PRIVATE TEST_NR_DLL)
set_target_properties(asi_test_nr_hook PROPERTIES OUTPUT_NAME test_nr_hook RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/asi-tests
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/asi-tests)
add_dependencies(asi_test_mochi_hook asi_test_nr_hook)
