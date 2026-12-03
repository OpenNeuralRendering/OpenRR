// SPDX-License-Identifier: GPL-3.0-or-later
// MSVC build: vulkan-1.dll is delay-loaded (/DELAYLOAD), so there is no table of entry points to fill; the MinGW build
// gets these from asi/build/vulkan_lazy.sh. The device-direct path of rr_vk_use_loader is for vkd3d-proton only.
extern "C" void rr_vk_load(void) {}
extern "C" void rr_vk_use_loader(int) {}
extern "C" const char* rr_vk_source = "vulkan-1.dll (delay-loaded)";
extern "C" int rr_vk_missing = 0;
extern "C" const char* rr_vk_first_missing = "";
