// SPDX-License-Identifier: MIT
// Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace openrr::pe {

struct Config {
    bool enabled = true;
    std::string backend = "auto";                  // auto, d3d12, vulkan
    uint32_t compiler = 0;                         // OnrRrCreateInfo.compiler: 0 auto (ACO on D3D12), 1 ACO, 2 LLPC
    std::string coexist_split = "auto";            // auto, off
    int mode = 1;                                  // OnrRrSetFastMode: 0 legacy, 1 new, 2 experimental
    std::string vk_input_layout = "shader_read";   // shader_read, general
    std::optional<bool> hardware_depth = std::nullopt; // nullopt = auto, true = HW, false = linear

    bool use_disocclusion_mask = true;
    bool invert_disocclusion_mask = false;
    bool clamp_disocclusion_mask = true;
    float disocclusion_mask_scale = 1.0f;
    bool use_sss_guide = true;
    bool use_responsivity_mask = false;
    bool use_color_before_transparency = false;
    bool use_depth_of_field_guide = false;
    bool use_reflection_motion_vectors = false;
    bool use_layer_opacity_and_motion = false;

    // Hidden [Debug] offline diagnostic frame capture (disabled by default; zero overhead when off)
    bool capture_enabled = false;
    std::string capture_dir;     // empty or "auto" -> %LOCALAPPDATA%\OpenRR\captures\<ExeName>
    int capture_frames = 16;     // clamped to [1, 60] (16 for bug reports, 36 for training clips)
    int capture_ref = 1;         // clamped to [0, 2] (0=inputs only, 1=first+last ref, 2=all ref)
};

int network_mode_level(const std::string& value);

// Ensure openrr-amd.ini exists in folder (writes default template if missing).
void restore_ini(const std::string& folder);

// Read openrr-amd.ini (cached by (mtime, size) and polled at most every 500 ms; force reload via touch_config()).
Config load_config_file(const std::string& path);
Config current_config();
void touch_config();
// Refresh cached config and (mtime, size) stamp after an internal UI save so self-writes never log an external reload.
void notify_internal_save(const std::string& path);

} // namespace openrr::pe
