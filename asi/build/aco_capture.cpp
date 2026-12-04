// SPDX-License-Identifier: MIT
// Compile only: use the runtime's exact feature chain and both pipeline layouts.
#include "opennr_rr/vk.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

static uint32_t parse_wave_size(const char* raw, const char* src) {
    if (!raw || !*raw) return 32u;
    if (std::strcmp(raw, "32") == 0) return 32u;
    if (std::strcmp(raw, "64") == 0) return 64u;
    throw std::runtime_error(std::string("unsupported wave size in ") + src + ": " + raw + " (expected 32 or 64)");
}

int main(int argc, char** argv) {
    try {
        const char* spv_path = nullptr;
        uint32_t wave_size = parse_wave_size(std::getenv("ONR_ACO_WAVE_SIZE"), "ONR_ACO_WAVE_SIZE");
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--wave-size") == 0) {
                if (i + 1 >= argc) throw std::runtime_error("--wave-size requires an argument (32 or 64)");
                wave_size = parse_wave_size(argv[++i], "--wave-size");
            } else if (!spv_path) {
                spv_path = argv[i];
            } else {
                throw std::runtime_error("usage: aco_capture [--wave-size 32|64] shader.spv (ONR_ACO_CAPTURE must name the output prefix)");
            }
        }
        if (!spv_path) {
            throw std::runtime_error("usage: aco_capture [--wave-size 32|64] shader.spv (ONR_ACO_CAPTURE must name the output prefix)");
        }
        onr::Device device;
        std::string error;
        if (!device.init(error)) throw std::runtime_error(error);
        std::printf("capture device: %s / %s (wave=%u)\n", device.info().name.c_str(), device.info().driver_info.c_str(), wave_size);
        auto kernel = device.load(spv_path, wave_size);
        device.destroy(kernel);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ACO capture: %s\n", e.what());
        return 1;
    }
}
