// SPDX-License-Identifier: GPL-3.0-or-later
// openrr-amd.ini saved with the game open: a malformed line does not stop the reload, a write in progress does not reach it.
#include "rr_pe_config.hpp"
#include "rr_pe_log.hpp"

#include <windows.h>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <string>

static std::string folder, logged;

namespace openrr::pe {
const char* module_folder() { return folder.c_str(); }
void log(const char* format, ...) {
    char text[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(text, sizeof text, format, args);
    va_end(args);
    logged += std::string(text) + "\n";
}
}  // namespace openrr::pe

static void save(const char* text) {
    FILE* f = fopen((folder + "\\openrr-amd.ini").c_str(), "wb");
    fputs(text, f);
    fclose(f);
}

static int bad = 0;
static void check(bool ok, const char* what) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    bad += !ok;
}

static size_t count(const char* what) {
    size_t n = 0;
    for (size_t at = 0; (at = logged.find(what, at)) != std::string::npos; ++at) ++n;
    return n;
}

int main() {
    using openrr::pe::current_config;
    folder = (std::filesystem::temp_directory_path() / ("openrr-config-reload-" + std::to_string(GetCurrentProcessId()))).string();
    std::filesystem::create_directory(folder);
    save("[OpenRR]\nMode = new\n");
    check(current_config().mode == 1, "first read");

    save("[OpenRR]\nMo");
    Sleep(600);
    check(current_config().mode == 1 && logged.empty(), "a write in progress keeps the last config");
    save("[OpenRR]\nMode = fast\n");
    Sleep(600);
    check(current_config().mode == 2, "the finished write is read");

    logged.clear();
    save("[OpenRR]\nMode = legacy\nUseSssGuide\nUseDisocclusionMask = false\n");
    for (int i = 0; i < 5; ++i) Sleep(550), current_config();
    const auto c = current_config();
    check(c.mode == 0 && !c.use_disocclusion_mask && c.use_sss_guide, "a line without '=' is left out, the others are read");
    check(count("line 3") == 1, "it is logged once");

    logged.clear();
    save("[OpenRR\nMode = fast\n");
    for (int i = 0; i < 5; ++i) Sleep(550), current_config();
    check(count("line 1") == 1, "an unclosed section is logged once");
    save("[OpenRR]\nMode = fast\n");
    Sleep(600);
    check(current_config().mode == 2, "the corrected file is read");
    printf("%s", logged.c_str());
    std::filesystem::remove_all(folder);
    return bad != 0;
}
