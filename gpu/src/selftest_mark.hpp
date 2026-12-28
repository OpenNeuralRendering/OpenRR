// SPDX-License-Identifier: GPL-3.0-or-later
// The first ELF of ours on a driver runs under a file in that driver's cache folder. Left there (the GPU or the process
// went with it) twice, the ELFs are not tried again on that driver.
#pragma once
#include <windows.h>
#include <d3d12.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

// OPENNR_DRIVER_PATH, for a driver newer than this build: "safe" leaves the ELFs alone from the start, "trust" takes PAL
// metadata 3.7 and later as 3.6 (the self-tests still decide)
inline bool driver_path(const char* what) {
    const char* e = std::getenv("OPENNR_DRIVER_PATH");
    return e && !std::strcmp(e, what);
}

struct SelfTestMark {
    std::filesystem::path run, ok;
    HANDLE h = INVALID_HANDLE_VALUE;
    ID3D12Device* dev;
    bool left = false;                     // two earlier ones never ended
    bool passed = false, stuck = false;    // stuck: the GPU did not finish
    SelfTestMark(const std::wstring& cache, ID3D12Device* d, const wchar_t* name = L"selftest") : dev(d) {
        std::error_code ec;
        if (cache.empty()) return;
        run = std::filesystem::path(cache) / (std::wstring(name) + L"-running"), ok = std::filesystem::path(cache) / (std::wstring(name) + L"-ok");
        if (std::filesystem::exists(ok, ec)) return;
        std::filesystem::create_directories(cache, ec);
        h = CreateFileW(run.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_FLAG_WRITE_THROUGH, nullptr);
        if (h == INVALID_HANDLE_VALUE) return;   // open in another process: a self-test under way there
        // a byte for each run that never ended; one alone can be a game closed at that moment
        LARGE_INTEGER n{};
        DWORD w = 0;
        left = GetFileSizeEx(h, &n) && n.QuadPart >= 2;
        if (left) CloseHandle(h), h = INVALID_HANDLE_VALUE;
        else SetFilePointerEx(h, {}, nullptr, FILE_END), WriteFile(h, "1", 1, &w, nullptr);
    }
    SelfTestMark(const SelfTestMark&) = delete;
    ~SelfTestMark() {
        if (h == INVALID_HANDLE_VALUE) return;
        CloseHandle(h);
        std::error_code ec;
        if (stuck || FAILED(dev->GetDeviceRemovedReason())) return;
        if (passed) std::filesystem::rename(run, ok, ec);
        else std::filesystem::remove(run, ec);
    }
};
