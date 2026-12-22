// SPDX-License-Identifier: MIT
// Adapted from DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once

#include "rr_path_win.hpp"
#include "rr_pe_config.hpp"

#include <windows.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace openrr::ini_edit {

// In-place editor for openrr-amd.ini preserving comments, ordering, and key formatting.
class Ini {
public:
    explicit Ini(std::filesystem::path p) : path_(std::move(p)) {}

    enum class Refresh { Ready, Missing, Failed };

    Refresh refresh() {
        writable_ = false;
        WIN32_FILE_ATTRIBUTE_DATA d{};
        const std::string p_u8 = openrr::u8::text(path_);
        if (!openrr::u8::attributes_ex(p_u8, &d)) {
            if (GetLastError() != ERROR_FILE_NOT_FOUND) return Refresh::Failed;
            stamp_.reset();
            text_.clear();
            crlf_ = true;
            dirty_ = false;
            writable_ = true;
            return Refresh::Missing;
        }
        const std::pair<uint64_t, uint64_t> s{
            (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime,
            (uint64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow,
        };
        if (s == stamp_) {
            writable_ = true;
            return Refresh::Ready;
        }
        // Share read-only so concurrent non-atomic writers cause refresh() to fail closed instead of reading a truncated prefix.
        const HANDLE h = openrr::u8::create_file(p_u8, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                                 FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return Refresh::Failed;
        std::string raw;
        char buf[4096];
        DWORD got = 0;
        bool ok = true;
        while ((ok = (ReadFile(h, buf, sizeof buf, &got, nullptr) != 0)) && got > 0) {
            raw.append(buf, got);
        }
        CloseHandle(h);
        if (!ok) return Refresh::Failed;
        openrr::u8::decode_ini_text(raw);
        stamp_ = s;
        text_ = std::move(raw);
        crlf_ = text_.find("\r\n") != std::string::npos;
        dirty_ = false;
        writable_ = true;
        return Refresh::Ready;
    }

    std::string get(const std::string& sec, const std::string& key, const std::string& def = {}) const {
        const std::string want_s = lower(sec), want_k = lower(key);
        std::string cur_s;
        for (size_t at = 0; at < text_.size();) {
            const size_t eol = text_.find('\n', at);
            std::string line = text_.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
            at = eol == std::string::npos ? text_.size() : eol + 1;
            openrr::u8::strip_ini_comment(line);
            const std::string t = trim(line);
            if (t.empty() || t.front() == ';' || t.front() == '#') continue;
            if (t.front() == '[') {
                const auto e = t.find(']');
                cur_s = lower(trim(t.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
                continue;
            }
            const auto eq = t.find('=');
            if (cur_s == want_s && eq != std::string::npos && lower(trim(t.substr(0, eq))) == want_k) {
                return trim(t.substr(eq + 1));
            }
        }
        return def;
    }

    void set(const std::string& sec, const std::string& key, const std::string& value) {
        if (!writable_) return;
        const std::string want_s = lower(sec), want_k = lower(key);
        const std::string nl = crlf_ ? "\r\n" : "\n";
        std::string out, cur_s;
        bool done = false;
        size_t insert_at = std::string::npos;
        bool insert_needs_nl = false;
        for (size_t at = 0; at < text_.size();) {
            const size_t eol = text_.find('\n', at);
            const std::string line = text_.substr(at, eol == std::string::npos ? std::string::npos : eol - at + 1);
            at = eol == std::string::npos ? text_.size() : eol + 1;
            const std::string t = trim(line);
            const bool is_comment = t.empty() || t.front() == ';' || t.front() == '#';
            if (!is_comment && t.front() == '[') {
                const auto e = t.find(']');
                cur_s = lower(trim(t.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
                out += line;
                if (cur_s == want_s) {
                    insert_at = out.size();
                    insert_needs_nl = !out.empty() && out.back() != '\n';
                }
                continue;
            }
            if (!is_comment && cur_s == want_s) {
                const auto eq = t.find('=');
                if (eq != std::string::npos && lower(trim(t.substr(0, eq))) == want_k) {
                    if (!done) {
                        out += key + " = " + value + (!line.empty() && line.back() == '\n' ? nl : "");
                        done = true;
                    }
                    continue;
                }
                out += line;
                insert_at = out.size();
                insert_needs_nl = !out.empty() && out.back() != '\n';
                continue;
            }
            out += line;
        }
        if (!done) {
            if (insert_at != std::string::npos) {
                out.insert(insert_at, (insert_needs_nl ? nl : "") + key + " = " + value + nl);
            } else {
                if (!out.empty() && out.back() != '\n') out += nl;
                if (!out.empty()) out += nl;
                out += "[" + sec + "]" + nl + key + " = " + value + nl;
            }
        }
        if (out != text_) {
            text_ = std::move(out);
            dirty_ = true;
        }
    }

    bool save(bool notify_config = true) {
        if (!writable_) return false;
        if (!dirty_) return true;
        const std::string p_u8 = openrr::u8::text(path_);
        const std::string tmp_u8 = p_u8 + ".openrr.tmp";
        FILE* f = openrr::u8::fopen(tmp_u8.c_str(), "wb");
        if (!f) return false;
        const bool wrote = text_.empty() || std::fwrite(text_.data(), 1, text_.size(), f) == text_.size();
        const bool closed = std::fclose(f) == 0;
        const std::wstring tmp_w = openrr::u8::wide(tmp_u8);
        const std::wstring dst_w = openrr::u8::wide(p_u8);
        bool moved = false;
        if (wrote && closed) {
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (MoveFileExW(tmp_w.c_str(), dst_w.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                    moved = true;
                    break;
                }
                const DWORD err = GetLastError();
                if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
                Sleep(10);
            }
        }
        if (!moved) {
            DeleteFileW(tmp_w.c_str());
            return false;
        }
        dirty_ = false;
        WIN32_FILE_ATTRIBUTE_DATA d{};
        if (openrr::u8::attributes_ex(p_u8, &d))
            stamp_ = std::pair<uint64_t, uint64_t>{
                (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime,
                (uint64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow,
            };
        else
            stamp_.reset();
        if (notify_config) openrr::pe::notify_internal_save(p_u8);
        return true;
    }

private:
    static std::string trim(const std::string& s) {
        const auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    }
    static std::string lower(std::string s) {
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    std::filesystem::path path_;
    std::string text_;
    std::optional<std::pair<uint64_t, uint64_t>> stamp_;
    bool crlf_ = true;
    bool dirty_ = false;
    bool writable_ = false;
};

} // namespace openrr::ini_edit
