// SPDX-License-Identifier: MIT
// In-memory SPIR-V precision hardener for system Mesa RADV (Vulkan) without a patched Mesa binary.
// Mirrors OpenRR's offline ACO precision split (build_asi.sh: global exact vs 52 native-only *_lt/*_lx kernels)
// by attaching SpvDecorationNoContraction to target arithmetic and FP conversion result IDs in SPIR-V.
// In Mesa spirv_to_nir (vtn_alu.c / vtn_glsl450.c), SpvDecorationNoContraction sets nir_fp_exact, preserving
// f32<->f16 conversion rounding (half_rz) and preventing ffma_weak contraction splits on stock RADV.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace onr {

inline bool is_radv_native_precision_stem(const std::string& stem) {
    static const std::unordered_set<std::string> kNativeOnly = {
        "post_f_lt", "post_f_lx", "d3d_enc0_attr_f_lt", "d3d_enc0_attr_f_lx", "d3d_enc0_attr_f_w_lt",
        "d3d_enc0_attr_f_w_lx", "enc0_attr_f_lt", "enc0_attr_f_lx", "enc0_attr_f_w_lt", "enc0_attr_f_w_lx",
        "post_dlt_f_lt", "post_dlt_f_lx", "dec_head_32_64_f_lt", "dec_head_32_64_f_lx", "enc0_stage_32_64_f_lt",
        "enc0_stage_32_64_f_lx", "enc0_stage_32_64_k32_f_lt", "enc0_stage_32_64_k32_f_lx", "enc0_stage_32_64_f_w_lt", "enc0_stage_32_64_f_w_lx", "dec_up_32_64_64_f_lt",
        "dec_up_32_64_64_f_lx", "enc_stage_64_64_96_f_lt", "enc_stage_64_64_96_f_lx",
        "dec_up_64_64_96_f_lt", "dec_up_64_64_96_f_lx", "dec_dfn_64_64_f_lt", "dec_dfn_64_64_f_lx",
        "enc_stage_96_128_128_f_lt", "enc_stage_96_128_128_f_lx", "enc_stage_96_128_128_fl_lt",
        "dec_up_96_128_128_f_lt", "dec_up_96_128_128_f_lx", "dec_up_96_128_128_fl_lt",
        "dec_dfn_96_128_f_lt", "dec_dfn_96_128_f_lx", "dec_dfn_96_128_fl_lt", "enc_stage_128_128_160_f_lt",
        "enc_stage_128_128_160_fl_lt", "dec_up_128_128_160_fl_lt", "dec_up_128_128_160_f_lt", "dec_up_128_128_160_f_lx",
        "dec_dfn_128_128_f_lt", "dec_dfn_128_128_fl_lt", "dec_dfn_160_256_fl_lt", "dec_dfn_160_256_f_lt",
        "enc_stage_160_256_0_fl_lt", "enc_stage_160_256_0_f_lt", "enc_stage_160_256_160_fl_lt",
        "enc_stage_160_256_160_f_lt", "dec_up_160_256_160_f_lt", "dec_up_160_256_160_fl_lt",
    };
    return kNativeOnly.count(stem) != 0;
}

// The wave width the ACO set's kernels were captured at (wave_size in aco/<target>/openrr-d3d12-v1/manifest.json).
inline uint32_t radv_aco_set_wave(const std::string& stem) {
    const bool lite = stem.size() > 3 && (stem.compare(stem.size() - 3, 3, "_lt") == 0 || stem.compare(stem.size() - 3, 3, "_lx") == 0);
    return lite && (stem.rfind("post_", 0) == 0 || stem.rfind("d3d_enc0_attr_f", 0) == 0) ? 64u : 32u;
}

// Read OpExecutionMode LocalSize.x for the single GLCompute entry point (default "main").
// Returns 0 on invalid SPIR-V, LocalSizeId, or BuiltIn WorkgroupSize override.
inline uint32_t spirv_local_size_x(const uint8_t* bytes, size_t size, const char* entry_name = "main") {
    if (!bytes || size < 20 || (size % 4) != 0 || !entry_name) return 0;
    auto word = [&](size_t idx) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bytes + idx * 4, 4);
        return v;
    };
    if (word(0) != 0x07230203u) return 0;
    const size_t words = size / 4;
    constexpr uint32_t kOpEntryPoint = 15u;
    constexpr uint32_t kOpExecutionMode = 16u;
    constexpr uint32_t kOpDecorate = 71u;
    constexpr uint32_t kOpExecutionModeId = 331u;
    constexpr uint32_t kExecModelGLCompute = 5u;
    constexpr uint32_t kExecModeLocalSize = 17u;
    constexpr uint32_t kExecModeLocalSizeId = 38u;
    constexpr uint32_t kDecBuiltIn = 11u;
    constexpr uint32_t kBuiltInWorkgroupSize = 25u;
    uint32_t entry_id = 0, match_count = 0;
    bool has_wg_builtin = false;
    for (size_t i = 5; i < words;) {
        const uint32_t hdr = word(i), op = hdr & 0xFFFFu, cnt = hdr >> 16;
        if (cnt == 0 || i + cnt > words) return 0;
        if (op == kOpEntryPoint && cnt >= 4u && word(i + 1) == kExecModelGLCompute) {
            const size_t max_bytes = (cnt - 3u) * 4u;
            const char* raw = reinterpret_cast<const char*>(bytes + (i + 3u) * 4u);
            size_t len = 0;
            while (len < max_bytes && raw[len] != '\0') ++len;
            if (len < max_bytes && std::strlen(entry_name) == len && std::memcmp(raw, entry_name, len) == 0) {
                entry_id = word(i + 2);
                ++match_count;
            }
        } else if (op == kOpDecorate && cnt >= 4u && word(i + 2) == kDecBuiltIn && word(i + 3) == kBuiltInWorkgroupSize) {
            has_wg_builtin = true;
        }
        i += cnt;
    }
    if (match_count != 1u || has_wg_builtin) return 0;
    uint32_t local_size_x = 0;
    for (size_t i = 5; i < words;) {
        const uint32_t hdr = word(i), op = hdr & 0xFFFFu, cnt = hdr >> 16;
        if (cnt == 0 || i + cnt > words) return 0;
        if (op == kOpExecutionModeId && cnt >= 3u && word(i + 1) == entry_id && word(i + 2) == kExecModeLocalSizeId) return 0;
        if (op == kOpExecutionMode && cnt >= 6u && word(i + 1) == entry_id && word(i + 2) == kExecModeLocalSize)
            local_size_x = word(i + 3);
        i += cnt;
    }
    return local_size_x;
}

// Inspect an enc0_attr SPIR-V binary to determine whether it was compiled with LT_ATTR_NODS2:
// returns true iff the PushConstant block accesses Enc0AttrPC::ds (offset 80) and never accesses
// Enc0AttrPC::ds2 (offset 88) or Enc0AttrPC::ds2_size (offset 176). Fail-safe false on any ambiguity,
// whole-block OpLoad of a PushConstant variable, escaped/re-indexed derived pointer, or unresolved offset.
inline bool spirv_enc0_attr_no_ds2(const uint8_t* bytes, size_t byte_len) {
    if (!bytes || byte_len < 20 || (byte_len % 4) != 0) return false;
    const size_t n = byte_len / 4;
    auto word = [&](size_t idx) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bytes + idx * 4, 4);
        return v;
    };
    constexpr uint32_t kSpvMagic = 0x07230203u;
    if (word(0) != kSpvMagic) return false;

    constexpr uint32_t kOpExtInst = 12u;
    constexpr uint32_t kOpTypeInt = 21u;
    constexpr uint32_t kOpTypePointer = 32u;
    constexpr uint32_t kOpConstant = 43u;
    constexpr uint32_t kOpVariable = 59u;
    constexpr uint32_t kOpLoad = 61u;
    constexpr uint32_t kOpStore = 62u;
    constexpr uint32_t kOpCopyMemory = 63u;
    constexpr uint32_t kOpCopyMemorySized = 64u;
    constexpr uint32_t kOpAccessChain = 65u;
    constexpr uint32_t kOpInBoundsAccessChain = 66u;
    constexpr uint32_t kOpMemberDecorate = 72u;
    constexpr uint32_t kOpGroupMemberDecorate = 75u;
    constexpr uint32_t kOpVectorShuffle = 79u;
    constexpr uint32_t kOpCompositeExtract = 81u;
    constexpr uint32_t kOpCompositeInsert = 82u;
    constexpr uint32_t kOpSwitch = 251u;
    constexpr uint32_t kStoragePushConstant = 9u;
    constexpr uint32_t kDecOffset = 35u;
    constexpr uint32_t kDsOff = 80u;
    constexpr uint32_t kDs2Off = 88u;
    constexpr uint32_t kDs2SizeOff = 176u;

    auto is_non_exec_or_metadata = [](uint32_t op) -> bool {
        if (op >= 19u && op <= 39u) return true;  // OpType*
        if (op >= 41u && op <= 52u) return true;  // OpConstant* / OpSpecConstant*
        switch (op) {
            case 1:    // OpUndef
            case 2:    // OpSourceContinued
            case 3:    // OpSource
            case 4:    // OpSourceExtension
            case 5:    // OpName
            case 6:    // OpMemberName
            case 7:    // OpString
            case 8:    // OpLine
            case 10:   // OpExtension
            case 11:   // OpExtInstImport
            case 14:   // OpMemoryModel
            case 15:   // OpEntryPoint
            case 16:   // OpExecutionMode
            case 17:   // OpCapability
            case 71:   // OpDecorate
            case 72:   // OpMemberDecorate
            case 73:   // OpDecorationGroup
            case 74:   // OpGroupDecorate
            case 75:   // OpGroupMemberDecorate
            case 317:  // OpNoLine
            case 330:  // OpModuleProcessed
            case 331:  // OpExecutionModeId
            case 332:  // OpDecorateId
            case 5632: // OpDecorateString
            case 5633: // OpMemberDecorateString
                return true;
            default:
                return false;
        }
    };

    std::unordered_set<uint32_t> i32_types;
    std::unordered_map<uint32_t, uint32_t> i32_consts;
    std::unordered_map<uint32_t, uint32_t> pc_ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> pc_vars;
    std::unordered_map<uint64_t, uint32_t> member_offsets;

    // Pass 1: collect types, 32-bit integer constants, PushConstant variables, and member offsets.
    for (size_t i = 5; i < n;) {
        const uint32_t hdr = word(i);
        const uint32_t wc = hdr >> 16;
        const uint32_t op = hdr & 0xFFFFu;
        if (wc == 0 || i + wc > n) return false;
        if (op == kOpGroupMemberDecorate) return false;
        if (op == kOpTypeInt && wc >= 4 && word(i + 2) == 32u) {
            i32_types.insert(word(i + 1));
        } else if (op == kOpConstant && wc >= 4 && i32_types.count(word(i + 1))) {
            i32_consts[word(i + 2)] = word(i + 3);
        } else if (op == kOpTypePointer && wc >= 4 && word(i + 2) == kStoragePushConstant) {
            pc_ptr_pointee[word(i + 1)] = word(i + 3);
        } else if (op == kOpVariable && wc >= 4 && word(i + 3) == kStoragePushConstant) {
            auto it = pc_ptr_pointee.find(word(i + 1));
            if (it == pc_ptr_pointee.end()) return false;
            pc_vars[word(i + 2)] = it->second;
        } else if (op == kOpMemberDecorate && wc >= 5 && word(i + 3) == kDecOffset) {
            const uint64_t key = (uint64_t(word(i + 1)) << 32) | uint64_t(word(i + 2));
            member_offsets[key] = word(i + 4);
        }
        i += wc;
    }
    if (pc_vars.empty()) return false;

    // Pass 2a: validate every direct AccessChain from a PushConstant variable and record derived pointers.
    std::unordered_set<uint32_t> derived_pc_ptrs;
    bool accessed_ds = false;
    bool accessed_ds2 = false;
    for (size_t i = 5; i < n;) {
        const uint32_t hdr = word(i);
        const uint32_t wc = hdr >> 16;
        const uint32_t op = hdr & 0xFFFFu;
        if (op == kOpAccessChain || op == kOpInBoundsAccessChain) {
            if (wc >= 4) {
                auto vit = pc_vars.find(word(i + 3));
                if (vit != pc_vars.end()) {
                    if (wc < 5) return false;
                    auto cit = i32_consts.find(word(i + 4));
                    if (cit == i32_consts.end()) return false;
                    const uint64_t key = (uint64_t(vit->second) << 32) | uint64_t(cit->second);
                    auto oit = member_offsets.find(key);
                    if (oit == member_offsets.end()) return false;  // Unresolved member offset: fail-safe.
                    if (oit->second == kDsOff) accessed_ds = true;
                    else if (oit->second == kDs2Off || oit->second == kDs2SizeOff) accessed_ds2 = true;
                    derived_pc_ptrs.insert(word(i + 2));
                }
            }
        }
        i += wc;
    }

    auto is_tracked_pc = [&](uint32_t id) -> bool {
        return pc_vars.count(id) != 0 || derived_pc_ptrs.count(id) != 0;
    };

    // Pass 2b: fail-safe reject any whole-block OpLoad, escaped/passed/re-indexed PushConstant pointer, or unexpected op.
    for (size_t i = 5; i < n;) {
        const uint32_t hdr = word(i);
        const uint32_t wc = hdr >> 16;
        const uint32_t op = hdr & 0xFFFFu;
        if (is_non_exec_or_metadata(op)) {
            i += wc;
            continue;
        }
        if (op == kOpVariable) {
            if (wc >= 5 && is_tracked_pc(word(i + 4))) return false;
            i += wc;
            continue;
        }
        if (op == kOpAccessChain || op == kOpInBoundsAccessChain) {
            if (wc < 4) return false;
            const uint32_t base = word(i + 3);
            if (derived_pc_ptrs.count(base)) return false;  // Re-indexing a derived PushConstant pointer: fail-safe.
            for (size_t k = 4; k < wc; ++k) {
                if (is_tracked_pc(word(i + k))) return false;
            }
            i += wc;
            continue;
        }
        if (op == kOpLoad) {
            if (wc < 4) return false;
            const uint32_t ptr = word(i + 3);
            if (pc_vars.count(ptr)) return false;  // Whole-block OpLoad of PushConstant variable: fail-safe.
            // Loading through a validated derived PushConstant pointer is allowed.
            i += wc;
            continue;
        }
        if (op == kOpCompositeExtract) {
            if (wc >= 4 && is_tracked_pc(word(i + 3))) return false;
        } else if (op == kOpCompositeInsert || op == kOpVectorShuffle) {
            if ((wc >= 4 && is_tracked_pc(word(i + 3))) || (wc >= 5 && is_tracked_pc(word(i + 4)))) return false;
        } else if (op == kOpSwitch) {
            if (wc >= 2 && is_tracked_pc(word(i + 1))) return false;
        } else if (op == kOpExtInst) {
            for (size_t k = 5; k < wc; ++k) {
                if (is_tracked_pc(word(i + k))) return false;
            }
        } else if (op == kOpStore || op == kOpCopyMemory) {
            if ((wc >= 2 && is_tracked_pc(word(i + 1))) || (wc >= 3 && is_tracked_pc(word(i + 2)))) return false;
        } else if (op == kOpCopyMemorySized) {
            if ((wc >= 2 && is_tracked_pc(word(i + 1))) || (wc >= 3 && is_tracked_pc(word(i + 2))) ||
                (wc >= 4 && is_tracked_pc(word(i + 3))))
                return false;
        } else {
            // OpFunctionCall, OpPtrAccessChain, OpInBoundsPtrAccessChain, OpCopyObject, OpBitcast, OpSelect, OpPhi, etc.
            for (size_t k = 1; k < wc; ++k) {
                if (is_tracked_pc(word(i + k))) return false;
            }
        }
        i += wc;
    }
    return accessed_ds && !accessed_ds2;
}

inline std::vector<uint32_t> harden_spirv_for_radv(const uint8_t* bytes, size_t byte_len, const std::string& stem,
                                                   uint32_t* out_added_decorations = nullptr) {
    if (out_added_decorations) *out_added_decorations = 0;
    if (!bytes || byte_len < 20 || (byte_len % 4) != 0) return {};

    std::vector<uint32_t> words(byte_len / 4);
    std::memcpy(words.data(), bytes, byte_len);
    constexpr uint32_t kSpvMagic = 0x07230203u;
    if (words[0] != kSpvMagic) return words;

    const bool native_mode = is_radv_native_precision_stem(stem);

    // SPIR-V constants (Khronos unified specification).
    constexpr uint32_t kOpExtInstImport = 11u;
    constexpr uint32_t kOpExtInst = 12u;
    constexpr uint32_t kOpTypeFloat = 22u;
    constexpr uint32_t kOpTypeVector = 23u;
    constexpr uint32_t kOpTypeMatrix = 24u;
    constexpr uint32_t kOpFunction = 54u;
    constexpr uint32_t kOpFunctionEnd = 56u;
    constexpr uint32_t kOpDecorate = 71u;
    constexpr uint32_t kOpMemberDecorate = 72u;
    constexpr uint32_t kOpDecorationGroup = 73u;
    constexpr uint32_t kOpGroupDecorate = 74u;
    constexpr uint32_t kOpGroupMemberDecorate = 75u;
    constexpr uint32_t kOpDecorateId = 332u;
    constexpr uint32_t kOpDecorateString = 5632u;
    constexpr uint32_t kOpMemberDecorateString = 5633u;
    constexpr uint32_t kDecNoContraction = 42u;
    constexpr uint32_t kGlslFma = 50u;

    auto is_header_or_debug_or_annot = [](uint32_t op) {
        switch (op) {
            case 2: case 3: case 4: case 5: case 6: case 7: case 8:
            case 10: case 11: case 14: case 15: case 16: case 17:
            case 71: case 72: case 73: case 74: case 75:
            case 317: case 330: case 331: case 332: case 5632: case 5633:
                return true;
            default:
                return false;
        }
    };
    auto is_annotation = [](uint32_t op) {
        return op == kOpDecorate || op == kOpMemberDecorate || op == kOpDecorationGroup ||
               op == kOpGroupDecorate || op == kOpGroupMemberDecorate ||
               op == kOpDecorateId || op == kOpDecorateString || op == kOpMemberDecorateString;
    };
    auto is_global_fp_op = [](uint32_t op) {
        switch (op) {
            case 115: // OpFConvert
            case 116: // OpQuantizeToF16
            case 127: // OpFNegate
            case 129: // OpFAdd
            case 131: // OpFSub
            case 133: // OpFMul
            case 136: // OpFDiv
            case 139: // OpFRem
            case 140: // OpFMod
            case 142: // OpVectorTimesScalar
            case 143: // OpMatrixTimesScalar
            case 144: // OpVectorTimesMatrix
            case 145: // OpMatrixTimesVector
            case 146: // OpMatrixTimesMatrix
            case 147: // OpOuterProduct
            case 148: // OpDot
                return true;
            default:
                return false;
        }
    };
    auto is_glsl_fp_op = [](uint32_t glsl_op) {
        // Every floating-point ALU / math instruction in GLSL.std.450 (excluding Pack/Unpack/Int/Bit ops).
        if (glsl_op >= 13u && glsl_op <= 34u) return true; // Sin..Atanh, Pow..InverseSqrt, Determinant, MatrixInverse
        switch (glsl_op) {
            case 1: case 2: case 3: case 4: case 6: case 8: case 9: case 10: case 11: case 12:
            case 35: case 37: case 40: case 43: case 46: case 48: case 49: case 50: case 51: case 53:
            case 66: case 67: case 68: case 69: case 70: case 71: case 72: case 79: case 80: case 81:
                return true;
            default:
                return false;
        }
    };

    uint32_t glsl450_id = 0;
    std::unordered_set<uint32_t> f16_types, fp_types, existing_nc;
    size_t insert_word_idx = 0;
    bool found_insert_point = false;
    bool in_function = false;
    std::vector<uint32_t> add_ids;
    std::unordered_set<uint32_t> queued_ids;

    const size_t n = words.size();
    for (size_t i = 5; i < n;) {
        const uint32_t header = words[i];
        const uint32_t wc = header >> 16;
        const uint32_t op = header & 0xFFFFu;
        if (wc == 0 || i + wc > n) return words; // Malformed stream: leave untouched.

        if (!found_insert_point && !is_header_or_debug_or_annot(op)) {
            insert_word_idx = i;
            found_insert_point = true;
        }
        if (is_annotation(op) && !found_insert_point) {
            insert_word_idx = i + wc;
        }

        if (op == kOpExtInstImport && wc >= 3) {
            const char* name = reinterpret_cast<const char*>(&words[i + 2]);
            const size_t max_bytes = (wc - 2) * 4;
            if (max_bytes >= 13 && std::strncmp(name, "GLSL.std.450", max_bytes) == 0) {
                glsl450_id = words[i + 1];
            }
        } else if (op == kOpDecorate && wc >= 3 && words[i + 2] == kDecNoContraction) {
            existing_nc.insert(words[i + 1]);
        } else if (op == kOpTypeFloat && wc >= 3) {
            const uint32_t tid = words[i + 1];
            const uint32_t width = words[i + 2];
            if (width == 16 || width == 32 || width == 64) {
                fp_types.insert(tid);
                if (width == 16) f16_types.insert(tid);
            }
        } else if ((op == kOpTypeVector || op == kOpTypeMatrix) && wc >= 4) {
            const uint32_t tid = words[i + 1];
            const uint32_t elem = words[i + 2];
            if (fp_types.count(elem)) fp_types.insert(tid);
            if (f16_types.count(elem)) f16_types.insert(tid);
        } else if (op == kOpFunction) {
            in_function = true;
        } else if (op == kOpFunctionEnd) {
            in_function = false;
        } else if (in_function && wc >= 3) {
            const uint32_t rtype = words[i + 1];
            const uint32_t rid = words[i + 2];
            bool decorate = false;
            if (native_mode) {
                if (op == kOpExtInst && wc >= 5 && words[i + 3] == glsl450_id && words[i + 4] == kGlslFma &&
                    f16_types.count(rtype)) {
                    decorate = true;
                }
            } else {
                if (fp_types.count(rtype)) {
                    if (is_global_fp_op(op)) {
                        decorate = true;
                    } else if (op == kOpExtInst && wc >= 5 && words[i + 3] == glsl450_id &&
                               is_glsl_fp_op(words[i + 4])) {
                        decorate = true;
                    }
                }
            }
            if (decorate && !existing_nc.count(rid) && queued_ids.insert(rid).second) {
                add_ids.push_back(rid);
            }
        }

        i += wc;
    }

    if (add_ids.empty() || !found_insert_point) return words;

    std::vector<uint32_t> out;
    out.reserve(words.size() + add_ids.size() * 3);
    out.insert(out.end(), words.begin(), words.begin() + std::ptrdiff_t(insert_word_idx));
    for (uint32_t id : add_ids) {
        out.push_back((3u << 16) | kOpDecorate);
        out.push_back(id);
        out.push_back(kDecNoContraction);
    }
    out.insert(out.end(), words.begin() + std::ptrdiff_t(insert_word_idx), words.end());
    if (out_added_decorations) *out_added_decorations = uint32_t(add_ids.size());
    return out;
}

}  // namespace onr
