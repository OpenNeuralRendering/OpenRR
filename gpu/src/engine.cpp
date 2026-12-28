// SPDX-License-Identifier: GPL-3.0-or-later
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "opennr_rr/engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace onr {

namespace {

constexpr uint32_t kBlockBytes = 1088;

uint32_t bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

// 4x4 row-major products and inverse (row vectors: v' = v M)
void mul(const double* a, const double* b, double* r) {
    double t[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
            t[i * 4 + j] = s;
        }
    memcpy(r, t, sizeof t);
}

bool invert(const double* m, double* r) {
    double a[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? m[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
    for (int c = 0; c < 4; ++c) {
        int p = c;
        for (int i = c + 1; i < 4; ++i)
            if (std::fabs(a[i][c]) > std::fabs(a[p][c])) p = i;
        if (std::fabs(a[p][c]) < 1e-30) return false;
        if (p != c)
            for (int j = 0; j < 8; ++j) std::swap(a[p][j], a[c][j]);
        double d = a[c][c];
        for (int j = 0; j < 8; ++j) a[c][j] /= d;
        for (int i = 0; i < 4; ++i)
            if (i != c) {
                double f = a[i][c];
                for (int j = 0; j < 8; ++j) a[i][j] -= f * a[c][j];
            }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = a[i][j + 4];
    return true;
}

void to_d(const float* f, double* d) {
    for (int i = 0; i < 16; ++i) d[i] = f[i];
}

bool zero_matrix(const float* m) {
    for (int i = 0; i < 16; ++i)
        if (m[i] != 0) return false;
    return true;
}

// bicubic phase table of rr2_post (FASE3C section 7): Catmull-Rom least squares with the middle tap's offset
// quantised to 8 bits
std::vector<float> bicubic_table() {
    std::vector<float> t(513 * 4);
    for (int k = 0; k <= 512; ++k) {
        double f = k / 512.0;
        double c0 = f * (-0.5 + f * (1 - f / 2)), c1 = 1 + f * f * (-2.5 + 1.5 * f), c2 = f * (0.5 + f * (2 - 1.5 * f)),
               c3 = f * f * (-0.5 + f / 2);
        // oi = floor(256 c2 / (c1 + c2) + 1/2) in exact rationals: c1 + c2 > 0 and the products are exact in fp64
        int oi = int(std::floor(c2 / (c1 + c2) * 256 + 0.5));
        double r[4];
        if (k == 512) r[0] = 0, r[1] = 1, r[2] = 0, r[3] = 1;
        else if (oi == 0 || oi == 256) r[0] = 0, r[1] = 1, r[2] = 0, r[3] = std::min(oi, 255) / 256.0;
        else {
            double o = oi / 256.0, q = (1 - o) * (1 - o) + o * o, p = c1 * (1 - o) + c2 * o;
            double lam = (c1 + c2 - p / q) / (2 + 1 / q);
            r[0] = c0 + lam, r[1] = (lam + p) / q, r[2] = c3 + lam, r[3] = o;
        }
        for (int i = 0; i < 4; ++i) t[k * 4 + i] = float(r[i]);
    }
    return t;
}

// f32 texel values as the reference reads them: unorm10, snorm8 by byte, unorm8
std::vector<float> value_tables() {
    std::vector<float> t(1536);
    for (int i = 0; i < 1024; ++i) t[i] = float(i) / 1023.0f;
    for (int i = 0; i < 256; ++i) t[1024 + i] = std::max(float(int8_t(uint8_t(i))) / 127.0f, -1.0f);
    for (int i = 0; i < 256; ++i) t[1280 + i] = float(i) / 255.0f;
    return t;
}

I2 half_up(I2 s) { return {(s.x + 1) / 2, (s.y + 1) / 2}; }
I2 shr(I2 s, int l) { return {s.x >> l, s.y >> l}; }
// D3D12 takes at most 65535 groups per dimension: past that, ny rows of nx groups. The
// kernels of levels 0 and 1 put the linear index together (onr_block.glsl WID, enc0_attr.comp); level 2 gets there past
// 67 million render pixels only
I2 grid(int nx, int ny) { return nx * ny > 65535 ? I2{nx, ny} : I2{nx * ny, 1}; }
I2 windows(const EncBlockPC& b) { return grid(b.nwx, (b.size.y + b.shift.y + 7) / 8); }

}  // namespace

std::array<uint32_t, 272> enc0_block(const Enc0BlockInput& in) {
    std::array<uint32_t, 272> b{};
    auto F = [&](uint32_t cb, float v) { b[(cb - 0x160) / 4] = bits(v); };
    auto I = [&](uint32_t cb, int32_t v) { b[(cb - 0x160) / 4] = uint32_t(v); };
    float rx = float(in.render.x), ry = float(in.render.y), ix = float(in.internal.x), iy = float(in.internal.y);
    F(0x2e8, in.prev_jitter[0]), F(0x2ec, in.prev_jitter[1]);
    F(0x2f0, in.jitter[0]), F(0x2f4, in.jitter[1]);
    F(0x2f8, rx / ix), F(0x2fc, ry / iy);
    F(0x300, ix / rx), F(0x304, iy / ry);
    F(0x308, 1.0f / rx), F(0x30c, 1.0f / ry);
    F(0x310, 1.0f / ix), F(0x314, 1.0f / iy);
    F(0x318, in.prev_jitter[0] / rx), F(0x31c, in.prev_jitter[1] / ry);
    F(0x320, in.mv_scale[0] * (ix / rx)), F(0x324, in.mv_scale[1] * (iy / ry));
    F(0x328, in.mv_offset[0]), F(0x32c, in.mv_offset[1]);
    I(0x350, in.ds.x), I(0x354, in.ds.y);
    F(0x358, 1.0f / ix), F(0x35c, 1.0f / iy);
    F(0x360, 1.0f / float(in.ds.x)), F(0x364, 1.0f / float(in.ds.y));
    for (int i = 0; i < 4; ++i) F(0x39c + 4 * i, in.scalars[i]);
    // p588 / p592: the responsivity mask's scale and bias (the captures' values)
    F(0x3ac, 1.0f), F(0x3b0, 0.0f);
    F(0x590, 1.0f);

    double w2v[16], v2c[16], pw2v[16], pv2c[16], iw2v[16], iv2c[16], E[16], Fm[16];
    to_d(in.w2v, w2v), to_d(in.v2c, v2c), to_d(in.prev_w2v, pw2v), to_d(in.prev_v2c, pv2c);
    if (!invert(w2v, iw2v)) memset(iw2v, 0, sizeof iw2v), iw2v[0] = iw2v[5] = iw2v[10] = iw2v[15] = 1;
    if (!invert(v2c, iv2c)) memset(iv2c, 0, sizeof iv2c), iv2c[0] = iv2c[5] = iv2c[10] = iv2c[15] = 1;
    // world positions relative to the current camera: the same reflection vectors, but the shader's fp32 math no longer
    // works on game world coordinates (thousands of units in an open world), where pixel -> world -> previous pixel
    // lost whole pixels with a still camera and reflections crept across the screen (OpenRR 0.1.7)
    if (iw2v[12] != 0 || iw2v[13] != 0 || iw2v[14] != 0) {
        double t[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, iw2v[12], iw2v[13], iw2v[14], 1};
        mul(t, pw2v, pw2v);
        t[12] = -t[12], t[13] = -t[13], t[14] = -t[14];
        mul(iw2v, t, iw2v);
    }
    // camera position (world), the current projection, pixel -> world and world -> previous pixel
    F(0x3d8, float(iw2v[12])), F(0x3dc, float(iw2v[13])), F(0x3e0, float(iw2v[14]));
    // the projection as the depth guide reads it (row 2 takes view z)
    for (int i = 0; i < 16; ++i) F(0x424 + 4 * i, float(v2c[i] * (i / 4 == 2 ? in.depth_sign : 1.0)));
    const double pix2ndc[16] = {2 / double(rx), 0, 0, 0, 0, -2 / double(ry), 0, 0, 0, 0, 1, 0, -1, 1, 0, 1};
    mul(pix2ndc, iv2c, E);
    mul(E, iw2v, E);
    for (int i = 0; i < 16; ++i) F(0x4e4 + 4 * i, float(E[i]));
    const double ndc2pix[16] = {rx / 2.0, 0, 0, 0, 0, -ry / 2.0, 0, 0, 0, 0, 1, 0, rx / 2.0, ry / 2.0, 0, 1};
    mul(pw2v, pv2c, Fm);
    mul(Fm, ndc2pix, Fm);
    for (int i = 0; i < 16; ++i) F(0x524 + 4 * i, float(Fm[i]));
    return b;
}

Buffer Engine::make(size_t bytes) {
    Buffer b = dev_->create_unzeroed(bytes + 64);
    dev_->fill(b, 0);
    return b;
}

namespace {
thread_local std::vector<uint8_t>* t_pack_blob = nullptr;
thread_local std::vector<Buffer*>* t_pack_refs = nullptr;

Buffer pack_bytes(Gpu* dev, std::vector<Buffer>& fixed, const void* data, size_t bytes, Buffer* slot = nullptr) {
    if (!bytes) return {};
    if (t_pack_blob && slot) {
        const size_t off = (t_pack_blob->size() + 255) & ~size_t(255);
        t_pack_blob->resize(off + bytes, 0);
        std::memcpy(t_pack_blob->data() + off, data, bytes);
        slot->addr = off;
        slot->size = bytes;
        t_pack_refs->push_back(slot);
        return *slot;
    }
    Buffer b = dev->create_unzeroed(bytes);
    dev->upload(b, data, bytes);
    fixed.push_back(b);
    return b;
}
}  // namespace

Buffer Engine::upload(const H16& v) {
    if (v.empty()) return {};
    return pack_bytes(dev_, fixed_, v.data(), v.size() * 2);
}

// in_a / in_b: the fp16 weights, then the same values as OCP e4m3 codes (they are exact e4m3) for the FP8 Q/V
// products of the fast kernels
std::vector<uint8_t> qv_bytes(const uint16_t* v, size_t n) {
    std::vector<uint8_t> d(n * 3);
    std::memcpy(d.data(), v, n * 2);
    for (size_t i = 0; i < n; ++i) {
        uint32_t h = v[i], e = (h >> 10) & 31, m = h & 1023, c = 0;
        if (e >= 9) {
            if ((m & 127) || e > 23) throw std::runtime_error("Q/V weight is not an e4m3 value");
            c = ((e - 8) << 3) | (m >> 7);
            // OCP e4m3 codes 0x7f/0xff are NaN (largest finite is 448 = 0x7e); FP16 +-480.0
            // (0x5f80/0xdf80) would otherwise land exactly there
            if ((c & 0x7f) == 0x7f) throw std::runtime_error("Q/V weight is not an e4m3 value");
        } else if (e || m) {
            uint32_t k = 1024 + m, sh = 16 - e;   // value k 2^(e - 25) = (k >> sh) 2^-9
            if (!e || (k & ((1u << sh) - 1))) throw std::runtime_error("Q/V weight is not an e4m3 value");
            c = k >> sh;
        }
        d[n * 2 + i] = uint8_t(c | ((h >> 8) & 0x80));
    }
    return d;
}

std::vector<uint16_t> with_tiles(const std::vector<uint16_t>& v, size_t K) {
    size_t n = v.size();
    if (K % 16 || n % (16 * K)) throw std::runtime_error("weight matrix not in 16x16 tiles");
    std::vector<uint16_t> d(n * 2);
    std::copy(v.begin(), v.end(), d.begin());
    for (size_t r = 0; r < n / K; ++r)
        for (size_t k = 0; k < K; ++k) d[n + (r / 16) * 16 * K + (k / 16) * 256 + (r % 16) * 16 + k % 16] = v[r * K + k];
    return d;
}

// S_h = Q_h Q_h^T + bias depends on in_a only through A^T A, so rotating the rows of A_h changes no score. Rows made
// orthogonal (Hestenes) and sorted by falling norm: at C = 32 the 16 strongest hold 98.6-99.8% of the energy, and the fast
// mode's kernels (LT_Q16) use only those
static H16 lr_keys(const H16& a, int C, int X) {
    H16 o(a.size());
    for (int h = 0; h < X / 32; ++h) {
        double m[32][32];
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) m[r][c] = h2f(a[size_t(h) * 32 * C + r * C + c]);
        for (int sweep = 0; sweep < 40; ++sweep) {
            bool any = false;
            for (int p = 0; p < 32; ++p)
                for (int q = p + 1; q < 32; ++q) {
                    double aa = 0, bb = 0, ab = 0;
                    for (int i = 0; i < 32; ++i) aa += m[p][i] * m[p][i], bb += m[q][i] * m[q][i], ab += m[p][i] * m[q][i];
                    if (ab == 0 || std::fabs(ab) <= 1e-13 * std::sqrt(aa * bb)) continue;
                    any = true;
                    double z = (bb - aa) / (2 * ab), t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z)), co = 1 / std::sqrt(1 + t * t), si = co * t;
                    for (int i = 0; i < 32; ++i) { double x = m[p][i], y = m[q][i]; m[p][i] = co * x - si * y, m[q][i] = si * x + co * y; }
                }
            if (!any) break;
        }
        int ord[32];
        double nrm[32];
        for (int r = 0; r < 32; ++r) {
            ord[r] = r, nrm[r] = 0;
            for (int i = 0; i < 32; ++i) nrm[r] += m[r][i] * m[r][i];
        }
        std::stable_sort(ord, ord + 32, [&](int x, int y) { return nrm[x] > nrm[y]; });
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) o[size_t(h) * 32 * C + r * C + c] = f2h(float(m[ord[r]][c]));
    }
    return o;
}

// O_h out_h = P (x in_b_h^T) out_h^T: the value path is linear, so at C = 32, where a head has as many dims as channels,
// wout_h in_b_h in in_b's layout makes the out projection unnecessary (LT_VO)
static H16 vo_values(const H16& in_b, const H16& out, int C, int X) {
    H16 m(in_b.size());
    for (int h = 0; h < X / 32; ++h)
        for (int d = 0; d < 32; ++d)
            for (int k = 0; k < C; ++k) {
                double v = 0;
                for (int e = 0; e < 32; ++e) v += double(h2f(out[size_t(d) * X + h * 32 + e])) * h2f(in_b[size_t(h * 32 + e) * C + k]);
                m[size_t(h) * 32 * C + d * C + k] = f2h(float(v));
            }
    return m;
}

// fp16 bits -> OCP e4m3 code, round-to-nearest-even with satfinite semantics: |x| >= 448 (and inf/NaN)
// maps to the largest finite code +-448. The NaN codes 0x7f/0xff are never emitted.
uint8_t e4m3_rne(uint16_t h) {
    const float x = h2f(h);
    const uint32_t s = uint32_t(x < 0.0f) << 7;
    const float a = std::fabs(x);
    if (std::isnan(a) || a >= 448.0f) return uint8_t(s | 0x7e);
    const float sc = std::ldexp(a, 9);                  // in units of the e4m3 subnormal step 2^-9
    if (sc < 8.0f) {                                    // e4m3 subnormal / zero (ties-to-even at .5)
        const float r = std::nearbyint(sc);
        return uint8_t(s | (r >= 7.5f ? 8u : uint32_t(r)));
    }
    int ex;
    const float m = std::frexp(a, &ex);                // a = m * 2^ex, m in [0.5, 1)
    float r = std::nearbyint(m * 16.0f);               // 4-bit significand, [8, 16)
    int E = ex - 1;
    if (r >= 16.0f) { r -= 8.0f; E += 1; }              // carry into the exponent
    const uint32_t code = (uint32_t(E + 7) << 3) | (uint32_t(r) - 8u);
    return uint8_t(s | (code > 0x7e ? 0x7e : code));
}
Buffer Engine::upload_qv(const H16& v, const H16& lr, bool pack_fp8) {
    if (v.empty()) return {};
    auto d = qv_bytes(v.data(), v.size());
    const size_t base = v.size() * 3;
    d.resize(base + lr.size() * (pack_fp8 ? 3 : 2));   // LT_Q16 reads lr at 3 n bytes; LT_VO8 reads e4m3(lr) at 5 n bytes
    if (!lr.empty()) {
        std::memcpy(d.data() + base, lr.data(), lr.size() * 2);
        if (pack_fp8) {
            const size_t e8 = base + lr.size() * 2;
            for (size_t i = 0; i < lr.size(); ++i) d[e8 + i] = e4m3_rne(lr[i]);
        }
    }
    return pack_bytes(dev_, fixed_, d.data(), d.size());
}

void Engine::upload_stage(const StageWeights& s, StageBufs& b, bool pack_fp8) {
    auto U = [&](Buffer& dst, const H16& v) { if (!v.empty()) pack_bytes(dev_, fixed_, v.data(), v.size() * 2, &dst); else dst = {}; };
    auto UQ = [&](Buffer& dst, const H16& v, const H16& lr) {
        if (v.empty()) { dst = {}; return; }
        auto d = qv_bytes(v.data(), v.size());
        const size_t base = v.size() * 3;
        d.resize(base + lr.size() * (pack_fp8 ? 3 : 2));
        if (!lr.empty()) {
            std::memcpy(d.data() + base, lr.data(), lr.size() * 2);
            if (pack_fp8) {
                const size_t e8 = base + lr.size() * 2;
                for (size_t i = 0; i < lr.size(); ++i) d[e8 + i] = e4m3_rne(lr[i]);
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    UQ(b.in_a, s.b.in_a, s.b.C == 32 ? lr_keys(s.b.in_a, s.b.C, s.b.X) : H16{});
    UQ(b.in_b, s.b.in_b, s.b.C == 32 ? vo_values(s.b.in_b, s.b.out, s.b.C, s.b.X) : H16{});
    // LT_MLP8: fc1/fc2 get an RNE-saturated e4m3 code copy of the ORIGINAL (untiled) matrix appended after
    // the fp16 values + tiles, natural [row][K] order - the fast kernels load it straight as 1-byte A tiles
    // (zero conversions); Legacy reads only the fp16 prefix. The weights sit far inside +-448 and above the
    // e4m3 subnormal floor, so no per-tensor scaling is applied (a power-of-two scale cannot change the
    // relative quantization error of a floating-point format anyway).
    // out, fc1, fc2 (tile_codes): the codes of the tile copy follow, as in 0.1.7, where the default set's FP8 option
    // (_l8, LT_F8*) reads them at 5 n bytes
    auto UT8 = [&](Buffer& dst, const H16& tiled, const H16& orig, bool tile_codes = false) {
        if (orig.empty()) { dst = {}; return; }
        const size_t n = orig.size(), tail = pack_fp8 ? (tile_codes ? 2 * n : n) : 0;
        std::vector<uint8_t> d(tiled.size() * 2 + tail);
        std::memcpy(d.data(), tiled.data(), tiled.size() * 2);
        if (pack_fp8) {
            for (size_t i = 0; i < n; ++i) d[tiled.size() * 2 + i] = e4m3_rne(orig[i]);
            if (tile_codes) {
                auto q = qv_bytes(tiled.data() + n, n);
                std::memcpy(d.data() + tiled.size() * 2 + n, q.data() + 2 * n, n);
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    // WP-D5/D6 + Stage 1: keep [0, 4*C*X) fp16+tiles and [4*C*X, 5*C*X) natural e4m3 byte-identical,
    // and append [5*C*X, 6*C*X) head-major 16x16 tiled e4m3 [hd][n][hl][lr][lk] (256 B/tile)
    // so all 2*(C/16) tiles of head hd are contiguous and tile offsets fit immediate load offsets.
    auto UT8_OUT = [&](Buffer& dst, const H16& tiled, const H16& orig, int C, int X) {
        if (orig.empty()) { dst = {}; return; }
        const size_t n = orig.size();
        if (pack_fp8 && ((C % 16) != 0 || (X % 32) != 0 || n != size_t(C) * size_t(X)))
            throw std::runtime_error("W_out dimensions not aligned to 16x32 head tiles");
        std::vector<uint8_t> d(tiled.size() * 2 + (pack_fp8 ? 2 * n : 0));
        std::memcpy(d.data(), tiled.data(), tiled.size() * 2);
        if (pack_fp8) {
            const size_t nat_off = tiled.size() * 2;
            const size_t til_off = nat_off + n;
            const size_t NT = size_t(C) / 16;
            for (size_t r = 0; r < size_t(C); ++r) {
                const size_t row_tile = r >> 4, lr = r & 15;
                for (size_t k = 0; k < size_t(X); ++k) {
                    const uint8_t code = e4m3_rne(orig[r * size_t(X) + k]);
                    d[nat_off + r * size_t(X) + k] = code;
                    const size_t hd = k >> 5, hl = (k >> 4) & 1, lk = k & 15;
                    const size_t tile_idx = (hd * NT + row_tile) * 2 + hl;
                    d[til_off + tile_idx * 256 + lr * 16 + lk] = code;
                }
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    // the default set's _l8 reads 0.1.7's tile codes at 5 n bytes, the ACO set its head-major tiles there
    if (aco_layout_) UT8_OUT(b.out, with_tiles(s.b.out, s.b.X), s.b.out, s.b.C, s.b.X);
    else UT8(b.out, with_tiles(s.b.out, s.b.X), s.b.out, true);
    U(b.out_b, s.b.out_b);
    UT8(b.fc1, with_tiles(s.b.fc1, s.b.C), s.b.fc1, true);
    U(b.fc1_b, s.b.fc1_b);
    UT8(b.fc2, with_tiles(s.b.fc2, 4 * s.b.C), s.b.fc2, true);
    U(b.fc2_b, s.b.fc2_b);
    U(b.bias, s.b.bias);
    U(b.dfn_w, s.dfn_w);
    U(b.dfn_b, s.dfn_b);
    // the enc1 buffer (its input merge after the merge) and up_w at C <= 64: their e4m3 codes after the fp16 values, for the
    // fast mode's LT_MI8 / LT_UP8 products (the regular kernels never read past the fp16)
    auto U8 = [&](Buffer& dst, const H16& v) {
        if (v.empty()) { dst = {}; return; }
        auto d = qv_bytes(v.data(), v.size());
        pack_bytes(dev_, fixed_, d.data(), d.size(), &dst);
    };
    // LT_MRG8 (enc2+ output merge): the e4m3 codes of the ORIGINAL (untiled) [Co][4C] follow the
    // fp16 values + tiles (offset tiled.size() * 2 = 16 * Co * C bytes, matching the shader's
    // MRG_W8); the fp16 prefix stays byte-identical for the regular kernels. Tail bytes = Co*4C
    // exactly, so every A-tile read stays inside the packed blob by construction.
    if (s.Co && s.mrg_w.size() == size_t(s.Co) * 4 * s.b.C) UT8(b.mrg_w, with_tiles(s.mrg_w, 4 * s.b.C), s.mrg_w);
    else if (s.Co) U8(b.mrg_w, s.mrg_w);
    else U(b.mrg_w, s.mrg_w);
    U(b.mrg_b, s.mrg_b);
    // Every stage keeps the exact e4m3 codes of up_w after its fp16 values: Stage 3's native-FP8 products read
    // the tail directly, and with the fp16-only buffer a deep dec_up B-tile read walks past the packed wb blob's
    // end on the units weight layout (test_asi_units tripped a device removal; the bench layout happened not to).
    // The fp16 prefix is byte-identical, so the regular kernels are unaffected either way.
    if (!s.up_w.empty()) U8(b.up_w, s.up_w);
    U(b.up_b, s.up_b);
}

void Engine::init(Gpu& dev, const Kernels& k, const Weights& w, bool pack_fp8) {
    dev_ = &dev, base_ = k_ = &k, w_ = &w;
    std::vector<uint8_t> blob;
    std::vector<Buffer*> refs;
    blob.reserve(24ull << 20);
    t_pack_blob = &blob;
    t_pack_refs = &refs;
    for (int s = 0; s < 6; ++s) upload_stage(w.enc[s], enc_[s], pack_fp8);
    for (int l = 0; l < 5; ++l) upload_stage(w.dec0[l], dec0_[l], pack_fp8), upload_stage(w.dec1[l], dec1_[l], pack_fp8);
    // EMB8 (ENC_EMBED, W1 body): the exact e4m3 codes of the embed MLP's [64][64] + [32][64]
    // follow the fp16 values (offset 12,288 B, codes 6,144 B; the weights sit far inside +-448).
    // The fp16 prefix stays byte-identical - the Legacy embed reads only it.
    {
        std::vector<uint8_t> d(w.embed_w.size() * (pack_fp8 ? 3 : 2));
        std::memcpy(d.data(), w.embed_w.data(), w.embed_w.size() * 2);
        if (pack_fp8) {
            const size_t e8 = w.embed_w.size() * 2;
            for (size_t i = 0; i < w.embed_w.size(); ++i) d[e8 + i] = e4m3_rne(w.embed_w[i]);
            // P2-5 (K=32 reset): reuse unused fc1 columns 48..63 in the E4M3 tail (+0 B VRAM) to hold
            // [16..24, 34..37, 0, 0, 0] for hist_disabled() without optional guides (Legacy FP16 prefix untouched).
            // The ACO set's layout: the default set keeps 0.1.7's tail.
            for (size_t r = 0; aco_layout_ && r < 64; ++r) {
                for (size_t j = 0; j < 9; ++j) d[e8 + r * 64 + 48 + j] = d[e8 + r * 64 + 16 + j];
                for (size_t j = 0; j < 4; ++j) d[e8 + r * 64 + 57 + j] = d[e8 + r * 64 + 34 + j];
            }
        }
        pack_bytes(dev_, fixed_, d.data(), d.size(), &embed_w_);
    }
    pack_bytes(dev_, fixed_, w.embed_b.data(), w.embed_b.size() * 2, &embed_b_);
    pack_bytes(dev_, fixed_, w.lut.data(), w.lut.size() * 2, &lut_);
    H16 masks(512);
    for (int i = 0; i < 256; ++i) masks[i] = (i % 16) < 8 ? 0x3c00 : 0, masks[256 + i] = (i % 16) < 8 ? 0 : 0x3c00;
    pack_bytes(dev_, fixed_, masks.data(), masks.size() * 2, &masks_);
    auto tab = value_tables(), bic = bicubic_table();
    pack_bytes(dev_, fixed_, tab.data(), tab.size() * 4, &tab_);
    pack_bytes(dev_, fixed_, bic.data(), bic.size() * 4, &bicubic_);
    t_pack_blob = nullptr;
    t_pack_refs = nullptr;
    if (!blob.empty()) {
        Buffer wb = dev.create(blob.size() + 64);
        dev.upload(wb, blob.data(), blob.size());
        fixed_.push_back(wb);
        for (Buffer* r : refs) r->addr += wb.addr;
    }
    flow_ = dev.create(10 * 1280 * 4), fixed_.push_back(flow_);
    gtab_ = dev.create(sizeof(GuideTable)), fixed_.push_back(gtab_);
    hist_smp_ = dev.sampler(true, true);
    // the fast mode's deep levels (set_deep): gpu/fastmode.cmake's LT_ENGINE_DEEP, or ONR_RR_DEEP=mode,level,period,guard
    // (measurements; 0 turns it off)
    const char* e = getenv("ONR_RR_DEEP");
    deep_on_ = e != nullptr;
#ifdef ONR_LT_DEEP
    if (!e) e = ONR_LT_DEEP;
#endif
    if (e && *e) {
        int m = 0, l = 4, p = 2, g = 0;
        sscanf(e, "%d,%d,%d,%d", &m, &l, &p, &g);
        if (m >= 0 && m <= 3 && l >= 3 && l <= 5 && p >= 1) set_deep(m, l, p, g);
        deep_pair_ = !getenv("ONR_RR_DEEP_SERIAL");
        if (const char* q = getenv("ONR_RR_DEEP_PART")) deep_part_ = atoi(q), deep_pair_ = false;
    }
    cap_init();
}

void Engine::drop_display_history() {
    for (auto& b : dh_)
        if (b.addr) dev_->destroy(b);
    nr_frame_ = ~0ull;
}

void Engine::drop_transparency_history() {
    for (auto& b : tlh_)
        if (b.addr) dev_->destroy(b);
    for (auto& b : toh_)
        if (b.addr) dev_->destroy(b);
    tl_last_ = to_last_ = false;
}

void Engine::destroy() {
    if (!dev_) return;
    if (cap_.enabled) cap_destroy();
    drop_display_history();
    drop_transparency_history();
    for (auto& i : hist_img_) dev_->destroy(i);
    for (auto& h : hist_)
        if (h.addr) dev_->destroy(h);
    if (hist_smp_) dev_->destroy(hist_smp_), hist_smp_ = VK_NULL_HANDLE;
    for (auto& b : sized_) dev_->destroy(b);
    for (auto& b : fixed_) dev_->destroy(b);
    sized_.clear(), fixed_.clear();
    alloc_render_ = alloc_output_ = {};
    dev_ = nullptr;
}

std::vector<std::string> Engine::flow_kernel_names() {
    return {"enc_stage_96_128_128_fl", "enc_stage_128_128_160_fl", "enc_stage_160_256_160_fl", "enc_stage_160_256_0_fl", "dec_up_160_256_160_fl",
            "dec_dfn_160_256_fl", "dec_up_128_128_160_fl", "dec_dfn_128_128_fl", "dec_up_96_128_128_fl", "dec_dfn_96_128_fl"};
}

std::vector<std::string> Engine::kernel_names(const Weights& w, bool fast) {
    std::string f = fast ? "_f" : "";
    auto d = [](const BlockWeights& b) { return std::to_string(b.C) + "_" + std::to_string(b.X); };
    std::vector<std::string> n = {"pooled_history2", "ae", "enc0_attr" + f, "post" + f, "downsample", "downsample_tl", "post_tile",
                                  "dfn_export", "dfn_import", "post_dlt" + f, "enc0_stage_32_64" + f};
    if (!fast) n.insert(n.end(), {"post_fixup", "post_fixup_dlt"});   // the k8 post's fixup pass (_f has none)
    for (int s = 1; s <= 5; ++s) n.push_back("enc_stage_" + d(w.enc[s].b) + "_" + std::to_string(w.enc[s].Co) + f);
    for (int l = 4; l >= 0; --l) {
        n.push_back("dec_up_" + d(w.dec0[l].b) + "_" + std::to_string(w.dec0[l].Cp) + f);
        n.push_back((l ? "dec_dfn_" : "dec_head_") + d(w.dec1[l].b) + f);
    }
    return n;
}

// The fast mode's frame-scoped buffers in one arena, by when each is live (launch order in record_net; every overlap
// below has a barrier between its last read and its first write). Returns the bytes; with base, sets the addresses.
//   R0  enc0 tensor (attr .. dec_up_0), then the head's tile, ajab and mvf (head .. post)
//   R1  enc0 DFN (enc0 .. head)
//   R2  the image (attr .. enc0), then enc1's DFN and the small decoder levels (.. dec_dfn_1), then the head's DFN
//   X   enc0's DFN pool + the attribute records (attr .. enc1)
//       enc1's pooled outputs, enc2..5, dec0_2, dec1_2 from the bottom, enc1's tensor at the top (enc1 .. dec_up_1)
//       dec0_1 from the bottom (dec_up_1 .. dec_dfn_1); dec1_1's tensor in enc1's place, its DFN just below (.. dec_up_0 / head)
//       dec0_0 from the bottom (dec_up_0 .. head); aniso at the top (head .. post_tile)
//   R1 up  the post's colour (post .. downsample)
// The levels on row flags (enc2 .. dec2_1) run without barriers: they never share bytes with each other.
size_t Engine::fast_layout(I2 pad, size_t rp, size_t ip, uint64_t base) {
    auto A = [](size_t n) { return (n + 64 + 255) & ~size_t(255); };
    auto at = [&](size_t off, size_t n) { Buffer b{}; b.addr = base + off, b.size = n; return b; };
    auto px = [&](int l) { I2 z = shr(pad, l); return size_t(z.x) * z.y; };
    const size_t p0 = px(0), p1 = px(1), t24 = A(rp * 24), t8 = A(rp * 8), t4 = A(rp * 4);
    const size_t r0 = std::max(A(p0 * w_->enc[0].b.C), t24 + 2 * t4), r1 = r0, img = A(p0 * 8), r2 = r1 + A(p0 * 8);
    tile_ = at(0, rp * 24), ajab_ = at(t24, rp * 4), mvf_ = at(t24 + t4, rp * 4), aniso_ = {}, fix_ = {};
    enc_l_[0].tensor = at(0, p0 * w_->enc[0].b.C), enc_l_[0].dfn = at(r1, p0 * 8), enc_l_[0].pooled = {};
    img_ = at(r2, p0 * 8), dec1_l_[0].dfn = at(r2, p0 * 8), dec1_l_[0].tensor = {};
    size_t c2 = r2;
    auto R2 = [&](size_t n) { Buffer b = at(c2, n); c2 += A(n); return b; };
    enc_l_[1].dfn = R2(p1 * 8);
    for (int l : {3, 4}) dec0_l_[l].tensor = R2(px(l) * w_->dec0[l].b.C), dec1_l_[l].tensor = R2(px(l) * w_->dec1[l].b.C);
    for (int l : {2, 3, 4}) dec1_l_[l].dfn = R2(px(l) * 8);
    const size_t x = std::max(c2, r2 + img);
    const size_t pool = A(p0 / 4 * 8), t1 = A(p1 * std::max(w_->enc[1].b.C, w_->dec1[1].b.C)), d1 = A(p1 * 8);
    // the middle stack, from the pool up
    size_t b = pool;
    auto B = [&](size_t n) { Buffer r = at(x + b, n); b += A(n); return r; };
    enc_l_[1].pooled = B(p1 / 4 * std::max(w_->enc[1].Co, 32)), enc_l_[1].dfn_pool = B(p1 / 4 * 8);
    for (int s = 2; s < 6; ++s) {
        enc_l_[s].tensor = B(px(s) * w_->enc[s].b.C), enc_l_[s].dfn = B(px(s) * 8);
        enc_l_[s].pooled = B(px(s) / 4 * std::max(w_->enc[s].Co, 32)), enc_l_[s].dfn_pool = B(px(s) / 4 * 8);
    }
    dec0_l_[2].tensor = B(px(2) * w_->dec0[2].b.C), dec1_l_[2].tensor = B(px(2) * w_->dec1[2].b.C);
    const size_t d00 = A(p0 * w_->dec0[0].b.C), d01 = A(p1 * w_->dec0[1].b.C), attr = A(p0 * 48);
    const size_t xn = std::max({pool + attr, b + t1, d00 + d1 + t1, d01 + d1 + t1, t8 + t1});
    enc_l_[0].dfn_pool = at(x, p0 / 4 * 8), attr_ = at(x + pool, p0 * 48);
    enc_l_[1].tensor = at(x + xn - t1, p1 * w_->enc[1].b.C), dec1_l_[1].tensor = at(x + xn - t1, p1 * w_->dec1[1].b.C);
    dec1_l_[1].dfn = at(x + xn - t1 - d1, p1 * 8);
    dec0_l_[0].tensor = at(x, p0 * w_->dec0[0].b.C), dec0_l_[1].tensor = at(x, p1 * w_->dec0[1].b.C);
    aniso_ = at(x + xn - t1, rp * 8);
    const size_t f4 = A(ip * 4);
    frg_ = at(r1, ip * 4), fb_ = at(r1 + f4, ip * 2);
    return std::max(x + xn, r1 + f4 + A(ip * 2));
}

void Engine::resize(I2 render, I2 output, I2 max_render) {
    I2 cap = {std::max({render.x, max_render.x, alloc_render_.x}),
              std::max({render.y, max_render.y, alloc_render_.y})};
    const bool out_changed = output.x != alloc_output_.x || output.y != alloc_output_.y;
    const bool need_alloc = sized_.empty() || out_changed || sized_fast_ != fast_ ||
                            cap.x > alloc_render_.x || cap.y > alloc_render_.y;
    last_resize_allocated_ = need_alloc;
    if (out_changed) {
        drop_display_history();
        drop_transparency_history();
    } else {
        nr_frame_ = ~0ull;
        tl_last_ = to_last_ = false;
    }
    render_ = render, output_ = output;
    deep_wrote_ = deep_wb_[0] = deep_wb_[1] = ~0ull;
    internal_ = {output.x * 3 / 2, output.y * 3 / 2};
    ds_ = half_up(internal_), ds2_ = half_up(ds_);
    pad_ = {(render.x + 31) & ~31, (render.y + 31) & ~31};
    const size_t rp = size_t(render.x) * render.y, ip = size_t(internal_.x) * internal_.y;
    if (need_alloc) {
        for (auto& b : sized_) dev_->destroy(b);
        sized_.clear();
        alloc_render_ = cap;
        alloc_output_ = output;
        const I2 apad = {(cap.x + 31) & ~31, (cap.y + 31) & ~31};
        const size_t arp = size_t(cap.x) * cap.y;
        auto S = [&](size_t n) { Buffer b = make(n); sized_.push_back(b); return b; };
        const bool need_hist = out_changed || !hist_[0].addr;
        if (need_hist) {
            for (auto& i : hist_img_) dev_->destroy(i);
            for (auto& h : hist_) if (h.addr) dev_->destroy(h);
        }
        struct BatchScope {
            Gpu* d;
            ~BatchScope() {
                if (!d) return;
                try { d->end_batch(); } catch (...) {}   // an exception is on its way already
            }
        } batch{dev_};
        dev_->begin_batch();
        if (fast_) {
            arena_ = S(fast_layout(apad, arp, ip, 0));
        } else {
            for (int s = 0; s < 6; ++s) {
                I2 z = shr(apad, s);
                size_t px = size_t(z.x) * z.y;
                int C = w_->enc[s].b.C, Co = w_->enc[s].Co;
                enc_l_[s].tensor = S(px * C), enc_l_[s].dfn = S(px * 8);
                enc_l_[s].pooled = s ? S(px / 4 * std::max(Co, 32)) : Buffer{};
                enc_l_[s].dfn_pool = S(px / 4 * 8);
            }
            for (int l = 0; l < 5; ++l) {
                I2 z = shr(apad, l);
                size_t px = size_t(z.x) * z.y;
                dec0_l_[l].tensor = S(px * w_->dec0[l].b.C);
                dec1_l_[l].tensor = l ? S(px * w_->dec1[l].b.C) : Buffer{};
                dec1_l_[l].dfn = S(px * 8);
            }
            // 48 fp16 attributes per image pixel
            attr_ = S(arp * 96), img_ = S(size_t(apad.x) * apad.y * 8);
        }
        ero_ = S(arp * 4), nond_ = S(arp * 4);
        for (int i = 0; i < 2; ++i) {
            pmv2_[i] = S(arp * 8);
            expo_[i] = S(4);
        }
        // read before this frame's write (enc0_attr; the head and the post write them later): one buffer for both
        hidden_[0] = hidden_[1] = S(arp * 4), down_[0] = down_[1] = S(size_t(ds_.x) * ds_.y * 4);
        pdst_ = S(size_t(ds2_.x) * ds2_.y * 4), acc_ = S(16), blk_ = S(16);
        if (!fast_) {
            tile_ = S(arp * 24);
            fix_ = S(post_fix_bytes(internal_)), frg_ = S(ip * 4), fb_ = S(ip * 2);
            ajab_ = S(arp * 4), mvf_ = S(arp * 4), aniso_ = S(arp * 8);
        }
        prm_ = S(kBlockBytes + 64);
        attr_wide_ = {};
        for (int i = 0; i < 2; ++i) deep_t_[i] = deep_d_[i] = {};
        if (need_hist) {
            for (int i = 0; i < 2; ++i) hist_[i] = make(ip * 8);
        }
        batch.d = nullptr;
        dev_->end_batch();
        if (need_hist) {
            for (int i = 0; i < 2; ++i) {
                hist_img_[i] = dev_->alias_image(hist_[i], uint32_t(internal_.x), uint32_t(internal_.y), VK_FORMAT_R16G16B16A16_SFLOAT, 8);
                if (hist_img_[i].img) dev_->set_texture(uint32_t(i), hist_img_[i], hist_smp_);
            }
        }
        sized_fast_ = fast_;
    }
    if (fast_) fast_layout(pad_, rp, ip, arena_.addr);
    if (cap_.enabled) {
        cap_.active_slot = -1;
        if (need_alloc && cap_.recording) {
            // Output resolution or backing buffer allocation changed: abort active clip explicitly.
            // Intra-capacity DRS render changes (!need_alloc) keep recording seamlessly per-frame.
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "[openrr capture] clip_%04u aborted at frame %u/%u: output/capacity resized (%dx%d -> %dx%d)\n",
                          cap_.clip_id, cap_.clip_frame, cap_.clip_frames, render.x, render.y, output.x, output.y);
            cap_.recording = false;
            cap_.active_clip_dir.clear();
#ifdef _WIN32
            OutputDebugStringA(msg);
            if (cap_.start_frame < 0) {
                Beep(440, 60);
                Beep(440, 60);
            }
#else
            std::fputs(msg, stderr);
#endif
        }
    }
    fresh_ = true;
}

EncBlockPC Engine::block_pc(const StageWeights& s, const StageBufs& b, uint64_t x, uint64_t y, I2 size, I2 shift) const {
    return EncBlockPC{x, y, b.in_a.addr, b.in_b.addr, b.out.addr, b.out_b.addr, b.fc1.addr, b.fc1_b.addr, b.fc2.addr, b.fc2_b.addr,
                      b.bias.addr, size, shift, s.b.ls, (size.x + shift.x + 7) / 8, masks_.addr};
}

void Engine::record(const EngineFrame& f, const Guides& g, uint64_t out) {
    record_net(f, g);
    record_post(f, out);
}

void Engine::record_net(const EngineFrame& f, const Guides& g, uint64_t dfn_out, uint32_t dfn_pitch, DfnEdit edit, bool dfn_half) {
    if (f.render.x != render_.x || f.render.y != render_.y || f.output.x != output_.x || f.output.y != output_.y)
        throw std::runtime_error("Engine::record: sizes changed without resize()");
    Gpu& d = *dev_;
    frame_lite_ = lite_on_ && lk_ && fast_;
    k_ = legacy_ && !frame_lite_ ? legacy_ : base_;
    const Kernels& K = *k_;
    const bool aco_k = aco_layout_ && k_ != legacy_;
    const Weights& W = *w_;
    const bool reset = f.reset || fresh_;
    const int cur = int(frame_ & 1), old = cur ^ 1;
    const bool odd = (frame_ & 1) != 0;
    const I2 sh_enc = odd ? I2{6, 2} : I2{2, 6}, sh_a = odd ? I2{0, 4} : I2{4, 0}, sh_b = odd ? I2{4, 0} : I2{0, 4};
    if (fresh_) {
        memcpy(prev_w2v_, f.world_to_view, sizeof prev_w2v_);
        memcpy(prev_v2c_, f.view_to_clip, sizeof prev_v2c_);
        prev_jitter_[0] = prev_jitter_[1] = 0;
    }
    // without matrices: identity view and a plain perspective, so the reflection vectors stay finite
    const float ident[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const float persp[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, -0.1f, 0};
    const float* w2v = zero_matrix(f.world_to_view) ? ident : f.world_to_view;
    const float* pw2v = zero_matrix(prev_w2v_) ? ident : prev_w2v_;
    const float* v2c = zero_matrix(f.view_to_clip) ? persp : f.view_to_clip;
    const float* pv2c = zero_matrix(prev_v2c_) ? persp : prev_v2c_;
    float mvo[2] = {0, 0};
    for (int i = 0; i < 2 && f.mv_jittered && !reset; ++i)
        if (f.mv_scale[i] != 0.0f) mvo[i] = (f.jitter[i] - prev_jitter_[i]) / f.mv_scale[i];
    Enc0BlockInput bi{f.render, internal_, ds_, {f.jitter[0], f.jitter[1]}, {prev_jitter_[0], prev_jitter_[1]},
                      {f.mv_scale[0], f.mv_scale[1]}, {mvo[0], mvo[1]}, w2v, v2c, pw2v, pv2c, W.enc0_scalars, f.depth_sign};
    auto blk = enc0_block(bi);
    if (fresh_) {
        // AE clears its sum and counter only when the last workgroup sees the expected count: a stale count never finishes
        d.fill(acc_, 0, 16, 0);
        d.fill(expo_[old], 0, 4, 0);
    }
    d.update(prm_, 0, kBlockBytes, blk.data());
    const bool dg = g.direct && direct_guides_ok();
    if (dg) d.update(gtab_, 0, sizeof(GuideTable), g.direct);
    // the small levels (enc2 .. dec2_1) on row flags instead of barriers (the _fl kernels), while level 2 has at most
    // 240 window rows (onr_flow.glsl FLOW_ROWS; the shifts add at most one)
    bool flow = flow_on_ && fast_ && (pad_.y >> 2) / 8 + 1 <= 240;
    for (const auto& n : flow_kernel_names()) flow = flow && K.has(n);
    // the deep levels from an earlier frame (set_deep): reuse skips them this frame, late reads the previous frame's
    const int DL = deep_level_;
    bool reuse = false, late = false;
    int dw = 0, dr = 0;
    if (frame_lite_ && deep_on_ && deep_mode_) {
        if (!deep_t_[0].addr) {
            const I2 z = shr({(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31}, DL);
            const size_t px = size_t(z.x) * z.y;
            for (int i = 0; i < (deep_mode_ >= 2 ? 2 : 1); ++i)
                deep_t_[i] = dev_->create(px * (DL == 5 ? W.enc[5].b.C : W.dec1[DL].b.C) + 64), deep_d_[i] = dev_->create(px * 8 + 64), sized_.push_back(deep_t_[i]), sized_.push_back(deep_d_[i]);
            deep_wrote_ = deep_wb_[0] = deep_wb_[1] = ~0ull;
        }
        if (reset) deep_since_ = 0;
        const bool can = deep_wrote_ != ~0ull && !reset && deep_since_ >= uint64_t(deep_guard_);
        if (deep_mode_ == 1) {
            reuse = can && frame_ - deep_wrote_ < uint64_t(deep_period_);
        } else if (deep_mode_ == 2) {
            late = can && frame_ - deep_wrote_ == 1, dw = cur, dr = late ? old : cur;
        } else {
            // two frames run, then each of the next two reads the one two frames before it (same window shifts)
            dw = dr = cur;
            reuse = !reset && deep_since_ >= uint64_t(deep_guard_) && ((frame_ >> 1) & 1) && deep_wb_[cur] == frame_ - 2;
            if (!reuse) deep_wb_[cur] = frame_;
        }
        ++deep_since_;
        if (!reuse) deep_wrote_ = frame_;
        if (late) flow = false;   // (measurements: the regrouped order has no row flags yet)
    }
    // measurements (ONR_RR_DEEP_PART): only the tensor (1) or only the DFN image (2) read from the earlier frame
    const int drt = deep_part_ == 2 ? dw : dr, drd = deep_part_ == 1 ? dw : dr;
    if (flow && reuse) {
        // a skipped level's row flags read as done: the first decoder kernel that runs waits on the slot before it
        // (three fills that do not overlap: nothing orders them)
        const size_t sl = size_t(DL == 5 ? 3 : DL == 4 ? 5 : 7) * 1280 * 4;
        d.fill(flow_, 0, sl, 0);
        d.fill(flow_, sl, 1280 * 4, 1);
        d.fill(flow_, sl + 1280 * 4, 10 * 1280 * 4 - sl - 1280 * 4, 0);
    } else if (flow) {
        d.fill(flow_, 0, 10 * 1280 * 4, 0);
    }

    // Resolve the exact enc0_attr / enc0_stage_32_64 kernels for this frame before launch 0 so pooled_history2
    // is skipped strictly according to the selected enc0_attr kernel object's LT_ATTR_NODS2 capability.
    static_assert(offsetof(Enc0AttrPC, ds) == 80 && offsetof(Enc0AttrPC, ds2) == 88 && offsetof(Enc0AttrPC, ds2_size) == 176,
                  "Enc0AttrPC ds/ds2 offsets must match spirv_enc0_attr_no_ds2");
    const std::string fx = sfx();
    std::string attr_k = dg ? "d3d_enc0_attr_f" : "enc0_attr" + fx;
    std::string stage_k = "enc0_stage_32_64" + fx;
    const bool want_wide = f.depth_of_field || f.responsivity;
    const bool wide = want_wide && fast_ && K.has(attr_k + "_w") && K.has(stage_k + "_w");
    if (wide) attr_k += "_w", stage_k += "_w";
    // Native OCP E4M3 attributes (_lt/_lx) share a 48 B layout across normal and wide paths.
    // Pair writer/reader kernel sets so a partial lk_ never mixes E4M3 and e5m3 records.
    const bool pair_lite = frame_lite_ && lk_ && lk_->has(attr_k) && lk_->has(stage_k);
    const bool pair_e8 = pair_lite && fp8_ok_ && aco_layout_;   // the 48 B E4M3 records are the ACO set's
    const Kernel& attr_kernel = (pair_lite ? *lk_ : K)[attr_k];

    // launches 0 and 1: DownsampledHistory2 and the exposure (one dispatch; its last block leaves acc_ at +0)
    // Skip pooled_history2 only when the selected enc0_attr kernel object was compiled with LT_ATTR_NODS2
    // (never reads pc.ds2). Default New=1 (_lt) and _lt-backfilled sets keep attr_kernel.no_ds2 == false.
    const bool ds2 = !attr_kernel.no_ds2;
    last_ds2_ran_ = !fresh_ && ds2;
    if (last_ds2_ran_) (frame_lite_ && lk_ && lk_->has("pooled_history2") ? *lk_ : K).pooled_history2(d, PooledHistory2PC{down_[old].addr, pdst_.addr, ds_, ds2_});
    AePC ae{dg ? gtab_.addr : g.color, acc_.addr, f.render, {0, 0}, {f.render.x - 1, f.render.y - 1}, expo_[cur].addr, expo_[old].addr, blk_.addr,
            float(1.0 / (429496.71875 * double(f.render.x) * double(f.render.y))), reset ? 1u : 0u,
            uint32_t(div_up(f.render.x, 16) * div_up(f.render.y, 16))};
    d.dispatch(K[dg ? "d3d_ae" : "ae"], &ae, sizeof ae, div_up(f.render.x, 16), div_up(f.render.y, 16));
    d.barrier();

    // rr2_enc0
    auto dims = [](const BlockWeights& b) { return std::to_string(b.C) + "_" + std::to_string(b.X); };
    Enc0AttrPC a{g.color, g.albedo, g.spec, g.normals, g.rough, g.depth, g.mv, g.hit, pmv2_[old].addr, hidden_[old].addr,
                 down_[old].addr, pdst_.addr, blk_.addr, prm_.addr, tab_.addr, attr_.addr, pmv2_[cur].addr, ero_.addr, nond_.addr,
                 img_.addr, f.render, ds_, ds2_, reset ? 1u : 0u, pad_, internal_, f.disocclusion, f.sss, lut_.addr, uint32_t(frame_ % 8)};
    if (dg) {
        // d3d_enc0_attr_f: dwords 0..3 unused, the guide table in place of spec
        a.color = a.albedo = a.normals = a.rough = a.depth = a.mv = a.hit = 0;
        a.spec = gtab_.addr;
    }
    // the optional guide table after the block (enc0_attr.comp, OPT_*), only when something is in it; attributes 32 / 33
    // need the 64-byte record in the fast mode, without its kernels those two guides are left out
    {
        const uint64_t keep = !fast_ || wide;
        uint64_t t[8] = {f.responsivity * keep, f.color_before_transparency, f.depth_of_field * keep, f.specular_motion, f.no_hit ? 1u : 0u};
        if (t[0] || t[1] || t[2] || t[3] || t[4]) {
            d.update(prm_, kBlockBytes, sizeof t, t);
            a.hist_off |= 2u;
        }
        if (wide && !pair_e8) {
            const I2 apad = {(alloc_render_.x + 31) & ~31, (alloc_render_.y + 31) & ~31};
            // Wide attributes must not relocate views inside the lifetime arena.
            if (!attr_wide_.addr) {
                attr_wide_ = dev_->create(size_t(apad.x) * apad.y * 64 + 64);
                sized_.push_back(attr_wide_);
            }
            a.attr = attr_wide_.addr;
        }
    }
    const std::string k32_k = "enc0_stage_32_64_k32" + fx;
    const bool reset_k32 = reset && pair_e8 && !wide && lk_->has(k32_k) && !f.sss && !f.color_before_transparency && !f.depth_of_field && !f.responsivity;
    if (reset_k32) a.hist_off |= 4u;
    const uint32_t attr_wg = attr_kernel.local_size_x ? attr_kernel.local_size_x : 64u;
    const I2 attr_g = grid(pad_.x * 8 / int(attr_wg), pad_.y / 8);
    d.dispatch(attr_kernel, &a, sizeof a, attr_g.x, attr_g.y);
    d.barrier();
    if (cap_.enabled) {
        const Buffer& cap_attr_src = (wide && !pair_e8) ? attr_wide_ : attr_;
        const uint32_t cap_attr_stride = pair_e8 ? (reset_k32 ? 32u : 48u) : (fast_ ? (wide ? 64u : 48u) : 96u);
        const uint32_t cap_attr_bytes = pair_e8 ? uint32_t(size_t(pad_.x) * pad_.y * (reset_k32 ? 32u : 48u))
                                                : (fast_ ? uint32_t(size_t(pad_.x) * pad_.y * (wide ? 64u : 48u))
                                                         : uint32_t(size_t(f.render.x) * f.render.y * 96u));
        cap_begin_frame(f, reset, pair_e8, wide, reset_k32, cap_attr_src, cap_attr_stride, cap_attr_bytes, cur, old);
    }
    {
        const StageWeights& s = W.enc[0];
        const StageBufs& b = enc_[0];
        Enc0StagePC e{};
        e.s = EncStagePC{block_pc(s, b, 0, enc_l_[0].tensor.addr, pad_, sh_enc), b.dfn_w.addr, b.dfn_b.addr, embed_w_.addr, embed_b_.addr,
                         img_.addr, enc_l_[0].dfn.addr, enc_l_[0].dfn_pool.addr, 0, s.s_dfn, I2{}};
        e.attr = (wide && !pair_e8) ? attr_wide_.addr : attr_.addr, e.lut = lut_.addr, e.frame8 = uint32_t(frame_ % 8), e.img_h = f.render.y, e.img_w = f.render.x;
        const I2 g0 = windows(e.s.b);
        d.dispatch((pair_lite ? *lk_ : K)[reset_k32 ? k32_k : stage_k], &e, sizeof e, g0.x, g0.y);
        d.barrier();
    }
    // enc1..enc5
    const bool deep = frame_lite_ && deep_on_ && deep_mode_;
    auto enc_k = [&](int s, bool fl) {
        const StageWeights& sw = W.enc[s];
        const StageBufs& b = enc_[s];
        const Level& lo = enc_l_[s - 1];
        uint64_t x = s == 1 ? lo.tensor.addr : lo.pooled.addr;
        EncStagePC p{block_pc(sw, b, x, enc_l_[s].tensor.addr, shr(pad_, s), s == 5 ? sh_a : sh_enc), b.dfn_w.addr, b.dfn_b.addr,
                     b.mrg_w.addr, b.mrg_b.addr, lo.dfn_pool.addr, enc_l_[s].dfn.addr, enc_l_[s].dfn_pool.addr, enc_l_[s].pooled.addr,
                     sw.s_dfn, s == 1 ? pad_ : I2{}};
        if (fl) p.b.mask = flow_.addr;
        if (deep && DL == 5 && s == 5) p.b.y = deep_t_[dw].addr, p.dfn_out = deep_d_[dw].addr;
        run(d, "enc_stage_" + dims(sw.b) + "_" + std::to_string(sw.Co) + (fl ? "_fl" : fx), &p, sizeof p, windows(p.b));
    };
    // decN_0 over the tensor bt of the level below, decN_1 over its DFN image bd
    auto up_k = [&](int l, bool fl, uint64_t bt) {
        I2 z = shr(pad_, l);
        const StageWeights& s0 = W.dec0[l];
        DecUpPC u{block_pc(s0, dec0_[l], enc_l_[l].tensor.addr, dec0_l_[l].tensor.addr, z, sh_a), bt, dec0_[l].up_w.addr,
                  dec0_[l].up_b.addr, shr(z, 1), s0.s98, 0};
        // dec0_1 reads the rows and columns of its windows below (out_w, out_h); the dec0_0 windows past them are skipped
        // (live_h packs live_h in bits 0..15 and live_w in bits 16..31; 0 in either half means unclipped). The default
        // set's kernels read live_h as rows only.
        if (!l && aco_k) {
            const int lh = std::max(8 * ((f.render.y + sh_b.y + 7) / 8) - sh_b.y, sh_b.y + 1);
            const int lw = std::max(8 * ((f.render.x + sh_b.x + 7) / 8) - sh_b.x, sh_b.x + 1);
            const int clh = (lh < z.y && lh < 65536) ? lh : 0;
            const int clw = (lw < z.x && lw < 65536) ? lw : 0;
            u.live_h = clh | (clw << 16);
        } else if (!l) {
            const int lh = 8 * ((f.render.y + sh_b.y + 7) / 8) - sh_b.y;
            if (lh < z.y) u.live_h = lh;
        }
        if (fl) u.b.mask = flow_.addr;
        run(d, "dec_up_" + dims(s0.b) + "_" + std::to_string(s0.Cp) + (fl ? "_fl" : fx), &u, sizeof u, windows(u.b));
    };
    auto dfn_k = [&](int l, bool fl, uint64_t bd) {
        I2 z = shr(pad_, l);
        const StageWeights& s1 = W.dec1[l];
        DecDfnPC p{};
        p.b = block_pc(s1, dec1_[l], dec0_l_[l].tensor.addr, l ? dec1_l_[l].tensor.addr : 0, z, sh_b);
        p.dfn_w = dec1_[l].dfn_w.addr, p.dfn_b = dec1_[l].dfn_b.addr;
        p.below = bd, p.skip = enc_l_[l].dfn.addr, p.dfn_out = dec1_l_[l].dfn.addr;
        p.lo_size = shr(z, 1), p.s_dfn = s1.s_dfn, p.out_h = l ? z.y : f.render.y;
        if (!l) {
            p.ajab = ajab_.addr, p.mvf = mvf_.addr, p.hidden = hidden_[cur].addr, p.aniso = aniso_.addr;
            p.k_scale = W.head_k_scale, p.k_tanh = W.head_k_tanh, p.out_w = f.render.x;
            // the head writes the post tile, unless a loop edit replaces the DFN first (post_tile then, from the DFN,
            // ajab and aniso, which the head only writes without the tile)
            tile_late_ = edit == DfnEdit::loop;
            p.tile = tile_late_ ? 0 : tile_.addr;
            // with the tile written, only the export reads the DFN image
            if (fast_ && p.tile && !dfn_out) p.dfn_out = 0;
        }
        if (fl) p.b.mask = flow_.addr;
        if (deep && l == DL) p.b.y = deep_t_[dw].addr, p.dfn_out = deep_d_[dw].addr;
        run(d, (l ? "dec_dfn_" : "dec_head_") + dims(s1.b) + (fl ? "_fl" : fx), &p, sizeof p, windows(p.b));
    };
    int l_next = 4;
    uint64_t bt = enc_l_[5].tensor.addr, bd = enc_l_[5].dfn.addr;
    if (late && DL == 4 && deep_pair_) {
        // the deep levels beside the two decoder levels above them, which read the previous frame's level 4: no kernel of
        // a pair reads what the other writes, so each pair runs without a barrier inside (the deep one launched first)
        for (int s = 1; s <= 3; ++s) enc_k(s, false), d.barrier();
        enc_k(4, false), up_k(3, false, deep_t_[dr].addr), d.barrier();
        enc_k(5, false), dfn_k(3, false, deep_d_[dr].addr), d.barrier();
        up_k(4, false, bt), up_k(2, false, dec1_l_[3].tensor.addr), d.barrier();
        dfn_k(4, false, bd), dfn_k(2, false, dec1_l_[3].dfn.addr), d.barrier();
        bt = dec1_l_[2].tensor.addr, bd = dec1_l_[2].dfn.addr;
        l_next = 1;
    } else if (late && DL == 5 && deep_pair_) {
        // enc5 beside dec4_0, which reads the previous frame's enc5 (dec4_1 too)
        for (int s = 1; s <= 4; ++s) enc_k(s, false), d.barrier();
        enc_k(5, false), up_k(4, false, deep_t_[dr].addr), d.barrier();
        dfn_k(4, false, deep_d_[dr].addr), d.barrier();
        bt = dec1_l_[4].tensor.addr, bd = dec1_l_[4].dfn.addr;
        l_next = 3;
        flow = false;
    } else {
        for (int s = 1; s <= 5; ++s) {
            if (reuse && s >= DL) break;
            const bool fl = flow && s >= 2;
            enc_k(s, fl);
            // before a skipped level the decoder no longer waits for this one through the levels between: a barrier
            if (!fl || (reuse && s == DL - 1)) d.barrier();
        }
        if (deep && DL == 5) bt = deep_t_[drt].addr, bd = deep_d_[drd].addr;
    }
    // dec4..dec0
    for (int l = l_next; l >= 0; --l) {
        if (reuse && l >= DL) {
            if (l == DL) bt = deep_t_[dr].addr, bd = deep_d_[dr].addr;
            continue;
        }
        const bool fl = flow && l >= 2;
        up_k(l, fl, bt);
        if (!fl) d.barrier();
        dfn_k(l, fl, bd);
        // dec2_1 ends the flow: everything after it reads behind a barrier
        if (!(fl && l >= 3)) d.barrier();
        bt = dec1_l_[l].tensor.addr, bd = dec1_l_[l].dfn.addr;
        if (deep && l == DL) bt = deep_t_[drt].addr, bd = deep_d_[drd].addr;
    }
    if (cap_.enabled) cap_after_head(cur);
    if (dfn_out) {
        DfnExportPC e{dec1_l_[0].dfn.addr, blk_.addr, dfn_out, f.render, pad_.x, dfn_pitch, dfn_half ? 1u : 0u};
        d.dispatch((frame_lite_ && lk_->has("dfn_export") ? *lk_ : K)["dfn_export"], &e, sizeof e, div_up(f.render.x, 16), div_up(f.render.y, 16));
    }
}

void Engine::record_post(const EngineFrame& f, uint64_t out, DfnEdit edit, const DfnImport& in) {
    Gpu& d = *dev_;
    const Kernels& K = *k_;
    const Weights& W = *w_;
    const bool reset = f.reset || fresh_;
    const int cur = int(frame_ & 1), old = cur ^ 1;
    if (!in.src) edit = DfnEdit::none;
    // loop: the edit goes into the DFN itself, then the tile is built from it; display: into the tile's three free
    // halves, after the tile (the head's or post_tile's)
    DfnImportPC im{in.src, blk_.addr, dec1_l_[0].dfn.addr, tile_.addr, f.render, pad_.x, in.pitch, in.fmt, edit == DfnEdit::display ? 1u : 0u};
    auto import = [&] {
        d.dispatch((frame_lite_ && lk_->has("dfn_import") ? *lk_ : K)["dfn_import"], &im, sizeof im, div_up(f.render.x, 16), div_up(f.render.y, 16));
        d.barrier();
    };
    if (edit == DfnEdit::loop) import();
    if (tile_late_ || edit == DfnEdit::loop) {
        K.post_tile(d, PostTilePC{dec1_l_[0].dfn.addr, ajab_.addr, aniso_.addr, tile_.addr, f.render, pad_.x});
        d.barrier();
        if (cap_.enabled) cap_after_post_tile();
    }
    tile_late_ = false;
    if (edit == DfnEdit::display) import();
    // post and downsample
    PostPC pp{};
    pp.tile = tile_.addr, pp.mvf = mvf_.addr, pp.hist_in = hist_[old].addr, pp.mv = pmv2_[cur].addr, pp.mv_eroded = ero_.addr;
    pp.mv_nondil = nond_.addr, pp.exposure = blk_.addr, pp.bicubic = bicubic_.addr, pp.hist_out = hist_[cur].addr;
    pp.out_rg = frg_.addr, pp.out_b = fb_.addr, pp.down = down_[cur].addr, pp.fix = fix_.addr;
    pp.gate_scale = W.post_gate;
    pp.scale[0] = float(f.render.x) / float(internal_.x), pp.scale[1] = float(f.render.y) / float(internal_.y);
    pp.offset[0] = f.jitter[0], pp.offset[1] = f.jitter[1];
    pp.inv_size[0] = 1.0f / float(internal_.x), pp.inv_size[1] = 1.0f / float(internal_.y);
    pp.lr_inv_size[0] = 1.0f / float(f.render.x), pp.lr_inv_size[1] = 1.0f / float(f.render.y);
    pp.size = internal_, pp.lr_size = f.render, pp.origin = {0, 0}, pp.end = internal_, pp.slice = internal_;
    pp.reset = reset ? 1u : 0u;
    // fast post: the history taps on the sampler (the same values as its hand blend)
    if (fast_ && sampler_ && hist_img_[0].img && hist_img_[1].img) pp.reset |= 16u | uint32_t(old) << 5;
    // the mode's post has no hand blend of the history (LT_POST_HW) and keeps its group's tile texels in 16 x 26 of
    // shared memory (LT_POST_LDS: render up to 2/3 of internal, DLAA): without the sampler or above that, the other post
    const bool lite_post = frame_lite_ && (pp.reset & 16u) != 0u && f.render.x * 3 <= internal_.x * 2 && f.render.y * 3 <= internal_.y * 2;
    // display: the edit as a log delta over the network's display blend, with a history of its own; a frame without
    // an edit carries that history over
    if (edit == DfnEdit::display && !display_history()) {
        const size_t ip = size_t(internal_.x) * internal_.y * 4 + 64;
        for (auto& b : dh_) b = d.create(ip);   // never read before written: the first frame takes its own delta
        nr_frame_ = ~0ull;
    }
    if (display_history() && edit != DfnEdit::loop) {
        PostDltPC pn{pp, dh_[old].addr, dh_[cur].addr, dh_alpha_};
        if (nr_frame_ == ~0ull || nr_frame_ + 1 != frame_) pn.p.reset |= 4u;
        if (edit == DfnEdit::none) pn.p.reset |= 8u;
        (lite_post && lk_->has("post_dlt_f") ? *lk_ : K).post_dlt(d, pn, fix_, fast_);
        nr_frame_ = frame_;
    } else {
        (lite_post && lk_->has("post_f") ? *lk_ : K).post(d, pp, fix_, fast_);
    }
    d.barrier();
    if (cap_.enabled) cap_after_post();
    const DownsamplePC ds{frg_.addr, fb_.addr, out, blk_.addr, internal_, f.output, {0, 0}, f.output, internal_, {0, internal_.x}};
    // out_image_: out is the origin x | y << 16 in the D3D12 output texture, written by the d3d_ variants
    const bool img = out_image_ && k_->has("d3d_downsample") && k_->has("d3d_downsample_tl");
    const bool tl = f.transparency || (img && f.transparency_view);
    if (tl && k_->has("downsample_tl")) {
        if (!tlh_[0].addr)   // never read before written: the layer's first frame takes no history
            for (auto& b : tlh_) b = d.create(size_t(f.output.x) * f.output.y * 8 + 64);
        // the parameters NGX gives the kernel (constant 0.25 weight and output / internal motion scale in its captures)
        DownsampleTlPC p{ds, f.transparency, pmv2_[cur].addr, tlh_[old].addr, tlh_[cur].addr, f.render};
        const float r[2] = {float(f.render.x), float(f.render.y)}, o[2] = {float(f.output.x), float(f.output.y)};
        const float ir[2] = {float(internal_.x), float(internal_.y)};
        for (int i = 0; i < 2; ++i) {
            p.scale[i] = r[i] / o[i], p.offset[i] = f.jitter[i], p.offset_out[i] = f.jitter[i] * (o[i] / r[i]);
            p.mv_scale[i] = o[i] / ir[i];
        }
        p.weight = 0.25f, p.reset = reset || !tl_last_ ? 1u : 0u;
        if (img) p.tl_view = f.transparency_view, p.tl_origin = f.transparency_origin;
        if (f.transparency_motion) {
            p.tlmv = f.transparency_motion, p.tlmv_size = f.transparency_motion_size;
            p.tlmv_scale[0] = f.mv_scale[0], p.tlmv_scale[1] = f.mv_scale[1];
        }
        if (f.transparency_opacity) {
            if (!toh_[0].addr)
                for (auto& b : toh_) b = d.create(size_t(f.output.x) * f.output.y * 8 + 64);
            p.op = f.transparency_opacity, p.op_hist_in = toh_[old].addr, p.op_hist_out = toh_[cur].addr;
            p.op_reset = p.reset || !to_last_ ? 1u : 0u;
        }
        const std::string tlk = img ? "d3d_downsample_tl" : "downsample_tl";
        d.dispatch((frame_lite_ && lk_->has(tlk) ? *lk_ : K)[tlk], &p, sizeof p, div_up(f.output.x, 16), div_up(f.output.y, 16));
    } else if (img) {
        d.dispatch((frame_lite_ && lk_->has("d3d_downsample") ? *lk_ : K)["d3d_downsample"], &ds, sizeof ds, div_up(f.output.x, 16), div_up(f.output.y, 16));
    } else {
        (frame_lite_ && lk_->has("downsample") ? *lk_ : K).downsample(d, ds);
    }
    tl_last_ = tl;
    to_last_ = tl_last_ && f.transparency_opacity != 0;

    memcpy(prev_w2v_, f.world_to_view, sizeof prev_w2v_);
    memcpy(prev_v2c_, f.view_to_clip, sizeof prev_v2c_);
    prev_jitter_[0] = f.jitter[0], prev_jitter_[1] = f.jitter[1];
    fresh_ = false;
    ++frame_;
}

namespace {

std::mutex g_cap_cfg_mutex;
CaptureConfig g_cap_cfg{};

void cap_debug_log(const char* msg) {
#ifdef _WIN32
    OutputDebugStringA(msg);
#else
    std::fputs(msg, stderr);
#endif
}

std::string cap_trim_quotes(std::string s) {
    const auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
        while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    }
    return s;
}

std::string cap_lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string cap_wstr_to_u8(const wchar_t* ws) {
#ifdef _WIN32
    if (!ws || !*ws) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
#else
    (void)ws;
    return {};
#endif
}

std::string cap_env_u8(const char* name, const wchar_t* wname) {
#ifdef _WIN32
    (void)name;
    if (const wchar_t* wv = _wgetenv(wname); wv && *wv) return cap_trim_quotes(cap_wstr_to_u8(wv));
    return {};
#else
    (void)wname;
    if (const char* v = std::getenv(name); v && *v) return cap_trim_quotes(std::string(v));
    return {};
#endif
}

std::string cap_exe_stem_u8() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4] = {};
    const DWORD n = GetModuleFileNameW(nullptr, buf, DWORD(std::size(buf)));
    if (n > 0 && n < std::size(buf)) {
        std::filesystem::path p(buf);
        std::string stem = path_to_u8(p.stem());
        for (char& c : stem) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 32 || c == '<' || c == '>' || c == ':' || c == '"' || c == '/' || c == '\\' || c == '|' || c == '?' || c == '*')
                c = '_';
        }
        if (!stem.empty()) return stem;
    }
#endif
    return "game";
}

std::filesystem::path cap_clip_dir_path(const std::string& base_dir, uint32_t clip_id) {
    char name[32];
    std::snprintf(name, sizeof name, "clip_%04u", clip_id);
    return u8_to_path(base_dir) / name;
}

uint64_t cap_align256(uint64_t n) { return (n + 255ull) & ~255ull; }

bool cap_has_enough_space(const std::string& base_dir, uint64_t min_free_bytes, uint64_t& avail_out) {
    avail_out = 0;
    if (min_free_bytes == 0) return true;
    std::error_code ec;
    std::filesystem::path probe = u8_to_path(base_dir);
    std::filesystem::create_directories(probe, ec);
    ec.clear();
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        auto parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
        ec.clear();
    }
    if (probe.empty()) return false;
    const auto sp = std::filesystem::space(probe, ec);
    if (ec) return false;
    avail_out = static_cast<uint64_t>(sp.available);
    return avail_out >= min_free_bytes;
}

}  // namespace

void set_capture_config(const CaptureConfig& cfg) {
    std::lock_guard<std::mutex> lock(g_cap_cfg_mutex);
    g_cap_cfg = cfg;
}

CaptureConfig get_capture_config() {
    std::lock_guard<std::mutex> lock(g_cap_cfg_mutex);
    return g_cap_cfg;
}

std::string resolve_capture_dir(const std::string& configured_dir) {
    const std::string cleaned = cap_trim_quotes(configured_dir);
    if (!cleaned.empty() && cap_lower(cleaned) != "auto") return cleaned;
    std::string base = cap_env_u8("LOCALAPPDATA", L"LOCALAPPDATA");
    if (base.empty()) base = cap_env_u8("TEMP", L"TEMP");
    if (base.empty()) return {};
    const auto p = u8_to_path(base) / "OpenRR" / "captures" / u8_to_path(cap_exe_stem_u8());
    return path_to_u8(p);
}

uint64_t estimate_capture_clip_bytes(I2 render, I2 pad, I2 internal, uint32_t frames, int ref_mode, bool fast, bool pair_e8, bool wide) {
    if (!frames || render.x <= 0 || render.y <= 0 || pad.x <= 0 || pad.y <= 0 || internal.x <= 0 || internal.y <= 0) return 0;
    const uint64_t p0 = uint64_t(pad.x) * uint64_t(pad.y);
    const uint64_t rp = uint64_t(render.x) * uint64_t(render.y);
    const uint64_t ip = uint64_t(internal.x) * uint64_t(internal.y);
    const uint64_t attr_bytes = pair_e8 ? (p0 * 48ull) : (fast ? (p0 * (wide ? 64ull : 48ull)) : (rp * 96ull));
    const uint64_t per_frame_base = 512ull + attr_bytes + p0 * 8ull + rp * 8ull + rp * 4ull + rp * 4ull + 16ull;
    const uint64_t per_ref_extra = rp * 24ull + rp * 4ull + rp * 4ull + ip * 4ull + ip * 2ull;
    const uint32_t ref_frames = (ref_mode >= 2) ? frames : (ref_mode == 1 ? std::min<uint32_t>(frames, 2u) : 0u);
    const uint64_t hist_in_bytes = (ref_mode >= 1) ? (ip * 8ull) : 0ull;
    return uint64_t(frames) * per_frame_base + uint64_t(ref_frames) * per_ref_extra + hist_in_bytes;
}

bool reserve_exclusive_clip_dir(const std::string& base_dir, uint32_t& next_clip_id, uint32_t& out_clip_id, std::string& out_dir_u8) {
    out_dir_u8.clear();
    if (base_dir.empty()) return false;
    std::error_code ec;
    const auto root = u8_to_path(base_dir);
    std::filesystem::create_directories(root, ec);
    if (ec && !std::filesystem::is_directory(root, ec)) return false;
    for (uint32_t id = next_clip_id; id < 10000u; ++id) {
        const auto cand = cap_clip_dir_path(base_dir, id);
        ec.clear();
        if (std::filesystem::create_directory(cand, ec)) {
            out_clip_id = id;
            next_clip_id = id + 1u;
            out_dir_u8 = path_to_u8(cand);
            return true;
        }
        if (ec) {
            std::error_code ec2;
            if (!std::filesystem::exists(cand, ec2)) return false;   // real filesystem/permission failure
        }
    }
    return false;
}

void Engine::cap_init() {
    cap_ = CaptureState{};
    const std::string env_dir = cap_env_u8("ONR_RR_CAPTURE_DIR", L"ONR_RR_CAPTURE_DIR");
    if (!env_dir.empty()) {
        const std::string resolved = resolve_capture_dir(env_dir);
        if (resolved.empty()) return;
        cap_.enabled = true;
        cap_.dir = resolved;
        cap_.clip_frames = kCaptureDefaultFrames;
        cap_.start_frame = -1;
        cap_.ref_mode = 1;
        cap_.min_free_bytes = kCaptureDefaultMinFreeBytes;
        if (const char* s = std::getenv("ONR_RR_CAPTURE_FRAMES"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            cap_.clip_frames = uint32_t(std::clamp<long>(v, kCaptureMinFrames, kCaptureMaxFrames));
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_START"); s && *s) {
            cap_.start_frame = std::strtoll(s, nullptr, 10);
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_REF"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            cap_.ref_mode = int(std::clamp<long>(v, 0, 2));
        }
        if (const char* s = std::getenv("ONR_RR_CAPTURE_MIN_FREE_GB"); s && *s) {
            const long v = std::strtol(s, nullptr, 10);
            if (v >= 0 && v <= 1024) cap_.min_free_bytes = uint64_t(v) * 1024ull * 1024ull * 1024ull;
        }
    } else {
        const CaptureConfig cfg = get_capture_config();
        if (!cfg.enabled) return;
        const std::string resolved = resolve_capture_dir(cfg.dir);
        if (resolved.empty()) return;
        cap_.enabled = true;
        cap_.dir = resolved;
        cap_.clip_frames = uint32_t(std::clamp(cfg.frames, kCaptureMinFrames, kCaptureMaxFrames));
        cap_.start_frame = cfg.start_frame;
        cap_.ref_mode = std::clamp(cfg.ref_mode, 0, 2);
        cap_.min_free_bytes = cfg.min_free_bytes;
    }

    // one key, polled only while the capture is armed: Pause by default (games rarely bind it), ONR_RR_CAPTURE_KEY = a
    // Windows virtual-key code (0x78 = F9)
    if (const char* s = std::getenv("ONR_RR_CAPTURE_KEY"); s && *s) {
        const long v = std::strtol(s, nullptr, 0);
        if (v > 0 && v < 256) cap_.key = int(v);
    }

    try {
        const uint32_t sentinel_words[4] = {kCapDoneMagic, kCapDoneMagic, kCapDoneMagic, kCapDoneMagic};
        cap_.done_buf = dev_->create(sizeof(sentinel_words));
        dev_->upload(cap_.done_buf, sentinel_words, sizeof(sentinel_words));
    } catch (...) {
        cap_.enabled = false;
        return;
    }

    char msg[512];
    std::snprintf(msg, sizeof msg, "[openrr capture] armed dir=%s frames=%u start=%lld ref=%d min_free_gb=%.1f key=0x%02x\n",
                  cap_.dir.c_str(), cap_.clip_frames, static_cast<long long>(cap_.start_frame), cap_.ref_mode,
                  double(cap_.min_free_bytes) / double(1024ull * 1024ull * 1024ull), cap_.key);
    cap_debug_log(msg);
}

void Engine::cap_destroy() {
    if (!cap_.enabled) return;
    cap_.recording = false;
    cap_drain_ready(true);
    for (uint32_t i = 0; i < kCapRing; ++i) {
        auto& s = cap_.ring[i];
        if (dev_ && (s.buf.res || s.buf.buf)) dev_->destroy_readback(s.buf);
        s.buf = Buffer{};
        s.map = nullptr;
        s.clip_dir.clear();
        s.serial = 0;
        s.pending = false;
        s.tracked = false;
        s.post_recorded = false;
        s.sentinel_written = false;
        s.deferred_tile = false;
    }
    if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) dev_->destroy(cap_.done_buf);
    cap_.done_buf = Buffer{};
    cap_.pending_count = 0;
    cap_.active_slot = -1;
    cap_.recording = false;
    cap_.clip_report_pending = false;
    cap_.active_clip_dir.clear();
    cap_.clip_report_dir.clear();
}

bool Engine::cap_resolve_buf(const Buffer& b, const Buffer*& out_buf, VkDeviceSize& out_off, VkDeviceSize copy_bytes) const {
    if (b.res || b.buf) {
        if (copy_bytes > b.size) return false;
        out_buf = &b;
        out_off = 0;
        return true;
    }
    if ((arena_.res || arena_.buf) && b.addr >= arena_.addr) {
        const VkDeviceSize off = b.addr - arena_.addr;
        if (off <= arena_.size && copy_bytes <= arena_.size - off) {
            out_buf = &arena_;
            out_off = off;
            return true;
        }
    }
    return false;
}

bool Engine::cap_write_slot(CapSlot& s) {
    if (!s.map || s.clip_dir.empty()) return false;
    try {
        const auto clip_dir = u8_to_path(s.clip_dir);
        std::error_code ec;
        if (!std::filesystem::is_directory(clip_dir, ec)) return false;

        uint64_t foff = sizeof(CapHeader);
        for (uint32_t i = 0; i < s.hdr.blob_count; ++i) {
            s.hdr.blobs[i].offset = foff;
            foff += s.hdr.blobs[i].bytes;
        }

        char fname[64];
        std::snprintf(fname, sizeof fname, "frame_%04u.onrcap", s.hdr.clip_frame);
        const auto final_path = clip_dir / fname;
        auto tmp_path = final_path;
        tmp_path += ".tmp";

        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            out.write(reinterpret_cast<const char*>(&s.hdr), sizeof(CapHeader));
            const auto* base = static_cast<const char*>(s.map);
            for (uint32_t i = 0; i < s.hdr.blob_count; ++i) {
                out.write(base + s.rb_off[i], std::streamsize(s.hdr.blobs[i].bytes));
            }
            out.flush();
            if (!out) {
                out.close();
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }
        // Never overwrite an already-written frame file: atomic non-replacing rename.
#ifdef _WIN32
        if (!MoveFileExW(tmp_path.c_str(), final_path.c_str(), 0)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#else
        if (std::filesystem::exists(final_path, ec)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
#endif

        ++cap_.clip_written_frames;
        return true;
    } catch (...) {
        return false;
    }
}

void Engine::cap_drain_ready(bool at_destroy) {
    if (cap_.pending_count > 0) {
        const bool dev_lost = dev_ && dev_->device_lost();
        const uint64_t cur_serial = dev_ ? dev_->recording_serial() : 0;
        for (uint32_t step = 0; step < kCapRing; ++step) {
            const uint32_t idx = (cap_.ring_cursor + step) % kCapRing;
            auto& s = cap_.ring[idx];
            if (!s.pending) continue;

            bool sentinel_ok = false;
            if (s.tracked) {
                // Confirm GPU retirement (Destroy() contract requires GPU idle, or device loss) BEFORE
                // dereferencing s.map to avoid reading readback memory while GPU writes may still be in flight.
                const bool retired = at_destroy || (dev_ && dev_->recording_retired(s.serial)) || dev_lost;
                if (!retired) continue;
                sentinel_ok = s.map && s.sentinel_written &&
                              (*reinterpret_cast<const volatile uint32_t*>(s.map) == kCapDoneMagic);
            } else {
                // Unhooked standalone/synchronous callers only (e.g. openrr_bench, which waits per frame;
                // all live game ASI sessions use tracked allocator/command-buffer retirement hooks above).
                // Never inspect the currently-recording serial; wait for the post-barrier GPU sentinel.
                if (!at_destroy && s.serial != 0 && s.serial == cur_serial) continue;
                sentinel_ok = s.map && s.sentinel_written &&
                              (*reinterpret_cast<const volatile uint32_t*>(s.map) == kCapDoneMagic);
                if (!at_destroy && !sentinel_ok && !dev_lost) continue;
            }

            if (s.post_recorded && sentinel_ok) {
                if (!cap_write_slot(s)) {
                    cap_.recording = false;
                    if (!cap_.io_error_logged) {
                        cap_.io_error_logged = true;
                        cap_debug_log("[openrr capture] write error: aborting active clip safely\n");
                    }
                }
            } else if (s.post_recorded && !sentinel_ok) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "[openrr capture] skipped unexecuted/discarded GPU slot (clip_%04u frame %u)\n",
                              s.hdr.clip_id, s.hdr.clip_frame);
                cap_debug_log(msg);
            }
            if (s.map) *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;
            s.clip_dir.clear();
            s.serial = 0;
            s.pending = false;
            s.tracked = false;
            s.post_recorded = false;
            s.sentinel_written = false;
            s.deferred_tile = false;
            if (cap_.pending_count > 0) --cap_.pending_count;
        }
    }

    // Settle clip status only after recording ends AND every pending slot in the ring has drained,
    // so out-of-order retirement of the last frame never falsely reports a complete clip as incomplete.
    if (cap_.clip_report_pending && !cap_.recording && cap_.pending_count == 0) {
        cap_.clip_report_pending = false;
        char msg[512];
        if (cap_.clip_written_frames == cap_.clip_frames) {
            std::snprintf(msg, sizeof msg, "[openrr capture] clip_%04u complete (%u/%u frames) -> %s\n",
                          cap_.clip_id, cap_.clip_written_frames, cap_.clip_frames, cap_.clip_report_dir.c_str());
            cap_debug_log(msg);
#ifdef _WIN32
            if (cap_.start_frame < 0) Beep(1320, 70);
#endif
        } else {
            std::snprintf(msg, sizeof msg, "[openrr capture] clip_%04u incomplete (wrote %u/%u frames) -> %s\n",
                          cap_.clip_id, cap_.clip_written_frames, cap_.clip_frames, cap_.clip_report_dir.c_str());
            cap_debug_log(msg);
#ifdef _WIN32
            if (cap_.start_frame < 0) {
                Beep(440, 60);
                Beep(440, 60);
            }
#endif
        }
        cap_.clip_report_dir.clear();
    }
}

void Engine::cap_copy_blob(CapSlot& s, uint32_t blob_id, const Buffer& src, uint32_t bytes) {
    if (!bytes || s.hdr.blob_count >= 12u || !dev_) return;
    const Buffer* src_buf = nullptr;
    VkDeviceSize src_off = 0;
    if (!cap_resolve_buf(src, src_buf, src_off, bytes)) return;
    const uint64_t dst_off = cap_align256(s.total_rb_bytes);
    if (dst_off + bytes > s.buf.size) return;
    dev_->copy_recorded(*src_buf, src_off, s.buf, dst_off, bytes);
    const uint32_t i = s.hdr.blob_count++;
    s.hdr.blobs[i] = CapBlobDesc{blob_id, bytes, 0};
    s.rb_off[i] = dst_off;
    s.total_rb_bytes = dst_off + bytes;
}

void Engine::cap_begin_frame(const EngineFrame& f, bool reset, bool pair_e8, bool wide, bool reset_k32,
                             const Buffer& attr_src, uint32_t attr_stride, uint32_t attr_bytes, int cur, int old) {
    cap_.active_slot = -1;
    if (cap_.pending_count > 0 || (cap_.clip_report_pending && !cap_.recording)) cap_drain_ready(false);

    if (!cap_.recording) {
        bool start_now = false;
        if (cap_.start_frame >= 0) {
            if (!cap_.auto_triggered && frame_ == uint64_t(cap_.start_frame)) {
                cap_.auto_triggered = true;
                start_now = true;
            }
        } else {
#ifdef _WIN32
            const bool combo_down = (GetAsyncKeyState(cap_.key) & 0x8000) != 0;
            start_now = combo_down && !cap_.hotkey_prev;
            cap_.hotkey_prev = combo_down;
#endif
        }
        if (start_now && cap_.pending_count == 0) {
            // Estimate worst-case clip size using DRS max allocated render extent AND worst-case
            // wide attribute layout (pair_e8=false, wide=true -> 64 B/px on fast, 96 B/px on legacy)
            // so mid-clip DRS upscale or transparent/SSS wide-attr switches never bypass the reserve.
            const I2 max_r = {std::max(render_.x, alloc_render_.x), std::max(render_.y, alloc_render_.y)};
            const I2 max_p = {(max_r.x + 31) & ~31, (max_r.y + 31) & ~31};
            const uint64_t est_bytes = estimate_capture_clip_bytes(max_r, max_p, internal_, cap_.clip_frames, cap_.ref_mode, fast_, /*pair_e8=*/false, /*wide=*/true);
            const uint64_t req_bytes = (UINT64_MAX - est_bytes < cap_.min_free_bytes) ? UINT64_MAX : (est_bytes + cap_.min_free_bytes);
            uint64_t avail = 0;
            if (!cap_has_enough_space(cap_.dir, req_bytes, avail)) {
                char msg[512];
                std::snprintf(msg, sizeof msg,
                              "[openrr capture] refused: free %.2f GiB < estimated clip %.2f GiB + reserve %.2f GiB on %s\n",
                              double(avail) / double(1024ull * 1024ull * 1024ull),
                              double(est_bytes) / double(1024ull * 1024ull * 1024ull),
                              double(cap_.min_free_bytes) / double(1024ull * 1024ull * 1024ull), cap_.dir.c_str());
                cap_debug_log(msg);
#ifdef _WIN32
                if (cap_.start_frame < 0) {
                    Beep(440, 60);
                    Beep(440, 60);
                }
#endif
                return;
            }
            uint32_t reserved_id = 0;
            std::string reserved_dir;
            if (!reserve_exclusive_clip_dir(cap_.dir, cap_.next_clip_id, reserved_id, reserved_dir)) {
                cap_debug_log("[openrr capture] refused: failed to atomically reserve exclusive clip directory\n");
#ifdef _WIN32
                if (cap_.start_frame < 0) {
                    Beep(440, 60);
                    Beep(440, 60);
                }
#endif
                return;
            }
            cap_.clip_id = reserved_id;
            cap_.active_clip_dir = std::move(reserved_dir);
            cap_.clip_report_dir = cap_.active_clip_dir;
            cap_.clip_frame = 0;
            cap_.clip_written_frames = 0;
            cap_.io_error_logged = false;
            cap_.recording = true;
            cap_.clip_report_pending = true;
            char msg[512];
            std::snprintf(msg, sizeof msg, "[openrr capture] clip_%04u start (%ux%u -> %ux%u, frames=%u, ref=%d, est=%.2f GiB) -> %s\n",
                          cap_.clip_id, render_.x, render_.y, output_.x, output_.y, cap_.clip_frames, cap_.ref_mode,
                          double(est_bytes) / double(1024ull * 1024ull * 1024ull), cap_.active_clip_dir.c_str());
            cap_debug_log(msg);
#ifdef _WIN32
            if (cap_.start_frame < 0) Beep(880, 70);
#endif
        }
    }
    if (!cap_.recording) return;

    // Pick a retired/free slot; never overwrite a slot whose GPU copy has not retired yet.
    int free_idx = -1;
    for (uint32_t step = 0; step < kCapRing; ++step) {
        const uint32_t cand = (cap_.ring_cursor + step) % kCapRing;
        if (!cap_.ring[cand].pending) {
            free_idx = int(cand);
            break;
        }
    }
    if (free_idx < 0) return;
    CapSlot& s = cap_.ring[free_idx];

    const bool is_first = (cap_.clip_frame == 0);
    const bool is_last = (cap_.clip_frame + 1u >= cap_.clip_frames);
    const bool want_ref = (cap_.ref_mode == 2) || (cap_.ref_mode == 1 && (is_first || is_last));
    const bool want_hist_in = want_ref && is_first;

    const uint64_t p0 = uint64_t(pad_.x) * uint64_t(pad_.y);
    const uint64_t rp = uint64_t(render_.x) * uint64_t(render_.y);
    const uint64_t ip = uint64_t(internal_.x) * uint64_t(internal_.y);

    const uint64_t max_attr_bytes = std::max<uint64_t>(
        attr_bytes,
        pair_e8 ? (p0 * 48ull) : (fast_ ? (p0 * (wide ? 64ull : 48ull)) : (rp * 96ull)));
    // First 256 bytes hold the GPU-written 4-byte completion sentinel (offset 0); blobs start at offset 256.
    uint64_t need = 256ull + cap_align256(max_attr_bytes) + cap_align256(p0 * 8ull) + cap_align256(rp * 8ull) +
                    cap_align256(rp * 4ull) + cap_align256(rp * 4ull) + cap_align256(16ull);
    if (want_hist_in) need += cap_align256(ip * 8ull);
    if (want_ref) need += cap_align256(rp * 24ull) + cap_align256(rp * 4ull) + cap_align256(rp * 4ull) +
                          cap_align256(ip * 4ull) + cap_align256(ip * 2ull);

    try {
        if (s.buf.size < need) {
            if (s.buf.res || s.buf.buf) dev_->destroy_readback(s.buf);
            s.map = nullptr;
            s.buf = dev_->create_readback(need, &s.map);
        }
    } catch (...) {
        s.map = nullptr;
        cap_.recording = false;
        return;
    }

    // Clear completion sentinel before recording any GPU copies into this slot.
    *reinterpret_cast<volatile uint32_t*>(s.map) = 0u;

    std::memset(&s.hdr, 0, sizeof(s.hdr));
    std::memcpy(s.hdr.magic, "ONRCAP01", 8);
    s.hdr.version = 1u;
    s.hdr.clip_id = cap_.clip_id;
    s.hdr.clip_frame = cap_.clip_frame;
    s.hdr.flags = (reset ? 1u : 0u) | (fast_ ? 2u : 0u) | (frame_lite_ ? 4u : 0u) | (pair_e8 ? 8u : 0u) |
                  (wide ? 16u : 0u) | (reset_k32 ? 32u : 0u) | (want_ref ? 64u : 0u) | (want_hist_in ? 128u : 0u);
    s.hdr.engine_frame = frame_;
    s.hdr.render_w = render_.x;
    s.hdr.render_h = render_.y;
    s.hdr.output_w = output_.x;
    s.hdr.output_h = output_.y;
    s.hdr.pad_w = pad_.x;
    s.hdr.pad_h = pad_.y;
    s.hdr.internal_w = internal_.x;
    s.hdr.internal_h = internal_.y;
    s.hdr.ds_w = ds_.x;
    s.hdr.ds_h = ds_.y;
    s.hdr.jitter[0] = f.jitter[0];
    s.hdr.jitter[1] = f.jitter[1];
    s.hdr.prev_jitter[0] = prev_jitter_[0];
    s.hdr.prev_jitter[1] = prev_jitter_[1];
    s.hdr.mv_scale[0] = f.mv_scale[0];
    s.hdr.mv_scale[1] = f.mv_scale[1];
    s.hdr.post_gate = w_->post_gate;
    s.hdr.head_k_scale = w_->head_k_scale;
    s.hdr.head_k_tanh = w_->head_k_tanh;
    s.hdr.depth_sign = f.depth_sign;
    s.hdr.attr_stride_bytes = attr_stride;
    s.hdr.blob_count = 0;

    s.clip_dir = cap_.active_clip_dir;
    s.serial = 0;
    s.tracked = false;
    s.total_rb_bytes = 256ull;   // blobs start at offset 256; offset 0 holds the GPU completion sentinel
    s.post_recorded = false;
    s.sentinel_written = false;
    s.deferred_tile = false;
    cap_.active_slot = free_idx;

    cap_copy_blob(s, 1u, attr_src, attr_bytes);
    cap_copy_blob(s, 2u, img_, uint32_t(p0 * 8ull));
    cap_copy_blob(s, 3u, pmv2_[cur], uint32_t(rp * 8ull));
    cap_copy_blob(s, 4u, ero_, uint32_t(rp * 4ull));
    cap_copy_blob(s, 5u, nond_, uint32_t(rp * 4ull));
    cap_copy_blob(s, 6u, blk_, 16u);
    if (want_hist_in) cap_copy_blob(s, 12u, hist_[old], uint32_t(ip * 8ull));
}

void Engine::cap_after_head(int cur) {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if ((s.hdr.flags & 64u) == 0u) return;
    const uint32_t rp = uint32_t(render_.x) * uint32_t(render_.y);
    if (!tile_late_) cap_copy_blob(s, 7u, tile_, rp * 24u);
    else s.deferred_tile = true;
    cap_copy_blob(s, 8u, mvf_, rp * 4u);
    cap_copy_blob(s, 9u, hidden_[cur], rp * 4u);
}

void Engine::cap_after_post_tile() {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if (!s.deferred_tile) return;
    s.deferred_tile = false;
    const uint32_t rp = uint32_t(render_.x) * uint32_t(render_.y);
    cap_copy_blob(s, 7u, tile_, rp * 24u);
}

void Engine::cap_after_post() {
    if (cap_.active_slot < 0) return;
    CapSlot& s = cap_.ring[cap_.active_slot];
    if ((s.hdr.flags & 64u) != 0u) {
        const uint32_t ip = uint32_t(internal_.x) * uint32_t(internal_.y);
        cap_copy_blob(s, 10u, frg_, ip * 4u);
        cap_copy_blob(s, 11u, fb_, ip * 2u);
    }
    // Order all prior data copies before writing the GPU completion sentinel, then establish
    // the TRANSFER_WRITE -> HOST_READ memory dependency (Vulkan).
    if (dev_ && (cap_.done_buf.res || cap_.done_buf.buf)) {
        dev_->barrier_wide();
        dev_->copy_recorded(cap_.done_buf, 0, s.buf, 0, 4u);
        dev_->flush_readback_host();
        s.sentinel_written = true;
    }
    s.serial = dev_ ? dev_->recording_serial() : 0;
    s.tracked = dev_ && dev_->recording_tracked(s.serial);
    s.post_recorded = true;
    s.pending = true;
    ++cap_.pending_count;
    cap_.ring_cursor = (uint32_t(cap_.active_slot) + 1u) % kCapRing;
    cap_.active_slot = -1;
    ++cap_.clip_frame;
    if (cap_.clip_frame >= cap_.clip_frames) {
        cap_.recording = false;
        cap_.active_clip_dir.clear();
    }
}

}  // namespace onr
