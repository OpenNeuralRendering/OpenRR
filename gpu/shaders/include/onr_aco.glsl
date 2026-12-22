// SPDX-License-Identifier: GPL-3.0-or-later
// BLD(m, ref, off, st, lay): coopMatLoad of an fp16 tile from the buffer reference ref.
// ONR_ACO_LD (the RX 7000 set for Mesa's RADV, shaders-gfx11-radv): RADV makes a coopMatLoad element by element with a
// 64-bit address per lane; here the same elements come from a uniform base + a 32-bit lane offset (the saddr form), 16 bytes
// at a time where they are consecutive. RDNA3 fragments only (onr_frag.glsl): A and B hold the 16 elements of row / column
// l % 16 in both lane halves, accumulator element j is row 2 j + h of column l % 16
#ifdef ONR_ACO_LD
#ifdef ONR_GFX11
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer AcoU { uvec4 v; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer AcoH { float16_t v; };
#define ACO_LANE (gl_SubgroupInvocationID & 15u)
// the strides go in the uniform half of the address, the lane's 32-bit byte offset l apart
#define ACO_LDAB(T, ALONG) \
void aco_ld(out T m, uint64_t base, uint off, uint st, int lay) { \
    const uint64_t b = base + uint64_t(off << 1u); \
    if (lay == ALONG) { \
        const uint64_t l = uint64_t((ACO_LANE * st) << 1u); \
        [[unroll]] for (int q = 0; q < 2; ++q) { \
            const uvec4 d = AcoU(b + uint64_t(16 * q) + l).v; \
            [[unroll]] for (int i = 0; i < 4; ++i) { const f16vec2 v = unpackFloat2x16(d[i]); m[8 * q + 2 * i] = v.x; m[8 * q + 2 * i + 1] = v.y; } \
        } \
    } else { \
        const uint64_t l = uint64_t(ACO_LANE << 1u); \
        [[unroll]] for (int i = 0; i < 16; ++i) m[i] = AcoH(b + uint64_t((uint(i) * st) << 1u) + l).v; \
    } \
}
ACO_LDAB(MA, ROW)
ACO_LDAB(MB, COL)
void aco_ld(out MH m, uint64_t base, uint off, uint st, int lay) {
    const uint64_t b = base + uint64_t(off << 1u);
    const uint h = gl_SubgroupInvocationID >> 4u;
    const uint64_t l = uint64_t((lay == COL ? ACO_LANE * st + h : h * st + ACO_LANE) << 1u);
    const uint s = lay == COL ? 2u : 2u * st;
    m = MH(0.0hf);   // RADV holds 16 halves a lane, the odd ones unused: left unset they stay alive from one loop trip to the next
    [[unroll]] for (int j = 0; j < 8; ++j) m[j] = AcoH(b + uint64_t((uint(j) * s) << 1u) + l).v;
}
#define CPBK(b, w) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        const bool hi_ = gl_SubgroupInvocationID >= 16u; \
        f16vec2 m_ = unpackFloat2x16(w[k_]), o_ = unpackFloat2x16(subgroupShuffleXor(w[k_], 16u)); \
        f16vec2 ev_ = hi_ ? o_ : m_, od_ = hi_ ? m_ : o_; \
        b[4 * k_] = ev_.x, b[4 * k_ + 1] = od_.x, b[4 * k_ + 2] = ev_.y, b[4 * k_ + 3] = od_.y; } }
#define BLD(m, ref, off, st, lay) aco_ld(m, uint64_t(ref), off, st, lay)
#else   // RDNA4 fragments: only to test the forms ONR_ACO_LD picks (PACKQ, W1 and W2 slices) on an RX 9000
#define CPBK(b, w) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { const f16vec2 m_ = unpackFloat2x16(w[k_]); b[2 * k_] = m_.x, b[2 * k_ + 1] = m_.y; } }
#define BLD(m, ref, off, st, lay) coopMatLoad(m, ref.v, off, st, lay)
#endif
// PACKQ(q): Q and V tiles (f32 accumulators used as fp16 from here on) as 4 fp16 pairs, 4 registers instead of 8;
// CPBQ / CPAQ: CPB / CPA (onr_frag.glsl) from them
#define PACKQ(q) const uvec4 q##_k = uvec4(packFloat2x16(f16vec2(q[0], q[1])), packFloat2x16(f16vec2(q[2], q[3])), packFloat2x16(f16vec2(q[4], q[5])), packFloat2x16(f16vec2(q[6], q[7])));
#define CPBQ(b, q) CPBK(b, q##_k)
#define CPAQ(a, q) CPBK(a, q##_k)
#else
#define BLD(m, ref, off, st, lay) coopMatLoad(m, ref.v, off, st, lay)
#define PACKQ(q)
#define CPBQ(b, q) CPB(b, q)
#define CPAQ(a, q) CPA(a, q)
#endif
