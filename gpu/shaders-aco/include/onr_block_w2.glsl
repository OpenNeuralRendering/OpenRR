// SPDX-License-Identifier: GPL-3.0-or-later
// Two subgroups per window (W2: C = 64 and 96, fast variant), included by onr_block_fast.glsl in place of its main.
// Subgroup w holds the 32 tokens 32 w .. 32 w + 31 (token tiles 2 w, 2 w + 1) as x^T, 2 token tiles x NT channel
// tiles in registers, and does every row-local product for them with each weight fragment serving both tiles.
// Per head only the keys cross: each subgroup stores its Q_h (token rows) and V_h^T into one LDS buffer, a barrier
// publishes them and every key tile is read back as an A operand in key order (one more barrier before the next head
// overwrites them). The prologue (decoder _0 up, enc1 input merge) and the heads work from registers; the enc1 merge to
// the next level goes through the LDS. Same products, same K order, same roundings as the transposed body.

#define MMA(acc, a, b) acc = coopMatMulAdd(a, b, acc);
#define W2Q 0u   // Q_h [64 tokens][QST] (or 1024 halves = 2048 B packed e4m3 under LT_W2_QK8)
#if defined(LT_W2_QK8) && defined(LT_PV8) && FP8QV
#define W2V 1024u // V_h^T packed e4m3 right after 2 KB Q_h (total 4 KB)
#else
#define W2V (64u * QST)   // V_h^T [32 dims][VST]
#endif
#ifdef PROF_NOGW
// timing only: weight fragments read from the LDS (values meaningless)
#define WLD(m, buf, off, stride, lay) coopMatLoad(m, lds, ((off) & 1023u) & ~15u, 16u, lay)
#else
#define WLD(m, buf, off, stride, lay) coopMatLoad(m, buf, off, stride, lay)
#endif
// the same 16 record bytes as REC2 (onr_block_fast.glsl) as e4m3 B tiles (OCP codes), for LT_UP8 / LT_MI8 / LT_MRG8
#ifndef REC2Y
#define REC2Y(ya, yb, w_) { \
        u16vec2 p0_ = unpack16(OCP4((w_)[0])), p1_ = unpack16(OCP4((w_)[1])), \
                p2_ = unpack16(OCP4((w_)[2])), p3_ = unpack16(OCP4((w_)[3])); \
        u8vec4 a0_ = unpack8(pack32(u16vec2(p0_.x, p1_.x))), a1_ = unpack8(pack32(u16vec2(p2_.x, p3_.x))); \
        u8vec4 b0_ = unpack8(pack32(u16vec2(p0_.y, p1_.y))), b1_ = unpack8(pack32(u16vec2(p2_.y, p3_.y))); \
        (ya)[0] = uintBitsToFloate4m3EXT(a0_.x); (ya)[1] = uintBitsToFloate4m3EXT(a0_.y); \
        (ya)[2] = uintBitsToFloate4m3EXT(a0_.z); (ya)[3] = uintBitsToFloate4m3EXT(a0_.w); \
        (ya)[4] = uintBitsToFloate4m3EXT(a1_.x); (ya)[5] = uintBitsToFloate4m3EXT(a1_.y); \
        (ya)[6] = uintBitsToFloate4m3EXT(a1_.z); (ya)[7] = uintBitsToFloate4m3EXT(a1_.w); \
        (yb)[0] = uintBitsToFloate4m3EXT(b0_.x); (yb)[1] = uintBitsToFloate4m3EXT(b0_.y); \
        (yb)[2] = uintBitsToFloate4m3EXT(b0_.z); (yb)[3] = uintBitsToFloate4m3EXT(b0_.w); \
        (yb)[4] = uintBitsToFloate4m3EXT(b1_.x); (yb)[5] = uintBitsToFloate4m3EXT(b1_.y); \
        (yb)[6] = uintBitsToFloate4m3EXT(b1_.z); (yb)[7] = uintBitsToFloate4m3EXT(b1_.w); }
#endif
// channel tiles n (x0n, x1n: own token tiles a, b) and planes (pl: tiles a, b)
#if NT > 4
#define W2T45(M) M(4) M(5)
#define W2P2(M) M(2, 4, 5)
#else
#define W2T45(M)
#define W2P2(M)
#endif
#define W2T(M) M(0) M(1) M(2) M(3) W2T45(M)
#define W2P(M) M(0, 0, 1) M(1, 2, 3) W2P2(M)
// C = 96: the out projection after both token tiles' attention (each wout fragment loaded once, at use) and the
// MLP in 32-neuron slices
#ifndef W2_DEFER
#if NT > 4
#define W2_DEFER 1
#else
#define W2_DEFER 0
#endif
#endif
#ifndef W2_SL
#if NT > 4
#define W2_SL 32
#else
#define W2_SL 64
#endif
#endif

#if FLOW
#include "onr_flow.glsl"
void block_main(ivec2 win);
void main() {
#if DEC_UP
    int wid_ = pc.nwx * ((pc.size.y + pc.shift.y + 7) / 8) - 1 - int(gl_WorkGroupID.x);
#else
    int wid_ = int(gl_WorkGroupID.x);
#endif
    ivec2 win = ivec2(wid_ % pc.nwx, wid_ / pc.nwx);
    flow_wait(win);
    block_main(win);
    flow_signal(win);
}
void block_main(ivec2 win) {
#else
void main() {
#if DEC_UP
    // dec1_0 walks the grid backwards, so dec1_1 (forwards) starts on the rows dec1_0 wrote last (measured: the DLAA
    // frame -0.03 ms); the enc1 skip it reads comes from DRAM either way
    int wid_ = pc.nwx * ((pc.size.y + pc.shift.y + 7) / 8) - 1 - int(gl_WorkGroupID.x);
#else
    int wid_ = int(gl_WorkGroupID.x);
#endif
    ivec2 win = ivec2(wid_ % pc.nwx, wid_ / pc.nwx);
#endif
    uint w = gl_SubgroupID, ln = gl_SubgroupInvocationID, hh = ln >> 4;
    uint ra = 32u * w, rb = ra + 16u;
    float16_t ls1 = uint16BitsToFloat16(uint16_t(pc.ls & 0xffffu));
    float16_t ls2 = uint16BitsToFloat16(uint16_t(pc.ls >> 16));
    // lane l: token r + l % 16 of each own token tile, GPU channels 8 h .. 8 h + 7 of each channel tile
    bool towna, townb;
    ivec2 tpa = token_pixel(int(ra + (ln & 15u)), win, towna), tpb = token_pixel(int(rb + (ln & 15u)), win, townb);
#if DEC_UP
    // U^T [channels][16 low-res pixels] per PixelShuffle position = up_pos A^T + b, A^T straight from the planes below
    // (lane: pixel l % 16); subgroup w does positions 2 w, 2 w + 1 into the LDS [4][16][C], read by both
    {
        ivec2 q = (8 * win - pc.shift) / 2 + ivec2(ln & 3u, (ln >> 2) & 3u);
        q = ivec2(reflect_i(q.x, pc.lo_size.x), reflect_i(q.y, pc.lo_size.y));
        U32x4View lo = U32x4View(uint64_t(pc.xlo));
        uvec4 w0 = lo.v[plane_index_sz(q, int(hh) * 16, pc.lo_size) >> 4], w1 = lo.v[plane_index_sz(q, 32 + int(hh) * 16, pc.lo_size) >> 4];
        uvec4 w2 = lo.v[plane_index_sz(q, 64 + int(hh) * 16, pc.lo_size) >> 4];
#ifdef LT_UP8
#if ENC_CP > 128
#error "LT_UP8 in the W2 body: Cp = 128 at most"
#endif
#define UP8_W E4View(uint64_t(pc.up_w) + uint64_t(8u * ENC_C * ENC_CP)).v
        QB8 a0, a1, a2, a3, a4, a5;
        REC2Y(a0, a1, w0) REC2Y(a2, a3, w1) REC2Y(a4, a5, w2)
#if ENC_CP > 96
        uvec4 w3 = lo.v[plane_index_sz(q, 96 + int(hh) * 16, pc.lo_size) >> 4];
        QB8 a6, a7;
        REC2Y(a6, a7, w3)
#define UP_K3_8(o_) coopMatLoad(w_, UP8_W, o_ + 96u, ENC_CP, ROW); MMA(u, w_, a6) coopMatLoad(w_, UP8_W, o_ + 112u, ENC_CP, ROW); MMA(u, w_, a7)
#else
#define UP_K3_8(o_)
#endif
#define UP_T(p, n) { QC8 u = QC8(bias_acc_t(pc.up_b, (p) * ENC_C + (n) * 16u)); QA8 w_; uint o_ = ((p) * ENC_C + (n) * 16u) * ENC_CP; \
            coopMatLoad(w_, UP8_W, o_, ENC_CP, ROW); MMA(u, w_, a0) coopMatLoad(w_, UP8_W, o_ + 16u, ENC_CP, ROW); MMA(u, w_, a1) \
            coopMatLoad(w_, UP8_W, o_ + 32u, ENC_CP, ROW); MMA(u, w_, a2) coopMatLoad(w_, UP8_W, o_ + 48u, ENC_CP, ROW); MMA(u, w_, a3) \
            coopMatLoad(w_, UP8_W, o_ + 64u, ENC_CP, ROW); MMA(u, w_, a4) coopMatLoad(w_, UP8_W, o_ + 80u, ENC_CP, ROW); MMA(u, w_, a5) UP_K3_8(o_) \
            ROWS8(h_, MH(u)) lds4[(((p) * 16u + (ln & 15u)) * ENC_C + (n) * 16u + 8u * hh) >> 3] = uvec4(packFloat2x16(f16vec2(h_[0], h_[1])), \
                packFloat2x16(f16vec2(h_[2], h_[3])), packFloat2x16(f16vec2(h_[4], h_[5])), packFloat2x16(f16vec2(h_[6], h_[7]))); }
#else
        MB a0, a1, a2, a3, a4, a5;

        REC2B(a0, a1, w0) REC2B(a2, a3, w1) REC2B(a4, a5, w2)
#if ENC_CP > 96
        uvec4 w3 = lo.v[plane_index_sz(q, 96 + int(hh) * 16, pc.lo_size) >> 4];
        MB a6, a7;
        REC2B(a6, a7, w3)
#define UP_K3(o_) coopMatLoad(w_, pc.up_w.v, o_ + 96u, ENC_CP, ROW); MMA(u, w_, a6) coopMatLoad(w_, pc.up_w.v, o_ + 112u, ENC_CP, ROW); MMA(u, w_, a7)
#else
#define UP_K3(o_)
#endif
#define UP_T(p, n) { ACC u = bias_acc_t(pc.up_b, (p) * ENC_C + (n) * 16u); MA w_; uint o_ = ((p) * ENC_C + (n) * 16u) * ENC_CP; \
            coopMatLoad(w_, pc.up_w.v, o_, ENC_CP, ROW); MMA(u, w_, a0) coopMatLoad(w_, pc.up_w.v, o_ + 16u, ENC_CP, ROW); MMA(u, w_, a1) \
            coopMatLoad(w_, pc.up_w.v, o_ + 32u, ENC_CP, ROW); MMA(u, w_, a2) coopMatLoad(w_, pc.up_w.v, o_ + 48u, ENC_CP, ROW); MMA(u, w_, a3) \
            coopMatLoad(w_, pc.up_w.v, o_ + 64u, ENC_CP, ROW); MMA(u, w_, a4) coopMatLoad(w_, pc.up_w.v, o_ + 80u, ENC_CP, ROW); MMA(u, w_, a5) UP_K3(o_) \
            ROWS8(h_, MH(u)) lds4[(((p) * 16u + (ln & 15u)) * ENC_C + (n) * 16u + 8u * hh) >> 3] = uvec4(packFloat2x16(f16vec2(h_[0], h_[1])), \
                packFloat2x16(f16vec2(h_[2], h_[3])), packFloat2x16(f16vec2(h_[4], h_[5])), packFloat2x16(f16vec2(h_[6], h_[7]))); }
#endif
        uint p0 = 2u * w, p1 = p0 + 1u;
#define UP_P0(n) UP_T(p0, uint(n))
#define UP_P1(n) UP_T(p1, uint(n))
#ifndef PROF_NOUP
        W2T(UP_P0) W2T(UP_P1)
#endif
    }
    WG_SYNC();
    // x^T = fma(skip, s, U) per lane: the skip's record bytes as in XIN, U of the token (position, low-res pixel)
    float16_t sc = uint16BitsToFloat16(uint16_t(pc.s_skip));
#define XIN2(xa, xb, tp, t0, pl) XT xa, xb; { ROWV(xa) ROWV(xb) uvec4 w_ = U32x4View(uint64_t(pc.x)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4]; \
        uint t_ = (t0) + (ln & 15u), ua_ = (((((t_ >> 3) & 1u) << 1) + (t_ & 1u)) * 16u * ENC_C + (((t_ >> 4) << 2) + ((t_ & 7u) >> 1)) * ENC_C + (pl) * 32u + 8u * hh) >> 1; \
        [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
            f16vec2 a_ = unpackFloat2x16(e4m3_lo(w_[k_])), b_ = unpackFloat2x16(e4m3_hi(w_[k_])); \
            f16vec2 ua = unpackFloat2x16(lds1[ua_ + uint(k_)]), ubv = unpackFloat2x16(lds1[ua_ + 8u + uint(k_)]); \
            precise f16vec2 za = fma(a_, f16vec2(sc), ua), zb = fma(b_, f16vec2(sc), ubv); \
            RT(xa)[2 * k_] = za.x, RT(xa)[2 * k_ + 1] = za.y, RT(xb)[2 * k_] = zb.x, RT(xb)[2 * k_ + 1] = zb.y; } XROWSET(xa) XROWSET(xb) }
#if FP8QV
// the same read + skip fma, and the fma's fp16 result quantized once into the e4m3 B tiles the
// heads' QV products read (the same values XOUTQ writes; RDNA4 only - gfx11 strips FP8QV)
#define XINF(xa, xb, tp, t0, pl) MH xa, xb; { uvec4 w_ = U32x4View(uint64_t(pc.x)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4]; \
        uint t_ = (t0) + (ln & 15u), ua_ = (((((t_ >> 3) & 1u) << 1) + (t_ & 1u)) * 16u * ENC_C + (((t_ >> 4) << 2) + ((t_ & 7u) >> 1)) * ENC_C + (pl) * 32u + 8u * hh) >> 1; \
        [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
            f16vec2 a_ = unpackFloat2x16(e4m3_lo(w_[k_])), b_ = unpackFloat2x16(e4m3_hi(w_[k_])); \
            f16vec2 ua = unpackFloat2x16(lds1[ua_ + uint(k_)]), ubv = unpackFloat2x16(lds1[ua_ + 8u + uint(k_)]); \
            precise f16vec2 za = fma(a_, f16vec2(sc), ua), zb = fma(b_, f16vec2(sc), ubv); \
            xa[2 * k_] = za.x, xa[2 * k_ + 1] = za.y, xb[2 * k_] = zb.x, xb[2 * k_ + 1] = zb.y; } }
// D6.0: every channel tile's skip fma first, then ONE quantization sweep over all x tiles, so
// ACO never flips MODE.FP16_OVFL (s_setreg) back and forth at each tile boundary
#define XINQ(xa, xb, ya, yb) QB8 ya, yb; { [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
        fe4m3vec2 qa_ = qe4_pair32(vec2(xa[i_], xa[i_ + 1])), qb_ = qe4_pair32(vec2(xb[i_], xb[i_ + 1])); \
        ya[i_] = qa_.x, ya[i_ + 1] = qa_.y, yb[i_] = qb_.x, yb[i_ + 1] = qb_.y; } }
#define XIN_FMA_A(pl, a, b) XINF(x0##a, x0##b, tpa, ra, uint(pl))
#define XIN_FMA_B(pl, a, b) XINF(x1##a, x1##b, tpb, rb, uint(pl))
#define XIN_QY_A(pl, a, b) XINQ(x0##a, x0##b, y0##a, y0##b)
#define XIN_QY_B(pl, a, b) XINQ(x1##a, x1##b, y1##a, y1##b)
#else
#define XIN_A(pl, a, b) XIN2(x0##a, x0##b, tpa, ra, uint(pl))
#define XIN_B(pl, a, b) XIN2(x1##a, x1##b, tpb, rb, uint(pl))
#endif
#elif ENC_MERGE_IN
#if NT != 4
#error "W2 input merge: C = 64 only"
#endif
    // rr2_enc1 input merge, transposed: x^T [channel tile][token tile] = mrg_in A^T + b, K = (2 ky + kx) CIN + c; the
    // B operands come straight from the enc0 planes (lane: token l % 16, 16 record bytes per input pixel = K tiles
    // 2 q, 2 q + 1), each weight fragment serves both token tiles
#ifdef LT_MI8
    QC8 mi00 = QC8(bias_acc_t(pc.mrg_b, ENC_CO)), mi01 = QC8(bias_acc_t(pc.mrg_b, ENC_CO + 16u)), mi02 = QC8(bias_acc_t(pc.mrg_b, ENC_CO + 32u)), mi03 = QC8(bias_acc_t(pc.mrg_b, ENC_CO + 48u));
    QC8 mi10 = mi00, mi11 = mi01, mi12 = mi02, mi13 = mi03;
#define MI_A QA8
#define MI_B QB8
#define MI_REC REC2Y
// the codes of the whole mrg_w buffer follow its fp16 values
#define MI_W(m, o) coopMatLoad(m, E4View(uint64_t(pc.mrg_w) + uint64_t(2u * (ENC_CO * 4u * ENC_C + ENC_C * 4u * ENC_CIN))).v, o, 4u * ENC_CIN, ROW)
#else
    ACC mi00 = bias_acc_t(pc.mrg_b, ENC_CO), mi01 = bias_acc_t(pc.mrg_b, ENC_CO + 16u), mi02 = bias_acc_t(pc.mrg_b, ENC_CO + 32u), mi03 = bias_acc_t(pc.mrg_b, ENC_CO + 48u);
    ACC mi10 = mi00, mi11 = mi01, mi12 = mi02, mi13 = mi03;
#define MI_A MA
#define MI_B MB
#define MI_REC REC2B
#define MI_W(m, o) WLD(m, pc.mrg_w.v, o, 4u * ENC_CIN, ROW)
#endif
    {
        uvec4 wa[4], wb[4];
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            ivec2 o = ivec2(q & 1u, q >> 1);
            wa[q] = U32x4View(uint64_t(pc.x)).v[plane_index_sz(2 * tpa + o, int(hh) * 16, pc.in_size) >> 4];
            wb[q] = U32x4View(uint64_t(pc.x)).v[plane_index_sz(2 * tpb + o, int(hh) * 16, pc.in_size) >> 4];
        }
#define MI_K(kt, ba, bb) { MI_A m_; uint o_ = ENC_CO * 4u * ENC_C + (kt) * 16u; \
            MI_W(m_, o_); MMA(mi00, m_, ba) MMA(mi10, m_, bb) \
            MI_W(m_, o_ + 16u * 4u * ENC_CIN); MMA(mi01, m_, ba) MMA(mi11, m_, bb) \
            MI_W(m_, o_ + 32u * 4u * ENC_CIN); MMA(mi02, m_, ba) MMA(mi12, m_, bb) \
            MI_W(m_, o_ + 48u * 4u * ENC_CIN); MMA(mi03, m_, ba) MMA(mi13, m_, bb) }
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            MI_B ba0, ba1, bb0, bb1;
            MI_REC(ba0, ba1, wa[q]) MI_REC(bb0, bb1, wb[q])
            MI_K(2u * q, ba0, bb0) MI_K(2u * q + 1u, ba1, bb1)
        }
    }
#if XRB
    XT x00, x01, x02, x03, x10, x11, x12, x13;
    EMB_X(x00, x01, mi00, mi01) EMB_X(x02, x03, mi02, mi03) EMB_X(x10, x11, mi10, mi11) EMB_X(x12, x13, mi12, mi13)
#else
    MH x00 = MH(mi00), x01 = MH(mi01), x02 = MH(mi02), x03 = MH(mi03), x10 = MH(mi10), x11 = MH(mi11), x12 = MH(mi12), x13 = MH(mi13);
#endif
#if FP8QV
    // the merge's fp16 output quantized once into the e4m3 B tiles the heads read (the same
    // values XOUTQ writes; RDNA4 only - gfx11 strips FP8QV)
#define XW2Q(xa, xb, ya, yb) QB8 ya, yb; { [[unroll]] for (int i_ = 0; i_ < (ya).length(); i_ += 2) { \
        fe4m3vec2 qa_ = qe4_pair32(vec2(xa[i_], xa[i_ + 1])), qb_ = qe4_pair32(vec2(xb[i_], xb[i_ + 1])); \
        ya[i_] = qa_.x, ya[i_ + 1] = qa_.y, yb[i_] = qb_.x, yb[i_ + 1] = qb_.y; } }
    XW2Q(x00, x01, y00, y01) XW2Q(x02, x03, y02, y03) XW2Q(x10, x11, y10, y11) XW2Q(x12, x13, y12, y13)
#endif
#define XIN_A(pl, a, b)
#define XIN_B(pl, a, b)
#define XIN2(xa, xb, tp, t0, pl)
#else
#define XIN2(xa, xb, tp, t0, pl) XT xa, xb; { ROWV(xa) ROWV(xb) uvec4 w_ = U32x4View(uint64_t(pc.x)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4]; \
        [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
            f16vec2 a_ = unpackFloat2x16(e4m3_lo(w_[k_])), b_ = unpackFloat2x16(e4m3_hi(w_[k_])); \
            RT(xa)[2 * k_] = a_.x, RT(xa)[2 * k_ + 1] = a_.y, RT(xb)[2 * k_] = b_.x, RT(xb)[2 * k_ + 1] = b_.y; } XROWSET(xa) XROWSET(xb) }
#if FP8QV
    // and the same bytes as e4m3 B tiles (OCP codes), as the transposed body's XIN8
#define XIN2Y(xa, xb, ya, yb, tp, pl) MH xa, xb; QB8 ya, yb; { uvec4 w_ = U32x4View(uint64_t(pc.x)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4]; \
        REC2Y(ya, yb, w_) \
        [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
            f16vec2 a_ = unpackFloat2x16(e4m3_lo(w_[k_])), b_ = unpackFloat2x16(e4m3_hi(w_[k_])); \
            xa[2 * k_] = a_.x, xa[2 * k_ + 1] = a_.y, xb[2 * k_] = b_.x, xb[2 * k_ + 1] = b_.y; } }
#endif
#if FP8QV
#define XIN_A(pl, a, b) XIN2Y(x0##a, x0##b, y0##a, y0##b, tpa, uint(pl))
#define XIN_B(pl, a, b) XIN2Y(x1##a, x1##b, y1##a, y1##b, tpb, uint(pl))
#else
#define XIN_A(pl, a, b) XIN2(x0##a, x0##b, tpa, ra, uint(pl))
#define XIN_B(pl, a, b) XIN2(x1##a, x1##b, tpb, rb, uint(pl))
#endif
#endif
#if DEC_UP && FP8QV
    W2P(XIN_FMA_A) W2P(XIN_FMA_B) W2P(XIN_QY_A) W2P(XIN_QY_B)
#else
    W2P(XIN_A) W2P(XIN_B)
#endif
// FP8 W_out: head-major 16x16 tiled e4m3 (+5*C*X, stride=16) + cross-head full FP32 (QC8) accumulation.
#if defined(LT_W2_WOUT8) && LT_W2_WOUT8
#if ONR_GFX11 || !defined(LT_PV8) || !FP8QV || !defined(LT_MLP8)
#error "LT_W2_WOUT8 requires RDNA4 && LT_PV8 && FP8QV && LT_MLP8"
#endif
#define WOUT8_ON 1
#else
#define WOUT8_ON 0
#endif

#if WOUT8_ON
#define DECL_C0(n) QC8 c0##n = QC8(bias_acc_t(pc.out_b, uint(n) * 16u));
#define DECL_C1(n) QC8 c1##n = c0##n;
#else
#define DECL_C0(n) ACC c0##n = bias_acc_t(pc.out_b, uint(n) * 16u);
#define DECL_C1(n) ACC c1##n = c0##n;
#endif
    W2T(DECL_C0) W2T(DECL_C1)
#if DEC_UP
    // both subgroups have read U before head 0 overwrites it (a barrier inside the head loop costs the weight prefetch)
    WG_SYNC();
#endif
    HD_UNROLL for (uint hd = 0u; hd < LT_HEADS; ++hd) {
        uint wq = hd * 32u * ENC_C;
#if FP8QV
        // Q^T, V^T [dim tile][token tile] = in_a x^T, in_b x^T on e4m3 x e4m3 -> fp32, one rounding to fp16 (or direct e4m3 under LT_W2_QK8)
#if defined(LT_W2_QK8) && defined(LT_PV8)
        QB8 q00, q01, q10, q11;
#else
        ACC q00, q01, q10, q11;
#endif
#ifndef LT_PV8
        ACC v00, v01, v10, v11;
#endif
#if WOUT8_ON && defined(LT_W2_QK8) && defined(LT_PV8) && (NT > 4)
        // C=96 cross-head FP32 c0..c5 (96 VGPR): split independent Q and V loops (-32 VGPR peak, 0 extra WMMAs/loads/barriers, 0-ULP identical Q/V)
        {
            uint64_t wa8 = uint64_t(pc.in_a) + uint64_t(QV8_OFF);
            QC8 fq00 = QC8(0.0), fq01 = QC8(0.0), fq10 = QC8(0.0), fq11 = QC8(0.0);
#define Q_K8(n, ya, yb) { QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) }
#define Q_K8N(n) Q_K8(uint(n), y0##n, y1##n)
            W2T(Q_K8N)
            if (hd > 0u) WG_SYNC();
            QK8_PACK_Q(q00, fq00, (W2Q >> 2) + (2u * w) * 64u + ln)
            QK8_PACK_Q(q01, fq01, (W2Q >> 2) + (2u * w) * 64u + 32u + ln)
            QK8_PACK_Q(q10, fq10, (W2Q >> 2) + (2u * w + 1u) * 64u + ln)
            QK8_PACK_Q(q11, fq11, (W2Q >> 2) + (2u * w + 1u) * 64u + 32u + ln)
        }
        {
            uint64_t wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#define V_K8(n, ya, yb) { QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#define V_K8N(n) V_K8(uint(n), y0##n, y1##n)
            W2T(V_K8N)
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
        }
#else
        {
            uint64_t wa8 = uint64_t(pc.in_a) + uint64_t(QV8_OFF), wb8 = uint64_t(pc.in_b) + uint64_t(QV8_OFF);
            QC8 fq00 = QC8(0.0), fq01 = QC8(0.0), fq10 = QC8(0.0), fq11 = QC8(0.0);
            QC8 fv00 = QC8(0.0), fv01 = QC8(0.0), fv10 = QC8(0.0), fv11 = QC8(0.0);
#ifdef LT_PV8
#define QV_K8(n, ya, yb) { QA8 a0_, a1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) \
            QA8 xa_, xb_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { xa_[i_] = (ya)[i_]; xb_[i_] = (yb)[i_]; } \
            QB8 b0_, b1_; coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, COL); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            MMA(fv00, xa_, b0_) MMA(fv01, xa_, b1_) MMA(fv10, xb_, b0_) MMA(fv11, xb_, b1_) }
#else
#define QV_K8(n, ya, yb) { QA8 a0_, a1_, b0_, b1_; \
            coopMatLoad(a0_, E4View(wa8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(a1_, E4View(wa8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            coopMatLoad(b0_, E4View(wb8).v, wq + (n) * 16u, ENC_C, ROW); coopMatLoad(b1_, E4View(wb8).v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            MMA(fq00, a0_, ya) MMA(fq01, a1_, ya) MMA(fq10, a0_, yb) MMA(fq11, a1_, yb) \
            MMA(fv00, b0_, ya) MMA(fv01, b1_, ya) MMA(fv10, b0_, yb) MMA(fv11, b1_, yb) }
#endif
#define QV_K8N(n) QV_K8(uint(n), y0##n, y1##n)
            W2T(QV_K8N)
#if defined(LT_W2_QK8) && defined(LT_PV8)
            if (hd > 0u) WG_SYNC();
            QK8_PACK_Q(q00, fq00, (W2Q >> 2) + (2u * w) * 64u + ln)
            QK8_PACK_Q(q01, fq01, (W2Q >> 2) + (2u * w) * 64u + 32u + ln)
            QK8_PACK_Q(q10, fq10, (W2Q >> 2) + (2u * w + 1u) * 64u + ln)
            QK8_PACK_Q(q11, fq11, (W2Q >> 2) + (2u * w + 1u) * 64u + 32u + ln)
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
#elif defined(LT_PV8)
            q00 = MH(fq00), q01 = MH(fq01), q10 = MH(fq10), q11 = MH(fq11);
            if (hd > 0u) WG_SYNC();
            lds2[(W2V >> 2) + (2u * w) * 64u + ln] = pv8_pack(fv00);
            lds2[(W2V >> 2) + (2u * w) * 64u + 32u + ln] = pv8_pack(fv01);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + ln] = pv8_pack(fv10);
            lds2[(W2V >> 2) + (2u * w + 1u) * 64u + 32u + ln] = pv8_pack(fv11);
#else
            q00 = MH(fq00), q01 = MH(fq01), q10 = MH(fq10), q11 = MH(fq11);
            v00 = MH(fv00), v01 = MH(fv01), v10 = MH(fv10), v11 = MH(fv11);
#endif
        }
#endif
#define VLAY ROW
#else
#define VLAY COL
        // Q^T [dim tile][token tile] = in_a x^T, V [token tile][dim tile] = x in_b^T; K = channel tiles in order
        ACC q00 = ACC(0.0), q01 = ACC(0.0), q10 = ACC(0.0), q11 = ACC(0.0);
        ACC v00 = ACC(0.0), v01 = ACC(0.0), v10 = ACC(0.0), v11 = ACC(0.0);
#define QV_TOK(xt, qa, qb, va, vb) { MB b_; XPB(b_, xt) MMA(qa, wa0, b_) MMA(qb, wa1, b_) \
            MA a_; XPA(a_, xt) MMA(va, a_, wb0) MMA(vb, a_, wb1) }
#define QV_K(n, xa, xb) { MA wa0, wa1; MB wb0, wb1; \
            WLD(wa0, pc.in_a.v, wq + (n) * 16u, ENC_C, ROW); WLD(wa1, pc.in_a.v, wq + 16u * ENC_C + (n) * 16u, ENC_C, ROW); \
            WLD(wb0, pc.in_b.v, wq + (n) * 16u, ENC_C, COL); WLD(wb1, pc.in_b.v, wq + 16u * ENC_C + (n) * 16u, ENC_C, COL); \
            QV_TOK(xa, q00, q01, v00, v01) QV_TOK(xb, q10, q11, v10, v11) }
#define QV_KN(n) QV_K(uint(n), x0##n, x1##n)
        W2T(QV_KN)
#endif
        // the other subgroup has read the keys of the previous head before they are overwritten
#if !(FP8QV && defined(LT_PV8))
        if (hd > 0u) WG_SYNC();
#endif
        // Q rows: Q^T stored column-major; V^T rows: V stored column-major (FP8QV: V^T row-major)
#if !(FP8QV && defined(LT_PV8) && defined(LT_W2_QK8))
        coopMatStore(q00, lds, W2Q + ra * QST, QST, COL); coopMatStore(q01, lds, W2Q + ra * QST + 16u, QST, COL);
        coopMatStore(q10, lds, W2Q + rb * QST, QST, COL); coopMatStore(q11, lds, W2Q + rb * QST + 16u, QST, COL);
#endif
#if !(FP8QV && defined(LT_PV8))
        coopMatStore(v00, lds, W2V + ra, VST, VLAY); coopMatStore(v01, lds, W2V + 16u * VST + ra, VST, VLAY);
        coopMatStore(v10, lds, W2V + rb, VST, VLAY); coopMatStore(v11, lds, W2V + 16u * VST + rb, VST, VLAY);
#endif
#if WOUT8_ON
        uint64_t wout8_hd_ = uint64_t(pc.wout) + uint64_t(5u * ENC_C * ENC_X) + uint64_t(hd) * uint64_t(32u * ENC_C);
#define WOUT8_LD(f_, n, hl) coopMatLoad(f_, E4View(wout8_hd_).v, uint(n) * 512u + uint(hl) * 256u, 16u, ROW);
#endif
#if !W2_DEFER
#if WOUT8_ON
        QA8 wo00, wo01, wo10, wo11, wo20, wo21, wo30, wo31;
        WOUT8_LD(wo00, 0, 0) WOUT8_LD(wo01, 0, 1)
        WOUT8_LD(wo10, 1, 0) WOUT8_LD(wo11, 1, 1)
        WOUT8_LD(wo20, 2, 0) WOUT8_LD(wo21, 2, 1)
        WOUT8_LD(wo30, 3, 0) WOUT8_LD(wo31, 3, 1)
#else
        // out projection fragments of the head: [channel tile][dim tile], K = 32 hd + dims
        MA wo00, wo01, wo10, wo11, wo20, wo21, wo30, wo31;
        WLD(wo00, pc.wout.v, WT_OUT(hd * 32u), WS_OUT, ROW); WLD(wo01, pc.wout.v, WT_OUT(hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo10, pc.wout.v, WT_OUT(16u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo11, pc.wout.v, WT_OUT(16u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo20, pc.wout.v, WT_OUT(32u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo21, pc.wout.v, WT_OUT(32u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
        WLD(wo30, pc.wout.v, WT_OUT(48u * ENC_X + hd * 32u), WS_OUT, ROW); WLD(wo31, pc.wout.v, WT_OUT(48u * ENC_X + hd * 32u + 16u), WS_OUT, ROW);
#endif
#endif
        WG_SYNC();
        // own token tile: S^T [64 keys][16] = Q_keys Q_own^T + bias^T, softmax in registers (the transposed body's
        // tree), O^T = V^T P^T into o0, o1
#if defined(LT_PV8) && FP8QV
#define W2_PV8_T(p, kt) { QB8 pb_; [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                fe4m3vec2 q_ = qe4_pair32(vec2(f16vec2((p)[e_], (p)[e_ + 1])) * r256_); \
                pb_[e_] = q_.x, pb_[e_ + 1] = q_.y; } \
            QA8 va_; PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + ln) o0_8 = coopMatMulAdd(va_, pb_, o0_8); \
            PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + 32u + ln) o1_8 = coopMatMulAdd(va_, pb_, o1_8); }
#if defined(LT_W2_SYM) && LT_W2_SYM == 2 && defined(LT_W2_QK8) && !ONR_GFX11
// Exact (0, 1, 2, 3) key order on BOTH w=0 and w=1 -> 100% 0-ULP bit-exact to 7d38831!
// Quantize p0..p3 into 2-dword uvec2 (exact qe4_pair32), branchlessly permute (2,3,1,0)->(0,1,2,3) on w=1
// via 8x 32-bit v_cndmask_b32, then accumulate with constant W2V offsets 0..3 (100% CSE'd across ATT_A/ATT_B).
#define W2_PV8_PACK(p) uvec2( \
            qe4_pack2(qe4_pair32(vec2(f16vec2((p)[0], (p)[1])) * r256_), qe4_pair32(vec2(f16vec2((p)[2], (p)[3])) * r256_)), \
            qe4_pack2(qe4_pair32(vec2(f16vec2((p)[4], (p)[5])) * r256_), qe4_pair32(vec2(f16vec2((p)[6], (p)[7])) * r256_)))
#define W2_PV8_UNPACK_M(u_, kt) { QB8 pb_; u8vec4 b0_ = unpack8((u_).x), b1_ = unpack8((u_).y); \
            pb_[0] = uintBitsToFloate4m3EXT(b0_.x), pb_[1] = uintBitsToFloate4m3EXT(b0_.y), \
            pb_[2] = uintBitsToFloate4m3EXT(b0_.z), pb_[3] = uintBitsToFloate4m3EXT(b0_.w), \
            pb_[4] = uintBitsToFloate4m3EXT(b1_.x), pb_[5] = uintBitsToFloate4m3EXT(b1_.y), \
            pb_[6] = uintBitsToFloate4m3EXT(b1_.z), pb_[7] = uintBitsToFloate4m3EXT(b1_.w); \
            QA8 va_; PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + ln) o0_8 = coopMatMulAdd(va_, pb_, o0_8); \
            PV8_LOAD_A(va_, (W2V >> 2) + (kt) * 64u + 32u + ln) o1_8 = coopMatMulAdd(va_, pb_, o1_8); }
#define W2_PV_ALL { \
            uvec2 u0_ = W2_PV8_PACK(p0), u1_ = W2_PV8_PACK(p1), u2_ = W2_PV8_PACK(p2), u3_ = W2_PV8_PACK(p3); \
            bool w0_ = (w == 0u); \
            uvec2 k0u_ = w0_ ? u0_ : u3_, k1u_ = w0_ ? u1_ : u2_, k2u_ = w0_ ? u2_ : u0_, k3u_ = w0_ ? u3_ : u1_; \
            IFK((r0_) >> 4, 0u) W2_PV8_UNPACK_M(k0u_, 0u) IFK((r0_) >> 4, 1u) W2_PV8_UNPACK_M(k1u_, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_UNPACK_M(k2u_, 2u) IFK((r0_) >> 4, 3u) W2_PV8_UNPACK_M(k3u_, 3u) }
#if WOUT8_ON
#define W2_ATT_PV_SYM(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            W2_PV_ALL \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 q0_ = qe4_pair32(vec2(o0_8[i_], o0_8[i_ + 1]) * (1.0 / 256.0)); \
                fe4m3vec2 q1_ = qe4_pair32(vec2(o1_8[i_], o1_8[i_ + 1]) * (1.0 / 256.0)); \
                (o0)[i_] = q0_.x, (o0)[i_ + 1] = q0_.y, (o1)[i_] = q1_.x, (o1)[i_ + 1] = q1_.y; } }
#else
#define W2_ATT_PV_SYM(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            W2_PV_ALL \
            MH o0_h_, o1_h_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
                o0_h_[i_] = float16_t(o0_8[i_] * (1.0 / 256.0)); o1_h_[i_] = float16_t(o1_8[i_] * (1.0 / 256.0)); } \
            o0 = ACC(o0_h_); o1 = ACC(o1_h_); }
#endif
#endif
#if WOUT8_ON
// Direct single-rounding f32 -> e4m3 from PV8's QC8 accumulator straight into W_out8 QB8 operands (no f16 round-trip, no v_perm phi).
#define W2_ATT_PV(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_PV8_T(p0, 0u) IFK((r0_) >> 4, 1u) W2_PV8_T(p1, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_T(p2, 2u) IFK((r0_) >> 4, 3u) W2_PV8_T(p3, 3u) \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                fe4m3vec2 q0_ = qe4_pair32(vec2(o0_8[i_], o0_8[i_ + 1]) * (1.0 / 256.0)); \
                fe4m3vec2 q1_ = qe4_pair32(vec2(o1_8[i_], o1_8[i_ + 1]) * (1.0 / 256.0)); \
                (o0)[i_] = q0_.x, (o0)[i_ + 1] = q0_.y, (o1)[i_] = q1_.x, (o1)[i_ + 1] = q1_.y; } }
#else
#define W2_ATT_PV(o0, o1) { float r256_ = float(RCP_SUM(sum)) * 256.0; \
            QC8 o0_8 = QC8(0.0), o1_8 = QC8(0.0); \
            IFK((r0_) >> 4, 0u) W2_PV8_T(p0, 0u) IFK((r0_) >> 4, 1u) W2_PV8_T(p1, 1u) \
            IFK((r0_) >> 4, 2u) W2_PV8_T(p2, 2u) IFK((r0_) >> 4, 3u) W2_PV8_T(p3, 3u) \
            MH o0_h_, o1_h_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { \
                o0_h_[i_] = float16_t(o0_8[i_] * (1.0 / 256.0)); o1_h_[i_] = float16_t(o1_8[i_] * (1.0 / 256.0)); } \
            o0 = ACC(o0_h_); o1 = ACC(o1_h_); }
#endif
#else
#define W2_ATT_PV(o0, o1) { float16_t r = RCP_SUM(sum); \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                precise f16vec2 u0 = f16vec2(p0[e], p0[e + 1]) * r, u1 = f16vec2(p1[e], p1[e + 1]) * r; \
                precise f16vec2 u2 = f16vec2(p2[e], p2[e + 1]) * r, u3 = f16vec2(p3[e], p3[e + 1]) * r; \
                p0[e] = u0.x, p0[e + 1] = u0.y, p1[e] = u1.x, p1[e + 1] = u1.y; \
                p2[e] = u2.x, p2[e + 1] = u2.y, p3[e] = u3.x, p3[e + 1] = u3.y; \
            } \
            { MB b_; MA a_; \
              IFK((r0_) >> 4, 0u) { CPB(b_, p0) coopMatLoad(a_, lds, W2V, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 1u) { CPB(b_, p1) coopMatLoad(a_, lds, W2V + 16u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 16u, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { CPB(b_, p2) coopMatLoad(a_, lds, W2V + 32u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 32u, VST, ROW); MMA(o1, a_, b_) } \
              IFK((r0_) >> 4, 3u) { CPB(b_, p3) coopMatLoad(a_, lds, W2V + 48u, VST, ROW); MMA(o0, a_, b_) coopMatLoad(a_, lds, W2V + 16u * VST + 48u, VST, ROW); MMA(o1, a_, b_) } } }
#endif
#if defined(LT_W2_QK8) && defined(LT_PV8) && FP8QV
#define W2_QK8_S(rr_, p, kt, boff, qo0, qo1) MH p; { \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { \
                QA8 qa_; PV8_LOAD_A(qa_, (W2Q >> 2) + (kt) * 64u + ln) s_ = coopMatMulAdd(qa_, qo0, s_); \
                PV8_LOAD_A(qa_, (W2Q >> 2) + (kt) * 64u + 32u + ln) s_ = coopMatMulAdd(qa_, qo1, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; ++e_) p[e_] = float16_t(fma(s_[e_], invs2_, float(bh_[e_]))); }
#if defined(LT_W2_SYM) && LT_W2_SYM == 2 && !ONR_GFX11
// Cross-wave + intra-wave symmetry (Step 2, branchless, 5-vs-5 load balanced, 1 WG_SYNC per head):
// Saves 3/8 = 37.5% of QK8+bias+exp work per wave!
// Wave 0 computes (0,2)->slot0, (1,3)->slot1, (0,1)->slot4, then (0,0) and (1,1).
// Wave 1 computes (2,1)->slot2, (3,0)->slot3, (2,3)->slot5, then (2,2) and (3,3).
#define W2S 2048u
        uint k0_ = 2u * w, k1_ = k0_ + 1u, k_oth_ = k0_ ^ 2u;
        uint k_ca_ = k_oth_ + w, k_cb_ = k_oth_ + (1u - w);
#define W2_QK8_EK(rr_, p, kt, boff, qa0_, qa1_, qo0, qo1) { \
            QC8 s_ = QC8(0.0); \
            IFK((rr_) >> 4, kt) { s_ = coopMatMulAdd(qa0_, qo0, s_); s_ = coopMatMulAdd(qa1_, qo1, s_); } \
            MH bh_; coopMatLoad(bh_, pc.bias.v, hd * 4096u + (rr_) * 64u + (boff), 64u, COL); \
            const float invs2_ = float(1.0 / (float(LT_W2_QSCALE) * float(LT_W2_QSCALE))); \
            [[unroll]] for (int e_ = 0; e_ < 8; e_ += 2) { \
                f16vec2 s2_ = f16vec2(float16_t(fma(s_[e_], invs2_, float(bh_[e_]))), \
                                      float16_t(fma(s_[e_ + 1], invs2_, float(bh_[e_ + 1])))); \
                f16vec2 t_ = TK((rr_) >> 4, kt, unpackFloat2x16(exp_bits2(s2_))); \
                p[e_] = t_.x, p[e_ + 1] = t_.y; } }
#define W2_QK8_EL(rr_, p, kt, boff, qoff_, qo0, qo1) { \
            QA8 qa0_, qa1_; PV8_LOAD_A(qa0_, qoff_) PV8_LOAD_A(qa1_, (qoff_) + 32u) \
            W2_QK8_EK(rr_, p, kt, boff, qa0_, qa1_, qo0, qo1) }
#define W2_SYM_LOAD_SLOT(p, slot_) { \
            uint sb_ = W2S + (slot_) * 256u + hh * 128u + (ln & 15u); \
            [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) { \
                f16vec2 pr_ = f16vec2(lds[sb_ + uint(i_) * 16u], lds[sb_ + uint(i_ + 1) * 16u]); \
                (p)[i_] = pr_.x; (p)[i_ + 1] = pr_.y; } }
        MH pc_a_, pi_a_;
        {
            W2_QK8_EL(ra, pc_a_, k_ca_, k_ca_ * 16u, (W2Q >> 2) + k_ca_ * 64u + ln, q00, q01)
            coopMatStore(pc_a_, lds, W2S + (2u * w) * 256u, 16u, COL);
            MH pc_b_;
            W2_QK8_EL(rb, pc_b_, k_cb_, k_cb_ * 16u, (W2Q >> 2) + k_cb_ * 64u + ln, q10, q11)
            coopMatStore(pc_b_, lds, W2S + (2u * w + 1u) * 256u, 16u, COL);
            W2_QK8_EL(ra, pi_a_, k1_, rb, (W2Q >> 2) + k1_ * 64u + ln, q00, q01)
            coopMatStore(pi_a_, lds, W2S + (4u + w) * 256u, 16u, COL);
        }
        WG_SYNC();
#define ATT_A(r0_, qo0, qo1, o0, o1) { \
            MH p0, p1 = pi_a_, p2 = pc_a_, p3; \
            W2_QK8_EL(r0_, p0, k0_, ra, (W2Q >> 2) + k0_ * 64u + ln, qo0, qo1) \
            W2_SYM_LOAD_SLOT(p3, 3u * (1u - w)) \
            SM_E2(e2, p0, p1, p2, p3) \
            SM_SUMR(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV_SYM(o0, o1) }
#define ATT_B(r0_, qo0, qo1, o0, o1) { \
            MH p0, p1, p2, p3; \
            W2_SYM_LOAD_SLOT(p0, 4u + w) \
            W2_QK8_EL(r0_, p1, k1_, rb, (W2Q >> 2) + k1_ * 64u + ln, qo0, qo1) \
            W2_SYM_LOAD_SLOT(p2, 2u - w) \
            coopMatLoad(p3, lds, W2S + (2u * w + 1u) * 256u, 16u, COL); \
            SM_E2(e2, p0, p1, p2, p3) \
            SM_SUMR(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV_SYM(o0, o1) }
#else
#define ATT(r0_, qo0, qo1, o0, o1) { \
            W2_QK8_S(r0_, p0, 0u, 0u, qo0, qo1) W2_QK8_S(r0_, p1, 1u, 16u, qo0, qo1) \
            W2_QK8_S(r0_, p2, 2u, 32u, qo0, qo1) W2_QK8_S(r0_, p3, 3u, 48u, qo0, qo1) \
            f16vec2 e2[4]; \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                f16vec2 t0 = TK((r0_) >> 4, 0u, unpackFloat2x16(exp_bits2(f16vec2(p0[e], p0[e + 1])))); \
                f16vec2 t1 = TK((r0_) >> 4, 1u, unpackFloat2x16(exp_bits2(f16vec2(p1[e], p1[e + 1])))); \
                f16vec2 t2 = TK((r0_) >> 4, 2u, unpackFloat2x16(exp_bits2(f16vec2(p2[e], p2[e + 1])))); \
                f16vec2 t3 = TK((r0_) >> 4, 3u, unpackFloat2x16(exp_bits2(f16vec2(p3[e], p3[e + 1])))); \
                p0[e] = t0.x, p0[e + 1] = t0.y, p1[e] = t1.x, p1[e + 1] = t1.y; \
                p2[e] = t2.x, p2[e + 1] = t2.y, p3[e] = t3.x, p3[e + 1] = t3.y; \
                precise f16vec2 sm = (t0 + t1) + (t2 + t3); \
                e2[e >> 1] = sm; \
            } \
            SM_SUM(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV(o0, o1) }
#define ATT_A ATT
#define ATT_B ATT
#endif
#else
#define ATT(r0_, qo0, qo1, o0, o1) { \
            MH bh; \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u, 64u, COL); ACC s0 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 16u, 64u, COL); ACC s1 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 32u, 64u, COL); ACC s2 = ACC(bh); \
            coopMatLoad(bh, pc.bias.v, hd * 4096u + (r0_) * 64u + 48u, 64u, COL); ACC s3 = ACC(bh); \
            { MB b_; MA a_; CPB(b_, qo0) \
              IFK((r0_) >> 4, 0u) { coopMatLoad(a_, lds, W2Q, QST, ROW); MMA(s0, a_, b_) } IFK((r0_) >> 4, 1u) { coopMatLoad(a_, lds, W2Q + 16u * QST, QST, ROW); MMA(s1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { coopMatLoad(a_, lds, W2Q + 32u * QST, QST, ROW); MMA(s2, a_, b_) } IFK((r0_) >> 4, 3u) { coopMatLoad(a_, lds, W2Q + 48u * QST, QST, ROW); MMA(s3, a_, b_) } \
              CPB(b_, qo1) \
              IFK((r0_) >> 4, 0u) { coopMatLoad(a_, lds, W2Q + 16u, QST, ROW); MMA(s0, a_, b_) } IFK((r0_) >> 4, 1u) { coopMatLoad(a_, lds, W2Q + 16u * QST + 16u, QST, ROW); MMA(s1, a_, b_) } \
              IFK((r0_) >> 4, 2u) { coopMatLoad(a_, lds, W2Q + 32u * QST + 16u, QST, ROW); MMA(s2, a_, b_) } IFK((r0_) >> 4, 3u) { coopMatLoad(a_, lds, W2Q + 48u * QST + 16u, QST, ROW); MMA(s3, a_, b_) } } \
            MH p0 = MH(s0), p1 = MH(s1), p2 = MH(s2), p3 = MH(s3); \
            f16vec2 e2[4]; \
            [[unroll]] for (int e = 0; e < 8; e += 2) { \
                f16vec2 t0 = TK((r0_) >> 4, 0u, unpackFloat2x16(exp_bits2(f16vec2(p0[e], p0[e + 1])))); \
                f16vec2 t1 = TK((r0_) >> 4, 1u, unpackFloat2x16(exp_bits2(f16vec2(p1[e], p1[e + 1])))); \
                f16vec2 t2 = TK((r0_) >> 4, 2u, unpackFloat2x16(exp_bits2(f16vec2(p2[e], p2[e + 1])))); \
                f16vec2 t3 = TK((r0_) >> 4, 3u, unpackFloat2x16(exp_bits2(f16vec2(p3[e], p3[e + 1])))); \
                p0[e] = t0.x, p0[e + 1] = t0.y, p1[e] = t1.x, p1[e + 1] = t1.y; \
                p2[e] = t2.x, p2[e + 1] = t2.y, p3[e] = t3.x, p3[e + 1] = t3.y; \
                precise f16vec2 sm = (t0 + t1) + (t2 + t3); \
                e2[e >> 1] = sm; \
            } \
            SM_SUM(sum, e2, p0, p1, p2, p3) \
            W2_ATT_PV(o0, o1) }
#define ATT_A ATT
#define ATT_B ATT
#endif
#if W2_DEFER
#if WOUT8_ON
        // C=96 deferred out projection on head-major tiled e4m3 W_out + cross-head FP32 accumulation
        QB8 oa0, oa1, ob0, ob1;
        ATT_A(ra, q00, q01, oa0, oa1)
        ATT_B(rb, q10, q11, ob0, ob1)
        {
#define OMM8(n, f0_, f1_) MMA(c0##n, f0_, oa0) MMA(c1##n, f0_, ob0) MMA(c0##n, f1_, oa1) MMA(c1##n, f1_, ob1)
#if NT == 6
            { QA8 p0, p1, q0, q1;
              WOUT8_LD(p0, 0, 0) WOUT8_LD(p1, 0, 1) WOUT8_LD(q0, 1, 0) WOUT8_LD(q1, 1, 1)
              OMM8(0, p0, p1) WOUT8_LD(p0, 2, 0) WOUT8_LD(p1, 2, 1)
              OMM8(1, q0, q1) WOUT8_LD(q0, 3, 0) WOUT8_LD(q1, 3, 1)
              OMM8(2, p0, p1) WOUT8_LD(p0, 4, 0) WOUT8_LD(p1, 4, 1)
              OMM8(3, q0, q1) WOUT8_LD(q0, 5, 0) WOUT8_LD(q1, 5, 1)
              OMM8(4, p0, p1) OMM8(5, q0, q1) }
#else
#define OUTP8(n) { QA8 f0_, f1_; WOUT8_LD(f0_, n, 0) WOUT8_LD(f1_, n, 1) OMM8(n, f0_, f1_) }
            W2T(OUTP8)
#endif
        }
#else
        // both token tiles first, then the out projection with each fragment serving both
        ACC oa0 = ACC(0.0), oa1 = ACC(0.0), ob0 = ACC(0.0), ob1 = ACC(0.0);
        ATT_A(ra, q00, q01, oa0, oa1)
        ATT_B(rb, q10, q11, ob0, ob1)
        {
            MB ba0, ba1, bb0, bb1;
            MH oh = MH(oa0); CPB(ba0, oh) oh = MH(oa1); CPB(ba1, oh) oh = MH(ob0); CPB(bb0, oh) oh = MH(ob1); CPB(bb1, oh)
#define OUTP(n) { MA wo_; WLD(wo_, pc.wout.v, WT_OUT(uint(n) * 16u * ENC_X + hd * 32u), WS_OUT, ROW); MMA(c0##n, wo_, ba0) MMA(c1##n, wo_, bb0) \
            WLD(wo_, pc.wout.v, WT_OUT(uint(n) * 16u * ENC_X + hd * 32u + 16u), WS_OUT, ROW); MMA(c0##n, wo_, ba1) MMA(c1##n, wo_, bb1) }
#if NT == 6
            // the wout fragments of channel tile n + 1 issued before the products of tile n
#define OLD(f_, n, hl) WLD(f_, pc.wout.v, uint(n) * 16u * ENC_X + hd * 32u + (hl) * 16u, ENC_X, ROW);
#define OMM(n, f0_, f1_) MMA(c0##n, f0_, ba0) MMA(c1##n, f0_, bb0) MMA(c0##n, f1_, ba1) MMA(c1##n, f1_, bb1)
            { MA p0, p1, q0, q1;
              OLD(p0, 0, 0) OLD(p1, 0, 1) OLD(q0, 1, 0) OLD(q1, 1, 1)
              OMM(0, p0, p1) OLD(p0, 2, 0) OLD(p1, 2, 1)
              OMM(1, q0, q1) OLD(q0, 3, 0) OLD(q1, 3, 1)
              OMM(2, p0, p1) OLD(p0, 4, 0) OLD(p1, 4, 1)
              OMM(3, q0, q1) OLD(q0, 5, 0) OLD(q1, 5, 1)
              OMM(4, p0, p1) OMM(5, q0, q1) }
#else
            W2T(OUTP)
#endif
        }
#endif
#else
#if WOUT8_ON
#define OUT4(o0, o1, ca0, ca1, ca2, ca3) { \
            MMA(ca0, wo00, o0) MMA(ca1, wo10, o0) MMA(ca2, wo20, o0) MMA(ca3, wo30, o0) \
            MMA(ca0, wo01, o1) MMA(ca1, wo11, o1) MMA(ca2, wo21, o1) MMA(ca3, wo31, o1) }
        { QB8 o0, o1; ATT_A(ra, q00, q01, o0, o1) OUT4(o0, o1, c00, c01, c02, c03) }
        { QB8 o0, o1; ATT_B(rb, q10, q11, o0, o1) OUT4(o0, o1, c10, c11, c12, c13) }
#else
#define OUT4(o0, o1, ca0, ca1, ca2, ca3) { MB b_; \
            MH oh = MH(o0); CPB(b_, oh) MMA(ca0, wo00, b_) MMA(ca1, wo10, b_) MMA(ca2, wo20, b_) MMA(ca3, wo30, b_) \
            oh = MH(o1); CPB(b_, oh) MMA(ca0, wo01, b_) MMA(ca1, wo11, b_) MMA(ca2, wo21, b_) MMA(ca3, wo31, b_) }
        { ACC o0 = ACC(0.0), o1 = ACC(0.0); ATT_A(ra, q00, q01, o0, o1) OUT4(o0, o1, c00, c01, c02, c03) }
        { ACC o0 = ACC(0.0), o1 = ACC(0.0); ATT_B(rb, q10, q11, o0, o1) OUT4(o0, o1, c10, c11, c12, c13) }
#endif
#endif
    }
    // x1 = fma(O out^T + b, ls1, x)
#define RESID1(cn, xn, l) { RES_IN(a16, cn) for (int i = 0; i < a16.length(); i += 2) { \
        precise f16vec2 v = fma(f16vec2(a16[i], a16[i + 1]), f16vec2(l), f16vec2(xn[i], xn[i + 1])); xn[i] = v.x, xn[i + 1] = v.y; } }
#define RES_A1(n) RESID1(c0##n, x0##n, ls1)
#define RES_B1(n) RESID1(c1##n, x1##n, ls1)
#define RES_A2(n) RESID1(c0##n, x0##n, ls2)
#define RES_B2(n) RESID1(c1##n, x1##n, ls2)
    W2T(RES_A1) W2T(RES_B1)
#ifdef LT_MLP8
    // Native-FP8 MLP, W2: fc1/fc2 stream as 1-byte e4m3 A tiles from the UT8 tail (natural
    // [row][K] order, NOT FC1_TILE which addresses the fp16 tile suffix); the x1 token tiles
    // quantize once in pairs below and feed every fc1 tile of every slice. One hidden tile at
    // a time: a fc1 QC8 accumulator dies into its 2-VGPR QB8 the moment its K chain completes
    // (gelu_f32 + qe4_pair32 straight from the f32 tile via GELUQ8), keeping VGPRs within
    // budget with zero scratch. fc2 accumulates in QC8 (f32 WMMA) across slices.
#define W2_FC1_W8 E4View(uint64_t(pc.fc1) + uint64_t(4u * HID * ENC_C)).v
#define W2_FC2_W8 E4View(uint64_t(pc.fc2) + uint64_t(4u * HID * ENC_C)).v
#define W2_XQ8(n) QB8 x8a##n, x8b##n; { [[unroll]] for (int i_ = 0; i_ < x8a##n.length(); i_ += 2) { \
        fe4m3vec2 qa_ = qe4_pair32(vec2(x0##n[i_], x0##n[i_ + 1])); \
        fe4m3vec2 qb_ = qe4_pair32(vec2(x1##n[i_], x1##n[i_ + 1])); \
        x8a##n[i_] = qa_.x, x8a##n[i_ + 1] = qa_.y, x8b##n[i_] = qb_.x, x8b##n[i_ + 1] = qb_.y; } }
    W2T(W2_XQ8)
#define W2_MB(n) QC8 m0##n = QC8(bias_acc_t(pc.fc2_b, uint(n) * 16u)), m1##n = m0##n;
    W2T(W2_MB)
#if NT > 4
#define W2_FC245(m) W2_FC21(4, m) W2_FC21(5, m)
#else
#define W2_FC245(m)
#endif
#define W2_FC21(n, m) { QA8 g8_; coopMatLoad(g8_, W2_FC2_W8, uint(n) * 16u * HID + j + (m) * 16u, HID, ROW); \
            m0##n = coopMatMulAdd(g8_, ga##m, m0##n); m1##n = coopMatMulAdd(g8_, gb##m, m1##n); }
#define W2_FC1K(n) { QA8 f8_; coopMatLoad(f8_, W2_FC1_W8, fc1r_ * ENC_C + uint(n) * 16u, ENC_C, ROW); \
            h0_ = coopMatMulAdd(f8_, x8a##n, h0_); h1_ = coopMatMulAdd(f8_, x8b##n, h1_); }
#define W2_FC1Q(ga, gb, jrow) QB8 ga, gb; { uint fc1r_ = (jrow); \
            QC8 h0_ = QC8(bias_acc_t(pc.fc1_b, jrow)), h1_ = h0_; \
            W2T(W2_FC1K) \
            GELUQ8(h0_, ga) GELUQ8(h1_, gb) }
#if W2_SL == 64
    MLP_SLICE_LOOP for (uint j = 0u; j < LT_HID; j += 64u) {
        W2_FC1Q(ga0, gb0, j) W2_FC1Q(ga1, gb1, j + 16u) W2_FC1Q(ga2, gb2, j + 32u) W2_FC1Q(ga3, gb3, j + 48u)
        W2_FC21(0, 0) W2_FC21(1, 0) W2_FC21(2, 0) W2_FC21(3, 0) W2_FC245(0)
        W2_FC21(0, 1) W2_FC21(1, 1) W2_FC21(2, 1) W2_FC21(3, 1) W2_FC245(1)
        W2_FC21(0, 2) W2_FC21(1, 2) W2_FC21(2, 2) W2_FC21(3, 2) W2_FC245(2)
        W2_FC21(0, 3) W2_FC21(1, 3) W2_FC21(2, 3) W2_FC21(3, 3) W2_FC245(3)
    }
#else
    MLP_SLICE_LOOP for (uint j = 0u; j < LT_HID; j += 32u) {
        W2_FC1Q(ga0, gb0, j) W2_FC1Q(ga1, gb1, j + 16u)
        W2_FC21(0, 0) W2_FC21(1, 0) W2_FC21(2, 0) W2_FC21(3, 0) W2_FC245(0)
        W2_FC21(0, 1) W2_FC21(1, 1) W2_FC21(2, 1) W2_FC21(3, 1) W2_FC245(1)
    }
#endif
#if !(defined(LT_XOUT_F32) && defined(LT_MLP8) && DEC_UP && !ENC_STAGE && !DEC_DFN && !defined(LT_MRG8) && !FRAG_ROWS && !ONR_GFX11)
#define W2_RES8(cn, xn) { MH r_ = MH(cn); for (int i_ = 0; i_ < r_.length(); i_ += 2) { precise f16vec2 v_ = fma(f16vec2(r_[i_], r_[i_ + 1]), f16vec2(ls2), f16vec2(xn[i_], xn[i_ + 1])); xn[i_] = v_.x, xn[i_ + 1] = v_.y; } }
#define W2_RA2(n) W2_RES8(m0##n, x0##n)
#define W2_RB2(n) W2_RES8(m1##n, x1##n)
    W2T(W2_RA2) W2T(W2_RB2)
#endif
#else
#define FC2B0(n) c0##n = bias_acc_t(pc.fc2_b, uint(n) * 16u);
#define FC2B1(n) c1##n = c0##n;
    W2T(FC2B0) W2T(FC2B1)
    // MLP in 64-neuron slices: h^T = gelu(fc1 x1^T + b), m^T += fc2 h^T (K order of the fc2 chain unchanged); each
    // fragment serves both token tiles
#define GELU1(h) { MH g_ = MH(h); for (int i = 0; i < g_.length(); i += 2) { f16vec2 q = gelu2(f16vec2(g_[i], g_[i + 1])); g_[i] = q.x, g_[i + 1] = q.y; } h = ACC(g_); }
#if NT > 4
#define FC2_45(m, ba, bb) FC2_1(4, m, ba, bb) FC2_1(5, m, ba, bb)
#else
#define FC2_45(m, ba, bb)
#endif
#define FC2_1(n, m, ba, bb) { MA g_; WLD(g_, pc.fc2.v, WT_FC2(uint(n) * 16u * HID + j + (m) * 16u), WS_FC2, ROW); MMA(c0##n, g_, ba) MMA(c1##n, g_, bb) }
#define FC2_N(m, ha, hb) { MB ba_, bb_; CPB(ba_, ha) CPB(bb_, hb) \
            FC2_1(0, m, ba_, bb_) FC2_1(1, m, ba_, bb_) FC2_1(2, m, ba_, bb_) FC2_1(3, m, ba_, bb_) FC2_45(m, ba_, bb_) }
#if W2_SL == 64
    MLP_SLICE_LOOP for (uint j = 0u; j < LT_HID; j += 64u) {
        ACC hb0 = bias_acc_t(pc.fc1_b, j), hb1 = bias_acc_t(pc.fc1_b, j + 16u), hb2 = bias_acc_t(pc.fc1_b, j + 32u), hb3 = bias_acc_t(pc.fc1_b, j + 48u);
        ACC h00 = hb0, h01 = hb1, h02 = hb2, h03 = hb3, h10 = hb0, h11 = hb1, h12 = hb2, h13 = hb3;
#define FC1_K(n, xa, xb) { MA f0, f1, f2, f3; MB b_; \
            WLD(f0, pc.fc1.v, WT_FC1(j * ENC_C + (n) * 16u), WS_FC1, ROW); WLD(f1, pc.fc1.v, WT_FC1((j + 16u) * ENC_C + (n) * 16u), WS_FC1, ROW); \
            WLD(f2, pc.fc1.v, WT_FC1((j + 32u) * ENC_C + (n) * 16u), WS_FC1, ROW); WLD(f3, pc.fc1.v, WT_FC1((j + 48u) * ENC_C + (n) * 16u), WS_FC1, ROW); \
            XPB(b_, xa) MMA(h00, f0, b_) MMA(h01, f1, b_) MMA(h02, f2, b_) MMA(h03, f3, b_) \
            XPB(b_, xb) MMA(h10, f0, b_) MMA(h11, f1, b_) MMA(h12, f2, b_) MMA(h13, f3, b_) }
#define FC1_KN(n) FC1_K(uint(n), x0##n, x1##n)
        W2T(FC1_KN)
        GELU1(h00) GELU1(h01) GELU1(h02) GELU1(h03) GELU1(h10) GELU1(h11) GELU1(h12) GELU1(h13)
        FC2_N(0u, h00, h10) FC2_N(1u, h01, h11) FC2_N(2u, h02, h12) FC2_N(3u, h03, h13)
    }
#else
    // 32-neuron slices: hidden tiles h0t (token tile a), h1t (b)
    MLP_SLICE_LOOP for (uint j = 0u; j < LT_HID; j += 32u) {
        ACC hb0 = bias_acc_t(pc.fc1_b, j), hb1 = bias_acc_t(pc.fc1_b, j + 16u);
        ACC h00 = hb0, h01 = hb1, h10 = hb0, h11 = hb1;
#define FC1_K2(n) { MA f0, f1; MB b_; \
            WLD(f0, pc.fc1.v, WT_FC1(j * ENC_C + uint(n) * 16u), WS_FC1, ROW); WLD(f1, pc.fc1.v, WT_FC1((j + 16u) * ENC_C + uint(n) * 16u), WS_FC1, ROW); \
            XPB(b_, x0##n) MMA(h00, f0, b_) MMA(h01, f1, b_) \
            XPB(b_, x1##n) MMA(h10, f0, b_) MMA(h11, f1, b_) }
        W2T(FC1_K2)
        GELU1(h00) GELU1(h01) GELU1(h10) GELU1(h11)
        FC2_N(0u, h00, h10) FC2_N(1u, h01, h11)
    }
#endif
    W2T(RES_A2) W2T(RES_B2)
#endif
    // TensorOutput of the own tokens straight from the x^T tiles, one 16-byte store per lane and plane
#ifdef LT_MRG8
    // MRG8: the same 16 record bytes also go to an LDS code mirror over the region the merge's fp16
    // staging used (dead by XOUT time; the attention's Q/V scratch ended earlier). Plane-record layout
    // per 32-channel block: [64 tokens][32 bytes], lane half hh at byte hh*16; zeros for unowned
    // tokens keep the merge B fragments deterministic across fresh engines. The mirror aliases the
    // [0, 64 C) merge-rows region, so the W2 LDS footprint does not grow.
#define XOUT2_MIR(pl, t0) lds4[(((pl) * 2048u + ((t0) + (ln & 15u)) * 32u + hh * 16u) >> 4)] = w_;
#define XOUT2(xa, xb, tp, own, pl, t0) { uvec4 w_ = uvec4(0u); if (own) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) \
        w_[k_] = XOUTQ(f16vec2(xa[2 * k_], xa[2 * k_ + 1]), f16vec2(xb[2 * k_], xb[2 * k_ + 1])); \
        U32x4View(uint64_t(pc.y)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4] = w_; } XOUT2_MIR(pl, t0) }
#define XOUT_A(pl, a, b) XOUT2(x0##a, x0##b, tpa, towna, uint(pl), ra)
#define XOUT_B(pl, a, b) XOUT2(x1##a, x1##b, tpb, townb, uint(pl), rb)
#elif defined(LT_XOUT_F32) && defined(LT_MLP8) && DEC_UP && !ENC_STAGE && !DEC_DFN && !FRAG_ROWS && !ONR_GFX11
// A4 sub-step 2: non-DFN DEC_UP fuses FP32 QC8 fc2 accumulator + ls2 residual directly into XOUTQ (single rounding, zero fp16 round-trip)
#define XOUT2_F32(ma, xa, mb, xb, tp, own, pl) if (own) { uvec4 w_; float ls2f_ = float(ls2); [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        vec2 va_ = fma(vec2(ma[2 * k_], ma[2 * k_ + 1]), vec2(ls2f_), vec2(xa[2 * k_], xa[2 * k_ + 1])); \
        vec2 vb_ = fma(vec2(mb[2 * k_], mb[2 * k_ + 1]), vec2(ls2f_), vec2(xb[2 * k_], xb[2 * k_ + 1])); \
        w_[k_] = qe4_pack2(qe4_pair32(va_), qe4_pair32(vb_)); } \
        U32x4View(uint64_t(pc.y)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4] = w_; }
#define XOUT_A(pl, a, b) XOUT2_F32(m0##a, x0##a, m0##b, x0##b, tpa, towna, uint(pl))
#define XOUT_B(pl, a, b) XOUT2_F32(m1##a, x1##a, m1##b, x1##b, tpb, townb, uint(pl))
#else
#if FRAG_ROWS
#define XOUT2(xa, xb, tp, own, pl) { XROWS8(ta_, xa) XROWS8(tb_, xb) if (own) YST(plane_index(tp, int(pl) * 32 + int(hh) * 16), ta_, tb_) }
#else
#define XOUT2(xa, xb, tp, own, pl) if (own) { uvec4 w_; [[unroll]] for (int k_ = 0; k_ < 4; ++k_) \
        w_[k_] = XOUTQ(f16vec2(xa[2 * k_], xa[2 * k_ + 1]), f16vec2(xb[2 * k_], xb[2 * k_ + 1])); \
        U32x4View(uint64_t(pc.y)).v[plane_index(tp, int(pl) * 32 + int(hh) * 16) >> 4] = w_; }
#endif
#define XOUT_A(pl, a, b) XOUT2(x0##a, x0##b, tpa, towna, uint(pl))
#define XOUT_B(pl, a, b) XOUT2(x1##a, x1##b, tpb, townb, uint(pl))
#endif
    W2P(XOUT_A) W2P(XOUT_B)
#if ENC_STAGE
    // DFN head: d^T = dfn x2^T + b per token tile (3 rows used, in lane half 0); lane half 0 takes tile a, half 1
    // tile b (its 3 values moved across the halves), gains and DFNOutput per lane, the 2x2 pooling by shuffles
    {
        ACC da = bias_acc_t(pc.dfn_b, 0u), db = da;
        {
            MA dw; MB b_;
#define DFN_K(n) coopMatLoad(dw, pc.dfn_w.v, uint(n) * 16u, ENC_C, ROW); XPB(b_, x0##n) MMA(da, dw, b_) XPB(b_, x1##n) MMA(db, dw, b_)
            W2T(DFN_K)
        }
#if FRAG_ROWS
        ROWS8(ha_, MH(da)) ROWS8(hb_, MH(db))
#else
        MH ha_ = MH(da), hb_ = MH(db);
#endif
        f16vec2 r0_ = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(f16vec2(hb_[0], hb_[1])), 16u));
        float16_t r1_ = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(f16vec2(hb_[2], 0.0hf)), 16u)).x;
        f16vec3 dv = hh != 0u ? f16vec3(r0_, r1_) : f16vec3(ha_[0], ha_[1], ha_[2]);
        float16_t sd = uint16BitsToFloat16(uint16_t(pc.s_dfn));
        bool own;
        ivec2 p = token_pixel(int(ra + ln), win, own);
        f16vec4 o = f16vec4(0.0hf);
        if (own) {
            uint pi = uint(p.y * pc.size.x + p.x);
            f16vec4 im = F16x4Buf(uint64_t(pc.dfn_in)).v[pi];
            for (int c = 0; c < 3; ++c) {
                precise float e = exp2(SIG_IN(float(dv[c])) * uintBitsToFloat(0xbfb8aa3bu));
                float16_t g = float16_t(SIG_RCP(e + 1.0));
                precise float16_t gs = g * sd;
                precise float16_t v = im[c] * gs;
                o[c] = min(v, 65504.0hf);
            }
            precise float16_t a = im.w * 0.0hf;
            o.w = a;
            F16x4Buf(uint64_t(pc.dfn_out)).v[pi] = o;
        }
        // DFNPooledOutput: ((p00 + p01) + (p10 + p11)) * 0.25 in fp16
        uint src = (ln & 16u) + 2u * (ln & 3u), oxy = packFloat2x16(o.xy), ozw = packFloat2x16(o.zw);
        f16vec4 o00 = f16vec4(unpackFloat2x16(subgroupShuffle(oxy, src)), unpackFloat2x16(subgroupShuffle(ozw, src)));
        f16vec4 o01 = f16vec4(unpackFloat2x16(subgroupShuffle(oxy, src + 1u)), unpackFloat2x16(subgroupShuffle(ozw, src + 1u)));
        f16vec4 o10 = f16vec4(unpackFloat2x16(subgroupShuffle(oxy, src + 8u)), unpackFloat2x16(subgroupShuffle(ozw, src + 8u)));
        f16vec4 o11 = f16vec4(unpackFloat2x16(subgroupShuffle(oxy, src + 9u)), unpackFloat2x16(subgroupShuffle(ozw, src + 9u)));
        if ((ln & 15u) < 4u) {
            ivec2 pp = token_pixel(int(ra + src), win, own);
            if (own && pp.x + 1 < pc.size.x && pp.y + 1 < pc.size.y) {
                ivec2 q = pp >> 1;
                f16vec4 po;
                for (int c = 0; c < 4; ++c) {
                    precise float16_t s0 = o00[c] + o01[c];
                    precise float16_t s1 = o10[c] + o11[c];
                    precise float16_t v = (s0 + s1) * 0.25hf;
                    po[c] = v;
                }
                F16x4Buf(uint64_t(pc.dfn_pool)).v[uint(q.y * (pc.size.x >> 1) + q.x)] = po;
            }
        }
    }
    // merge: A row r = pooled pixel (r / 4, r % 4) of the window, K = (2 ky + kx) C + c, written straight from the
    // x^T tiles into the LDS [16][4 C] (one 16-byte store per lane and channel tile); pooled (16 x Co) = A mrg^T + b,
    // output tiles split between the subgroups, then through the LDS to the e4m3 planes
    WG_SYNC();   // the code mirrors of both subgroups (MRG8) / the DFN section's last reads (fp16) are ordered here
#ifdef LT_MRG8
    // MRG8: pooled (16 x Co) = A(mrg codes) x B(x2 code mirror) + b. The mrg_w buffer already carries
    // the e4m3 codes of everything after its fp16 values (U8/qv_bytes, shared with LT_MI8); the B
    // fragments read the XOUT2 code mirror exactly like the input merge reads the enc0 planes
#if ENC_CIN > 0
    // enc1: mrg_w packs fp16 + tiles + e4m3 via U8 (qv_bytes straight after the values)
#define MRG8_W E4View(uint64_t(pc.mrg_w) + uint64_t(2u * (ENC_CO * 4u * ENC_C + ENC_C * 4u * ENC_CIN))).v
#else
    // enc2+: mrg_w packs via UT8(with_tiles(...)); the e4m3 tail sits at tiled.size() * 2 = 16 * Co * C bytes
#define MRG8_W E4View(uint64_t(pc.mrg_w) + uint64_t(16u * ENC_CO * ENC_C)).v
#endif
    {
        // output tiles n0 .. n0 + Co / 32 - 1
        uint n0 = (ENC_CO / 32u) * w;
        QC8 m0 = QC8(bias_acc_t(pc.mrg_b, n0 * 16u)), m1 = QC8(bias_acc_t(pc.mrg_b, n0 * 16u + 16u)), m2 = QC8(bias_acc_t(pc.mrg_b, n0 * 16u + 32u));
#if ENC_CO > 96
        QC8 m3 = QC8(bias_acc_t(pc.mrg_b, n0 * 16u + 48u));
#endif
        [[unroll]] for (uint q = 0u; q < 4u; ++q) {
            // lane column n = pooled row r = ln & 15; its token of quarter q (2 ky + kx = q)
            uint t_ = (2u * ((ln & 15u) >> 2) + (q >> 1)) * 8u + 2u * ((ln & 15u) & 3u) + (q & 1u);
            [[unroll]] for (uint cb = 0u; cb < ENC_C / 32u; ++cb) {
                uvec4 w_ = lds4[(cb * 2048u + t_ * 32u + hh * 16u) >> 4];
                QB8 ba0, ba1;
                REC2Y(ba0, ba1, w_)
                const uint kt = q * (ENC_C / 16u) + cb * 2u;
#define MRG8_A(m, r0_) { QA8 a_; \
                    coopMatLoad(a_, MRG8_W, (r0_) * 4u * ENC_C + kt * 16u, 4u * ENC_C, ROW); m = coopMatMulAdd(a_, ba0, m); \
                    coopMatLoad(a_, MRG8_W, (r0_) * 4u * ENC_C + (kt + 1u) * 16u, 4u * ENC_C, ROW); m = coopMatMulAdd(a_, ba1, m); }
                MRG8_A(m0, n0 * 16u) MRG8_A(m1, n0 * 16u + 16u) MRG8_A(m2, n0 * 16u + 32u)
#if ENC_CO > 96
                MRG8_A(m3, n0 * 16u + 48u)
#endif
            }
        }
        WG_SYNC();   // both subgroups done reading the mirror before the outputs overwrite it
        coopMatStore(MH(m0), lds, n0 * 16u, ENC_CO, COL);
        coopMatStore(MH(m1), lds, n0 * 16u + 16u, ENC_CO, COL);
        coopMatStore(MH(m2), lds, n0 * 16u + 32u, ENC_CO, COL);
#if ENC_CO > 96
        coopMatStore(MH(m3), lds, n0 * 16u + 48u, ENC_CO, COL);
#endif
    }
#else
#define MST(xn, t0, n) { XROWS8(h_, xn) uint t_ = (t0) + (ln & 15u); \
        uint a_ = ((t_ >> 4) * 4u + ((t_ & 7u) >> 1)) * 4u * ENC_C + ((((t_ >> 3) & 1u) << 1) + (t_ & 1u)) * ENC_C + (n) * 16u + 8u * hh; \
        lds4[a_ >> 3] = uvec4(packFloat2x16(f16vec2(h_[0], h_[1])), packFloat2x16(f16vec2(h_[2], h_[3])), \
            packFloat2x16(f16vec2(h_[4], h_[5])), packFloat2x16(f16vec2(h_[6], h_[7]))); }
#define MST_A(n) MST(x0##n, ra, uint(n))
#define MST_B(n) MST(x1##n, rb, uint(n))
    W2T(MST_A) W2T(MST_B)
    WG_SYNC();
    {
        // output tiles n0 .. n0 + Co / 32 - 1
        uint n0 = (ENC_CO / 32u) * w;
        ACC m0 = bias_acc(pc.mrg_b, n0 * 16u), m1 = bias_acc(pc.mrg_b, n0 * 16u + 16u), m2 = bias_acc(pc.mrg_b, n0 * 16u + 32u);
#if ENC_CO > 96
        ACC m3 = bias_acc(pc.mrg_b, n0 * 16u + 48u);
#endif
        for (uint k = 0u; k < 4u * ENC_C; k += 16u) {
            MA a_;
            MB b_;
            coopMatLoad(a_, lds, k, 4u * ENC_C, ROW);
            WLD(b_, pc.mrg_w.v, n0 * 16u * 4u * ENC_C + k, 4u * ENC_C, COL); MMA(m0, a_, b_)
            WLD(b_, pc.mrg_w.v, (n0 * 16u + 16u) * 4u * ENC_C + k, 4u * ENC_C, COL); MMA(m1, a_, b_)
            WLD(b_, pc.mrg_w.v, (n0 * 16u + 32u) * 4u * ENC_C + k, 4u * ENC_C, COL); MMA(m2, a_, b_)
#if ENC_CO > 96
            WLD(b_, pc.mrg_w.v, (n0 * 16u + 48u) * 4u * ENC_C + k, 4u * ENC_C, COL); MMA(m3, a_, b_)
#endif
        }
        WG_SYNC();
        coopMatStore(MH(m0), lds, n0 * 16u, ENC_CO, ROW);
        coopMatStore(MH(m1), lds, n0 * 16u + 16u, ENC_CO, ROW);
        coopMatStore(MH(m2), lds, n0 * 16u + 32u, ENC_CO, ROW);
#if ENC_CO > 96
        coopMatStore(MH(m3), lds, n0 * 16u + 48u, ENC_CO, ROW);
#endif
    }
#endif
    WG_SYNC();
    // PooledOutput: e4m3 of the pooled pixels the window owns
    {
        ivec2 ps = pc.size >> 1;
        for (uint i = gl_LocalInvocationIndex; i < ENC_CO; i += 64u) {
            uint r = i / (ENC_CO / 16u), a = (i % (ENC_CO / 16u)) * 16u;
            bool own;
            ivec2 p = token_pixel(int((2u * (r >> 2)) * 8u + 2u * (r & 3u)), win, own);
            if (!own) continue;
            ivec2 q = p >> 1;
            U32x4View(uint64_t(pc.pooled)).v[(uint(a >> 5) * uint(ps.x * ps.y * 32) + uint((q.y * ps.x + q.x) * 32) + (a & 31u)) >> 4] =
                get16(r * ENC_CO, a);
        }
    }
#endif
#if DEC_DFN
    // decoder DFN: d^T = dfn x2^T + b per token tile (4 rows used, in lane half 0); lane half 0 takes tile a, half 1
    // tile b (its 4 values moved across the halves)
    {
        ACC da = bias_acc_t(pc.dfn_b, 0u), db = da;
        {
            MA dw; MB b_;
#define DFN_K(n) coopMatLoad(dw, pc.dfn_w.v, uint(n) * 16u, ENC_C, ROW); XPB(b_, x0##n) MMA(da, dw, b_) XPB(b_, x1##n) MMA(db, dw, b_)
            W2T(DFN_K)
        }
#if FRAG_ROWS
        ROWS8(ha, MH(da)) ROWS8(hb, MH(db))
#else
        MH ha = MH(da), hb = MH(db);
#endif
        f16vec2 r0 = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(f16vec2(hb[0], hb[1])), 16u));
        f16vec2 r1 = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(f16vec2(hb[2], hb[3])), 16u));
        f16vec4 dv = hh != 0u ? f16vec4(r0, r1) : f16vec4(ha[0], ha[1], ha[2], ha[3]);
        ivec2 p = hh != 0u ? tpb : tpa;
        bool own = hh != 0u ? townb : towna;
        // up = bilinear(below) * fp16(sig(d_c) s); out = min(fma(skip, 1 - sig(d3), up * sig(d3)), 65504)
        if (own && p.y < pc.out_h) {
            uint pi = uint(p.y * pc.size.x + p.x) * 4u;
            float16_t sd = uint16BitsToFloat16(uint16_t(pc.s_dfn));
            float16_t g3 = sigmoid16(dv[3]);
            precise float16_t omg = 1.0hf - g3;
            f16vec3 u = upsample_below(p);
            f16vec4 sk = F16x4Buf(uint64_t(pc.skip)).v[pi >> 2], o;
            for (int c = 0; c < 3; ++c) {
                float16_t g = sigmoid16(dv[c]);
                precise float16_t gs = g * sd;
                precise float16_t ug = u[c] * gs;
                precise float16_t tt = ug * g3;
                precise float16_t oc = fma(sk[c], omg, tt);
                o[c] = min(oc, 65504.0hf);
            }
            precise float16_t ow = sk.w * omg;
            o.w = min(ow, 65504.0hf);
            F16x4Buf(uint64_t(pc.dfn_out)).v[pi >> 2] = o;
        }
    }
#endif
}
