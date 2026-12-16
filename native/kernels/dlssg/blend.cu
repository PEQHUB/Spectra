#include "ptx_ops.cuh"

struct alignas(8) BlendParams {
    uint64_t tex_a;       // +0
    uint64_t tex_b;       // +8
    uint64_t tex_depth;   // +16
    uint64_t mvec_a;      // +24 (used for tex_b warp)
    uint64_t mvec_b;      // +32 (used for tex_a warp)
    uint64_t tex_weights; // +40
    uint8_t  _pad0[64];   // +48..+111
    int32_t  mvec_w;      // +112
    int32_t  mvec_h;      // +116
    uint32_t out_w;       // +120
    uint32_t out_h;       // +124
    uint8_t  has_ui;      // +128
    uint8_t  _pad1[7];    // +129..+135
    uint64_t tex_ui_a;    // +136
    uint64_t tex_ui_b;    // +144
    uint64_t surf_cand_a; // +152
    uint64_t surf_cand_b; // +160
    uint64_t surf_mask;   // +168
    uint64_t ds_cand_a;   // +176
    uint64_t ds_cand_b;   // +184
    uint64_t ds_mask;     // +192
    uint8_t  _pad2[24];   // +200..+223
    uint32_t ds_w;        // +224 (padded full-res width)
    uint32_t ds_h;        // +228 (padded full-res height)
    int32_t  ds_factor;   // +232 (1, 2, 4, 8, 16)
    uint32_t _pad3[3];    // +236..+247
};
static_assert(sizeof(BlendParams) == 248, "BlendParams size mismatch");

static constexpr int64_t MVEC_SENTINEL = 9223372034707292159LL; // 0x7FFFFFFF7FFFFFFF

__device__ __forceinline__ void store_f16x4(uint64_t ptr, uint32_t idx,
                                            float c0, float c1, float c2, float c3) {
    uint2 v;
    v.x = pack_f16x2(c0, c1);
    v.y = pack_f16x2(c2, c3);
    reinterpret_cast<uint2*>(ptr)[idx] = v;
}

#ifdef BLEND_CTA_SWIZ
__device__ __forceinline__ void swizzle_cta_2d(uint32_t& out_bx, uint32_t& out_by) {
    constexpr uint32_t G = 8u;
    const uint32_t gx = gridDim.x;
    const uint32_t gy = gridDim.y;
    const uint32_t lin = blockIdx.y * gx + blockIdx.x;
    const uint32_t full_bands = gy / G;
    const uint32_t band_size  = gx * G;
    const uint32_t band = lin / band_size;
    if (band < full_bands) {
        const uint32_t rem = lin - band * band_size;
        out_bx = rem / G;
        out_by = band * G + (rem - out_bx * G);
    } else {
        const uint32_t rem = lin - full_bands * band_size;
        const uint32_t tail_h = gy - full_bands * G;
        out_bx = rem / tail_h;
        out_by = full_bands * G + (rem - out_bx * tail_h);
    }
}
#endif

extern "C" __global__ __launch_bounds__(256, 6)
void Kernel_BlendCandidatesFused(BlendParams p) {
    __shared__ float4 s_cand_a[8];
    __shared__ float4 s_cand_b[8];
    __shared__ uint32_t s_mask[8];

    const uint32_t tid = threadIdx.x;

    // Exact 16x16 Morton decode matching stock
    const uint32_t t_even = tid & 85u;
    const uint32_t t_ex   = (t_even >> 1) | t_even;
    const uint32_t lx     = ((t_ex >> 2) & 12u) | (t_ex & 3u);

    const uint32_t t_odd  = ((tid >> 1) & 68u) | (tid & 34u);
    const uint32_t ly     = (t_odd >> 3) | ((t_odd >> 1) & 3u);

    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
#ifdef BLEND_CTA_SWIZ
    swizzle_cta_2d(bx, by);
#endif
    const uint32_t bx16 = bx << 4;
    const uint32_t by16 = by << 4;
    const uint32_t x = bx16 | lx;
    const uint32_t y = by16 | ly;

    const float u = sat_ftz(div_approx_ftz(add_ftz(static_cast<float>(x), 0.5f), static_cast<float>(p.out_w)));
    const float v = sat_ftz(div_approx_ftz(add_ftz(static_cast<float>(y), 0.5f), static_cast<float>(p.out_h)));

    if (x >= p.ds_w || y >= p.ds_h) {
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    bool  mask_flag = false;

    const bool in_out = (x < p.out_w) && (y < p.out_h);
    const bool quad_2x = (p.out_w == static_cast<uint32_t>(p.mvec_w) * 2u) &&
                         (p.out_h == static_cast<uint32_t>(p.mvec_h) * 2u);

    if (in_out) {
        // Issue ALL motion-vector-independent fetches first (base_a/b, weights, depth)
        const float4 base_a = tex2d_base_f32(p.tex_a, static_cast<int32_t>(x), static_cast<int32_t>(y));
        const float4 base_b = tex2d_base_f32(p.tex_b, static_cast<int32_t>(x), static_cast<int32_t>(y));
        const float4 w      = tex2d_norm_f32(p.tex_weights, u, v);
        const float4 d_base = tex2d_norm_f32(p.tex_depth, u, v);

        float dx_b = 0.0f, dy_b = 0.0f;
        float dx_a = 0.0f, dy_a = 0.0f;
        bool  sent_a = false;
        bool  sent_b = false;

        const uint32_t active = __activemask();
        if (quad_2x && (active == 0xffffffffu)) {
            uint32_t pk_a = 0u, pk_b = 0u, flags = 0u;
            if ((tid & 3u) == 0u) {
                const int32_t mx = static_cast<int32_t>(x >> 1);
                const int32_t my = static_cast<int32_t>(y >> 1);
                const int64_t idx = static_cast<int64_t>(my * p.mvec_w + mx);
                const int64_t ma = reinterpret_cast<const int64_t*>(p.mvec_a)[idx];
                const int64_t mb = reinterpret_cast<const int64_t*>(p.mvec_b)[idx];
                const bool sa = (ma == MVEC_SENTINEL);
                const bool sb = (mb == MVEC_SENTINEL);
                pk_a = sa ? 0u : static_cast<uint32_t>(ma);
                pk_b = sb ? 0u : static_cast<uint32_t>(mb);
                flags = (sa ? 1u : 0u) | (sb ? 2u : 0u);
            }
            const int src_lane = static_cast<int>(tid & 28u);
            pk_a  = __shfl_sync(0xffffffffu, pk_a,  src_lane);
            pk_b  = __shfl_sync(0xffffffffu, pk_b,  src_lane);
            flags = __shfl_sync(0xffffffffu, flags, src_lane);
            sent_a = (flags & 1u) != 0u;
            sent_b = (flags & 2u) != 0u;
            dx_b = f16_to_f32(static_cast<uint16_t>(pk_a >> 16));
            dy_b = f16_to_f32(static_cast<uint16_t>(pk_a & 0xffffu));
            dx_a = f16_to_f32(static_cast<uint16_t>(pk_b >> 16));
            dy_a = f16_to_f32(static_cast<uint16_t>(pk_b & 0xffffu));
        } else {
            const float eps_m23 = __uint_as_float(0xB4000000u);
            const float fx = add_ftz(fma_rn_ftz(u, static_cast<float>(p.mvec_w), -0.5f), eps_m23);
            const float fy = add_ftz(fma_rn_ftz(v, static_cast<float>(p.mvec_h), -0.5f), eps_m23);
            const int32_t mx = cvt_rni_s32_ftz(fx);
            const int32_t my = cvt_rni_s32_ftz(fy);
            const int64_t idx = static_cast<int64_t>(my * p.mvec_w + mx);
            const int64_t ma = reinterpret_cast<const int64_t*>(p.mvec_a)[idx];
            const int64_t mb = reinterpret_cast<const int64_t*>(p.mvec_b)[idx];
            sent_a = (ma == MVEC_SENTINEL);
            sent_b = (mb == MVEC_SENTINEL);
            if (!sent_a) {
                dx_b = f16_to_f32(static_cast<uint16_t>((static_cast<uint64_t>(ma) >> 16) & 0xffffu));
                dy_b = f16_to_f32(static_cast<uint16_t>(static_cast<uint64_t>(ma) & 0xffffu));
            }
            if (!sent_b) {
                dx_a = f16_to_f32(static_cast<uint16_t>((static_cast<uint64_t>(mb) >> 16) & 0xffffu));
                dy_a = f16_to_f32(static_cast<uint16_t>(static_cast<uint64_t>(mb) & 0xffffu));
            }
        }

        const float uA = add_ftz(u, dx_a);
        const float vA = add_ftz(v, dy_a);
        const float uB = add_ftz(u, dx_b);
        const float vB = add_ftz(v, dy_b);

        // Straight-line parallel TEX burst (zero BSSY / zero depth-branch serialization!):
        const float4 warp_a = tex2d_norm_f32(p.tex_a, uA, vA);
        const float4 warp_b = tex2d_norm_f32(p.tex_b, uB, vB);
        const float  dA_warp = tex2d_norm_f32(p.tex_depth, uA, vA).x;
        const float  dB_warp = tex2d_norm_f32(p.tex_depth, uB, vB).y;

        // Overlap UI fetches with blend arithmetic
        float4 ui_a, ui_b;
        if (p.has_ui != 0u) {
            ui_a = tex2d_base_f32(p.tex_ui_a, static_cast<int32_t>(x), static_cast<int32_t>(y));
            ui_b = tex2d_base_f32(p.tex_ui_b, static_cast<int32_t>(x), static_cast<int32_t>(y));
        }

        const float f_sb = sent_b ? 1.0f : 0.0f;
        const float f_sa = sent_a ? 1.0f : 0.0f;

        const float ca_r = fma_rn_ftz(f_sb, sub_ftz(warp_b.x, warp_a.x), warp_a.x);
        const float ca_g = fma_rn_ftz(f_sb, sub_ftz(warp_b.y, warp_a.y), warp_a.y);
        const float ca_b = fma_rn_ftz(f_sb, sub_ftz(warp_b.z, warp_a.z), warp_a.z);

        const float cb_r = fma_rn_ftz(f_sa, sub_ftz(warp_a.x, warp_b.x), warp_b.x);
        const float cb_g = fma_rn_ftz(f_sa, sub_ftz(warp_a.y, warp_b.y), warp_b.y);
        const float cb_b = fma_rn_ftz(f_sa, sub_ftz(warp_a.z, warp_b.z), warp_b.z);

        a0 = fma_rn_ftz(w.x, sub_ftz(ca_r,    base_a.x), base_a.x);
        a1 = fma_rn_ftz(w.x, sub_ftz(ca_g,    base_a.y), base_a.y);
        a2 = fma_rn_ftz(w.x, sub_ftz(ca_b,    base_a.z), base_a.z);
        a3 = fma_rn_ftz(w.x, sub_ftz(dA_warp, d_base.x), d_base.x);

        b0 = fma_rn_ftz(w.y, sub_ftz(cb_r,    base_b.x), base_b.x);
        b1 = fma_rn_ftz(w.y, sub_ftz(cb_g,    base_b.y), base_b.y);
        b2 = fma_rn_ftz(w.y, sub_ftz(cb_b,    base_b.z), base_b.z);
        b3 = fma_rn_ftz(w.y, sub_ftz(dB_warp, d_base.y), d_base.y);

        mask_flag = sent_a && sent_b && ((!(w.x < 0.5f)) || (!(w.y < 0.5f)));

        if (p.has_ui != 0u) {
            const float om_ua = sub_ftz(1.0f, ui_a.w);
            a0 = fma_rn_ftz(a0, om_ua, ui_a.x);
            a1 = fma_rn_ftz(a1, om_ua, ui_a.y);
            a2 = fma_rn_ftz(a2, om_ua, ui_a.z);

            const float om_ub = sub_ftz(1.0f, ui_b.w);
            b0 = fma_rn_ftz(b0, om_ub, ui_b.x);
            b1 = fma_rn_ftz(b1, om_ub, ui_b.y);
            b2 = fma_rn_ftz(b2, om_ub, ui_b.z);

            const float diff_sum = add_ftz(fabs_ftz(sub_ftz(ui_a.z, ui_b.z)),
                                           add_ftz(fabs_ftz(sub_ftz(ui_a.x, ui_b.x)),
                                                   fabs_ftz(sub_ftz(ui_a.y, ui_b.y))));
            const float ui_d = sat_ftz(div_approx_ftz(diff_sum, 3.0f));
            const float ui_eps = __uint_as_float(0x34000000u);
            if (ui_a.w > ui_eps) a3 = ui_d;
            if (ui_b.w > ui_eps) b3 = ui_d;
            mask_flag = mask_flag && (ui_a.w < ui_eps) && (ui_b.w < ui_eps);
        }

        sust2d_p_v4_f32(p.surf_cand_a, static_cast<int32_t>(x), static_cast<int32_t>(y), a0, a1, a2, a3);
        sust2d_p_v4_f32(p.surf_cand_b, static_cast<int32_t>(x), static_cast<int32_t>(y), b0, b1, b2, b3);
        sust2d_p_f32(p.surf_mask, static_cast<int32_t>(x), static_cast<int32_t>(y), mask_flag ? 1.0f : 0.0f);
    }

    const int32_t dsf = p.ds_factor;
    // Hot path first: ds_factor == 8 (4K) or 16 (8K)
    if (dsf == 8 || dsf == 16) {
        const bool p0 = (tid & 1u) != 0u;
        const bool p1 = (tid & 2u) != 0u;
        const bool p2 = (tid & 4u) != 0u;

        float t0 = add_ftz(p0 ? a1 : a0, shfl_bfly_f32(p0 ? a0 : a1, 1));
        float t1 = add_ftz(p0 ? a3 : a2, shfl_bfly_f32(p0 ? a2 : a3, 1));
        float t2 = add_ftz(p0 ? b1 : b0, shfl_bfly_f32(p0 ? b0 : b1, 1));
        float t3 = add_ftz(p0 ? b3 : b2, shfl_bfly_f32(p0 ? b2 : b3, 1));

        float u0 = add_ftz(p1 ? t1 : t0, shfl_bfly_f32(p1 ? t0 : t1, 2));
        float u1 = add_ftz(p1 ? t3 : t2, shfl_bfly_f32(p1 ? t2 : t3, 2));

        float wsum = add_ftz(p2 ? u1 : u0, shfl_bfly_f32(p2 ? u0 : u1, 4));
        wsum = add_ftz(wsum, shfl_bfly_f32(wsum, 8));
        wsum = add_ftz(wsum, shfl_bfly_f32(wsum, 16));

        const uint32_t any_m = __any_sync(0xffffffffu, mask_flag) ? 1u : 0u;
        const uint32_t warp_id = tid >> 5;
        if ((tid & 24u) == 0u) {
            float* dst = p2 ? reinterpret_cast<float*>(&s_cand_b[warp_id])
                            : reinterpret_cast<float*>(&s_cand_a[warp_id]);
            dst[tid & 3u] = wsum;
        }
        if ((tid & 31u) == 0u) {
            s_mask[warp_id] = any_m;
        }
        __syncthreads();

        if (dsf == 8) {
            if (tid < 8u) {
                const uint32_t sub = tid >> 1;
                const bool is_b = (tid & 1u) != 0u;
                const float4* src = is_b ? s_cand_b : s_cand_a;
                const float4 v0 = src[sub * 2u];
                const float4 v1 = src[sub * 2u + 1u];
                const float c0 = mul_ftz(add_ftz(v0.x, v1.x), 0.015625f);
                const float c1 = mul_ftz(add_ftz(v0.y, v1.y), 0.015625f);
                const float c2 = mul_ftz(add_ftz(v0.z, v1.z), 0.015625f);
                const float c3 = mul_ftz(add_ftz(v0.w, v1.w), 0.015625f);

                const uint32_t gx = bx16 + ((sub & 1u) << 3);
                const uint32_t gy = by16 + ((sub >> 1) << 3);
                const int32_t  ds_stride = static_cast<int32_t>(p.ds_w) / 8;
                const uint32_t out_idx = (static_cast<uint32_t>(ds_stride * static_cast<int32_t>(gy)) + gx) >> 3;
                store_f16x4(is_b ? p.ds_cand_b : p.ds_cand_a, out_idx, c0, c1, c2, c3);
                if (!is_b) {
                    const uint32_t m = s_mask[sub * 2u] | s_mask[sub * 2u + 1u];
                    reinterpret_cast<uint16_t*>(p.ds_mask)[out_idx] = s32_to_f16(m ? 1 : 0);
                }
            }
            return;
        }

        if (tid < 2u) {
            const bool is_b = (tid == 1u);
            const float4* src = is_b ? s_cand_b : s_cand_a;
            const float4 p01 = make_float4(add_ftz(src[0].x, src[1].x), add_ftz(src[0].y, src[1].y),
                                           add_ftz(src[0].z, src[1].z), add_ftz(src[0].w, src[1].w));
            const float4 p23 = make_float4(add_ftz(src[2].x, src[3].x), add_ftz(src[2].y, src[3].y),
                                           add_ftz(src[2].z, src[3].z), add_ftz(src[2].w, src[3].w));
            const float4 p45 = make_float4(add_ftz(src[4].x, src[5].x), add_ftz(src[4].y, src[5].y),
                                           add_ftz(src[4].z, src[5].z), add_ftz(src[4].w, src[5].w));
            const float4 p67 = make_float4(add_ftz(src[6].x, src[7].x), add_ftz(src[6].y, src[7].y),
                                           add_ftz(src[6].z, src[7].z), add_ftz(src[6].w, src[7].w));
            const float4 q03 = make_float4(add_ftz(p01.x, p23.x), add_ftz(p01.y, p23.y),
                                           add_ftz(p01.z, p23.z), add_ftz(p01.w, p23.w));
            const float4 q47 = make_float4(add_ftz(p45.x, p67.x), add_ftz(p45.y, p67.y),
                                           add_ftz(p45.z, p67.z), add_ftz(p45.w, p67.w));
            const float c0 = mul_ftz(add_ftz(q03.x, q47.x), 0.00390625f);
            const float c1 = mul_ftz(add_ftz(q03.y, q47.y), 0.00390625f);
            const float c2 = mul_ftz(add_ftz(q03.z, q47.z), 0.00390625f);
            const float c3 = mul_ftz(add_ftz(q03.w, q47.w), 0.00390625f);

            const int32_t  ds_stride = static_cast<int32_t>(p.ds_w) / 16;
            const uint32_t out_idx = (static_cast<uint32_t>(ds_stride * static_cast<int32_t>(by16)) + bx16) >> 4;
            store_f16x4(is_b ? p.ds_cand_b : p.ds_cand_a, out_idx, c0, c1, c2, c3);
            if (!is_b) {
                const uint32_t m = s_mask[0] | s_mask[1] | s_mask[2] | s_mask[3] |
                                   s_mask[4] | s_mask[5] | s_mask[6] | s_mask[7];
                reinterpret_cast<uint16_t*>(p.ds_mask)[out_idx] = s32_to_f16(m ? 1 : 0);
            }
        }
        return;
    }

    if (dsf == 1) {
        const uint32_t idx = y * p.ds_w + x;
        store_f16x4(p.ds_cand_a, idx, a0, a1, a2, a3);
        store_f16x4(p.ds_cand_b, idx, b0, b1, b2, b3);
        reinterpret_cast<uint16_t*>(p.ds_mask)[idx] = s32_to_f16(mask_flag ? 1 : 0);
        return;
    }

    if (dsf == 2 || dsf == 4) {
        const bool p0 = (tid & 1u) != 0u;
        const bool p1 = (tid & 2u) != 0u;

        float s0 = add_ftz(p0 ? b0 : a0, shfl_bfly_f32(p0 ? a0 : b0, 1));
        float s1 = add_ftz(p0 ? b1 : a1, shfl_bfly_f32(p0 ? a1 : b1, 1));
        float s2 = add_ftz(p0 ? b2 : a2, shfl_bfly_f32(p0 ? a2 : b2, 1));
        float s3 = add_ftz(p0 ? b3 : a3, shfl_bfly_f32(p0 ? a3 : b3, 1));

        float v0 = add_ftz(p1 ? s2 : s0, shfl_bfly_f32(p1 ? s0 : s2, 2));
        float v1 = add_ftz(p1 ? s3 : s1, shfl_bfly_f32(p1 ? s1 : s3, 2));

        const uint32_t ballot = __ballot_sync(0xffffffffu, mask_flag);

        if (dsf == 2) {
            const uint32_t group_mask = (ballot >> (tid & 28u)) & 15u;
            const uint32_t gx = x & ~1u;
            const uint32_t gy = y & ~1u;
            const int32_t  ds_stride = static_cast<int32_t>(p.ds_w) / 2;
            const uint32_t out_idx = (static_cast<uint32_t>(ds_stride * static_cast<int32_t>(gy)) + gx) >> 1;

            const uint32_t half_pair = pack_f16x2(mul_ftz(v0, 0.25f), mul_ftz(v1, 0.25f));
            const uint32_t other_pair = __shfl_xor_sync(0xffffffffu, half_pair, 2);
            if (!p1) {
                uint2 packed;
                packed.x = half_pair;
                packed.y = other_pair;
                reinterpret_cast<uint2*>(p0 ? p.ds_cand_b : p.ds_cand_a)[out_idx] = packed;
                if (!p0) {
                    reinterpret_cast<uint16_t*>(p.ds_mask)[out_idx] = s32_to_f16(group_mask ? 1 : 0);
                }
            }
            return;
        }

        v0 = add_ftz(v0, shfl_bfly_f32(v0, 4));
        v1 = add_ftz(v1, shfl_bfly_f32(v1, 4));
        v0 = add_ftz(v0, shfl_bfly_f32(v0, 8));
        v1 = add_ftz(v1, shfl_bfly_f32(v1, 8));

        const uint32_t group_mask = (ballot >> (tid & 16u)) & 0xffffu;
        const uint32_t half_pair = pack_f16x2(mul_ftz(v0, 0.0625f), mul_ftz(v1, 0.0625f));
        const uint32_t other_pair = __shfl_xor_sync(0xffffffffu, half_pair, 2);
        if ((tid & 14u) == 0u) {
            const uint32_t gx = x & ~3u;
            const uint32_t gy = y & ~3u;
            const int32_t  ds_stride = static_cast<int32_t>(p.ds_w) / 4;
            const uint32_t out_idx = (static_cast<uint32_t>(ds_stride * static_cast<int32_t>(gy)) + gx) >> 2;
            uint2 packed;
            packed.x = half_pair;
            packed.y = other_pair;
            reinterpret_cast<uint2*>(p0 ? p.ds_cand_b : p.ds_cand_a)[out_idx] = packed;
            if (!p0) {
                reinterpret_cast<uint16_t*>(p.ds_mask)[out_idx] = s32_to_f16(group_mask ? 1 : 0);
            }
        }
    }
}
