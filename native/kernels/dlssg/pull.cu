#include "ptx_ops.cuh"

struct alignas(8) OutputPullParams {
    uint64_t surf_out_rgb;  // +0
    int32_t  off_x;         // +8
    int32_t  off_y;         // +12
    uint64_t tex_cand_a;    // +16
    uint64_t tex_cand_b;    // +24
    uint8_t  _pad0[32];     // +32..+63
    uint64_t net_out;       // +64
    uint64_t tex_in_mask;   // +72
    uint64_t mip1;          // +80
    uint64_t mip2;          // +88
    uint64_t mip3;          // +96
    uint64_t mip4;          // +104
    uint64_t surf_out_mask; // +112
    uint64_t _pad1;         // +120
    int32_t  coarse_w;      // +128
    int32_t  coarse_h;      // +132
    uint32_t out_w;         // +136
    uint32_t out_h;         // +140
    uint32_t _pad2;         // +144
    int32_t  scale;         // +148
};
static_assert(sizeof(OutputPullParams) == 152, "OutputPullParams size mismatch");

struct CoarseCell {
    float dxA, dyA, dxB, dyB, sig;
};

__device__ __forceinline__ CoarseCell load_coarse_cell(uint64_t net_out_ptr, int32_t idx) {
    const uint4 raw = reinterpret_cast<const uint4*>(net_out_ptr)[idx];
    CoarseCell c;
    c.dxA = f16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu));
    c.dyA = f16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    c.dxB = f16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu));
    c.dyB = f16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    const float logit = f16_to_f32(static_cast<uint16_t>(raw.z & 0xffffu));
    const float neg_log2e = __uint_as_float(0xBFB8AA3Bu);
    const float e = ex2_approx_ftz(mul_ftz(logit, neg_log2e));
    c.sig = rcp_approx_ftz(add_ftz(e, 1.0f));
    return c;
}

__device__ __forceinline__ float3 blend4(
    float fx, float fy,
    const float4& c00, const float4& c10, const float4& c01, const float4& c11)
{
    const float omx = sub_ftz(1.0f, fx);
    const float omy = sub_ftz(1.0f, fy);
    const float w00 = mul_ftz(omx, omy);
    const float w10 = mul_ftz(fx,  omy);
    const float w01 = mul_ftz(fy,  omx);
    const float w11 = mul_ftz(fx,  fy);

    float r = fma_rn_ftz(w00, c00.x, mul_ftz(w10, c10.x));
    float g = fma_rn_ftz(w00, c00.y, mul_ftz(w10, c10.y));
    float b = fma_rn_ftz(w00, c00.z, mul_ftz(w10, c10.z));

    r = fma_rn_ftz(w01, c01.x, r);
    g = fma_rn_ftz(w01, c01.y, g);
    b = fma_rn_ftz(w01, c01.z, b);

    r = fma_rn_ftz(w11, c11.x, r);
    g = fma_rn_ftz(w11, c11.y, g);
    b = fma_rn_ftz(w11, c11.z, b);
    return make_float3(r, g, b);
}

__device__ __forceinline__ void store_mip_f16x4(
    uint64_t dst_ptr, uint32_t idx, float sum_r, float sum_g, float sum_b, float sum_w, float count_f)
{
    const float eps = __uint_as_float(0x2B8CBCCCu);
    const float denom = fmax_ftz(sum_w, eps);
    uint2 packed;
    packed.x = pack_f16x2(div_approx_ftz(sum_r, denom), div_approx_ftz(sum_g, denom));
    packed.y = pack_f16x2(div_approx_ftz(sum_b, denom), div_approx_ftz(sum_w, count_f));
    reinterpret_cast<uint2*>(dst_ptr)[idx] = packed;
}

__device__ __forceinline__ void store_mip_f16x4_clear(
    uint64_t dst_ptr, uint32_t idx, float sum_r, float sum_g, float sum_b, float inv_count_f)
{
    uint2 packed;
    packed.x = pack_f16x2(mul_ftz(sum_r, inv_count_f), mul_ftz(sum_g, inv_count_f));
    packed.y = pack_f16x2(mul_ftz(sum_b, inv_count_f), 1.0f);
    reinterpret_cast<uint2*>(dst_ptr)[idx] = packed;
}

#ifdef PULL_CTA_SWIZ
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
void Kernel_OutputPull(OutputPullParams p) {
    __shared__ uint8_t s_mask[400];
    __shared__ float4  s_partial[16];
    __shared__ float4  s_net_flow[100];
    __shared__ float   s_net_sig[100];

    const uint32_t tid = threadIdx.x;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
#ifdef PULL_CTA_SWIZ
    swizzle_cta_2d(bx, by);
#endif
    const int32_t  tile_x = static_cast<int32_t>(bx << 4);
    const int32_t  tile_y = static_cast<int32_t>(by << 4);
    const int32_t  halo_x = tile_x - 2;
    const int32_t  halo_y = tile_y - 2;
    const int32_t  out_wi = static_cast<int32_t>(p.out_w);
    const int32_t  out_hi = static_cast<int32_t>(p.out_h);

    // 1. Preload coarse net_out patch into s_net (fast zero-div 3x3 path for scale == 8!)
    const bool fast_scale8 = (p.scale == 8) && (static_cast<int32_t>(bx * 2u + 2u) < p.coarse_w) &&
                             (static_cast<int32_t>(by * 2u + 2u) < p.coarse_h);
    const float   f_scale   = static_cast<float>(p.scale);
    const float   inv_scale = fast_scale8 ? 0.125f : rcp_approx_ftz(f_scale);
    const float   cw_m1_f   = add_ftz(static_cast<float>(p.coarse_w), -1.0f);
    const float   ch_m1_f   = add_ftz(static_cast<float>(p.coarse_h), -1.0f);

    int32_t cx_base, cy_base, net_w, net_h;
    bool use_snet;
    if (fast_scale8) {
        cx_base = static_cast<int32_t>(bx << 1);
        cy_base = static_cast<int32_t>(by << 1);
        net_w = 3;
        net_h = 3;
        use_snet = true;
        if (tid < 9u) {
            const uint32_t ny = (tid >= 6u) ? 2u : ((tid >= 3u) ? 1u : 0u);
            const uint32_t nx = tid - ny * 3u;
            const int32_t g_idx = (cy_base + static_cast<int32_t>(ny)) * p.coarse_w + (cx_base + static_cast<int32_t>(nx));
            const CoarseCell c = load_coarse_cell(p.net_out, g_idx);
            s_net_flow[tid] = make_float4(c.dxA, c.dyA, c.dxB, c.dyB);
            s_net_sig[tid]  = c.sig;
        }
    } else {
        cx_base = cvt_rzi_s32_ftz(floor_ftz(fmin_ftz(mul_ftz(inv_scale, static_cast<float>(tile_x)), cw_m1_f)));
        cy_base = cvt_rzi_s32_ftz(floor_ftz(fmin_ftz(mul_ftz(inv_scale, static_cast<float>(tile_y)), ch_m1_f)));
        const int32_t cx_end = min(cvt_rzi_s32_ftz(floor_ftz(fmin_ftz(mul_ftz(inv_scale, static_cast<float>(tile_x + 15)), cw_m1_f))) + 1, p.coarse_w - 1);
        const int32_t cy_end = min(cvt_rzi_s32_ftz(floor_ftz(fmin_ftz(mul_ftz(inv_scale, static_cast<float>(tile_y + 15)), ch_m1_f))) + 1, p.coarse_h - 1);
        net_w = cx_end - cx_base + 1;
        net_h = cy_end - cy_base + 1;
        use_snet = (cx_base >= 0 && cy_base >= 0 && net_w <= 10 && net_h <= 10 && net_w > 0 && net_h > 0);
        const uint32_t net_n = use_snet ? static_cast<uint32_t>(net_w * net_h) : 0u;
        if (tid < net_n) {
            // Avoid CALL.REL.NOINC u16 division: net_w is in [1..10], loop at most 9 iterations (only rare border/non-8 tiles)
            uint32_t ny = 0u, rem = tid;
            const uint32_t nw = static_cast<uint32_t>(net_w);
            while (rem >= nw) { rem -= nw; ++ny; }
            const int32_t g_idx = (cy_base + static_cast<int32_t>(ny)) * p.coarse_w + (cx_base + static_cast<int32_t>(rem));
            const CoarseCell c = load_coarse_cell(p.net_out, g_idx);
            s_net_flow[tid] = make_float4(c.dxA, c.dyA, c.dxB, c.dyB);
            s_net_sig[tid]  = c.sig;
        }
    }

    // 2. Fast 100-tap unnormalized TLD4.R mask halo clear-tile check on interior tiles (98.5% of 4K tiles)
    const bool interior_tile = (halo_x >= 0) && (halo_y >= 0) &&
                               (tile_x + 17 < out_wi) && (tile_y + 17 < out_hi);
    bool tile_has_mask;
    if (interior_tile) {
        bool any4 = false;
        if (tid < 100u) {
            const uint32_t qy = tid / 10u;
            const uint32_t qx = tid - qy * 10u;
            const float u = static_cast<float>(halo_x + static_cast<int32_t>(qx * 2u) + 1);
            const float v = static_cast<float>(halo_y + static_cast<int32_t>(qy * 2u) + 1);
            const float4 g = tld4_r_2d_f32(p.tex_in_mask, u, v);
            any4 = (g.x > 0.0f) || (g.y > 0.0f) || (g.z > 0.0f) || (g.w > 0.0f);
        }
        tile_has_mask = bar_red_or(any4);
        if (tile_has_mask) {
            {
                const uint32_t ly = tid / 20u;
                const uint32_t lx = tid - ly * 20u;
                const float4 mv = tex2d_base_f32(p.tex_in_mask, halo_x + static_cast<int32_t>(lx), halo_y + static_cast<int32_t>(ly));
                s_mask[tid] = (mv.x > 0.0f) ? 1u : 0u;
            }
            if (tid < 144u) {
                const uint32_t idx2 = tid + 256u;
                const uint32_t ly = idx2 / 20u;
                const uint32_t lx = idx2 - ly * 20u;
                const float4 mv = tex2d_base_f32(p.tex_in_mask, halo_x + static_cast<int32_t>(lx), halo_y + static_cast<int32_t>(ly));
                s_mask[idx2] = (mv.x > 0.0f) ? 1u : 0u;
            }
            __syncthreads();
        }
    } else {
        uint8_t m0 = 1u;
        {
            const uint32_t ly = tid / 20u;
            const uint32_t lx = tid - ly * 20u;
            const int32_t  gx = halo_x + static_cast<int32_t>(lx);
            const int32_t  gy = halo_y + static_cast<int32_t>(ly);
            if ((gx | gy) >= 0 && gx < out_wi && gy < out_hi) {
                const float4 mv = tex2d_base_f32(p.tex_in_mask, gx, gy);
                m0 = (mv.x > 0.0f) ? 1u : 0u;
            }
            s_mask[tid] = m0;
        }
        bool any_mask = (m0 != 0u);
        if (tid < 144u) {
            const uint32_t idx2 = tid + 256u;
            const uint32_t ly = idx2 / 20u;
            const uint32_t lx = idx2 - ly * 20u;
            const int32_t  gx = halo_x + static_cast<int32_t>(lx);
            const int32_t  gy = halo_y + static_cast<int32_t>(ly);
            uint8_t m1 = 1u;
            if (gx >= 0 && gx < out_wi && gy < out_hi) {
                const float4 mv = tex2d_base_f32(p.tex_in_mask, gx, gy);
                m1 = (mv.x > 0.0f) ? 1u : 0u;
            }
            s_mask[idx2] = m1;
            any_mask = any_mask || (m1 != 0u);
        }
        tile_has_mask = bar_red_or(any_mask);
    }

    const uint32_t lx = ((tid >> 4) & 8u) | (tid & 7u);
    const uint32_t ly = (tid >> 3) & 15u;
    const uint32_t px = static_cast<uint32_t>(tile_x) + lx;
    const uint32_t py = static_cast<uint32_t>(tile_y) + ly;

    float out_r = 0.0f, out_g = 0.0f, out_b = 0.0f, out_w_valid = 0.0f;

    if (px < p.out_w && py < p.out_h) {
        bool need_inpaint = false;
        if (tile_has_mask) {
            const uint8_t* m = &s_mask[ly * 20u + lx];
            uint32_t r0c0 = m[0]  | m[1]  | m[2];
            uint32_t r0c1 = m[1]  | m[2]  | m[3];
            uint32_t r0c2 = m[2]  | m[3]  | m[4];
            uint32_t r1c0 = m[20] | m[21] | m[22];
            uint32_t r1c1 = m[21] | m[22] | m[23];
            uint32_t r1c2 = m[22] | m[23] | m[24];
            uint32_t r2c0 = m[40] | m[41] | m[42];
            uint32_t r2c1 = m[41] | m[42] | m[43];
            uint32_t r2c2 = m[42] | m[43] | m[44];
            uint32_t r3c0 = m[60] | m[61] | m[62];
            uint32_t r3c1 = m[61] | m[62] | m[63];
            uint32_t r3c2 = m[62] | m[63] | m[64];
            uint32_t r4c0 = m[80] | m[81] | m[82];
            uint32_t r4c1 = m[81] | m[82] | m[83];
            uint32_t r4c2 = m[82] | m[83] | m[84];
            need_inpaint = ((r0c0 | r1c0 | r2c0) != 0u) &&
                           ((r0c1 | r1c1 | r2c1) != 0u) &&
                           ((r0c2 | r1c2 | r2c2) != 0u) &&
                           ((r1c0 | r2c0 | r3c0) != 0u) &&
                           ((r1c1 | r2c1 | r3c1) != 0u) &&
                           ((r1c2 | r2c2 | r3c2) != 0u) &&
                           ((r2c0 | r3c0 | r4c0) != 0u) &&
                           ((r2c1 | r3c1 | r4c1) != 0u) &&
                           ((r2c2 | r3c2 | r4c2) != 0u);
        }

        float out_mask_f = 1.0f;
        if (!need_inpaint) {
            const float fpx = static_cast<float>(px);
            const float fpy = static_cast<float>(py);
            int32_t cx0, cy0, cx1, cy1;
            float wx, wy;
            if (fast_scale8) {
                // Exact IEEE-754 identity: rcp(8)=0.125 exact, px*0.125 exact -> floor=px>>3, frac=(px&7)*0.125!
                cx0 = static_cast<int32_t>(px >> 3);
                cy0 = static_cast<int32_t>(py >> 3);
                cx1 = cx0 + 1;
                cy1 = cy0 + 1;
                wx  = mul_ftz(static_cast<float>(px & 7u), 0.125f);
                wy  = mul_ftz(static_cast<float>(py & 7u), 0.125f);
            } else {
                const float fy = fmin_ftz(mul_ftz(inv_scale, fpy), ch_m1_f);
                const float fx = fmin_ftz(mul_ftz(inv_scale, fpx), cw_m1_f);
                cy0 = cvt_rzi_s32_ftz(floor_ftz(fy));
                cx0 = cvt_rzi_s32_ftz(floor_ftz(fx));
                cy1 = min(cy0 + 1, p.coarse_h - 1);
                cx1 = min(cx0 + 1, p.coarse_w - 1);
                wy  = sub_ftz(fy, static_cast<float>(cy0));
                wx  = sub_ftz(fx, static_cast<float>(cx0));
            }

            float4 f00, f10, f01, f11;
            float  s00, s10, s01, s11;
            if (use_snet) {
                const int32_t rx0 = cx0 - cx_base;
                const int32_t rx1 = cx1 - cx_base;
                const int32_t ry0 = (cy0 - cy_base) * net_w;
                const int32_t ry1 = (cy1 - cy_base) * net_w;
                const int32_t i00 = ry0 + rx0;
                const int32_t i10 = ry0 + rx1;
                const int32_t i01 = ry1 + rx0;
                const int32_t i11 = ry1 + rx1;
                f00 = s_net_flow[i00]; f10 = s_net_flow[i10];
                f01 = s_net_flow[i01]; f11 = s_net_flow[i11];
                s00 = s_net_sig[i00];  s10 = s_net_sig[i10];
                s01 = s_net_sig[i01];  s11 = s_net_sig[i11];
            } else {
                const CoarseCell c00 = load_coarse_cell(p.net_out, cy0 * p.coarse_w + cx0);
                const CoarseCell c10 = load_coarse_cell(p.net_out, cy0 * p.coarse_w + cx1);
                const CoarseCell c01 = load_coarse_cell(p.net_out, cy1 * p.coarse_w + cx0);
                const CoarseCell c11 = load_coarse_cell(p.net_out, cy1 * p.coarse_w + cx1);
                f00 = make_float4(c00.dxA, c00.dyA, c00.dxB, c00.dyB);
                f10 = make_float4(c10.dxA, c10.dyA, c10.dxB, c10.dyB);
                f01 = make_float4(c01.dxA, c01.dyA, c01.dxB, c01.dyB);
                f11 = make_float4(c11.dxA, c11.dyA, c11.dxB, c11.dyB);
                s00 = c00.sig; s10 = c10.sig; s01 = c01.sig; s11 = c11.sig;
            }

            const float omwx = sub_ftz(1.0f, wx);
            const float omwy = sub_ftz(1.0f, wy);

            const float t0_dxA = fma_rn_ftz(omwx, f00.x, mul_ftz(wx, f10.x));
            const float t0_dyA = fma_rn_ftz(omwx, f00.y, mul_ftz(wx, f10.y));
            const float t0_dxB = fma_rn_ftz(omwx, f00.z, mul_ftz(wx, f10.z));
            const float t0_dyB = fma_rn_ftz(omwx, f00.w, mul_ftz(wx, f10.w));

            const float t1_dxA = fma_rn_ftz(omwx, f01.x, mul_ftz(wx, f11.x));
            const float t1_dyA = fma_rn_ftz(omwx, f01.y, mul_ftz(wx, f11.y));
            const float t1_dxB = fma_rn_ftz(omwx, f01.z, mul_ftz(wx, f11.z));
            const float t1_dyB = fma_rn_ftz(omwx, f01.w, mul_ftz(wx, f11.w));

            const float sxA = add_ftz(mul_ftz(fma_rn_ftz(omwy, t0_dxA, mul_ftz(wy, t1_dxA)), f_scale), fpx);
            const float syA = add_ftz(mul_ftz(fma_rn_ftz(omwy, t0_dyA, mul_ftz(wy, t1_dyA)), f_scale), fpy);
            const float sxB = add_ftz(mul_ftz(fma_rn_ftz(omwy, t0_dxB, mul_ftz(wy, t1_dxB)), f_scale), fpx);
            const float syB = add_ftz(mul_ftz(fma_rn_ftz(omwy, t0_dyB, mul_ftz(wy, t1_dyB)), f_scale), fpy);

            const float t0_sig = fma_rn_ftz(omwx, s00, mul_ftz(wx, s10));
            const float t1_sig = fma_rn_ftz(omwx, s01, mul_ftz(wx, s11));
            const float alpha  = fma_rn_ftz(omwy, t0_sig, mul_ftz(wy, t1_sig));

            // Compute ALL A and B texel coordinates FIRST and issue all 8 TLD.LZ in an overlapped burst!
            const int32_t max_x = out_wi - 1;
            const int32_t max_y = out_hi - 1;
            const int32_t ixA = cvt_rmi_s32_ftz(sxA);
            const int32_t iyA = cvt_rmi_s32_ftz(syA);
            const float   fxA = sub_ftz(sxA, static_cast<float>(ixA));
            const float   fyA = sub_ftz(syA, static_cast<float>(iyA));
            const int32_t ax0 = max(min(ixA,     max_x), 0);
            const int32_t ax1 = max(min(ixA + 1, max_x), 0);
            const int32_t ay0 = max(min(iyA,     max_y), 0);
            const int32_t ay1 = max(min(iyA + 1, max_y), 0);

            const int32_t ixB = cvt_rmi_s32_ftz(sxB);
            const int32_t iyB = cvt_rmi_s32_ftz(syB);
            const float   fxB = sub_ftz(sxB, static_cast<float>(ixB));
            const float   fyB = sub_ftz(syB, static_cast<float>(iyB));
            const int32_t bx0 = max(min(ixB,     max_x), 0);
            const int32_t bx1 = max(min(ixB + 1, max_x), 0);
            const int32_t by0 = max(min(iyB,     max_y), 0);
            const int32_t by1 = max(min(iyB + 1, max_y), 0);

            // Issue all 4 A taps + first 2 B taps before waiting on A, keeping L2 texture pipelines saturated
            // while staying within 40 registers (100% SM 12.0 occupancy)!
            const float4 a00 = tex2d_base_f32(p.tex_cand_a, ax0, ay0);
            const float4 a10 = tex2d_base_f32(p.tex_cand_a, ax1, ay0);
            const float4 a01 = tex2d_base_f32(p.tex_cand_a, ax0, ay1);
            const float4 a11 = tex2d_base_f32(p.tex_cand_a, ax1, ay1);

            const float4 b00 = tex2d_base_f32(p.tex_cand_b, bx0, by0);
            const float4 b10 = tex2d_base_f32(p.tex_cand_b, bx1, by0);

            const float3 colA = blend4(fxA, fyA, a00, a10, a01, a11);

            const float4 b01 = tex2d_base_f32(p.tex_cand_b, bx0, by1);
            const float4 b11 = tex2d_base_f32(p.tex_cand_b, bx1, by1);
            const float3 colB = blend4(fxB, fyB, b00, b10, b01, b11);

            const float oma = sub_ftz(1.0f, alpha);
            out_r = sat_ftz(fma_rn_ftz(alpha, colA.x, mul_ftz(oma, colB.x)));
            out_g = sat_ftz(fma_rn_ftz(alpha, colA.y, mul_ftz(oma, colB.y)));
            out_b = sat_ftz(fma_rn_ftz(alpha, colA.z, mul_ftz(oma, colB.z)));
            out_w_valid = 1.0f;
            out_mask_f  = 0.0f;
        }

        sust2d_p_f32(p.surf_out_mask, static_cast<int32_t>(px), static_cast<int32_t>(py), out_mask_f);
        sust2d_p_v4_f32(p.surf_out_rgb, p.off_x + static_cast<int32_t>(px), p.off_y + static_cast<int32_t>(py),
                        out_r, out_g, out_b, 1.0f);
    }

    const bool full_clear = (!tile_has_mask) && (static_cast<uint32_t>(tile_x + 15) < p.out_w) && (static_cast<uint32_t>(tile_y + 15) < p.out_h);

    float sr = add_ftz(out_r, shfl_down_f32(out_r, 1));
    float sg = add_ftz(out_g, shfl_down_f32(out_g, 1));
    float sb = add_ftz(out_b, shfl_down_f32(out_b, 1));
    float sw = full_clear ? 2.0f : add_ftz(out_w_valid, shfl_down_f32(out_w_valid, 1));

    sr = add_ftz(sr, shfl_down_f32(sr, 8));
    sg = add_ftz(sg, shfl_down_f32(sg, 8));
    sb = add_ftz(sb, shfl_down_f32(sb, 8));
    sw = full_clear ? 4.0f : add_ftz(sw, shfl_down_f32(sw, 8));

    if ((tid & 9u) == 0u) {
        const uint32_t m1_x = px >> 1;
        const uint32_t m1_y = py >> 1;
        const uint32_t m1_w = (p.out_w + 1u) >> 1;
        const uint32_t m1_h = (p.out_h + 1u) >> 1;
        if (full_clear) {
            store_mip_f16x4_clear(p.mip1, m1_y * m1_w + m1_x, sr, sg, sb, 0.25f);
        } else if (m1_x < m1_w && m1_y < m1_h) {
            store_mip_f16x4(p.mip1, m1_y * m1_w + m1_x, sr, sg, sb, sw, 4.0f);
        }
    }

    sr = add_ftz(sr, shfl_down_f32(sr, 2));
    sg = add_ftz(sg, shfl_down_f32(sg, 2));
    sb = add_ftz(sb, shfl_down_f32(sb, 2));
    sw = full_clear ? 8.0f : add_ftz(sw, shfl_down_f32(sw, 2));

    sr = add_ftz(sr, shfl_down_f32(sr, 16));
    sg = add_ftz(sg, shfl_down_f32(sg, 16));
    sb = add_ftz(sb, shfl_down_f32(sb, 16));
    sw = full_clear ? 16.0f : add_ftz(sw, shfl_down_f32(sw, 16));

    if ((tid & 27u) == 0u) {
        const uint32_t m2_x = px >> 2;
        const uint32_t m2_y = py >> 2;
        const uint32_t m2_w = (p.out_w + 3u) >> 2;
        const uint32_t m2_h = (p.out_h + 3u) >> 2;
        if (full_clear) {
            store_mip_f16x4_clear(p.mip2, m2_y * m2_w + m2_x, sr, sg, sb, 0.0625f);
        } else if (m2_x < m2_w && m2_y < m2_h) {
            store_mip_f16x4(p.mip2, m2_y * m2_w + m2_x, sr, sg, sb, sw, 16.0f);
        }
        const uint32_t slot = (((tid >> 3) & 12u) | ((((tid >> 4) & 8u) | (tid & 4u)) >> 2));
        s_partial[slot] = make_float4(sr, sg, sb, sw);
    }

    __syncthreads();

    if (tid < 16u) {
        const float4 v = s_partial[tid];
        const uint32_t x4 = (tid & 3u);
        const uint32_t y4 = (tid >> 2);
        const uint32_t base_px = static_cast<uint32_t>(tile_x) + (x4 << 2);
        const uint32_t base_py = static_cast<uint32_t>(tile_y) + (y4 << 2);

        float r3 = add_ftz(v.x, shfl_down_f32(v.x, 1, 0xffffu));
        float g3 = add_ftz(v.y, shfl_down_f32(v.y, 1, 0xffffu));
        float b3 = add_ftz(v.z, shfl_down_f32(v.z, 1, 0xffffu));
        float w3 = full_clear ? 32.0f : add_ftz(v.w, shfl_down_f32(v.w, 1, 0xffffu));

        r3 = add_ftz(r3, shfl_down_f32(r3, 4, 0xffffu));
        g3 = add_ftz(g3, shfl_down_f32(g3, 4, 0xffffu));
        b3 = add_ftz(b3, shfl_down_f32(b3, 4, 0xffffu));
        w3 = full_clear ? 64.0f : add_ftz(w3, shfl_down_f32(w3, 4, 0xffffu));

        if (((base_px | base_py) & 7u) == 0u) {
            const uint32_t m3_x = base_px >> 3;
            const uint32_t m3_y = base_py >> 3;
            const uint32_t m3_w = (p.out_w + 7u) >> 3;
            const uint32_t m3_h = (p.out_h + 7u) >> 3;
            if (full_clear) {
                store_mip_f16x4_clear(p.mip3, m3_y * m3_w + m3_x, r3, g3, b3, 0.015625f);
            } else if (m3_x < m3_w && m3_y < m3_h) {
                store_mip_f16x4(p.mip3, m3_y * m3_w + m3_x, r3, g3, b3, w3, 64.0f);
            }
        }

        float r4 = add_ftz(r3, shfl_down_f32(r3, 2, 0xffffu));
        float g4 = add_ftz(g3, shfl_down_f32(g3, 2, 0xffffu));
        float b4 = add_ftz(b3, shfl_down_f32(b3, 2, 0xffffu));
        float w4 = full_clear ? 128.0f : add_ftz(w3, shfl_down_f32(w3, 2, 0xffffu));

        r4 = add_ftz(r4, shfl_down_f32(r4, 8, 0xffffu));
        g4 = add_ftz(g4, shfl_down_f32(g4, 8, 0xffffu));
        b4 = add_ftz(b4, shfl_down_f32(b4, 8, 0xffffu));
        w4 = full_clear ? 256.0f : add_ftz(w4, shfl_down_f32(w4, 8, 0xffffu));

        if (((base_px | base_py) & 15u) == 0u) {
            const uint32_t m4_x = base_px >> 4;
            const uint32_t m4_y = base_py >> 4;
            const uint32_t m4_w = (p.out_w + 15u) >> 4;
            const uint32_t m4_h = (p.out_h + 15u) >> 4;
            if (full_clear) {
                store_mip_f16x4_clear(p.mip4, m4_y * m4_w + m4_x, r4, g4, b4, 0.00390625f);
            } else if (m4_x < m4_w && m4_y < m4_h) {
                store_mip_f16x4(p.mip4, m4_y * m4_w + m4_x, r4, g4, b4, w4, 256.0f);
            }
        }
    }
}
