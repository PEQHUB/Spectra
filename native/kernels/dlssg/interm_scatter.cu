#include "ptx_ops.cuh"

struct alignas(8) IntermScatterParams {
    uint64_t tex_mv_c2p;     // +0
    uint64_t tex_mv_p2c;     // +8
    uint64_t tex_depth_c;    // +16
    uint64_t tex_depth_p;    // +24
    float    t;              // +32
    uint32_t _pad_t;         // +36
    uint64_t out_c2p;        // +40 (int64_t*)
    uint64_t out_p2c;        // +48 (int64_t*)
    uint8_t  _pad0[56];      // +56..+111
    uint32_t w;              // +112
    uint32_t h;              // +116
    float    mv_thresh_div;  // +120
    float    depth_thresh;   // +124
    float    depth_scale;    // +128
    uint32_t _pad1;          // +132
    uint8_t  depth_inverted; // +136
    uint8_t  _pad2[7];       // +137..+143
};
static_assert(sizeof(IntermScatterParams) == 144, "IntermScatterParams size mismatch");

static constexpr int64_t TILE_EMPTY = 0x7FFFFFFFFFFFFFFFLL;

__device__ __forceinline__ float unpack_linear_depth(
    uint64_t tex_depth, int32_t x, int32_t y, float depth_scale, uint8_t depth_inverted)
{
    const uint4 raw4 = tex2d_base_u32(tex_depth, x, y);
    const uint32_t raw = raw4.x;
    const uint32_t mask = ((raw & 0x60000000u) == 0u) ? 0x80000000u : 0x20000000u;
    const uint32_t bit29 = ((raw & mask) == 0u) ? 0u : 0x20000000u;
    const float d = __uint_as_float(bit29 | (raw & 0x1FFFFFFFu));
    const float d_lin = (depth_inverted == 0u) ? sub_ftz(1.0f, d) : d;
    const float d_clamped = fmax_ftz(d_lin, __uint_as_float(0x33D6BF95u)); // 1e-7f
    return mul_ftz(depth_scale, rcp_approx_ftz(d_clamped));
}

// s_halo stores float4(mvx, mvy, z, z_u) -> 16B aligned STS.128 / LDS.128!
__device__ __forceinline__ void compute_splat_size(
    const float4* s_halo, uint32_t lx, uint32_t ly,
    uint32_t x, uint32_t y, float depth_thresh,
    float& out_mvx, float& out_mvy, float& out_z,
    int32_t& out_sx, int32_t& out_sy)
{
    const float fx0  = add_ftz(static_cast<float>(x), 0.5f);
    const float fxm1 = add_ftz(fx0, -1.0f);
    const float fxp1 = add_ftz(fx0,  1.0f);
    const float fy0  = add_ftz(static_cast<float>(y), 0.5f);
    const float fym1 = add_ftz(fy0, -1.0f);
    const float fyp1 = add_ftz(fy0,  1.0f);

    const uint32_t base = ly * 18u + lx;
    const float4 v00 = s_halo[base + 0u];
    float px = add_ftz(fxm1, v00.x);
    float py = add_ftz(fym1, v00.y);
    float max_x = fmax_ftz(px, -10000.0f), min_x = fmin_ftz(px, 10000.0f);
    float max_y = fmax_ftz(py, -10000.0f), min_y = fmin_ftz(py, 10000.0f);
    float max_z = fmax_ftz(v00.z, -10000.0f), min_z = fmin_ftz(v00.z, 10000.0f);

    auto accum = [&](float4 v, float fx, float fy) {
        float qx = add_ftz(fx, v.x);
        float qy = add_ftz(fy, v.y);
        max_x = fmax_ftz(max_x, qx); min_x = fmin_ftz(min_x, qx);
        max_y = fmax_ftz(max_y, qy); min_y = fmin_ftz(min_y, qy);
        max_z = fmax_ftz(max_z, v.z); min_z = fmin_ftz(min_z, v.z);
    };

    accum(s_halo[base + 18u], fxm1, fy0);
    accum(s_halo[base + 36u], fxm1, fyp1);
    accum(s_halo[base + 1u],  fx0,  fym1);

    const float4 vc = s_halo[base + 19u];
    const float cx = add_ftz(fx0, vc.x);
    const float cy = add_ftz(fy0, vc.y);
    max_x = fmax_ftz(max_x, cx); min_x = fmin_ftz(min_x, cx);
    max_y = fmax_ftz(max_y, cy); min_y = fmin_ftz(min_y, cy);
    max_z = fmax_ftz(max_z, vc.z); min_z = fmin_ftz(min_z, vc.z);

    accum(s_halo[base + 37u], fx0,  fyp1);
    accum(s_halo[base + 2u],  fxp1, fym1);
    accum(s_halo[base + 20u], fxp1, fy0);
    accum(s_halo[base + 38u], fxp1, fyp1);

    out_mvx = vc.x;
    out_mvy = vc.y;
    out_z   = vc.z;

    const float dx_span = fmax_ftz(fabs_ftz(sub_ftz(max_x, cx)), fabs_ftz(sub_ftz(min_x, cx)));
    const float dy_span = fmax_ftz(fabs_ftz(sub_ftz(max_y, cy)), fabs_ftz(sub_ftz(min_y, cy)));

    int32_t sx = 2;
    int32_t sy = 2;
    if (!(fabs_ftz(sub_ftz(max_z, vc.z)) > depth_thresh) &&
        !(fabs_ftz(sub_ftz(min_z, vc.z)) > depth_thresh)) {
        sx = max(min(cvt_rpi_s32_ftz(add_ftz(dx_span, 0.5f)), 5), 2);
        sy = max(min(cvt_rpi_s32_ftz(add_ftz(dy_span, 0.5f)), 5), 2);
    }
    out_sx = sx;
    out_sy = sy;
}

__device__ __forceinline__ int64_t pack_mvec_entry(float mvx, float mvy, float z, float fw, float fh) {
    const float nx = div_approx_ftz(neg_ftz(mvx), fw);
    const float ny = div_approx_ftz(neg_ftz(mvy), fh);
    const uint64_t z_hi = static_cast<uint64_t>(__float_as_uint(z)) << 32;
    const uint64_t hx   = static_cast<uint64_t>(f32_to_f16(nx)) << 16;
    const uint64_t hy   = static_cast<uint64_t>(f32_to_f16(ny));
    return static_cast<int64_t>(z_hi | hx | hy);
}

// Monotonic pre-check skips ~60-75% of software ATOMS.CAST.SPIN.64 spin-loops in shared memory!
// Soundness proof: s_tile[slot] only decreases monotonically; if cur <= packed then true_val <= cur <= packed.
__device__ __forceinline__ void emit_scatter(
    int64_t* s_tile, int32_t tile_ox, int32_t tile_oy,
    int64_t* g_out, uint32_t w,
    int32_t tx, int32_t ty, int64_t packed)
{
    const uint32_t rx = static_cast<uint32_t>(tx - tile_ox);
    const uint32_t ry = static_cast<uint32_t>(ty - tile_oy);
    if (rx < 24u && ry < 24u) {
        const uint32_t slot = ry * 24u + rx;
        if (packed < *reinterpret_cast<const volatile int64_t*>(&s_tile[slot])) {
            atomic_min_s64_shared(&s_tile[slot], packed);
        }
    } else {
        atomic_min_s64_global(&g_out[static_cast<uint32_t>(ty) * w + static_cast<uint32_t>(tx)], packed);
    }
}

__device__ __forceinline__ void flush_tile(
    int64_t* s_tile, int32_t tile_ox, int32_t tile_oy,
    int64_t* g_out, uint32_t w, uint32_t tid, bool reset_after)
{
    #pragma unroll
    for (uint32_t base = 0u; base < 576u; base += 256u) {
        const uint32_t idx = base + tid;
        if (idx < 576u) {
            const int64_t v = s_tile[idx];
            if (reset_after) {
                s_tile[idx] = TILE_EMPTY;
            }
            if (v != TILE_EMPTY) {
                const uint32_t ry = idx / 24u;
                const uint32_t rx = idx - ry * 24u;
                const uint32_t gx = static_cast<uint32_t>(tile_ox + static_cast<int32_t>(rx));
                const uint32_t gy = static_cast<uint32_t>(tile_oy + static_cast<int32_t>(ry));
                atomic_min_s64_global(&g_out[gy * w + gx], v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 6)
void Kernel_EstimateIntermMvecsScatter(IntermScatterParams p) {
    // 18x18 float4 halo (5184 B, 16B aligned STS.128/LDS.128) + 24x24 int64 coalescing tile (4608 B)
    // Total = 9792 B (+1024 B = 10816 B -> 6 blocks/SM = 64.9 KB <= 100 KB -> 100% occupancy on SM 12.0!)
    __shared__ float4  s_halo[324];
    __shared__ int64_t s_tile[576];

    const uint32_t tid  = threadIdx.x;
    const uint32_t bx16 = blockIdx.x << 4;
    const uint32_t by16 = blockIdx.y << 4;
    const float fw  = static_cast<float>(p.w);
    const float fh  = static_cast<float>(p.h);
    const float omt = sub_ftz(1.0f, p.t);

    const uint32_t lx = tid & 15u;
    const uint32_t ly = tid >> 4;
    const uint32_t x  = bx16 | lx;
    const uint32_t y  = by16 + ly;
    const bool in_bounds = (x < p.w) && (y < p.h);

    const uint32_t hy0 = tid / 18u;
    const uint32_t hx0 = tid - hy0 * 18u;
    const int32_t  gx0 = static_cast<int32_t>(bx16 + hx0) - 1;
    const int32_t  gy0 = static_cast<int32_t>(by16 + hy0) - 1;

    uint32_t idx2 = tid + 256u;
    int32_t gx1 = 0, gy1 = 0;
    if (tid < 68u) {
        const uint32_t hy1 = idx2 / 18u;
        const uint32_t hx1 = idx2 - hy1 * 18u;
        gx1 = static_cast<int32_t>(bx16 + hx1) - 1;
        gy1 = static_cast<int32_t>(by16 + hy1) - 1;
    }

    // =========================================================================
    // PASS 1: Curr2Prev -> p.out_c2p
    // =========================================================================
    {
        // Load Pass 1 halo + vectorized STS.128 init of s_tile[576] (144 uint4s!)
        {
            const float z = unpack_linear_depth(p.tex_depth_c, gx0, gy0, p.depth_scale, p.depth_inverted);
            const float4 mv = tex2d_base_f32(p.tex_mv_c2p, gx0, gy0);
            const float z_u = static_cast<float>(cvt_rzi_u32_ftz(z));
            s_halo[tid] = make_float4(mul_ftz(omt, mul_ftz(mv.x, fw)),
                                      mul_ftz(omt, mul_ftz(mv.y, fh)), z, z_u);
        }
        if (tid < 68u) {
            const float z = unpack_linear_depth(p.tex_depth_c, gx1, gy1, p.depth_scale, p.depth_inverted);
            const float4 mv = tex2d_base_f32(p.tex_mv_c2p, gx1, gy1);
            const float z_u = static_cast<float>(cvt_rzi_u32_ftz(z));
            s_halo[idx2] = make_float4(mul_ftz(omt, mul_ftz(mv.x, fw)),
                                       mul_ftz(omt, mul_ftz(mv.y, fh)), z, z_u);
        }
        if (tid < 288u) {
            reinterpret_cast<uint4*>(s_tile)[tid] = make_uint4(0xFFFFFFFFu, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu);
        }
        if (tid < 32u) {
            reinterpret_cast<uint4*>(s_tile)[tid + 256u] = make_uint4(0xFFFFFFFFu, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu);
        }

        __syncthreads();

        const float4 center_ref = s_halo[9u * 18u + 9u];
        const int32_t tile_ox = static_cast<int32_t>(bx16) + cvt_rzi_s32_ftz(center_ref.x) - 4;
        const int32_t tile_oy = static_cast<int32_t>(by16) + cvt_rzi_s32_ftz(center_ref.y) - 4;
        int64_t* g_out = reinterpret_cast<int64_t*>(p.out_c2p);

        if (in_bounds) {
            float mvx, mvy, z;
            int32_t sx, sy;
            compute_splat_size(s_halo, lx, ly, x, y, p.depth_thresh, mvx, mvy, z, sx, sy);

            const float mv_sq = fma_rn_ftz(mvx, mvx, mul_ftz(mvy, mvy));
            const float mv_thresh = fmax_ftz(div_approx_ftz(mv_sq, p.mv_thresh_div), 1.0f);
            const int64_t packed = pack_mvec_entry(mvx, mvy, z, fw, fh);

            const int32_t dst_x = static_cast<int32_t>(x) + cvt_rzi_s32_ftz(mvx);
            const int32_t dst_y = static_cast<int32_t>(y) + cvt_rzi_s32_ftz(mvy);
            const int32_t step_x = (mvx > 0.0f) ? 1 : -1;
            const int32_t step_y = (mvy > 0.0f) ? 1 : -1;

            if (static_cast<uint32_t>(dst_x) < p.w && static_cast<uint32_t>(dst_y) < p.h) {
                if ((mvx == mvx) && (mvy == mvy)) {
                    emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, dst_x, dst_y, packed);
                }
            }

            if (sx == 2 && sy == 2) {
                // Fast unrolled 2x2 splat (~95% of pixels): all 3 neighbors guaranteed inside 18x18 s_halo!
                const uint32_t c_idx = (ly + 1u) * 18u + (lx + 1u);
                const int32_t tx0 = dst_x;
                const int32_t tx1 = dst_x + step_x;
                const int32_t ty0 = dst_y;
                const int32_t ty1 = dst_y + step_y;
                const bool ok_x0 = static_cast<uint32_t>(tx0) < p.w;
                const bool ok_x1 = static_cast<uint32_t>(tx1) < p.w;
                const bool ok_y0 = static_cast<uint32_t>(ty0) < p.h;
                const bool ok_y1 = static_cast<uint32_t>(ty1) < p.h;

                auto check_emit = [&](int32_t tx, int32_t ty, uint32_t hidx) {
                    const float4 h = s_halo[hidx];
                    const bool z_fail = !(fabs_ftz(sub_ftz(h.w, z)) < 3.0f);
                    const float dmx = sub_ftz(h.x, mvx);
                    const float dmy = sub_ftz(h.y, mvy);
                    const float diff_sq = fma_rn_ftz(dmx, dmx, mul_ftz(dmy, dmy));
                    const bool mv_fail = !(diff_sq < mv_thresh);
                    if (!(z_fail && mv_fail)) {
                        emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, tx, ty, packed);
                    }
                };
                if (ok_x0 && ok_y1) check_emit(tx0, ty1, c_idx + step_y * 18);
                if (ok_x1 && ok_y0) check_emit(tx1, ty0, c_idx + step_x);
                if (ok_x1 && ok_y1) check_emit(tx1, ty1, c_idx + step_y * 18 + step_x);
            } else {
                for (int32_t ix = 0; ix < sx; ++ix) {
                    const int32_t ox = ix * step_x;
                    const int32_t tx = dst_x + ox;
                    if (static_cast<uint32_t>(tx) >= p.w) continue;
                    const int32_t sh_x = static_cast<int32_t>(lx + 1u) + ox;
                    const int32_t nb_gx = static_cast<int32_t>(x) + ox;

                    for (int32_t iy = (ix == 0 ? 1 : 0); iy < sy; ++iy) {
                        const int32_t oy = iy * step_y;
                        const int32_t ty = dst_y + oy;
                        if (static_cast<uint32_t>(ty) >= p.h) continue;
                        const int32_t sh_y = static_cast<int32_t>(ly + 1u) + oy;
                        float nb_mvx, nb_mvy, nb_z_u;
                        if (static_cast<uint32_t>(sh_x) < 18u && static_cast<uint32_t>(sh_y) < 18u) {
                            const float4 h = s_halo[sh_y * 18 + sh_x];
                            nb_mvx = h.x; nb_mvy = h.y; nb_z_u = h.w;
                        } else {
                            const int32_t nb_gy = static_cast<int32_t>(y) + oy;
                            const float nb_z = unpack_linear_depth(p.tex_depth_c, nb_gx, nb_gy, p.depth_scale, p.depth_inverted);
                            const float4 raw_mv = tex2d_base_f32(p.tex_mv_c2p, nb_gx, nb_gy);
                            nb_mvx = mul_ftz(omt, mul_ftz(raw_mv.x, fw));
                            nb_mvy = mul_ftz(omt, mul_ftz(raw_mv.y, fh));
                            nb_z_u = static_cast<float>(cvt_rzi_u32_ftz(nb_z));
                        }
                        const bool z_fail = !(fabs_ftz(sub_ftz(nb_z_u, z)) < 3.0f);
                        const float dmx = sub_ftz(nb_mvx, mvx);
                        const float dmy = sub_ftz(nb_mvy, mvy);
                        const float diff_sq = fma_rn_ftz(dmx, dmx, mul_ftz(dmy, dmy));
                        const bool mv_fail = !(diff_sq < mv_thresh);
                        if (!(z_fail && mv_fail)) {
                            emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, tx, ty, packed);
                        }
                    }
                }
            }
        }

        __syncthreads();

        // Fused middle phase: issue Pass 2 texture fetches FIRST to hide latency behind Pass 1's global REDG flush!
        const float z2_0 = unpack_linear_depth(p.tex_depth_p, gx0, gy0, p.depth_scale, p.depth_inverted);
        const float4 mv2_0 = tex2d_base_f32(p.tex_mv_p2c, gx0, gy0);
        float z2_1 = 0.0f;
        float4 mv2_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 68u) {
            z2_1 = unpack_linear_depth(p.tex_depth_p, gx1, gy1, p.depth_scale, p.depth_inverted);
            mv2_1 = tex2d_base_f32(p.tex_mv_p2c, gx1, gy1);
        }

        flush_tile(s_tile, tile_ox, tile_oy, g_out, p.w, tid, true);

        s_halo[tid] = make_float4(mul_ftz(p.t, mv2_0.x), mul_ftz(p.t, mv2_0.y), z2_0, 0.0f);
        if (tid < 68u) {
            s_halo[idx2] = make_float4(mul_ftz(p.t, mv2_1.x), mul_ftz(p.t, mv2_1.y), z2_1, 0.0f);
        }
    }

    // =========================================================================
    // PASS 2: Prev2Curr -> p.out_p2c
    // =========================================================================
    {
        __syncthreads();

        const float4 center_ref = s_halo[9u * 18u + 9u];
        const int32_t tile_ox = static_cast<int32_t>(bx16) + cvt_rzi_s32_ftz(center_ref.x) - 4;
        const int32_t tile_oy = static_cast<int32_t>(by16) + cvt_rzi_s32_ftz(center_ref.y) - 4;
        int64_t* g_out = reinterpret_cast<int64_t*>(p.out_p2c);

        if (in_bounds) {
            float mvx, mvy, z;
            int32_t sx, sy;
            compute_splat_size(s_halo, lx, ly, x, y, p.depth_thresh, mvx, mvy, z, sx, sy);

            const float mv_sq = fma_rn_ftz(mvx, mvx, mul_ftz(mvy, mvy));
            const float mv_thresh = fmax_ftz(div_approx_ftz(mv_sq, p.mv_thresh_div), 1.0f);
            const int64_t packed = pack_mvec_entry(mvx, mvy, z, fw, fh);

            const int32_t dst_x = static_cast<int32_t>(x) + cvt_rzi_s32_ftz(mvx);
            const int32_t dst_y = static_cast<int32_t>(y) + cvt_rzi_s32_ftz(mvy);
            const int32_t step_x = (mvx > 0.0f) ? 1 : -1;
            const int32_t step_y = (mvy > 0.0f) ? 1 : -1;

            if (static_cast<uint32_t>(dst_x) < p.w && static_cast<uint32_t>(dst_y) < p.h) {
                if ((mvx == mvx) && (mvy == mvy)) {
                    emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, dst_x, dst_y, packed);
                }
            }

            if (sx == 2 && sy == 2) {
                const uint32_t c_idx = (ly + 1u) * 18u + (lx + 1u);
                const int32_t tx0 = dst_x;
                const int32_t tx1 = dst_x + step_x;
                const int32_t ty0 = dst_y;
                const int32_t ty1 = dst_y + step_y;
                const bool ok_x0 = static_cast<uint32_t>(tx0) < p.w;
                const bool ok_x1 = static_cast<uint32_t>(tx1) < p.w;
                const bool ok_y0 = static_cast<uint32_t>(ty0) < p.h;
                const bool ok_y1 = static_cast<uint32_t>(ty1) < p.h;

                auto check_emit2 = [&](int32_t tx, int32_t ty, uint32_t hidx) {
                    const float4 h = s_halo[hidx];
                    const float dmx = sub_ftz(h.x, mvx);
                    const float dmy = sub_ftz(h.y, mvy);
                    const float diff_sq = fma_rn_ftz(dmx, dmx, mul_ftz(dmy, dmy));
                    if (diff_sq < mv_thresh) {
                        emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, tx, ty, packed);
                    }
                };
                if (ok_x0 && ok_y1) check_emit2(tx0, ty1, c_idx + step_y * 18);
                if (ok_x1 && ok_y0) check_emit2(tx1, ty0, c_idx + step_x);
                if (ok_x1 && ok_y1) check_emit2(tx1, ty1, c_idx + step_y * 18 + step_x);
            } else {
                for (int32_t ix = 0; ix < sx; ++ix) {
                    const int32_t ox = ix * step_x;
                    const int32_t tx = dst_x + ox;
                    if (static_cast<uint32_t>(tx) >= p.w) continue;
                    const int32_t sh_x = static_cast<int32_t>(lx + 1u) + ox;
                    const int32_t nb_gx = static_cast<int32_t>(x) + ox;

                    for (int32_t iy = (ix == 0 ? 1 : 0); iy < sy; ++iy) {
                        const int32_t oy = iy * step_y;
                        const int32_t ty = dst_y + oy;
                        if (static_cast<uint32_t>(ty) >= p.h) continue;
                        const int32_t sh_y = static_cast<int32_t>(ly + 1u) + oy;
                        float nb_mvx, nb_mvy;
                        if (static_cast<uint32_t>(sh_x) < 18u && static_cast<uint32_t>(sh_y) < 18u) {
                            const float4 h = s_halo[sh_y * 18 + sh_x];
                            nb_mvx = h.x; nb_mvy = h.y;
                        } else {
                            const int32_t nb_gy = static_cast<int32_t>(y) + oy;
                            const float4 raw_mv = tex2d_base_f32(p.tex_mv_p2c, nb_gx, nb_gy);
                            nb_mvx = mul_ftz(p.t, raw_mv.x);
                            nb_mvy = mul_ftz(p.t, raw_mv.y);
                        }
                        const float dmx = sub_ftz(nb_mvx, mvx);
                        const float dmy = sub_ftz(nb_mvy, mvy);
                        const float diff_sq = fma_rn_ftz(dmx, dmx, mul_ftz(dmy, dmy));
                        if (diff_sq < mv_thresh) {
                            emit_scatter(s_tile, tile_ox, tile_oy, g_out, p.w, tx, ty, packed);
                        }
                    }
                }
            }
        }

        __syncthreads();
        flush_tile(s_tile, tile_ox, tile_oy, g_out, p.w, tid, false);
    }
}
