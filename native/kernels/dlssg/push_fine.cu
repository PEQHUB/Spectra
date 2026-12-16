#include "ptx_ops.cuh"

struct alignas(8) PushFineParams {
    uint64_t tex_mask;    // +0
    uint64_t surf_out;    // +8
    int32_t  off_x;       // +16
    int32_t  off_y;       // +20
    uint64_t mip1;        // +24
    uint64_t mip2;        // +32
    uint64_t mip3;        // +40
    uint64_t mip4;        // +48
    int32_t  start_level; // +56
    uint32_t out_w;       // +60
    uint32_t out_h;       // +64
    uint32_t _pad;        // +68
};
static_assert(sizeof(PushFineParams) == 72, "PushFineParams size mismatch");

__device__ __forceinline__ float4 load_mip_f16x4(uint64_t base_ptr, uint32_t idx) {
    const uint2 raw = reinterpret_cast<const uint2*>(base_ptr)[idx];
    float4 v;
    v.x = f16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu));
    v.y = f16_to_f32(static_cast<uint16_t>(raw.x >> 16));
    v.z = f16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu));
    v.w = f16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    return v;
}

__device__ __forceinline__ float4 push_sample4(
    const float4* src_smem, int stride,
    int cx_rel, int cy_rel, int nx_rel, int ny_rel)
{
    const int base_off = stride + 1;
    const float4 c0 = src_smem[base_off + cy_rel * stride + cx_rel];
    const float4 c1 = src_smem[base_off + cy_rel * stride + nx_rel];
    const float4 c2 = src_smem[base_off + ny_rel * stride + cx_rel];
    const float4 c3 = src_smem[base_off + ny_rel * stride + nx_rel];

    float ar = fma_rn_ftz(mul_ftz(c0.x, c0.w), 0.5625f, 0.0f);
    float ag = fma_rn_ftz(mul_ftz(c0.y, c0.w), 0.5625f, 0.0f);
    float ab = fma_rn_ftz(mul_ftz(c0.z, c0.w), 0.5625f, 0.0f);
    float aw = fma_rn_ftz(c0.w,                0.5625f, 0.0f);

    ar = fma_rn_ftz(mul_ftz(c1.x, c1.w), 0.1875f, ar);
    ag = fma_rn_ftz(mul_ftz(c1.y, c1.w), 0.1875f, ag);
    ab = fma_rn_ftz(mul_ftz(c1.z, c1.w), 0.1875f, ab);
    aw = fma_rn_ftz(c1.w,                0.1875f, aw);

    ar = fma_rn_ftz(mul_ftz(c2.x, c2.w), 0.1875f, ar);
    ag = fma_rn_ftz(mul_ftz(c2.y, c2.w), 0.1875f, ag);
    ab = fma_rn_ftz(mul_ftz(c2.z, c2.w), 0.1875f, ab);
    aw = fma_rn_ftz(c2.w,                0.1875f, aw);

    ar = fma_rn_ftz(mul_ftz(c3.x, c3.w), 0.0625f, ar);
    ag = fma_rn_ftz(mul_ftz(c3.y, c3.w), 0.0625f, ag);
    ab = fma_rn_ftz(mul_ftz(c3.z, c3.w), 0.0625f, ab);
    aw = fma_rn_ftz(c3.w,                0.0625f, aw);

    return make_float4(ar, ag, ab, aw);
}

__device__ __forceinline__ float clamp_push_weight(float w) {
    const float eps = __uint_as_float(0x2B8CBCCCu); // 1e-12f
    float d = (w >= 1.0f) ? 1.0f : w;
    d = (w <= eps) ? eps : d;
    return d;
}

__device__ __forceinline__ void process_push_tile(
    const PushFineParams& p, uint32_t bx, uint32_t by, uint32_t tid,
    float4* s_push1, float4* s_push2)
{
    const uint32_t px = (bx << 4) + (tid & 15u);
    const uint32_t py = (by << 4) + (tid >> 4);
    const bool in_bounds = (px < p.out_w) && (py < p.out_h);
    bool mask_active = false;
    if (in_bounds) {
        const float4 m = tex2d_base_f32(p.tex_mask, static_cast<int32_t>(px), static_cast<int32_t>(py));
        mask_active = (m.x > 0.0f);
    }
    if (!bar_red_or(mask_active)) {
        return;
    }

    const int32_t start_level = p.start_level;
    const int32_t rel_lvl = start_level - 9;
    uint64_t start_mip = 0;
    if (start_level == 13)      start_mip = p.mip4;
    else if (start_level == 12) start_mip = p.mip3;
    else if (start_level == 11) start_mip = p.mip2;
    else if (start_level == 10) start_mip = p.mip1;
    else return;

    const uint32_t step = 1u << rel_lvl;
    const uint32_t sm_w = (p.out_w + step - 1u) >> rel_lvl;
    const uint32_t sm_h = (p.out_h + step - 1u) >> rel_lvl;
    const uint32_t tile_n = (16u >> rel_lvl) + 2u;

    if (tid < tile_n * tile_n) {
        const uint32_t ly = tid / tile_n;
        const uint32_t lx = tid - ly * tile_n;
        const int32_t gx = static_cast<int32_t>((bx << 4) >> rel_lvl) + static_cast<int32_t>(lx) - 1;
        const int32_t gy = static_cast<int32_t>((by << 4) >> rel_lvl) + static_cast<int32_t>(ly) - 1;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gx >= 0 && gy >= 0 && static_cast<uint32_t>(gx) < sm_w && static_cast<uint32_t>(gy) < sm_h) {
            val = load_mip_f16x4(start_mip, static_cast<uint32_t>(gy) * sm_w + static_cast<uint32_t>(gx));
        }
        float4* dst = ((rel_lvl & 1) == 1) ? s_push1 : s_push2;
        dst[tid] = val;
    }
    __syncthreads();

    if (rel_lvl >= 4) {
        if (tid < 16u) {
            const uint32_t l3_w = (p.out_w + 7u) >> 3;
            const uint32_t l3_h = (p.out_h + 7u) >> 3;
            const int32_t gx = static_cast<int32_t>(bx << 1) + static_cast<int32_t>(tid & 3u) - 1;
            const int32_t gy = static_cast<int32_t>(by << 1) + static_cast<int32_t>(tid >> 2) - 1;

            const int32_t cx = gx / 2;
            const int32_t cy = gy / 2;
            const int32_t max_c = (1 << (start_level - 4)) - 1;
            int32_t nx = cx + ((gx & 1) ? 1 : -1);
            nx = (nx > 0) ? min(nx, max_c) : 0;
            int32_t ny = cy + ((gy & 1) ? 1 : -1);
            ny = (ny > 0) ? min(ny, max_c) : 0;

            const float4 acc = push_sample4(
                s_push2, 3,
                cx - static_cast<int32_t>(bx), cy - static_cast<int32_t>(by),
                nx - static_cast<int32_t>(bx), ny - static_cast<int32_t>(by));

            float4 fine = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gx >= 0 && gy >= 0 && static_cast<uint32_t>(gx) < l3_w && static_cast<uint32_t>(gy) < l3_h) {
                fine = load_mip_f16x4(p.mip3, static_cast<uint32_t>(gy) * l3_w + static_cast<uint32_t>(gx));
            }
            const float denom = clamp_push_weight(acc.w);
            const bool use_fine = !(fine.w <= 0.0f);
            float4 out;
            out.x = use_fine ? fine.x : div_approx_ftz(acc.x, denom);
            out.y = use_fine ? fine.y : div_approx_ftz(acc.y, denom);
            out.z = use_fine ? fine.z : div_approx_ftz(acc.z, denom);
            out.w = use_fine ? fine.w : acc.w;
            s_push1[tid] = out;
        }
        __syncthreads();
    }

    if (rel_lvl >= 3) {
        if (tid < 36u) {
            const uint32_t l2_w = (p.out_w + 3u) >> 2;
            const uint32_t l2_h = (p.out_h + 3u) >> 2;
            const uint32_t ly = tid / 6u;
            const uint32_t lx = tid - ly * 6u;
            const int32_t gx = static_cast<int32_t>(bx << 2) + static_cast<int32_t>(lx) - 1;
            const int32_t gy = static_cast<int32_t>(by << 2) + static_cast<int32_t>(ly) - 1;

            const int32_t cx = gx / 2;
            const int32_t cy = gy / 2;
            const int32_t max_c = (1 << (start_level - 3)) - 1;
            int32_t nx = cx + ((gx & 1) ? 1 : -1);
            nx = (nx > 0) ? min(nx, max_c) : 0;
            int32_t ny = cy + ((gy & 1) ? 1 : -1);
            ny = (ny > 0) ? min(ny, max_c) : 0;

            const float4 acc = push_sample4(
                s_push1, 4,
                cx - static_cast<int32_t>(bx << 1), cy - static_cast<int32_t>(by << 1),
                nx - static_cast<int32_t>(bx << 1), ny - static_cast<int32_t>(by << 1));

            float4 fine = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gx >= 0 && gy >= 0 && static_cast<uint32_t>(gx) < l2_w && static_cast<uint32_t>(gy) < l2_h) {
                fine = load_mip_f16x4(p.mip2, static_cast<uint32_t>(gy) * l2_w + static_cast<uint32_t>(gx));
            }
            const float denom = clamp_push_weight(acc.w);
            const bool use_fine = !(fine.w <= 0.0f);
            float4 out;
            out.x = use_fine ? fine.x : div_approx_ftz(acc.x, denom);
            out.y = use_fine ? fine.y : div_approx_ftz(acc.y, denom);
            out.z = use_fine ? fine.z : div_approx_ftz(acc.z, denom);
            out.w = use_fine ? fine.w : acc.w;
            s_push2[tid] = out;
        }
        __syncthreads();
    }

    if (rel_lvl >= 2) {
        if (tid < 100u) {
            const uint32_t l1_w = (p.out_w + 1u) >> 1;
            const uint32_t l1_h = (p.out_h + 1u) >> 1;
            const uint32_t ly = tid / 10u;
            const uint32_t lx = tid - ly * 10u;
            const int32_t gx = static_cast<int32_t>(bx << 3) + static_cast<int32_t>(lx) - 1;
            const int32_t gy = static_cast<int32_t>(by << 3) + static_cast<int32_t>(ly) - 1;

            const int32_t cx = gx / 2;
            const int32_t cy = gy / 2;
            const int32_t max_c = (1 << (start_level - 2)) - 1;
            int32_t nx = cx + ((gx & 1) ? 1 : -1);
            nx = (nx > 0) ? min(nx, max_c) : 0;
            int32_t ny = cy + ((gy & 1) ? 1 : -1);
            ny = (ny > 0) ? min(ny, max_c) : 0;

            const float4 acc = push_sample4(
                s_push2, 6,
                cx - static_cast<int32_t>(bx << 2), cy - static_cast<int32_t>(by << 2),
                nx - static_cast<int32_t>(bx << 2), ny - static_cast<int32_t>(by << 2));

            float4 fine = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gx >= 0 && gy >= 0 && static_cast<uint32_t>(gx) < l1_w && static_cast<uint32_t>(gy) < l1_h) {
                fine = load_mip_f16x4(p.mip1, static_cast<uint32_t>(gy) * l1_w + static_cast<uint32_t>(gx));
            }
            const float denom = clamp_push_weight(acc.w);
            const bool use_fine = !(fine.w <= 0.0f);
            float4 out;
            out.x = use_fine ? fine.x : div_approx_ftz(acc.x, denom);
            out.y = use_fine ? fine.y : div_approx_ftz(acc.y, denom);
            out.z = use_fine ? fine.z : div_approx_ftz(acc.z, denom);
            out.w = use_fine ? fine.w : acc.w;
            s_push1[tid] = out;
        }
        __syncthreads();
    }

    if (mask_active) {
        const int32_t cx = static_cast<int32_t>(px >> 1);
        const int32_t cy = static_cast<int32_t>(py >> 1);
        const uint32_t max_c = (1u << start_level) - 1u;
        int32_t nx = cx + ((tid & 1u) ? 1 : -1);
        nx = (nx > 0) ? static_cast<int32_t>(min(static_cast<uint32_t>(nx), max_c)) : 0;
        int32_t ny = cy + ((tid & 16u) ? 1 : -1);
        ny = (ny > 0) ? static_cast<int32_t>(min(static_cast<uint32_t>(ny), max_c)) : 0;

        const float4 acc = push_sample4(
            s_push1, 10,
            cx - static_cast<int32_t>(bx << 3), cy - static_cast<int32_t>(by << 3),
            nx - static_cast<int32_t>(bx << 3), ny - static_cast<int32_t>(by << 3));

        const float denom = clamp_push_weight(acc.w);
        const float r = div_approx_ftz(acc.x, denom);
        const float g = div_approx_ftz(acc.y, denom);
        const float b = div_approx_ftz(acc.z, denom);
        sust2d_p_v4_f32(p.surf_out, p.off_x + static_cast<int32_t>(px), p.off_y + static_cast<int32_t>(py), r, g, b, 1.0f);
    }
}

// Launch with grid = ceil(stock_grid / (8, 8, 1)) = (30, 17, 1) = 510 CTAs at 4K (64x fewer CTAs!), block = 256.
// Eliminates GigaThread CTA dispatch overhead (which dominated the 18.8 us of 32,400 empty CTAs!).
extern "C" __global__ __launch_bounds__(256)
void Kernel_OutputPushFine(PushFineParams p) {
    __shared__ float4   s_push1[100]; // 1600 B
    __shared__ float4   s_push2[36];  // 576 B
    __shared__ uint32_t s_dirty[2];   // 8 B (64-bit dirty bitmask for 8x8 super-tile)

    const uint32_t tid = threadIdx.x;
    const uint32_t bx_base = blockIdx.x << 3;
    const uint32_t by_base = blockIdx.y << 3;
    const uint32_t mip4_w = (p.out_w + 15u) >> 4;
    const uint32_t mip4_h = (p.out_h + 15u) >> 4;
    const bool use_mip4 = (p.start_level == 12 || p.start_level == 13) && (p.mip4 != 0ULL);

    bool dirty = false;
    if (tid < 64u) {
        const uint32_t tx = bx_base + (tid & 7u);
        const uint32_t ty = by_base + (tid >> 3);
        if (tx < mip4_w && ty < mip4_h) {
            if (use_mip4) {
                const uint16_t w_bits = reinterpret_cast<const uint16_t*>(p.mip4)[(ty * mip4_w + tx) * 4u + 3u];
                dirty = (w_bits != 0x3C00u);
            } else {
                dirty = true;
            }
        }
        const uint32_t warp_mask = __ballot_sync(0xffffffffu, dirty);
        if ((tid & 31u) == 0u) {
            s_dirty[tid >> 5] = warp_mask;
        }
    }

    // Single CTA-wide barrier + OR reduction: on 99.997% of super-tiles, all 510 CTAs exit immediately!
    if (!bar_red_or(dirty)) {
        return;
    }

    uint64_t mask = (static_cast<uint64_t>(s_dirty[1]) << 32) | static_cast<uint64_t>(s_dirty[0]);
    while (mask != 0ULL) {
        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
        mask &= (mask - 1ULL);
        process_push_tile(p, bx_base + (bit & 7u), by_base + (bit >> 3), tid, s_push1, s_push2);
        __syncthreads();
    }
}
