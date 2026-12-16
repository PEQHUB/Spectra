#include <cuda_fp16.h>
#include <stdint.h>

// ============================================================================
// Spectra DLSS-G 310.9.16.0 Non-Cooperative SM 12.0 Kernels
//
// Strict invariants:
//   - 100% non-cooperative: zero grid barriers, zero SM-count assumptions,
//     safe under WDDM preemption and Vulkan/D3D12 time-slicing on any SM 12.0 GPU.
//   - 100% byte-identical to stock DLSS-G 310.9.16.0 across resolutions,
//     SDR/HDR, and 2x/4x MFG (exact stock FP16 MMA/epilogue/bilinear order).
//   - Resolution-general: every kernel reads runtime H/W from stock pParams
//     and bounds-checks both halo loads and output stores.
// ============================================================================

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1)
    );
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%5, %6};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1)
    );
}

// Exact custom_block0_conv2 epilogue: LeakyReLU(0.01) -> clamp[-6, +6] -> + (res or +0.0h)
__device__ __forceinline__ uint32_t act_clamp_res(uint32_t v, uint32_t res_or_zero) {
    const uint32_t k001 = 0x211F211Fu;
    const uint32_t k6   = 0x46004600u;
    const uint32_t kn6  = 0xC600C600u;
    uint32_t out;
    asm(
        "mul.f16x2 %0, %1, %2;\n\t"
        "max.f16x2 %0, %0, %1;\n\t"
        "max.f16x2 %0, %0, %3;\n\t"
        "min.f16x2 %0, %0, %4;\n\t"
        "add.f16x2 %0, %0, %5;"
        : "=&r"(out)
        : "r"(v), "r"(k001), "r"(kn6), "r"(k6), "r"(res_or_zero)
    );
    return out;
}

// Exact small-network avgpool activation: LeakyReLU(0.01) -> clamp[-6, +6]
__device__ __forceinline__ uint32_t act_clamp_only(uint32_t v) {
    const uint32_t k001 = 0x211F211Fu;
    const uint32_t k6   = 0x46004600u;
    const uint32_t kn6  = 0xC600C600u;
    uint32_t out;
    asm(
        "mul.f16x2 %0, %1, %2;\n\t"
        "max.f16x2 %0, %0, %1;\n\t"
        "max.f16x2 %0, %0, %3;\n\t"
        "min.f16x2 %0, %0, %4;"
        : "=&r"(out)
        : "r"(v), "r"(k001), "r"(kn6), "r"(k6)
    );
    return out;
}

// Exact CNN k_conv_fp16_nhwc LeakyReLU(0.01)
__device__ __forceinline__ uint32_t act_lrelu_cnn(uint32_t v) {
    const uint32_t k001 = 0x211F211Fu;
    uint32_t out;
    asm(
        "mul.f16x2 %0, %2, %1;\n\t"
        "max.f16x2 %0, %1, %0;"
        : "=&r"(out)
        : "r"(v), "r"(k001)
    );
    return out;
}

__device__ __forceinline__ uint32_t add_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t max_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return (uint32_t)__cvta_generic_to_shared(ptr);
}

// ============================================================================
// PART 1: Once-Per-Rendered-Frame CNN 3x3 Convolutions (k_conv_fp16_nhwc)
//         Exact 9-parameter (48-byte) ABI matching stock DLSS-G.
// ============================================================================

template<
    int C_IN,
    int C_OUT,
    int TILE_Y,       // output rows per CTA
    int WARPS_Y,      // warps along Y (TILE_Y must be divisible by WARPS_Y)
    int WARPS_N,      // warps along N per CTA
    int N_PER_WARP,   // N-tiles (of 8 channels) computed per warp
    bool KX_OUTER     // false: kt->kx->ky (c749, 7f9c, e925); true: kx->kt->ky (6f2f)
>
__device__ __forceinline__ void cnn_conv3x3_impl(
    uint64_t p_WB, uint64_t p_X,
    uint32_t in_W, uint32_t in_H, uint32_t pad_W, uint32_t pad_H,
    uint64_t p_Y, uint32_t out_W, uint32_t out_H
) {
    (void)pad_W;
    (void)pad_H;
    constexpr int K_TILES = C_IN / 16;
    constexpr int K8 = C_IN / 8;
    constexpr int HALO_W = 18;
    constexpr int HALO_H = TILE_Y + 2;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + ((HALO_PX % 8 == 0) ? 1 : 0);
    constexpr int ROWS_PER_WARP = TILE_Y / WARPS_Y;
    constexpr int N_PER_CTA = WARPS_N * N_PER_WARP;
    constexpr int THREADS = WARPS_Y * WARPS_N * 32;
    constexpr int W_NTILE_BYTES = 9 * K_TILES * 256;
    constexpr int W_KY_BYTES = 3 * K_TILES * 256;
    constexpr int W_KX_BYTES = K_TILES * 256;
    constexpr uint64_t BIAS_OFF = (uint64_t)2 * (uint64_t)(C_OUT / 8) * (uint64_t)W_NTILE_BYTES;

    __shared__ uint4 A_smem[K8 * SLICE_STRIDE];

    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int wy = warp_id % WARPS_Y;
    const int wn = warp_id / WARPS_Y;
    const int tid = warp_id * 32 + lane;

    const int bx = (int)blockIdx.x * 16;
    const int by = (int)blockIdx.y * TILE_Y;
    const int n_cta_base = (int)blockIdx.z * N_PER_CTA;
    const int n_warp_base = n_cta_base + wn * N_PER_WARP;

    const uint4* X_u4 = (const uint4*)p_X;
    constexpr int TOTAL_U4 = HALO_PX * K8;
    for (int idx = tid; idx < TOTAL_U4; idx += THREADS) {
        const int px = idx / K8;
        const int k8 = idx - px * K8;
        const int ry = px / HALO_W;
        const int rx = px - ry * HALO_W;
        const int xp = bx + rx;
        const int yp = by + ry;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (xp > 0 && xp <= (int)in_W && yp > 0 && yp <= (int)in_H) {
            v = X_u4[((yp - 1) * (int)in_W + (xp - 1)) * K8 + k8];
        }
        A_smem[k8 * SLICE_STRIDE + px] = v;
    }

    const uint8_t* WB = (const uint8_t*)p_WB;
    const uint32_t bias_lane_off = (uint32_t)((lane << 2) & 12);
    uint32_t d0[ROWS_PER_WARP][N_PER_WARP];
    uint32_t d1[ROWS_PER_WARP][N_PER_WARP];
    #pragma unroll
    for (int n = 0; n < N_PER_WARP; ++n) {
        uint32_t bv = *(const uint32_t*)(WB + BIAS_OFF + (uint64_t)(n_warp_base + n) * 256u + bias_lane_off);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            d0[r][n] = bv;
            d1[r][n] = bv;
        }
    }

    const int m_x = lane & 15;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_y0 = smem_base + (uint32_t)((k_half * SLICE_STRIDE + (wy * ROWS_PER_WARP) * HALO_W + m_x) * 16);
    const uint8_t* W_base = WB + (uint64_t)n_warp_base * W_NTILE_BYTES + (uint64_t)lane * 8u;

    __syncthreads();

    if constexpr (!KX_OUTER) {
        #pragma unroll 1
        for (int kt = 0; kt < K_TILES; ++kt) {
            const uint32_t k_smem = (uint32_t)(kt * 2 * SLICE_STRIDE * 16);
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t x_smem = (uint32_t)(kx * 16);
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const uint32_t y_smem = (uint32_t)(ky * HALO_W * 16);
                    uint32_t a0[ROWS_PER_WARP], a1[ROWS_PER_WARP], a2[ROWS_PER_WARP], a3[ROWS_PER_WARP];
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        ldmatrix_x4(a0[r], a1[r], a2[r], a3[r], ldm_y0 + (uint32_t)(r * HALO_W * 16) + y_smem + x_smem + k_smem);
                    }
                    const uint32_t w_off = (uint32_t)(ky * W_KY_BYTES + kx * W_KX_BYTES + kt * 256);
                    #pragma unroll
                    for (int n = 0; n < N_PER_WARP; ++n) {
                        uint2 bv = *(const uint2*)(W_base + (uint64_t)n * W_NTILE_BYTES + w_off);
                        #pragma unroll
                        for (int r = 0; r < ROWS_PER_WARP; ++r) {
                            mma_m16n8k16_f16(d0[r][n], d1[r][n], a0[r], a1[r], a2[r], a3[r], bv.x, bv.y, d0[r][n], d1[r][n]);
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t x_smem = (uint32_t)(kx * 16);
            #pragma unroll 2
            for (int kt = 0; kt < K_TILES; ++kt) {
                const uint32_t k_smem = (uint32_t)(kt * 2 * SLICE_STRIDE * 16);
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const uint32_t y_smem = (uint32_t)(ky * HALO_W * 16);
                    uint32_t a0[ROWS_PER_WARP], a1[ROWS_PER_WARP], a2[ROWS_PER_WARP], a3[ROWS_PER_WARP];
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        ldmatrix_x4(a0[r], a1[r], a2[r], a3[r], ldm_y0 + (uint32_t)(r * HALO_W * 16) + y_smem + x_smem + k_smem);
                    }
                    const uint32_t w_off = (uint32_t)(ky * W_KY_BYTES + kx * W_KX_BYTES + kt * 256);
                    #pragma unroll
                    for (int n = 0; n < N_PER_WARP; ++n) {
                        uint2 bv = *(const uint2*)(W_base + (uint64_t)n * W_NTILE_BYTES + w_off);
                        #pragma unroll
                        for (int r = 0; r < ROWS_PER_WARP; ++r) {
                            mma_m16n8k16_f16(d0[r][n], d1[r][n], a0[r], a1[r], a2[r], a3[r], bv.x, bv.y, d0[r][n], d1[r][n]);
                        }
                    }
                }
            }
        }
    }

    uint32_t* Y_u32 = (uint32_t*)p_Y;
    const int x0 = bx + (lane >> 2);
    const int x1 = x0 + 8;
    const bool vx0 = (x0 < (int)out_W);
    const bool vx1 = (x1 < (int)out_W);
    const int c_lane = lane & 3;
    constexpr int OUT_H2 = C_OUT / 2;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int oy = by + wy * ROWS_PER_WARP + r;
        if (oy < (int)out_H) {
            const int row_base = oy * (int)out_W;
            if (vx0) {
                const int px_base = (row_base + x0) * OUT_H2 + c_lane;
                #pragma unroll
                for (int n = 0; n < N_PER_WARP; ++n) {
                    Y_u32[px_base + (n_warp_base + n) * 4] = act_lrelu_cnn(d0[r][n]);
                }
            }
            if (vx1) {
                const int px_base = (row_base + x1) * OUT_H2 + c_lane;
                #pragma unroll
                for (int n = 0; n < N_PER_WARP; ++n) {
                    Y_u32[px_base + (n_warp_base + n) * 4] = act_lrelu_cnn(d1[r][n]);
                }
            }
        }
    }
}

// c74961f6f71f: C_in=128, C_out=128, TILE_Y=2, N_PER_CTA=2 -> grid=(ceil(W/16), ceil(H/2), 8), blk=(32,2,1)
extern "C" __global__ __launch_bounds__(64, 5)
void cnn_3x3_c74961f6f71f_v3(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5, uint64_t p6, uint32_t p7, uint32_t p8
) {
    cnn_conv3x3_impl<128, 128, 2, 1, 2, 1, false>(p0, p1, p2, p3, p4, p5, p6, p7, p8);
}

// 7f9c1f110e8e: C_in=48, C_out=32, TILE_Y=8, N_PER_CTA=4 -> grid=(ceil(W/16), ceil(H/8), 1), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 4)
void cnn_3x3_7f9c1f110e8e_v1(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5, uint64_t p6, uint32_t p7, uint32_t p8
) {
    cnn_conv3x3_impl<48, 32, 8, 4, 1, 4, false>(p0, p1, p2, p3, p4, p5, p6, p7, p8);
}

// 6f2ffbe7faac: C_in=128, C_out=256, TILE_Y=2, N_PER_CTA=2, KX_OUTER=true -> grid=(ceil(W/16), ceil(H/2), 16), blk=(32,2,1)
extern "C" __global__ __launch_bounds__(64, 5)
void cnn_3x3_6f2ffbe7faac_v2(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5, uint64_t p6, uint32_t p7, uint32_t p8
) {
    cnn_conv3x3_impl<128, 256, 2, 1, 2, 1, true>(p0, p1, p2, p3, p4, p5, p6, p7, p8);
}

// e925f5116540: C_in=64, C_out=128, TILE_Y=2, N_PER_CTA=4 -> grid=(ceil(W/16), ceil(H/2), 4), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 6)
void cnn_3x3_e925f5116540_v2(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5, uint64_t p6, uint32_t p7, uint32_t p8
) {
    cnn_conv3x3_impl<64, 128, 2, 1, 4, 1, false>(p0, p1, p2, p3, p4, p5, p6, p7, p8);
}

// ============================================================================
// PART 2: Once-Per-Rendered-Frame CNN 1x1 Pointwise Convolutions (12 kernels)
//         Exact 7-parameter (40-byte) ABI matching stock DLSS-G.
//         Zero __syncthreads() across all 12 kernels!
// ============================================================================

template<
    int C_IN,
    int C_OUT,
    int WARPS_Y,      // rows per CTA (16 px each)
    int WARPS_N,      // warps splitting N within CTA (always 1 here -> 0 bar.sync)
    int N_PER_WARP,   // N-tiles per warp
    bool HAS_LRELU
>
__device__ __forceinline__ void cnn_conv1x1_impl(
    uint64_t p_WB, uint64_t p_X,
    uint32_t in_W, uint32_t in_H,
    uint64_t p_Y, uint32_t out_W, uint32_t out_H
) {
    constexpr int K_TILES = C_IN / 16;
    constexpr int K8 = C_IN / 8;
    constexpr int N_PER_CTA = WARPS_N * N_PER_WARP;
    constexpr int W_NTILE_BYTES = K_TILES * 256;
    constexpr uint64_t BIAS_OFF = (uint64_t)2 * (uint64_t)(C_OUT / 8) * (uint64_t)W_NTILE_BYTES;

    constexpr int HALF_STRIDE = 17;
    __shared__ uint4 A_smem[WARPS_Y * 2 * HALF_STRIDE];

    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int wy = warp_id % WARPS_Y;
    const int wn = warp_id / WARPS_Y;

    const int bx = (int)blockIdx.x * 16;
    const int oy = (int)blockIdx.y * WARPS_Y + wy;
    const int n_warp_base = (int)blockIdx.z * N_PER_CTA + wn * N_PER_WARP;

    const uint8_t* WB = (const uint8_t*)p_WB;
    const uint32_t bias_lane_off = (uint32_t)((lane << 2) & 12);
    uint32_t d0[N_PER_WARP];
    uint32_t d1[N_PER_WARP];
    #pragma unroll
    for (int n = 0; n < N_PER_WARP; ++n) {
        uint32_t bv = *(const uint32_t*)(WB + BIAS_OFF + (uint64_t)(n_warp_base + n) * 256u + bias_lane_off);
        d0[n] = bv;
        d1[n] = bv;
    }

    const uint4* X_u4 = (const uint4*)p_X;
    const uint8_t* W_base = WB + (uint64_t)n_warp_base * W_NTILE_BYTES + (uint64_t)lane * 8u;

    const int l_px = lane >> 1;
    const int l_kh = lane & 1;
    const int lx = bx + l_px;
    const bool l_inb = (oy < (int)in_H && lx < (int)in_W);
    const int l_row_u4_base = (oy * (int)in_W + lx) * K8 + l_kh;

    const int m_x = lane & 15;
    const int m_kh = lane >> 4;
    const uint32_t smem_row_base = cvta_shared_u32(&A_smem[wy * 2 * HALF_STRIDE]);
    const uint32_t ldm_addr = smem_row_base + (uint32_t)((m_kh * HALF_STRIDE + m_x) * 16);

    #pragma unroll 2
    for (int kt = 0; kt < K_TILES; ++kt) {
        if constexpr (WARPS_N == 1) {
            uint4 v = l_inb ? X_u4[l_row_u4_base + kt * 2] : make_uint4(0, 0, 0, 0);
            A_smem[(wy * 2 + l_kh) * HALF_STRIDE + l_px] = v;
            __syncwarp();
        } else {
            if (wn == 0) {
                uint4 v = l_inb ? X_u4[l_row_u4_base + kt * 2] : make_uint4(0, 0, 0, 0);
                A_smem[(wy * 2 + l_kh) * HALF_STRIDE + l_px] = v;
            }
            __syncthreads();
        }

        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, ldm_addr);

        const uint32_t w_off = (uint32_t)(kt * 256);
        #pragma unroll
        for (int n = 0; n < N_PER_WARP; ++n) {
            uint2 bv = *(const uint2*)(W_base + (uint64_t)n * W_NTILE_BYTES + w_off);
            mma_m16n8k16_f16(d0[n], d1[n], a0, a1, a2, a3, bv.x, bv.y, d0[n], d1[n]);
        }

        if constexpr (WARPS_N > 1) {
            __syncthreads();
        }
    }

    if (oy < (int)out_H) {
        uint32_t* Y_u32 = (uint32_t*)p_Y;
        const int x0 = bx + (lane >> 2);
        const int x1 = x0 + 8;
        const int c_lane = lane & 3;
        constexpr int OUT_H2 = C_OUT / 2;
        const int row_base = oy * (int)out_W;

        if (x0 < (int)out_W) {
            const int px_base = (row_base + x0) * OUT_H2 + c_lane;
            #pragma unroll
            for (int n = 0; n < N_PER_WARP; ++n) {
                uint32_t v = HAS_LRELU ? act_lrelu_cnn(d0[n]) : d0[n];
                Y_u32[px_base + (n_warp_base + n) * 4] = v;
            }
        }
        if (x1 < (int)out_W) {
            const int px_base = (row_base + x1) * OUT_H2 + c_lane;
            #pragma unroll
            for (int n = 0; n < N_PER_WARP; ++n) {
                uint32_t v = HAS_LRELU ? act_lrelu_cnn(d1[n]) : d1[n];
                Y_u32[px_base + (n_warp_base + n) * 4] = v;
            }
        }
    }
}

// 1) 331853771cae: 512->256, WARPS_Y=1, gz=32, blk=(32,1,1)
extern "C" __global__ __launch_bounds__(32, 16)
void cnn_1x1_331853771cae(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<512, 256, 1, 1, 1, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 2) 8e7abed27b7e: 256->256, WARPS_Y=1, gz=16, blk=(32,1,1)
extern "C" __global__ __launch_bounds__(32, 16)
void cnn_1x1_8e7abed27b7e(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<256, 256, 1, 1, 2, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 3) 939d5d9cf701: 256->128, WARPS_Y=1, gz=8, blk=(32,1,1)
extern "C" __global__ __launch_bounds__(32, 16)
void cnn_1x1_939d5d9cf701(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<256, 128, 1, 1, 2, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 4) 2f490857c6f7: 256->512, WARPS_Y=1, gz=32, blk=(32,1,1)
extern "C" __global__ __launch_bounds__(32, 16)
void cnn_1x1_2f490857c6f7(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<256, 512, 1, 1, 2, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 5) 93f3bb1be638: 128->128, WARPS_Y=2, gz=8, blk=(32,2,1)
extern "C" __global__ __launch_bounds__(64, 16)
void cnn_1x1_93f3bb1be638(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<128, 128, 2, 1, 2, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 6) 53fdf8d5404c: 128->128, WARPS_Y=2, gz=4, blk=(32,2,1)
extern "C" __global__ __launch_bounds__(64, 12)
void cnn_1x1_53fdf8d5404c(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<128, 128, 2, 1, 4, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 7) 7113dfaae494: 128->64, WARPS_Y=2, gz=2, blk=(32,2,1)
extern "C" __global__ __launch_bounds__(64, 12)
void cnn_1x1_7113dfaae494(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<128, 64, 2, 1, 4, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 8) 304d0c0e5895: 32->32, WARPS_Y=4, gz=1, blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 8)
void cnn_1x1_304d0c0e5895(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<32, 32, 4, 1, 4, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 9) 8a3efc1e9166: 64->64, WARPS_Y=4, gz=2, N_PER_WARP=4 (56 regs, 0 bar.sync), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 8)
void cnn_1x1_8a3efc1e9166(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<64, 64, 4, 1, 4, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 10) 11906664ac54: 64->32, WARPS_Y=4, gz=1, blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 8)
void cnn_1x1_11906664ac54(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<64, 32, 4, 1, 4, true>(p0, p1, p2, p3, p4, p5, p6);
}
// 11) 27486bcc1db8: 32->16 (Linear), WARPS_Y=4, gz=1, blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 8)
void cnn_1x1_27486bcc1db8(uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint64_t p4, uint32_t p5, uint32_t p6) {
    cnn_conv1x1_impl<32, 16, 4, 1, 2, false>(p0, p1, p2, p3, p4, p5, p6);
}

// ============================================================================
// PART 3: CNN 2x2 FP16 MaxPool (k_pooling, a29a3d7041cb)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 8)
void k_pooling_opt(
    const uint4* __restrict__ X,
    uint4* __restrict__ Y,
    int32_t W_in, int32_t H_in,
    int32_t W_out, int32_t H_out, int32_t C
) {
    const int c_u4 = C >> 3;
    const int oy = (int)blockIdx.y;
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int row_elems = W_out * c_u4;
    if (oy >= H_out || t >= row_elems) return;

    int ox, c;
    if ((c_u4 & (c_u4 - 1)) == 0) {
        int sh = __ffs(c_u4) - 1;
        ox = t >> sh;
        c  = t & (c_u4 - 1);
    } else {
        ox = t / c_u4;
        c  = t - ox * c_u4;
    }

    const int x0 = ox * 2, y0 = oy * 2, x1 = x0 + 1, y1 = y0 + 1;
    uint4 m = X[(y0 * W_in + x0) * c_u4 + c];
    if (x1 < W_in) {
        uint4 v = X[(y0 * W_in + x1) * c_u4 + c];
        m.x = max_f16x2(m.x, v.x); m.y = max_f16x2(m.y, v.y);
        m.z = max_f16x2(m.z, v.z); m.w = max_f16x2(m.w, v.w);
    }
    if (y1 < H_in) {
        uint4 v = X[(y1 * W_in + x0) * c_u4 + c];
        m.x = max_f16x2(m.x, v.x); m.y = max_f16x2(m.y, v.y);
        m.z = max_f16x2(m.z, v.z); m.w = max_f16x2(m.w, v.w);
        if (x1 < W_in) {
            uint4 v2 = X[(y1 * W_in + x1) * c_u4 + c];
            m.x = max_f16x2(m.x, v2.x); m.y = max_f16x2(m.y, v2.y);
            m.z = max_f16x2(m.z, v2.z); m.w = max_f16x2(m.w, v2.w);
        }
    }
    Y[oy * row_elems + t] = m;
}

// ============================================================================
// PART 4: Small-Network Non-Cooperative Conv2 (custom_block0_conv2_kernel)
//         Exact 92-byte stock ABI, zero grid barriers, resolution-general.
//         Tile = 15x4, N = 16/CTA -> grid=(ceil(W/15), ceil(H/4), 4), blk=(32,8,1)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4)
void block0_conv2_single_v4(
    uint64_t p_W, uint64_t p_B, uint32_t C_out, uint32_t KH, uint32_t KW, uint32_t C_in_w,
    uint64_t p_X, uint64_t p_R, uint32_t in_N, uint32_t H_u, uint32_t W_u, uint32_t C_in,
    uint64_t p_Y, uint32_t out_N, uint32_t out_H, uint32_t out_W, uint32_t out_C, uint32_t has_res_u
) {
    (void)C_out; (void)KH; (void)KW; (void)C_in_w;
    (void)in_N; (void)C_in; (void)out_N; (void)out_H; (void)out_W; (void)out_C;
    constexpr int K8 = 8, HALO_W = 17, HALO_PX = 102, SLICE_STRIDE = 103;
    __shared__ uint4 A_smem[K8 * SLICE_STRIDE];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int lane = threadIdx.x;
    const int m_idx = threadIdx.y & 3;
    const int n_local = threadIdx.y >> 2;
    const int n_tile = blockIdx.z * 2 + n_local;
    const int bx = blockIdx.x * 15, by = blockIdx.y * 4;
    const int H = (int)H_u, W_dim = (int)W_u;

    const uint4* X_u4 = (const uint4*)p_X;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        if (it < 3 || idx < HALO_PX * K8) {
            const int px = idx >> 3, k8 = idx & 7;
            const int ry = px / HALO_W, rx = px - ry * HALO_W;
            const int iy = by - 1 + ry, ix = bx - 1 + rx;
            A_smem[k8 * SLICE_STRIDE + px] = ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W_dim)
                ? X_u4[(iy * W_dim + ix) * K8 + k8] : make_uint4(0, 0, 0, 0);
        }
    }
    const uint32_t b_off_u16 = (uint32_t)((n_tile << 3) | ((lane << 1) & 6));
    uint32_t d0 = *(const uint32_t*)((const uint16_t*)p_B + b_off_u16);
    uint32_t d1 = d0;
    const uint32_t* W_ptr = (const uint32_t*)p_W + (uint32_t)(n_tile * 8 * 9 * 32 + lane);
    const int m_px = lane & 15;
    const int rx_m = (m_px < 15) ? m_px : 0;
    const uint32_t ldm_base = cvta_shared_u32(A_smem) + (uint32_t)(((lane >> 4) * SLICE_STRIDE + m_idx * HALO_W + rx_m) * 16);
    __syncthreads();

    #pragma unroll 1
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t spatial_off = (uint32_t)((ky * HALO_W + kx) * 16);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, ldm_base + spatial_off + (uint32_t)(kt * 2 * SLICE_STRIDE * 16));
                const uint32_t w_step = (uint32_t)(((ky * 3 + kx) * 4 + kt) * 64);
                mma_m16n8k16_f16(d0, d1, a0, a1, a2, a3, __ldg(W_ptr + w_step), __ldg(W_ptr + w_step + 32), d0, d1);
            }
        }
    }

    const int x0_l = lane >> 2, x1_l = x0_l + 8;
    const int oy = by + m_idx, ox0 = bx + x0_l, ox1 = bx + x1_l;
    const int c_h2 = (n_tile << 2) | (lane & 3);
    const uint32_t* R_u32 = (const uint32_t*)p_R;
    uint32_t* Y_u32 = (uint32_t*)p_Y;
    const bool has_res = (has_res_u == 1u);
    if (oy < H && ox0 < W_dim) {
        int oi = (oy * W_dim + ox0) * 32 + c_h2;
        Y_u32[oi] = act_clamp_res(d0, has_res ? R_u32[oi] : 0u);
    }
    if (x1_l < 15 && oy < H && ox1 < W_dim) {
        int oi = (oy * W_dim + ox1) * 32 + c_h2;
        Y_u32[oi] = act_clamp_res(d1, has_res ? R_u32[oi] : 0u);
    }
}

// ============================================================================
// PART 5: Small-Network Fused Conv3x3 + Clamp[-6,6] + 2x2 AvgPool
//         Exact 80-byte stock ABI, warp-shuffle avgpool, resolution-general.
// ============================================================================

// a371abef8e41: custom_block0_convPre_kernel (C_in<=16 even -> C_out=32)
// Tile = 16x8 input -> 8x4 output -> grid=(ceil(in_W/16), ceil(in_H/8), 1), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 6)
void block0_convPre_opt(
    uint64_t p_W, uint64_t p_B,
    uint32_t C_out, uint32_t KH, uint32_t KW, uint32_t C_in_pad,
    uint64_t p_X, uint32_t in_N, uint32_t in_H, uint32_t in_W, uint32_t C_in,
    uint64_t p_Y, uint32_t out_N, uint32_t out_H, uint32_t out_W, uint32_t out_C
) {
    (void)C_in_pad; (void)in_N; (void)out_N; (void)out_C;
    constexpr int HALO_W = 18;
    constexpr int HALO_H = 10;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + 1;

    __shared__ uint4 A_smem[2 * SLICE_STRIDE];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int bx = (int)blockIdx.x * 16;
    const int by = (int)blockIdx.y * 8;
    const int H = (int)in_H;
    const int W_dim = (int)in_W;
    const int c_in_h2 = (int)(C_in >> 1);

    const uint32_t* X_u32 = (const uint32_t*)p_X;
    uint32_t* A_u32 = (uint32_t*)A_smem;
    for (int idx = tid; idx < HALO_PX * 8; idx += 128) {
        const int px = idx >> 3;
        const int h2 = idx & 7;
        const int k8 = h2 >> 2;
        const int h2_in_k8 = h2 & 3;
        const int ry = px / HALO_W;
        const int rx = px - ry * HALO_W;
        const int iy = by - 1 + ry;
        const int ix = bx - 1 + rx;
        uint32_t val = 0u;
        if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W_dim && h2 < c_in_h2) {
            val = X_u32[(iy * W_dim + ix) * c_in_h2 + h2];
        }
        A_u32[(k8 * SLICE_STRIDE + px) * 4 + h2_in_k8] = val;
    }

    const uint32_t b_off_u16 = (uint32_t)((warp << 3) | ((lane << 1) & 6));
    const uint32_t bias = *(const uint32_t*)((const uint16_t*)p_B + b_off_u16);
    const uint32_t* W_ptr = (const uint32_t*)p_W + (uint32_t)((warp * (int)KH * (int)KW) << 6) + lane;

    const int m_px = lane & 15;
    const int m_ry = m_px >> 3;
    const int m_rx = m_px & 7;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_sub = smem_base + (uint32_t)((k_half * SLICE_STRIDE + m_ry * HALO_W + m_rx) * 16);

    __syncthreads();

    uint32_t wb0[9], wb1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wb0[k] = W_ptr[k * 64];
        wb1[k] = W_ptr[k * 64 + 32];
    }

    uint32_t* Y_u32 = (uint32_t*)p_Y;
    const int out_w_half = (int)(in_W >> 1);
    const int c_out_h2 = (int)(C_out >> 1);
    const int c_h2 = (warp << 2) | (lane & 3);
    const int x_in_sub = (lane >> 2);
    const bool is_even_x = ((lane & 4) == 0);
    const uint32_t k025 = 0x34003400u;

    #pragma unroll
    for (int my = 0; my < 4; ++my) {
        #pragma unroll
        for (int mx = 0; mx < 2; ++mx) {
            uint32_t d0 = bias, d1 = bias;
            const uint32_t tile_base = ldm_sub + (uint32_t)((my * 2 * HALO_W + mx * 8) * 16);
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, tile_base + (uint32_t)((ky * HALO_W + kx) * 16));
                    const int k = ky * 3 + kx;
                    mma_m16n8k16_f16(d0, d1, a0, a1, a2, a3, wb0[k], wb1[k], d0, d1);
                }
            }
            uint32_t p00 = act_clamp_only(d0);
            uint32_t p10 = act_clamp_only(d1);
            uint32_t p01 = __shfl_xor_sync(0xffffffffu, p00, 4);
            uint32_t p11 = __shfl_xor_sync(0xffffffffu, p10, 4);
            if (is_even_x) {
                const int py = (by >> 1) + my;
                const int px = (bx >> 1) + mx * 4 + (x_in_sub >> 1);
                if (py < (int)out_H && px < (int)out_W) {
                    uint32_t s = add_f16x2(p00, p01);
                    s = add_f16x2(s, p10);
                    s = add_f16x2(s, p11);
                    s = mul_f16x2(s, k025);
                    Y_u32[(py * out_w_half + px) * c_out_h2 + c_h2] = s;
                }
            }
        }
    }
}

// 5a33f08403b4: custom_block1_conv0_kernel (C_in=18 -> C_out=16)
// Tile = 16x8 input -> 8x4 output -> grid=(ceil(in_W/16), ceil(in_H/8), 1), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 6)
void block1_conv0_opt(
    uint64_t p_W, uint64_t p_B,
    uint32_t C_out, uint32_t KH, uint32_t KW, uint32_t C_in_w,
    uint64_t p_X, uint32_t in_N, uint32_t in_H, uint32_t in_W, uint32_t C_in,
    uint64_t p_Y, uint32_t out_N, uint32_t out_H, uint32_t out_W, uint32_t out_C
) {
    (void)in_N; (void)out_N; (void)out_C;
    constexpr int HALO_W = 18;
    constexpr int HALO_H = 10;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + 1;

    __shared__ uint4 A_smem[2 * SLICE_STRIDE];
    __shared__ uint32_t A_tail[HALO_PX];

    const int lane = threadIdx.x;
    const int wy = threadIdx.y & 1;
    const int n_tile = threadIdx.y >> 1;
    const int tid = threadIdx.y * 32 + lane;
    const int bx = (int)blockIdx.x * 16;
    const int by = (int)blockIdx.y * 8;
    const int H = (int)in_H;
    const int W_dim = (int)in_W;
    const int c_in_h2 = (int)(C_in >> 1);

    const uint32_t* X_u32 = (const uint32_t*)p_X;
    uint32_t* A_u32 = (uint32_t*)A_smem;

    for (int idx = tid; idx < HALO_PX * 9; idx += 128) {
        const int px = idx / 9;
        const int h2 = idx - px * 9;
        const int ry = px / HALO_W;
        const int rx = px - ry * HALO_W;
        const int iy = by - 1 + ry;
        const int ix = bx - 1 + rx;
        uint32_t val = 0u;
        if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W_dim) {
            val = X_u32[(iy * W_dim + ix) * c_in_h2 + h2];
        }
        if (h2 < 8) {
            const int k8 = h2 >> 2;
            const int sub = h2 & 3;
            A_u32[(k8 * SLICE_STRIDE + px) * 4 + sub] = val;
        } else {
            A_tail[px] = val;
        }
    }

    const uint32_t b_off_u16 = (uint32_t)((n_tile << 3) | ((lane << 1) & 6));
    const uint32_t bias = *(const uint32_t*)((const uint16_t*)p_B + b_off_u16);

    const int out_ch = (n_tile << 3) + (lane >> 2);
    const int c_in_w_h2 = (int)(C_in_w >> 1);
    const uint32_t w_row_base_h2 = (uint32_t)(out_ch * (int)KH * (int)KW * c_in_w_h2);
    const uint32_t* W_u32 = (const uint32_t*)p_W + w_row_base_h2;
    const int lane_mod4 = lane & 3;

    uint32_t wb0[9], wb1[9], wb2[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int kb = k * 9;
        wb0[k] = W_u32[kb + lane_mod4];
        wb1[k] = W_u32[kb + lane_mod4 + 4];
        wb2[k] = (lane_mod4 == 0) ? W_u32[kb + 8] : 0u;
    }

    const int m_px = lane & 15;
    const int m_ry = m_px >> 3;
    const int m_rx = m_px & 7;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_sub = smem_base + (uint32_t)((k_half * SLICE_STRIDE + m_ry * HALO_W + m_rx) * 16);

    const int x_in_sub = lane >> 2;
    const bool is_tail_lane = (lane_mod4 == 0);
    const bool is_even_x = ((lane & 4) == 0);

    __syncthreads();

    uint32_t* Y_u32 = (uint32_t*)p_Y;
    const int out_w_half = (int)(in_W >> 1);
    const int c_out_h2 = (int)(C_out >> 1);
    const int c_h2 = (n_tile << 2) | lane_mod4;
    const uint32_t k025 = 0x34003400u;

    #pragma unroll
    for (int my_local = 0; my_local < 2; ++my_local) {
        const int my = wy * 2 + my_local;
        #pragma unroll
        for (int mx = 0; mx < 2; ++mx) {
            uint32_t d0 = bias, d1 = bias;
            const int base_ry = my * 2;
            const int base_rx = mx * 8;
            const uint32_t tile_base = ldm_sub + (uint32_t)((base_ry * HALO_W + base_rx) * 16);
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int k = ky * 3 + kx;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, tile_base + (uint32_t)((ky * HALO_W + kx) * 16));
                    mma_m16n8k16_f16(d0, d1, a0, a1, a2, a3, wb0[k], wb1[k], d0, d1);
                    uint32_t t0 = 0u, t1 = 0u;
                    if (is_tail_lane) {
                        const int t_px0 = (base_ry + ky) * HALO_W + (base_rx + x_in_sub + kx);
                        t0 = A_tail[t_px0];
                        t1 = A_tail[t_px0 + HALO_W];
                    }
                    mma_m16n8k8_f16(d0, d1, t0, t1, wb2[k], d0, d1);
                }
            }
            uint32_t p00 = act_clamp_only(d0);
            uint32_t p10 = act_clamp_only(d1);
            uint32_t p01 = __shfl_xor_sync(0xffffffffu, p00, 4);
            uint32_t p11 = __shfl_xor_sync(0xffffffffu, p10, 4);
            if (is_even_x) {
                const int py = (by >> 1) + my;
                const int px = (bx >> 1) + mx * 4 + (x_in_sub >> 1);
                if (py < (int)out_H && px < (int)out_W) {
                    uint32_t s = add_f16x2(p00, p01);
                    s = add_f16x2(s, p10);
                    s = add_f16x2(s, p11);
                    s = mul_f16x2(s, k025);
                    Y_u32[(py * out_w_half + px) * c_out_h2 + c_h2] = s;
                }
            }
        }
    }
}

template<int C_IN, int C_OUT, int SUB_X, int SUB_Y, int N_PER_CTA>
__device__ __forceinline__ void conv_avgpool_generic_impl(
    uint64_t p_W, uint64_t p_B,
    uint32_t C_out, uint32_t KH, uint32_t KW, uint32_t C_in_w,
    uint64_t p_X, uint32_t in_N, uint32_t in_H, uint32_t in_W, uint32_t C_in,
    uint64_t p_Y, uint32_t out_N, uint32_t out_H, uint32_t out_W, uint32_t out_C
) {
    (void)in_N; (void)C_in; (void)out_N; (void)out_C;
    constexpr int K_TILES = C_IN / 16;
    constexpr int K8 = C_IN / 8;
    constexpr int TILE_W = SUB_X * 8;
    constexpr int TILE_H = SUB_Y * 2;
    constexpr int HALO_W = TILE_W + 2;
    constexpr int HALO_H = TILE_H + 2;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + ((HALO_PX % 8 == 0) ? 1 : 0);
    constexpr int WARPS = N_PER_CTA;
    constexpr int THREADS = WARPS * 32;

    __shared__ uint4 A_smem[K8 * SLICE_STRIDE];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int n_tile = (int)blockIdx.z * N_PER_CTA + warp;
    const int bx = (int)blockIdx.x * TILE_W;
    const int by = (int)blockIdx.y * TILE_H;
    const int H = (int)in_H;
    const int W_dim = (int)in_W;

    const uint4* X_u4 = (const uint4*)p_X;
    constexpr int TOTAL_U4 = HALO_PX * K8;
    for (int idx = tid; idx < TOTAL_U4; idx += THREADS) {
        const int px = idx / K8;
        const int k8 = idx - px * K8;
        const int ry = px / HALO_W;
        const int rx = px - ry * HALO_W;
        const int iy = by - 1 + ry;
        const int ix = bx - 1 + rx;
        uint4 v = make_uint4(0, 0, 0, 0);
        if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W_dim) {
            v = X_u4[(iy * W_dim + ix) * K8 + k8];
        }
        A_smem[k8 * SLICE_STRIDE + px] = v;
    }

    const uint32_t b_off_u16 = (uint32_t)((n_tile << 3) | ((lane << 1) & 6));
    const uint32_t bias = *(const uint32_t*)((const uint16_t*)p_B + b_off_u16);
    const uint32_t* W_ptr = (const uint32_t*)p_W + (uint32_t)(n_tile * 8 * (int)KH * (int)KW * (int)(C_in_w >> 1)) + lane;

    const int m_px = lane & 15;
    const int m_ry = m_px >> 3;
    const int m_rx = m_px & 7;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_sub = smem_base + (uint32_t)((k_half * SLICE_STRIDE + m_ry * HALO_W + m_rx) * 16);

    __syncthreads();

    uint32_t* Y_u32 = (uint32_t*)p_Y;
    const int out_w_half = (int)(in_W >> 1);
    const int c_out_h2 = (int)(C_out >> 1);
    const int c_h2 = (n_tile << 2) | (lane & 3);
    const int x_in_sub = lane >> 2;
    const bool is_even_x = ((lane & 4) == 0);
    const uint32_t k025 = 0x34003400u;

    uint32_t d0[SUB_Y][SUB_X], d1[SUB_Y][SUB_X];
    #pragma unroll
    for (int my = 0; my < SUB_Y; ++my) {
        #pragma unroll
        for (int mx = 0; mx < SUB_X; ++mx) {
            d0[my][mx] = bias;
            d1[my][mx] = bias;
        }
    }

    #pragma unroll 1
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                const uint32_t w_step = (uint32_t)(((ky * 3 + kx) * K_TILES + kt) * 64);
                const uint32_t b0 = W_ptr[w_step];
                const uint32_t b1 = W_ptr[w_step + 32];
                const uint32_t k_off = (uint32_t)((ky * HALO_W + kx + kt * 2 * SLICE_STRIDE) * 16);
                #pragma unroll
                for (int my = 0; my < SUB_Y; ++my) {
                    #pragma unroll
                    for (int mx = 0; mx < SUB_X; ++mx) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, ldm_sub + k_off + (uint32_t)((my * 2 * HALO_W + mx * 8) * 16));
                        mma_m16n8k16_f16(d0[my][mx], d1[my][mx], a0, a1, a2, a3, b0, b1, d0[my][mx], d1[my][mx]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int my = 0; my < SUB_Y; ++my) {
        #pragma unroll
        for (int mx = 0; mx < SUB_X; ++mx) {
            uint32_t p00 = act_clamp_only(d0[my][mx]);
            uint32_t p10 = act_clamp_only(d1[my][mx]);
            uint32_t p01 = __shfl_xor_sync(0xffffffffu, p00, 4);
            uint32_t p11 = __shfl_xor_sync(0xffffffffu, p10, 4);
            if (is_even_x) {
                const int py = (by >> 1) + my;
                const int px = (bx >> 1) + mx * 4 + (x_in_sub >> 1);
                if (py < (int)out_H && px < (int)out_W) {
                    uint32_t s = add_f16x2(p00, p01);
                    s = add_f16x2(s, p10);
                    s = add_f16x2(s, p11);
                    s = mul_f16x2(s, k025);
                    Y_u32[(py * out_w_half + px) * c_out_h2 + c_h2] = s;
                }
            }
        }
    }
}

// 8b0501ef1e90: custom_block0_conv0_c8_kernel (32->32), tile=16x4 -> grid=(ceil(in_W/16), ceil(in_H/4), 1), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 6)
void block0_conv0_c8_opt(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5,
    uint64_t p6, uint32_t p7, uint32_t p8, uint32_t p9, uint32_t p10,
    uint64_t p11, uint32_t p12, uint32_t p13, uint32_t p14, uint32_t p15
) {
    conv_avgpool_generic_impl<32, 32, 2, 2, 4>(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15);
}

// c36bedc4fe27: custom_block0_conv1_kernel (32->64), tile=8x4 -> grid=(ceil(in_W/8), ceil(in_H/4), 1), blk=(32,8,1)
extern "C" __global__ __launch_bounds__(256, 6)
void block0_conv1_opt(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5,
    uint64_t p6, uint32_t p7, uint32_t p8, uint32_t p9, uint32_t p10,
    uint64_t p11, uint32_t p12, uint32_t p13, uint32_t p14, uint32_t p15
) {
    conv_avgpool_generic_impl<32, 64, 1, 2, 8>(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15);
}

// 28801f3c1c1a: custom_block1_conv1_kernel (16->32), tile=16x4 -> grid=(ceil(in_W/16), ceil(in_H/4), 1), blk=(32,4,1)
extern "C" __global__ __launch_bounds__(128, 6)
void block1_conv1_opt(
    uint64_t p0, uint64_t p1, uint32_t p2, uint32_t p3, uint32_t p4, uint32_t p5,
    uint64_t p6, uint32_t p7, uint32_t p8, uint32_t p9, uint32_t p10,
    uint64_t p11, uint32_t p12, uint32_t p13, uint32_t p14, uint32_t p15
) {
    conv_avgpool_generic_impl<16, 32, 2, 2, 4>(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15);
}

// ============================================================================
// PART 6: Small-Network Fused 2x Bilinear Upsample + 3x3 Conv & Upsample
// ============================================================================

__device__ __forceinline__ uint32_t bilin_f16x2_exact(
    uint32_t v00, uint32_t v01, uint32_t v10, uint32_t v11,
    uint32_t wx_inv, uint32_t wx, uint32_t wy_inv, uint32_t wy
) {
    uint32_t out;
    asm(
        "{ .reg .b32 t0, t1, r0, t2, t3, r1;\n\t"
        "mul.f16x2 t0, %1, %5;\n\t"
        "mul.f16x2 t1, %2, %6;\n\t"
        "add.f16x2 t0, t0, t1;\n\t"
        "mul.f16x2 r0, %3, t0;\n\t"
        "mul.f16x2 t2, %1, %7;\n\t"
        "mul.f16x2 t3, %2, %8;\n\t"
        "add.f16x2 t2, t2, t3;\n\t"
        "mul.f16x2 r1, %4, t2;\n\t"
        "add.f16x2 %0, r0, r1; }"
        : "=r"(out)
        : "r"(wx_inv), "r"(wx), "r"(wy_inv), "r"(wy),
          "r"(v00), "r"(v01), "r"(v10), "r"(v11)
    );
    return out;
}

__device__ __forceinline__ uint16_t bilin_f16_exact(
    uint16_t v00, uint16_t v01, uint16_t v10, uint16_t v11,
    uint16_t wx_inv, uint16_t wx, uint16_t wy_inv, uint16_t wy
) {
    uint16_t out;
    asm(
        "{ .reg .b16 t0, t1, r0, t2, t3, r1;\n\t"
        "mul.f16 t0, %1, %5;\n\t"
        "mul.f16 t1, %2, %6;\n\t"
        "add.f16 t0, t0, t1;\n\t"
        "mul.f16 r0, %3, t0;\n\t"
        "mul.f16 t2, %1, %7;\n\t"
        "mul.f16 t3, %2, %8;\n\t"
        "add.f16 t2, t2, t3;\n\t"
        "mul.f16 r1, %4, t2;\n\t"
        "add.f16 %0, r0, r1; }"
        : "=h"(out)
        : "h"(wx_inv), "h"(wx), "h"(wy_inv), "h"(wy),
          "h"(v00), "h"(v01), "h"(v10), "h"(v11)
    );
    return out;
}

__device__ __forceinline__ uint32_t pack_f32_to_f16x2(float f) {
    uint32_t r;
    asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }" : "=r"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ void compute_bilin_coords_exact(
    int fx, int fy, int in_W, int in_H,
    int& x0, int& x1, int& y0, int& y1,
    uint32_t& wx_inv, uint32_t& wx, uint32_t& wy_inv, uint32_t& wy
) {
    float sx = ((float)fx - 0.5f) * 0.5f;
    float sy = ((float)fy - 0.5f) * 0.5f;
    uint32_t ux0, ux1, uy0, uy1;
    asm("cvt.rzi.ftz.u32.f32 %0, %1;" : "=r"(ux0) : "f"(sx));
    asm("cvt.rzi.ftz.u32.f32 %0, %1;" : "=r"(uy0) : "f"(sy));
    float sxp1, syp1;
    asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(sxp1) : "f"(sx));
    asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(syp1) : "f"(sy));
    asm("cvt.rzi.ftz.u32.f32 %0, %1;" : "=r"(ux1) : "f"(sxp1));
    asm("cvt.rzi.ftz.u32.f32 %0, %1;" : "=r"(uy1) : "f"(syp1));

    const uint32_t uW = (uint32_t)in_W;
    const uint32_t uH = (uint32_t)in_H;
    uint32_t cx0 = (ux1 >= uW) ? (uW - 1u) : ux0;
    uint32_t cx1 = (ux1 >= uW) ? (uW - 1u) : ux1;
    uint32_t cy0 = (uy1 >= uH) ? (uH - 1u) : uy0;
    uint32_t cy1 = (uy1 >= uH) ? (uH - 1u) : uy1;
    if (sx < 0.0f) { cx0 = 0u; cx1 = 0u; }
    if (sy < 0.0f) { cy0 = 0u; cy1 = 0u; }

    x0 = (int)cx0; x1 = (int)cx1;
    y0 = (int)cy0; y1 = (int)cy1;

    float fy0 = (float)cy0;
    float fx0 = (float)cx0;
    float dy, dx, dy_inv, dx_inv;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(dy) : "f"(sy), "f"(fy0));
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(dx) : "f"(sx), "f"(fx0));
    asm("sub.ftz.f32 %0, %1, %2; add.ftz.f32 %0, %0, 0f3F800000;" : "=f"(dy_inv) : "f"(fy0), "f"(sy));
    asm("sub.ftz.f32 %0, %1, %2; add.ftz.f32 %0, %0, 0f3F800000;" : "=f"(dx_inv) : "f"(fx0), "f"(sx));
    wy = pack_f32_to_f16x2(dy);
    wx = pack_f32_to_f16x2(dx);
    wy_inv = pack_f32_to_f16x2(dy_inv);
    wx_inv = pack_f32_to_f16x2(dx_inv);
}

struct Bot1HfParams {
    uint64_t W;
    uint64_t B;
    uint32_t C_out, KH, KW, C_in_w;
    uint64_t X[3];
    uint64_t R[3];
    uint32_t in_N, in_H, in_W, in_C;
    uint64_t Y;
    uint32_t out_N0, out_H0, out_W0, out_C0;
    uint32_t out_N1, out_H1, out_W1, out_C1;
    uint32_t out_N2, out_H2, out_W2, out_C2;
};
static_assert(sizeof(Bot1HfParams) == 152, "Bot1HfParams ABI mismatch");

__device__ __forceinline__ uint16_t bot1_epilogue_elem(uint16_t d, uint16_t r, bool is_branch0) {
    uint16_t out;
    if (is_branch0) {
        const uint16_t k2 = 0x4000u; // 2.0h
        asm("{ .reg .b16 t; mul.f16 t, %2, %3; add.f16 %0, %1, t; }"
            : "=h"(out) : "h"(d), "h"(k2), "h"(r));
    } else {
        const uint16_t k1 = 0x3C00u;  // 1.0h
        const uint16_t k6 = 0x4600u;  // 6.0h
        const uint16_t kn6 = 0xC600u; // -6.0h
        asm("{ .reg .b16 c, t; max.f16 c, %1, %3; min.f16 c, c, %4; mul.f16 t, %2, %5; add.f16 %0, c, t; }"
            : "=h"(out) : "h"(d), "h"(k1), "h"(kn6), "h"(k6), "h"(r));
    }
    return out;
}

// 6f82303a09e3: custom_block1_conv_bot1_hf_kernel
// Tile = 16x8 output -> grid=(ceil(out_W/16), ceil(out_H/8), 3), blk=(32,8,1)
extern "C" __global__ __launch_bounds__(256, 6)
void block1_conv_bot1_hf_opt(Bot1HfParams p) {
    constexpr int HALO_W = 18;
    constexpr int HALO_H = 10;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + 1;
    constexpr int COARSE_W = 10;
    constexpr int COARSE_H = 6;
    constexpr int COARSE_PX = COARSE_W * COARSE_H;

    __shared__ uint4 C_smem[COARSE_PX * 2];
    __shared__ uint4 A_smem[2 * SLICE_STRIDE];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int z = (int)blockIdx.z;

    const uint64_t x_ptr = (z == 0) ? p.X[0] : ((z == 1) ? p.X[1] : p.X[2]);
    const uint64_t r_ptr = (z == 0) ? p.R[0] : ((z == 1) ? p.R[1] : p.R[2]);
    const int out_H = (int)((z == 0) ? p.out_H0 : ((z == 1) ? p.out_H1 : p.out_H2));
    const int out_W = (int)((z == 0) ? p.out_W0 : ((z == 1) ? p.out_W1 : p.out_W2));
    const int out_C = (int)((z == 0) ? p.out_C0 : ((z == 1) ? p.out_C1 : p.out_C2));
    const int c_off = (z == 0) ? 0 : ((z == 1) ? (int)p.out_C0 : (int)(p.out_C0 + p.out_C1));

    const int bx = (int)blockIdx.x * 16;
    const int by = (int)blockIdx.y * 8;
    const int in_H = (int)p.in_H;
    const int in_W = (int)p.in_W;

    const int cx_base = (bx >> 1) - 1;
    const int cy_base = (by >> 1) - 1;
    if (tid < COARSE_PX * 2) {
        const int cpx = tid >> 1;
        const int ck8 = tid & 1;
        const int cry = cpx / COARSE_W;
        const int crx = cpx - cry * COARSE_W;
        const int cy = cy_base + cry;
        const int cx = cx_base + crx;
        uint4 v = make_uint4(0, 0, 0, 0);
        if ((unsigned)cy < (unsigned)in_H && (unsigned)cx < (unsigned)in_W) {
            v = ((const uint4*)x_ptr)[(cy * in_W + cx) * 2 + ck8];
        }
        C_smem[tid] = v;
    }

    const int ch_pair = (lane << 1) & 6;
    const uint32_t bias = *(const uint32_t*)((const uint16_t*)p.B + ch_pair);
    const bool w_active = (z == 0) ? (lane <= 15) : ((z == 1) ? ((lane & ~3) == 16) : (lane >= 20));
    const uint32_t* W_u32 = (const uint32_t*)p.W + lane;
    uint32_t wb0[9], wb1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wb0[k] = w_active ? W_u32[k * 64] : 0u;
        wb1[k] = w_active ? W_u32[k * 64 + 32] : 0u;
    }

    __syncthreads();

    const uint32_t* C_u32 = (const uint32_t*)C_smem;
    uint32_t* A_u32 = (uint32_t*)A_smem;
    if (bx < out_W && by < out_H) {
        for (int idx = tid; idx < HALO_PX * 8; idx += 256) {
            const int px = idx >> 3;
            const int h2 = idx & 7;
            const int ry = px / HALO_W;
            const int rx = px - ry * HALO_W;
            const int fx = bx - 1 + rx;
            const int fy = by - 1 + ry;
            uint32_t res = 0u;
            if ((unsigned)fx < (unsigned)out_W && (unsigned)fy < (unsigned)out_H) {
                int x0, x1, y0, y1;
                uint32_t wx_inv, wx, wy_inv, wy;
                compute_bilin_coords_exact(fx, fy, in_W, in_H, x0, x1, y0, y1, wx_inv, wx, wy_inv, wy);
                const int lx0 = x0 - cx_base;
                const int lx1 = x1 - cx_base;
                const int ly0 = y0 - cy_base;
                const int ly1 = y1 - cy_base;
                const uint32_t v00 = C_u32[(ly0 * COARSE_W + lx0) * 8 + h2];
                const uint32_t v01 = C_u32[(ly0 * COARSE_W + lx1) * 8 + h2];
                const uint32_t v10 = C_u32[(ly1 * COARSE_W + lx0) * 8 + h2];
                const uint32_t v11 = C_u32[(ly1 * COARSE_W + lx1) * 8 + h2];
                res = bilin_f16x2_exact(v00, v01, v10, v11, wx_inv, wx, wy_inv, wy);
            }
            const int k8 = h2 >> 2;
            const int sub = h2 & 3;
            A_u32[(k8 * SLICE_STRIDE + px) * 4 + sub] = res;
        }
    }

    __syncthreads();

    const int m_x = lane & 15;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_base = smem_base + (uint32_t)((k_half * SLICE_STRIDE + warp * HALO_W + m_x) * 16);

    uint32_t d0 = bias, d1 = bias;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, ldm_base + (uint32_t)((ky * HALO_W + kx) * 16));
            const int k = ky * 3 + kx;
            mma_m16n8k16_f16(d0, d1, a0, a1, a2, a3, wb0[k], wb1[k], d0, d1);
        }
    }

    const int oy = by + warp;
    if (oy >= out_H) return;
    const int ox0 = bx + (lane >> 2);
    const int ox1 = ox0 + 8;
    const int c0 = ch_pair;
    const int c1 = ch_pair + 1;
    const bool vc0 = (c0 >= c_off && c0 < c_off + out_C);
    const bool vc1 = (c1 >= c_off && c1 < c_off + out_C);
    const uint16_t* R_u16 = (const uint16_t*)r_ptr;
    uint16_t* Y_u16 = (uint16_t*)p.Y;
    const bool is_b0 = (z == 0);

    if (ox0 < out_W) {
        const int px0 = oy * out_W + ox0;
        const uint16_t h0 = (uint16_t)(d0 & 0xFFFFu);
        const uint16_t h1 = (uint16_t)(d0 >> 16);
        if (vc0) Y_u16[px0 * 8 + c0] = bot1_epilogue_elem(h0, R_u16[px0 * out_C + (c0 - c_off)], is_b0);
        if (vc1) Y_u16[px0 * 8 + c1] = bot1_epilogue_elem(h1, R_u16[px0 * out_C + (c1 - c_off)], is_b0);
    }
    if (ox1 < out_W) {
        const int px1 = oy * out_W + ox1;
        const uint16_t h0 = (uint16_t)(d1 & 0xFFFFu);
        const uint16_t h1 = (uint16_t)(d1 >> 16);
        if (vc0) Y_u16[px1 * 8 + c0] = bot1_epilogue_elem(h0, R_u16[px1 * out_C + (c0 - c_off)], is_b0);
        if (vc1) Y_u16[px1 * 8 + c1] = bot1_epilogue_elem(h1, R_u16[px1 * out_C + (c1 - c_off)], is_b0);
    }
}

struct Bot0HfParams {
    uint64_t W;
    uint64_t B;
    uint32_t C_out;
    uint32_t KH;
    uint32_t KW;
    uint32_t C_in_w;
    uint64_t X;
    uint32_t in_N;
    uint32_t in_H;
    uint32_t in_W;
    uint32_t in_C;
    uint64_t Y[3];
    uint32_t out_N;
    uint32_t out_H;
    uint32_t out_W;
    uint32_t out_C;
};
static_assert(sizeof(Bot0HfParams) == 96, "Bot0HfParams ABI mismatch");

// 0f80c161e89c: custom_block1_conv_bot0_hf_kernel
// Tile = 16x4 output -> grid=(ceil(out_W/16), ceil(out_H/4), 1), blk=(32,6,1)
extern "C" __global__ __launch_bounds__(192, 6)
void block1_conv_bot0_hf_opt(Bot0HfParams p) {
    constexpr int TILE_W = 16;
    constexpr int TILE_H = 4;
    constexpr int HALO_W = 18;
    constexpr int HALO_H = 6;
    constexpr int HALO_PX = HALO_W * HALO_H;
    constexpr int SLICE_STRIDE = HALO_PX + 1;
    constexpr int COARSE_W = 10;
    constexpr int COARSE_H = 4;
    constexpr int COARSE_PX = COARSE_W * COARSE_H;

    __shared__ uint4 C_smem[COARSE_PX * 4];
    __shared__ uint4 A_smem[4 * SLICE_STRIDE];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int bx = (int)blockIdx.x * TILE_W;
    const int by = (int)blockIdx.y * TILE_H;
    const int in_H = (int)p.in_H;
    const int in_W = (int)p.in_W;
    const int out_H = (int)p.out_H;
    const int out_W = (int)p.out_W;

    const int cx_base = (bx >> 1) - 1;
    const int cy_base = (by >> 1) - 1;
    if (tid < COARSE_PX * 4) {
        const int cpx = tid >> 2;
        const int ck8 = tid & 3;
        const int cry = cpx / COARSE_W;
        const int crx = cpx - cry * COARSE_W;
        const int cy = cy_base + cry;
        const int cx = cx_base + crx;
        uint4 v = make_uint4(0, 0, 0, 0);
        if ((unsigned)cy < (unsigned)in_H && (unsigned)cx < (unsigned)in_W) {
            v = ((const uint4*)p.X)[(cy * in_W + cx) * 4 + ck8];
        }
        C_smem[tid] = v;
    }

    const uint32_t b_off_u16 = (uint32_t)((warp << 3) | ((lane << 1) & 6));
    const uint32_t bias = *(const uint32_t*)((const uint16_t*)p.B + b_off_u16);
    const uint32_t* W_ptr = (const uint32_t*)p.W + (uint32_t)(warp * 8 * (int)p.KH * (int)p.KW * (int)(p.C_in_w >> 1)) + lane;

    __syncthreads();

    const uint32_t* C_u32 = (const uint32_t*)C_smem;
    uint32_t* A_u32 = (uint32_t*)A_smem;
    for (int idx = tid; idx < HALO_PX * 16; idx += 192) {
        const int px = idx >> 4;
        const int h2 = idx & 15;
        const int ry = px / HALO_W;
        const int rx = px - ry * HALO_W;
        const int fx = bx - 1 + rx;
        const int fy = by - 1 + ry;
        uint32_t res = 0u;
        if ((unsigned)fx < (unsigned)out_W && (unsigned)fy < (unsigned)out_H) {
            int x0, x1, y0, y1;
            uint32_t wx_inv, wx, wy_inv, wy;
            compute_bilin_coords_exact(fx, fy, in_W, in_H, x0, x1, y0, y1, wx_inv, wx, wy_inv, wy);
            const int lx0 = x0 - cx_base;
            const int lx1 = x1 - cx_base;
            const int ly0 = y0 - cy_base;
            const int ly1 = y1 - cy_base;
            const uint32_t v00 = C_u32[(ly0 * COARSE_W + lx0) * 16 + h2];
            const uint32_t v01 = C_u32[(ly0 * COARSE_W + lx1) * 16 + h2];
            const uint32_t v10 = C_u32[(ly1 * COARSE_W + lx0) * 16 + h2];
            const uint32_t v11 = C_u32[(ly1 * COARSE_W + lx1) * 16 + h2];
            res = bilin_f16x2_exact(v00, v01, v10, v11, wx_inv, wx, wy_inv, wy);
        }
        const int k8 = h2 >> 2;
        const int sub = h2 & 3;
        A_u32[(k8 * SLICE_STRIDE + px) * 4 + sub] = res;
    }

    __syncthreads();

    const int m_x = lane & 15;
    const int k_half = lane >> 4;
    const uint32_t smem_base = cvta_shared_u32(A_smem);
    const uint32_t ldm_y0 = smem_base + (uint32_t)((k_half * SLICE_STRIDE + m_x) * 16);

    uint32_t d0[4] = {bias, bias, bias, bias};
    uint32_t d1[4] = {bias, bias, bias, bias};

    #pragma unroll 1
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const uint32_t w_step = (uint32_t)(((ky * 3 + kx) * 2 + kt) * 64);
                const uint32_t b0 = W_ptr[w_step];
                const uint32_t b1 = W_ptr[w_step + 32];
                const uint32_t off = (uint32_t)((ky * HALO_W + kx + kt * 2 * SLICE_STRIDE) * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, ldm_y0 + (uint32_t)(r * HALO_W * 16) + off);
                    mma_m16n8k16_f16(d0[r], d1[r], a0, a1, a2, a3, b0, b1, d0[r], d1[r]);
                }
            }
        }
    }

    const int branch = warp >> 1;
    uint32_t* Y_u32 = (uint32_t*)((branch == 0) ? p.Y[0] : ((branch == 1) ? p.Y[1] : p.Y[2]));
    const int c_out_h2 = (int)(p.C_out >> 1);
    const int c_h2 = ((warp & 1) << 2) | (lane & 3);
    const int ox0 = bx + (lane >> 2);
    const int ox1 = ox0 + 8;
    const bool vx0 = (ox0 < out_W);
    const bool vx1 = (ox1 < out_W);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int oy = by + r;
        if (oy < out_H) {
            if (vx0) Y_u32[(oy * out_W + ox0) * c_out_h2 + c_h2] = act_lrelu_cnn(d0[r]);
            if (vx1) Y_u32[(oy * out_W + ox1) * c_out_h2 + c_h2] = act_lrelu_cnn(d1[r]);
        }
    }
}

struct __align__(8) UpsampleBranchDesc { uint64_t ptr; int32_t pad, H, W, C; };
struct __align__(8) UpsampleHfParams { UpsampleBranchDesc X[3]; UpsampleBranchDesc Y[3]; };
static_assert(sizeof(UpsampleHfParams) == 144, "UpsampleHfParams size");

// 1d19bfddd2af: custom_upsample_hf_kernel
// Tile = 16x16 output -> grid=(ceil(y_W/16), ceil(y_H/16), 3), blk=(16,16,1)
extern "C" __global__ __launch_bounds__(256, 4)
void custom_upsample_hf_opt(UpsampleHfParams p) {
    __shared__ uint16_t C_smem[10][10][4];
    const int br = (int)blockIdx.z;
    const uint64_t x_ptr = (br == 0) ? p.X[0].ptr : ((br == 1) ? p.X[1].ptr : p.X[2].ptr);
    const int x_H = (br == 0) ? p.X[0].H : ((br == 1) ? p.X[1].H : p.X[2].H);
    const int x_W = (br == 0) ? p.X[0].W : ((br == 1) ? p.X[1].W : p.X[2].W);
    const int C   = (br == 0) ? p.X[0].C : ((br == 1) ? p.X[1].C : p.X[2].C);
    const uint64_t y_ptr = (br == 0) ? p.Y[0].ptr : ((br == 1) ? p.Y[1].ptr : p.Y[2].ptr);
    const int y_H = (br == 0) ? p.Y[0].H : ((br == 1) ? p.Y[1].H : p.Y[2].H);
    const int y_W = (br == 0) ? p.Y[0].W : ((br == 1) ? p.Y[1].W : p.Y[2].W);
    const int y_C = (br == 0) ? p.Y[0].C : ((br == 1) ? p.Y[1].C : p.Y[2].C);

    const int ox_base = (int)blockIdx.x * 16, oy_base = (int)blockIdx.y * 16;
    if (ox_base >= y_W - 1 || oy_base >= y_H - 1) return;
    const int tx = (int)threadIdx.x, ty = (int)threadIdx.y, tid = ty * 16 + tx;
    const int cx_base = (int)blockIdx.x * 8 - 1, cy_base = (int)blockIdx.y * 8 - 1;

    if (tid < 100) {
        int ry = tid / 10, rx = tid - ry * 10;
        int cy = cy_base + ry, cx = cx_base + rx;
        if (cy < 0) cy = 0; else if (cy >= x_H) cy = x_H - 1;
        if (cx < 0) cx = 0; else if (cx >= x_W) cx = x_W - 1;
        const uint16_t* src = (const uint16_t*)x_ptr + (size_t)(cy * x_W + cx) * C;
        if (C == 4) *(uint2*)&C_smem[ry][rx][0] = *(const uint2*)src;
        else if (C == 1) C_smem[ry][rx][0] = src[0];
        else { C_smem[ry][rx][0] = src[0]; if (C > 1) C_smem[ry][rx][1] = src[1]; if (C > 2) C_smem[ry][rx][2] = src[2]; }
    }
    __syncthreads();

    const int ox = ox_base + tx, oy = oy_base + ty;
    if (ox >= y_W || oy >= y_H) return;
    int x0, x1, y0, y1;
    uint32_t wx_inv2, wx2, wy_inv2, wy2;
    compute_bilin_coords_exact(ox, oy, x_W, x_H, x0, x1, y0, y1, wx_inv2, wx2, wy_inv2, wy2);
    int rx0 = x0 - cx_base; if (rx0 < 0) rx0 = 0; else if (rx0 > 9) rx0 = 9;
    int rx1 = x1 - cx_base; if (rx1 < 0) rx1 = 0; else if (rx1 > 9) rx1 = 9;
    int ry0 = y0 - cy_base; if (ry0 < 0) ry0 = 0; else if (ry0 > 9) ry0 = 9;
    int ry1 = y1 - cy_base; if (ry1 < 0) ry1 = 0; else if (ry1 > 9) ry1 = 9;

    uint16_t* dst = (uint16_t*)y_ptr + (size_t)(oy * y_W + ox) * y_C;
    if (C == 4 && y_C == 4) {
        uint2 v00 = *(const uint2*)&C_smem[ry0][rx0][0];
        uint2 v01 = *(const uint2*)&C_smem[ry0][rx1][0];
        uint2 v10 = *(const uint2*)&C_smem[ry1][rx0][0];
        uint2 v11 = *(const uint2*)&C_smem[ry1][rx1][0];
        uint2 out;
        out.x = bilin_f16x2_exact(v00.x, v01.x, v10.x, v11.x, wx_inv2, wx2, wy_inv2, wy2);
        out.y = bilin_f16x2_exact(v00.y, v01.y, v10.y, v11.y, wx_inv2, wx2, wy_inv2, wy2);
        *(uint2*)dst = out;
    } else if (C == 1 && y_C == 1) {
        dst[0] = bilin_f16_exact(C_smem[ry0][rx0][0], C_smem[ry0][rx1][0], C_smem[ry1][rx0][0], C_smem[ry1][rx1][0],
                                 (uint16_t)(wx_inv2 & 0xffffu), (uint16_t)(wx2 & 0xffffu),
                                 (uint16_t)(wy_inv2 & 0xffffu), (uint16_t)(wy2 & 0xffffu));
    } else {
        uint16_t wxi = (uint16_t)(wx_inv2 & 0xffffu), wx = (uint16_t)(wx2 & 0xffffu);
        uint16_t wyi = (uint16_t)(wy_inv2 & 0xffffu), wy = (uint16_t)(wy2 & 0xffffu);
        #pragma unroll 1
        for (int c = 0; c < C; ++c) {
            dst[c] = bilin_f16_exact(C_smem[ry0][rx0][c], C_smem[ry0][rx1][c], C_smem[ry1][rx0][c], C_smem[ry1][rx1][c],
                                     wxi, wx, wyi, wy);
        }
    }
}

// ============================================================================
// PART 7: Live GPU Byte-Exactness Comparator
//         stats[0]    = mismatch_u32_count
//         stats[1]    = first_mismatch_u32_idx (init 0xFFFFFFFF)
//         stats[2]    = stock_val_at_first
//         stats[3]    = ours_val_at_first
//         stats[4]    = total_compares_executed (bumped by thread 0)
//         stats[5]    = first_mismatch_rule_id
//         stats[6..7] = uint64_t total_u32s_checked (8-byte aligned)
// ============================================================================

extern "C" __global__
void compare_u32_exact(uint64_t p_ref, uint64_t p_got, uint64_t p_stats, uint32_t num_u32, uint32_t kernel_tag) {
    const uint32_t* ref = (const uint32_t*)p_ref;
    const uint32_t* got = (const uint32_t*)p_got;
    uint32_t* stats = (uint32_t*)p_stats;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (tid == 0) {
        atomicAdd(&stats[4], 1u);
        unsigned long long* tot_ptr = (unsigned long long*)&stats[6];
        atomicAdd(tot_ptr, (unsigned long long)num_u32);
    }

    uint32_t local_diff = 0u;
    for (uint32_t i = tid; i < num_u32; i += stride) {
        const uint32_t a = ref[i];
        const uint32_t b = got[i];
        if (a != b) {
            local_diff++;
            const uint32_t prev = atomicMin(&stats[1], i);
            if (i < prev) {
                stats[2] = a;
                stats[3] = b;
                stats[5] = kernel_tag;
            }
        }
    }
    if (local_diff) {
        atomicAdd(&stats[0], local_diff);
    }
}
