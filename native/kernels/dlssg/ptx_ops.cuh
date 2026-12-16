#pragma once
#include <stdint.h>

__device__ __forceinline__ float add_ftz(float a, float b) {
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_ftz(float a, float b) {
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_ftz(float a, float b) {
    float r;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fma_rn_ftz(float a, float b, float c) {
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float ex2_approx_ftz(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float sat_ftz(float a) {
    float r;
    asm("cvt.ftz.sat.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float fmin_ftz(float a, float b) {
    float r;
    asm("min.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fmax_ftz(float a, float b) {
    float r;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float fabs_ftz(float a) {
    float r;
    asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float neg_ftz(float a) {
    float r;
    asm("neg.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float floor_ftz(float a) {
    float r;
    asm("cvt.rmi.ftz.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ int32_t cvt_rmi_s32_ftz(float a) {
    int32_t r;
    asm("cvt.rmi.ftz.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ int32_t cvt_rpi_s32_ftz(float a) {
    int32_t r;
    asm("cvt.rpi.ftz.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ int32_t cvt_rni_s32_ftz(float a) {
    int32_t r;
    asm("cvt.rni.ftz.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ int32_t cvt_rzi_s32_ftz(float a) {
    int32_t r;
    asm("cvt.rzi.ftz.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ uint32_t cvt_rzi_u32_ftz(float a) {
    uint32_t r;
    asm("cvt.rzi.ftz.u32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ uint16_t f32_to_f16(float a) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ uint16_t s32_to_f16(int32_t a) {
    uint16_t r;
    asm("cvt.rn.f16.s32 %0, %1;" : "=h"(r) : "r"(a));
    return r;
}

// Low 16 bits = lo, High 16 bits = hi
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float4 tex2d_base_f32(uint64_t tex, int32_t x, int32_t y) {
    float4 r;
#ifdef TEXMODE_INDEPENDENT
    uint64_t samp = tex >> 32;
    asm("tex.level.2d.v4.f32.s32 {%0,%1,%2,%3}, [%4, %5, {%6,%7}], 0;"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "l"(samp), "r"(x), "r"(y));
#else
    asm("tex.base.2d.v4.f32.s32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "r"(x), "r"(y));
#endif
    return r;
}

__device__ __forceinline__ uint4 tex2d_base_u32(uint64_t tex, int32_t x, int32_t y) {
    uint4 r;
    asm("tex.base.2d.v4.u32.s32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(tex), "r"(x), "r"(y));
    return r;
}

__device__ __forceinline__ float4 tex2d_norm_f32(uint64_t tex, float u, float v) {
    float4 r;
#ifdef TEXMODE_INDEPENDENT
    uint64_t samp = tex >> 32;
    asm("tex.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, %5, {%6,%7}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "l"(samp), "f"(u), "f"(v));
#elif defined(TEX_PACK32)
    uint32_t lo = static_cast<uint32_t>(tex);
    uint32_t hi = static_cast<uint32_t>(tex >> 32);
    uint64_t packed = (hi != 0u) ? static_cast<uint64_t>((lo & 0xFFFFFu) | ((hi & 0xFFFu) << 20)) : tex;
    asm("tex.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(packed), "f"(u), "f"(v));
#else
    asm("tex.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "f"(u), "f"(v));
#endif
    return r;
}

__device__ __forceinline__ float4 tld4_r_2d_f32(uint64_t tex, float u, float v) {
    float4 r;
#ifdef TEXMODE_INDEPENDENT
    uint64_t samp = tex >> 32;
    asm("tld4.r.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, %5, {%6,%7}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "l"(samp), "f"(u), "f"(v));
#else
    asm("tld4.r.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "f"(u), "f"(v));
#endif
    return r;
}

__device__ __forceinline__ float4 tld4_g_2d_f32(uint64_t tex, float u, float v) {
    float4 r;
    asm("tld4.g.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "f"(u), "f"(v));
    return r;
}

__device__ __forceinline__ float4 tld4_b_2d_f32(uint64_t tex, float u, float v) {
    float4 r;
    asm("tld4.b.2d.v4.f32.f32 {%0,%1,%2,%3}, [%4, {%5,%6}];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(tex), "f"(u), "f"(v));
    return r;
}

__device__ __forceinline__ uint32_t txq_norm_coords(uint64_t tex) {
    uint32_t r;
    asm("txq.normalized_coords.b32 %0, [%1];" : "=r"(r) : "l"(tex));
    return r;
}

__device__ __forceinline__ uint32_t txq_data_type(uint64_t tex) {
    uint32_t r;
    asm("txq.channel_data_type.b32 %0, [%1];" : "=r"(r) : "l"(tex));
    return r;
}

__device__ __forceinline__ void sust2d_p_v4_f32(uint64_t surf, int32_t x, int32_t y,
                                                float r, float g, float b, float a) {
    asm volatile("sust.p.2d.v4.b32.zero [%0, {%1,%2}], {%3,%4,%5,%6};"
                 :: "l"(surf), "r"(x), "r"(y), "f"(r), "f"(g), "f"(b), "f"(a)
                 : "memory");
}

__device__ __forceinline__ void sust2d_p_f32(uint64_t surf, int32_t x, int32_t y, float v) {
    asm volatile("sust.p.2d.b32.zero [%0, {%1,%2}], {%3};"
                 :: "l"(surf), "r"(x), "r"(y), "f"(v)
                 : "memory");
}

__device__ __forceinline__ bool bar_red_or(bool pred) {
    int32_t p = pred ? 1 : 0;
    int32_t out;
    asm volatile(
        "{\n\t"
        ".reg .pred %%p_in, %%p_out;\n\t"
        "setp.ne.s32 %%p_in, %1, 0;\n\t"
        "bar.red.or.pred %%p_out, 0, %%p_in;\n\t"
        "selp.s32 %0, 1, 0, %%p_out;\n\t"
        "}\n"
        : "=r"(out) : "r"(p) : "memory");
    return out != 0;
}

__device__ __forceinline__ float shfl_down_f32(float v, int delta, uint32_t mask = 0xffffffffu) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = __shfl_down_sync(mask, u, delta);
    return __uint_as_float(r);
}

__device__ __forceinline__ float shfl_bfly_f32(float v, int lane_mask, uint32_t mask = 0xffffffffu) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = __shfl_xor_sync(mask, u, lane_mask);
    return __uint_as_float(r);
}

__device__ __forceinline__ void atomic_min_s64_global(int64_t* addr, int64_t val) {
    asm volatile("red.global.min.s64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ void atomic_min_s64_shared(int64_t* addr, int64_t val) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
    asm volatile("red.shared.min.s64 [%0], %1;" :: "r"(saddr), "l"(val) : "memory");
}
