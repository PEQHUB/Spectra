// The traced world's depth in Minecraft's main depth texture, so that vanilla's rain, snow and
// lightning, drawn over the composite (renderer.client.VanillaOverPass), stop behind
// what the trace shows. Vanilla's depth is reversed, from its own projection (JOML, z toward the
// viewer, clip z = m22 z + m32 and clip w = -z): at a distance d along the view it is
// -m22 + m32 / d, dimensionless with m32 in blocks as d is.

[[vk::binding(0, 0)]] Texture2D<float> frame_depth;

// WeatherDepthPush in native/src/present/present_context.h.
struct WeatherDepthPush {
    uint2 extent;
    float near_plane;
    float clip_a;
    float clip_b;
};
[[vk::push_constant]] ConstantBuffer<WeatherDepthPush> push;

// The vertex shader is output_modes.hlsl's FullscreenVS: uv as the composite samples the ring.
float WeatherDepthPS(float4 position : SV_Position, float2 uv : TEXCOORD0) : SV_Depth {
    const uint2 texel = min(uint2(uv * float2(push.extent)), push.extent - 1u);
    // 1 - near / d (world_rt_frame_generation.comp).
    const float stored = frame_depth.Load(int3(texel, 0));
    const float distance = push.near_plane / max(1.0 - stored, 1.0e-7);
    return saturate(push.clip_a + push.clip_b / distance);
}
