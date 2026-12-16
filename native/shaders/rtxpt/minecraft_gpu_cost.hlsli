// Dev builds only (RADSER2_GPU_COST; native/src/diag/gpu_cost.h): the time
// (the device's clock, ns on NVIDIA: one clock for every SM, as a thread
// reordered by SER may end on another SM than it began, whose own cycle
// counter would not be comparable) a pixel's work takes in a pass of the path
// tracer, added with a count
// to its cell: g_Minecraft.diagnostics holds the cells' device address (low
// and high words, y and z) and the render's width and height (w's low and high
// halves, 0 for none). Each pixel's cell of a pass is written by one thread a
// frame, and the frames' passes lie behind barriers, so no add is lost.

#ifndef MINECRAFT_GPU_COST_HLSLI
#define MINECRAFT_GPU_COST_HLSLI

#if RADSER2_GPU_COST

// The passes' cells, in diag/gpu_cost.h's order.
#define MINECRAFT_GPU_COST_BUILD 0u
#define MINECRAFT_GPU_COST_FILL  1u
#define MINECRAFT_GPU_COST_SHARC 2u

uint64_t MinecraftGpuCostClock()
{
    return vk::ReadClock(vk::DeviceScope);
}

void MinecraftGpuCostAdd(uint2 pixel, uint pass, uint64_t start)
{
    const uint64_t end = vk::ReadClock(vk::DeviceScope);
    const uint4 diagnostics = g_Minecraft.diagnostics;
    const uint width = diagnostics.w & 0xFFFFu;
    const uint height = diagnostics.w >> 16;
    if (diagnostics.w == 0u || pixel.x >= width || pixel.y >= height)
        return;
    const uint64_t cell = ((uint64_t(diagnostics.z) << 32) | uint64_t(diagnostics.y))
        + 8ull * ((uint64_t(pass) * height + pixel.y) * width + pixel.x);
    float2 value = vk::RawBufferLoad<float2>(cell, 8);
    value += float2(float(end - start), 1.0);
    vk::RawBufferStore<float2>(cell, value, 8);
}

#endif // RADSER2_GPU_COST

#endif // MINECRAFT_GPU_COST_HLSLI
