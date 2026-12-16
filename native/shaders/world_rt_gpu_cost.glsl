// Dev builds only (RADSER2_GPU_COST; native/src/diag/gpu_cost.h): the time
// (the device's clock, ns on NVIDIA, as the path tracer's passes read it) a
// pixel's work takes in a pass of the clouds over the view, added with
// a count to its cell: cameraHistory.gpuCost holds the cells' device address
// (xy) and the render's width and height (z's low and high halves, 0 for
// none). Each pixel's cell of a pass is written by one thread a frame, and the
// frames' passes lie behind barriers, so no add is lost.
#ifndef WORLD_RT_GPU_COST_GLSL
#define WORLD_RT_GPU_COST_GLSL

#if RADSER2_GPU_COST
#extension GL_EXT_shader_realtime_clock : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

// The passes' cells, in diag/gpu_cost.h's order.
const uint kGpuCostCloudsMarch = 3u;
const uint kGpuCostCloudsView = 4u;

layout(buffer_reference, std430, buffer_reference_align = 8) buffer GpuCostCells {
    vec2 cells[];
};

uvec2 gpuCostClock() {
    return clockRealtime2x32EXT();
}

// The low words alone: a pixel's work takes far less than 2^32 ns.
void gpuCostAdd(uvec2 pixel, uint pass, uvec2 start) {
    const uvec2 end = clockRealtime2x32EXT();
    const uvec4 cost = cameraHistory.gpuCost;
    const uint width = cost.z & 0xFFFFu;
    const uint height = cost.z >> 16;
    if (cost.z == 0u || pixel.x >= width || pixel.y >= height) {
        return;
    }
    GpuCostCells cells = GpuCostCells(cost.xy);
    cells.cells[(pass * height + pixel.y) * width + pixel.x] += vec2(float(end.x - start.x), 1.0);
}
#endif

#endif
