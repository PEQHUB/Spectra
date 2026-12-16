// The water's surface about the camera (minecraft_water_surface.hlsl,
// rtxpt/water_surface.h): what its passes share with the host, which includes
// RTXPT's SampleConstantBuffer.h before it for donut::math's types.

#ifndef MINECRAFT_WATER_SURFACE_H
#define MINECRAFT_WATER_SURFACE_H

struct WaterSurfacePush
{
    // x: the mesh's quads along a side; y: the map's columns along a side;
    // z: the heights' texels along a side (minecraft_water_waves.h,
    // WATER_WAVE_SIZE); w: the columns about the mesh (a side).
    uint4 shape;
    // The mesh's vertices this frame (xy) and where each was the frame
    // before (zw): device addresses as low and high words.
    uint4 mesh;
    // The columns' buffer (xy) and the longest cascade's heights this frame
    // (zw; rtxpt/water_wave_field.h).
    uint4 buffers;
    // The water map (xy) and the longest cascade's heights the frame before
    // (zw).
    uint4 map;
    // The mesh's first vertex, in steps (xy), and the map's first column
    // (zw).
    int4 meshWindow;
    // The first column under the mesh the columns' buffer holds (xy).
    int4 columnWindow;
    // The mesh's step (m); the width (m) over which the waves fade toward a
    // column that is not open, still water; the inverse of the longest
    // cascade's tile (1/m); the width (m) over which they fade toward the
    // mesh's edge.
    float4 params;
    // Where the mesh's first vertex lies in the longest cascade's tile (xy,
    // m); zw 0.
    float4 field;
};

#endif // MINECRAFT_WATER_SURFACE_H
