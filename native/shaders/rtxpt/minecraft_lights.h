// Minecraft's emitters as NEE-AT's triangle lights (minecraft_emitters.hlsl):
// shared by HLSL and the host (native/src/rtxpt/lights_baker.cpp), which
// includes RTXPT's headers before it for donut::math's types.

#ifndef MINECRAFT_LIGHTS_H
#define MINECRAFT_LIGHTS_H

// One group of BakeMinecraftEmitters, as RTXPT's EmissiveTrianglesProcTask
// (Libraries/NEE-AT/NEEATBaker.hlsli) is of BakeEmissiveTriangles: up to
// LLB_MAX_TRIANGLES_PER_TASK of a section table row's triangle lights, two
// per emitter, read from LightsBaker's scratch buffer.
struct MinecraftEmitterTask
{
    // The device address of the row's emitters (GpuSectionEmitter[]).
    uint2 Emitters;
    // The row's TLAS instance custom index.
    uint Row;
    // The task's triangles of the row, two per emitter in its order.
    uint TriangleIndexFrom;
    uint TriangleIndexTo;
    // The light index of the task's first triangle this frame and the last,
    // and of its first cluster, or NEEAT_INVALID_LIGHT_INDEX.
    uint DestinationBufferOffset;
    uint HistoricBufferOffset;
    uint ClusterBufferOffset;
    uint HistoricClusterBufferOffset;
};

// A task's Row with its high bit set takes the row's merged lights
// (scene/emitter_merge.h), and the row's light base in u_EmitterLightBases
// then has its high bit set too: light indices end below NEEAT_MAX_LIGHTS.
#define MINECRAFT_EMITTER_TASK_MERGED 0x80000000u
#define MINECRAFT_EMITTER_LIGHTS_MERGED 0x80000000u

// A triangle light of a masked emitter (kWorldRtFlagEmissionMasked), whose
// cells NEE draws it by (minecraft_nee.hlsli, SampleMaskedEmitter): a bit of
// its ColorTypeAndFlags that RTXPT reads only of a shaped light, and in its
// extended record the cells' device address (IesProfileIndex low,
// PrimaryAxis high) and, in CosConeAngleAndSoftness, which of the emitter's
// triangles it is (bit 0) and whether its edges run from its corners in
// the other order (bit 1).
#define MINECRAFT_MASKED_EMITTER_LIGHT (1u << 29)
#define MINECRAFT_MASKED_SECOND_TRIANGLE 1u
#define MINECRAFT_MASKED_EDGES_SWAPPED 2u

#endif // MINECRAFT_LIGHTS_H
