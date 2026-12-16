// The particle sheets the camera sees (GOAL.md G6), in DLSS-RR's
// transparency layer, which Ray Reconstruction upscales and lays over its
// output without denoising (RR §3.4.10); after the guides pass
// (rtxpt/rtxpt_frame.cpp). RTXPT's camera rays leave the sheets out
// (rtxpt_minecraft.hlsl, NextHit), so the guides keep what lies behind a
// sheet, a lava surface under its embers, and no sheet enters that
// surface's history. As the GLSL trace's overlay draws them (world_rt.rgen,
// OVERLAY; world_rt_particles.glsl): along the camera's ray out to its first
// hit, the nearest sheets' texels that pass vanilla's alpha test, as many as
// Spectra's Overlap keeps, blended nearer over farther as vanilla's
// translucent particles blend. Each texel shows its albedo times the light
// the particle light pass found at its particle (world_rt.rgen,
// PARTICLE_LIGHT) and the lightmap's floor, and its glow as the bridge gives
// a particle's (path_tracer_surface_bridge_minecraft.hlsli), the texels its
// specular map marks alone where the map marks some; each fogged by
// Minecraft's fog at its own distance, as the guides pass fogs the radiance
// under it at its own, but for the edge of the chunks in view, which no
// particle reaches. In cd/m^2 as the radiance, premultiplied. The layer's
// motion is its nearest sheet's, elsewhere the pixel's own
// (pInTransparencyLayerMvecs).
// - The rays meet the sheets' own TLAS of one instance
//   (frame/world_rt_particles.h), so a ray that passes them all ends at a box.
// - Only the 8x8 tiles that show a sheet, or showed one when last drawn, are
//   written: a tile's word (u_SheetTiles) says whether it shows one. The rest
//   of the layer stays as the frame that last showed a sheet there left it,
//   cleared.
// - g_MiniConst.params1.x is 0 for a frame without sheets: the pass then
//   only clears the tiles that showed some.

#include "PathTracer/Config.h"
#include "minecraft_bindings.hlsli"
#include "minecraft_camera.hlsli"
#include "minecraft_material.hlsli"
#include "minecraft_fog.hlsli"
#include "minecraft_water.hlsli"

RaytracingAccelerationStructure                     t_SheetsBVH             : register(t26);
RWTexture2D<float4>                                 u_Transparency          : register(u80);
RWTexture2D<float2>                                 u_TransparencyMotion    : register(u81);
RWByteAddressBuffer                                 u_SheetTiles            : register(u82);

#define SHEETS_GROUP_SIZE 8

// The most sheets a pixel keeps (world_rt_particles.glsl, kSheetLayers).
static const int kSheetLayers = 8;
// Vanilla's particle shaders discard a texel whose alpha, times the
// vertex's, is below 0.1.
static const float kSheetAlphaCutoff = 26.0 / 255.0;
// How far a camera ray that meets no surface looks for sheets: the GLSL
// trace's sky distance.
static const float kSheetReach = 65504.0;

// The light a particle quad scatters per unit albedo (cd/m^2), which the
// particle light pass leaves 32 bytes into its record
// (frame::WorldRtParticleQuadGpuData).
float3 SheetLight(SectionHitEntry row, int quad)
{
    return vk::RawBufferLoad<float4>(SectionEmittersAddress(row) + uint64_t(quad) * 48u + 32u, 16).rgb;
}

// The LabPBR emission of a particle's specular map at uv, 0-1
// (world_rt_particles.glsl, particleMapEmission): alpha 0-254 emits 0% to
// 100%, 255 none; a RADSER2 map's, which only marks, where the material is
// masked alone. Its record (ParticleMap, 32 bytes): the first texel, the
// frame's width and height, the image's width, then its height, frames,
// flags (1 present, 2 RADSER2's).
float SheetMapEmission(SectionHitEntry row, int index, float2 uv, bool masked)
{
    if (index < 0 || index >= row.pbrRecordCount)
        return 0.0;
    const uint64_t record = DeviceAddress(row.pbrRecords) + uint64_t(index) * 32u;
    const int4 frame = vk::RawBufferLoad<int4>(record, 16);
    const int flags = vk::RawBufferLoad<int4>(record + 16u, 16).z;
    if ((flags & 1) == 0 || frame.y <= 0 || frame.z <= 0 || (!masked && (flags & 2) != 0))
        return 0.0;
    const float2 wrapped = clamp(uv, 0.0, 0.999999);
    const int x = clamp(int(floor(wrapped.x * float(frame.y))), 0, frame.y - 1);
    const int y = clamp(int(floor(wrapped.y * float(frame.z))), 0, frame.z - 1);
    const int texel = frame.x + y * frame.w + x;
    if (texel < 0 || texel >= row.pbrPixelCount)
        return 0.0;
    const uint code = vk::RawBufferLoad<uint>(DeviceAddress(row.pbrPixels) + uint64_t(texel) * 4u, 4) >> 24u;
    return code >= 255u ? 0.0 : float(code) / 254.0;
}

// What a sheet shows the camera where its ray meets the quad's triangle at
// the barycentrics, premultiplied by its coverage (cd/m^2); none where
// vanilla's alpha test discards the texel.
float4 SheetTexel(SectionHitEntry row, int quad, int triangleInQuad, float2 barycentrics)
{
    const PackedMaterial material = LoadMaterial(row, quad);
    const float2 uv = HitUv(row, quad, triangleInQuad, barycentrics);
    const HitTexels texels = PoolHitTexels(row, material, uv);
    const float alpha = texels.albedo.a * float(material.color >> 24u) / 255.0;
    if (!texels.albedoPresent || alpha < kSheetAlphaCutoff)
        return 0.0;
    const float3 albedo = saturate(texels.albedo.rgb * MaterialTint(material));
    float3 radiance = albedo * (SheetLight(row, quad) + g_Minecraft.ambientLight.rgb / g_Minecraft.preExposure);
    // A particle's level is fixed-point 8.8 (native/src/frame/world_rt_particles.cpp).
    const float level = clamp(float(material.lightEmission) / 256.0, 0.0, 15.0);
    const bool masked = (material.flagsLayerAlpha & kMaterialFlagEmissionMasked) != 0u;
    const float mapEmission = SheetMapEmission(row, material.specularMapIndex, uv, masked);
    const float luminance = masked ? mapEmission * EmitterLuminance(level)
                                   : max(EmitterLuminance(level), mapEmission * EmitterLuminance(15.0));
    if (luminance > 0.0)
        radiance += EmittedColour(albedo, material.emitterGroup) * (luminance * EmitterBrightness());
    return float4(radiance * alpha, alpha);
}

// A sheet `distance` along the camera's ray in water and Minecraft's fog:
// underwater sheets dim by the water's extinction and gather its haze at their
// distance, then fog toward Minecraft's fog colour by how much air/blindness
// fog hides there, their coverage kept. Laid over what lies behind, each at
// its own distance, medium attenuation and fog compose as one along the ray.
float4 FoggedSheet(float4 layer, uint2 pixelPos, float3 origin, float3 direction, float distance)
{
    if (g_Minecraft.cameraMedium == MINECRAFT_MATERIAL_WATER)
    {
        const WaterMedium water = WaterSegmentMedium(origin, direction, distance);
        const float3 transmittance = exp(-WaterGatheringExtinction(water) * distance);
        const float3 haze = WaterHaze(pixelPos, origin, direction, distance, true, water) / g_Minecraft.preExposure;
        layer.rgb = layer.rgb * transmittance + haze * layer.a;
    }
    const float fog = LinearFogValue(distance, g_Minecraft.fogDistances.x, g_Minecraft.fogDistances.y)
        * g_Minecraft.fogColour.a;
    return float4(lerp(layer.rgb, g_Minecraft.fogColour.rgb * layer.a, fog), layer.a);
}

// One thread per falling event, shared with WaterRainRings. Deposit the
// shutter segment once, before the sheets pass. No camera-ray cell traversal.
// Sheet tile bits 0 and 1 mean previous content and a fresh rain deposit.
[numthreads(8, 8, 1)]
void ProjectRain(uint3 tid : SV_DispatchThreadID)
{
    const int radius = int(g_MiniConst.params1.x);
    if (any(tid.xy > uint(2 * radius))) return;
    const float3 eye = g_Const.ptConsts.camera.PosW;
    const float2 plane = RainPlane(eye) / kRainCell;
    const int2 id = int2(floor(plane)) + int2(tid.xy) - radius;
    const uint seed = RainSeed(id);
    const float clock = RainClock(seed, eye.y);
    const int tick = int(floor(clock)) + int(tid.z) - int(g_MiniConst.params1.y);
    const uint eventId = RainEvent(seed, tick);
    const float probability = RainProbability();
    if (float(eventId & 1023u) >= 1024.0 * probability) return;
    const float dy = (float(tick) - clock) * kRainPitch;
    const float2 xz = (float2(id) - plane + RainOffset(eventId)) * kRainCell - g_Minecraft.rainTilt.xy * dy;
    float3 p = float3(xz.x, dy, xz.y);
    const float distance = length(p);
    const float reach = g_Minecraft.rainInfo.y;
    if (distance < 0.35 || distance >= reach || eye.y + p.y >= g_Minecraft.rainInfo.w) return;
    const float4 clip = mul(float4(p, 0.0), g_Const.view.matWorldToClip);
    // The drop can travel by one shutter plus a rebound below the eye.
    const float pad = 2.0 + kRainSpeed * g_Minecraft.rainInfo.z;
    if (clip.w < -pad || any(abs(clip.xy) > clip.w + abs(float2(
            g_Const.view.matViewToClip[0][0], g_Const.view.matViewToClip[1][1])) * pad)) return;
    float roof;
    if (!RainColumn(eye + p, roof)) return;
    float3 velocity = kRainSpeed * float3(g_Minecraft.rainTilt.x, -1.0, g_Minecraft.rainTilt.y);
    float contactAge = -1.0;
    float shutter = g_Minecraft.rainInfo.z;
    if (eye.y + dy <= roof + 0.2)
    {
        if (eye.y + dy < roof - 2.0) return;
        // The water survey holds the unperturbed level used by the ring.
        const float3 world = eye + p;
        const int2 column = int2(floor(world.xz));
        const uint n = g_Minecraft.waterMap.z;
        const int2 local = column - g_Minecraft.waterWindow.xy;
        if (WaterMapAddress() != 0 && all(local >= 0) && all(local < int(n)))
        {
            const uint4 surface = WaterMapCell(WaterMapAddress(), n, column);
            if (WaterMapCellCurrent(surface, column) && abs(asfloat(surface.z) - roof) < 0.5)
                roof = asfloat(surface.z);
        }
        contactAge = (roof - world.y) / kRainSpeed;
        if (contactAge >= 0.0)
        {
            // A ballistic rebound from the very same point as the wave packet.
            const float vertical = 0.54 + 0.32 * RainOffset(eventId).x;
            if (contactAge >= 2.0 * vertical / 9.81) return;
            const float3 contact = p - velocity * contactAge;
            if (!ReceivesRain(eye + contact)) return;
            const float2 kick = 0.52 * (RainOffset(Hash32(eventId)) - 0.5);
            p = contact + contactAge * float3(kick.x, vertical - 4.905 * contactAge, kick.y);
            velocity = float3(kick.x, vertical - 9.81 * contactAge, kick.y);
            shutter = min(shutter, contactAge);
        }
    }
    const float3 tail = p - velocity * shutter;
    const float4 a = mul(float4(p, 0.0), g_Const.view.matWorldToClip);
    const float4 b = mul(float4(tail, 0.0), g_Const.view.matWorldToClip);
    if (max(a.w, b.w) <= 0.05 || any(min(a.xy - a.w, b.xy - b.w) > 0.015)
        || any(max(a.xy + a.w, b.xy + b.w) < -0.015)) return;
    const float2 scale = g_Const.view.clipToWindowScale;
    const float2 bias = g_Const.view.clipToWindowBias;
    const float2 start = a.xy / max(a.w, 0.05) * scale + bias;
    const float2 end = b.xy / max(b.w, 0.05) * scale + bias;
    const float2 streak = end - start;
    const float lengthSq = dot(streak, streak);
    const float diameter = RainDiameter(eventId) * (contactAge >= 0.0 ? 1.25 : 1.0);
    const float pixels = diameter * abs(scale.y * g_Const.view.matViewToClip[1][1]) / max(a.w, 0.05);
    const float radiusPx = 0.5 * pixels + 0.65;
    const float fade = smoothstep(0.35, 0.85, distance) * (1.0 - smoothstep(0.8 * reach, reach, distance));
    // Integrated projected disk area per unit streak length. Multiplicity
    // represents unresolved drops drawn from the same diameter distribution.
    const float rate = asfloat(g_Minecraft.rainMap.w);
    const float multiplicity = contactAge >= 0.0 ? 1.0 : (rate / max(probability, 1e-6)) * 0.48;
    const float weight = fade * multiplicity * (0.785398 * pixels * pixels)
        / (max(length(streak), radiusPx) * radiusPx);
    const int2 size = int2(g_Const.ptConsts.imageWidth, g_Const.ptConsts.imageHeight);
    const uint2 tiles = (uint2(size) + 7u) / 8u;
    const bool vertical = abs(streak.y) >= abs(streak.x);
    const float2 q = vertical ? start.yx : start;
    const float2 v = vertical ? streak.yx : streak;
    const int2 bounds = vertical ? size.yx : size;
    const int first = max(0, int(floor(min(q.x, q.x + v.x) - radiusPx)));
    const int last = min(bounds.x - 1, int(floor(max(q.x, q.x + v.x) + radiusPx)));
    const float inv = abs(v.x) > 1e-5 ? 1.0 / v.x : 0.0;
    const float invLengthSq = 1.0 / max(lengthSq, 1e-8);
    DenoisingLayersContext layers = DenoisingLayersContext::make(u_DenoisingLayersHeader,
        u_DenoisingLayersBuffer, u_StableRadiance, g_Const.ptConsts);
    for (int i = first; i <= last; ++i)
    {
        const float mid = q.y + v.y * saturate((float(i) + 0.5 - q.x) * inv);
        const int lo = max(0, int(floor(mid - 1.415 * radiusPx)));
        const int hi = min(bounds.y - 1, int(floor(mid + 1.415 * radiusPx)));
        for (int j = lo; j <= hi; ++j)
        {
            const uint2 pixel = vertical ? uint2(j, i) : uint2(i, j);
            const float2 diff = float2(pixel) + 0.5 - start;
            const float f = saturate(dot(diff, streak) * invLengthSq);
            const float d = length(diff - f * streak);
            if (d >= radiusPx) continue;
            const float at = length(lerp(p, tail, f));
            if (at >= layers.LoadFirstHitRayLength(pixel)) continue;
            const float alpha = min(0.98, weight * (1.0 - smoothstep(0.0, radiusPx, d)));
            const uint optical = uint(round(-log(1.0 - alpha) * 65536.0));
            if (optical == 0) continue;
            const uint tile = (pixel.y >> 3) * tiles.x + (pixel.x >> 3);
            const uint address = 4 * tiles.x * tiles.y + 8 * (pixel.y * uint(size.x) + pixel.x);
            uint previous;
            u_SheetTiles.InterlockedOr(4 * tile, 2u, previous);
            u_SheetTiles.InterlockedAdd(address, optical, previous);
            u_SheetTiles.InterlockedMax(address + 4, (min(optical, 65535u) << 16) | f32tof16(contactAge < 0.0 ? at : -at), previous);
        }
    }
}

groupshared uint gs_TileShows;
groupshared uint gs_TileShowed;

[numthreads(SHEETS_GROUP_SIZE, SHEETS_GROUP_SIZE, 1)]
void DrawParticleSheets(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID,
    uint groupIndex : SV_GroupIndex)
{
    const uint2 pixelPos = dispatchThreadID.xy;
    const uint2 size = uint2(g_Const.ptConsts.imageWidth, g_Const.ptConsts.imageHeight);
    const bool inImage = all(pixelPos < size);
    const uint tilesX = (size.x + SHEETS_GROUP_SIZE - 1u) / SHEETS_GROUP_SIZE;
    const uint tileAddress = (groupID.y * tilesX + groupID.x) * 4u;
    if (groupIndex == 0u)
    {
        gs_TileShowed = u_SheetTiles.Load(tileAddress);
        gs_TileShows = (gs_TileShowed >> 1) & 1u;
    }
    GroupMemoryBarrierWithGroupSync();

    float4 overlay = 0.0;
    float3 nearestOffset = 0.0;
    float3 nearestMotion = 0.0;
    bool sheetShown = false;
    SectionHitEntry row;
    if (inImage && g_MiniConst.params1.x != 0u && LoadSectionRow(t_SectionTable, kParticleSheetCustomIndex, row))
    {
        const Ray cameraRay = MinecraftCameraRay(g_Const.ptConsts.camera, pixelPos, g_Const.ptConsts.camera.Jitter);
        RayDesc ray;
        ray.Origin = cameraRay.origin;
        ray.Direction = cameraRay.dir;
        ray.TMin = 0.0;
        ray.TMax = kSheetReach;
        // How far the camera's ray reaches before the first surface it
        // meets, read where it meets a sheet at all: most rays pass every
        // sheet's box.
        float reach = -1.0;
        // The nearest that show, as many as are kept, nearest first.
        const int kept = clamp(int(g_Minecraft.sheetLayers), 1, kSheetLayers);
        float depths[kSheetLayers];
        float4 layers[kSheetLayers];
        int quads[kSheetLayers];
        for (int index = 0; index < kSheetLayers; ++index)
        {
            depths[index] = 0.0;
            layers[index] = 0.0;
            quads[index] = 0;
        }
        int count = 0;
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        query.TraceRayInline(t_SheetsBVH, RAY_FLAG_NONE, 0xff, ray);
        while (query.Proceed())
        {
            if (reach < 0.0)
            {
                DenoisingLayersContext denoisingLayers = DenoisingLayersContext::make(u_DenoisingLayersHeader,
                    u_DenoisingLayersBuffer, u_StableRadiance, g_Const.ptConsts);
                reach = min(denoisingLayers.LoadFirstHitRayLength(pixelPos), kSheetReach);
            }
            const int primitive = int(query.CandidatePrimitiveIndex());
            const int quad = primitive / 2;
            const float t = query.CandidateTriangleRayT();
            if (t >= reach || quad >= row.quadCount || (count == kept && t >= depths[kept - 1]))
                continue;
            const float4 layer = SheetTexel(row, quad, primitive & 1, query.CandidateTriangleBarycentrics());
            if (!(layer.a > 0.0))
                continue;
            int at = min(count, kept - 1);
            while (at > 0 && depths[at - 1] > t)
            {
                depths[at] = depths[at - 1];
                layers[at] = layers[at - 1];
                quads[at] = quads[at - 1];
                --at;
            }
            depths[at] = t;
            layers[at] = layer;
            quads[at] = quad;
            count = min(count + 1, kept);
        }
        // Laid far to near.
        for (int part = count - 1; part >= 0; --part)
        {
            const float4 layer = FoggedSheet(layers[part], pixelPos, ray.Origin, ray.Direction, depths[part]);
            const float alpha = saturate(layer.a);
            overlay = float4(layer.rgb + (1.0 - alpha) * overlay.rgb, alpha + (1.0 - alpha) * overlay.a);
        }
        if (count > 0)
        {
            sheetShown = true;
            nearestOffset = ray.Direction * depths[0];
            nearestMotion = ParticleQuadMotion(row, quads[0]);
        }
        if (any(!isfinite(overlay)))
        {
            overlay = 0.0;
            sheetShown = false;
        }
    }
    if (sheetShown)
        InterlockedOr(gs_TileShows, 1u);
    GroupMemoryBarrierWithGroupSync();

    if (inImage && (gs_TileShows | gs_TileShowed) != 0u)
    {
        // RR §3.4.6's convention: where the content was in the last frame,
        // less where it is now, in render pixels.
        u_Transparency[pixelPos] = overlay;
        u_TransparencyMotion[pixelPos] = sheetShown
            ? MinecraftMotionVector(nearestOffset, nearestMotion, false)
            : u_MotionVectors[pixelPos];
    }
    if (groupIndex == 0u && gs_TileShows != gs_TileShowed)
        u_SheetTiles.Store(tileAddress, gs_TileShows);
}
