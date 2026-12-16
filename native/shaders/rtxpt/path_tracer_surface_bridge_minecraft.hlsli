/*
* Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
*
* NVIDIA CORPORATION and its licensors retain all intellectual property
* and proprietary rights in and to this software, related documentation
* and any modifications thereto.  Any use, reproduction, disclosure or
* distribution of this software and related documentation without an express
* license agreement from NVIDIA CORPORATION is strictly prohibited.
*
* This software contains source code provided by NVIDIA Corporation.
* Modified for RADSER2: the Minecraft bridge.
*/

// Minecraft's surface bridge (PathTracerSurfaceBridge.hlsli): the surface a
// path ray hit, as RTXPT's ShadingData and StandardBSDF. The HLSL twin of
// world_rt.rchit, after RTXPT's Donut surface bridge
// (PathTracerSurfaceBridgeDonut.hlsli). Water and the see-through texels of
// translucent blocks are smooth dielectrics, each kind one medium
// (minecraft_constants.h), water's surface under the wind's waves; every
// other face is opaque. Bridge::loadSurface
// runs in the closest-hit shader alone (PathTracer::HandleHit), so it reads
// the hit's instance through the ray tracing intrinsics.

#ifndef PATH_TRACER_SURFACE_BRIDGE_MINECRAFT_HLSLI
#define PATH_TRACER_SURFACE_BRIDGE_MINECRAFT_HLSLI

#include "PathTracerSurfaceBridge.hlsli"
#include "path_tracer_bridge_minecraft.hlsli"
#include "minecraft_lights.h"
#include "minecraft_water.hlsli"

// A surface that returns nothing: a hit whose records cannot be read (an
// upload not yet visible) ends its path.
PathTracer::Surface AbsorbingSurface(float3 posW, float3 rayDir)
{
    ShadingData shadingData = ShadingData::make();
    shadingData.posW = posW;
    shadingData.V = -rayDir;
    shadingData.N = -rayDir;
    shadingData.faceNCorrected = -rayDir;
    shadingData.frontFacing = true;
    shadingData.SetGeometryNormalAndShadowTerminatorK(-rayDir, 0.0);
    shadingData.ComputeTangentSpace(true);
    shadingData.SetMaterialIDAndPosErrorScale(MINECRAFT_MATERIAL_OPAQUE, max(abs(posW.x), max(abs(posW.y), abs(posW.z))));
    shadingData.SetIoR(1.0, 1.0);
    const StandardBSDF bsdf = StandardBSDF::make(StandardBSDFData::make(0, 0, 1, 0, 0, 0, 0));
    return PathTracer::Surface::make(shadingData, bsdf, NEEAT_INVALID_LIGHT_INDEX, NEEAT_INVALID_LIGHT_INDEX);
}

// The triangle light of NEE-AT a hit at posW, at barycentrics b of its
// triangle of the row's quad, is: two per emitter after the row's first
// (minecraft_emitters.hlsl), one emitter a quad; or NEEAT_INVALID_LIGHT_INDEX
// where NEE-AT draws none, and the hit's emission then counts in full
// (MinecraftBSDFMISForEmissiveTriangle). A masked emitter's lights draw only
// its cells, so a hit outside them (a coarser mip's glow) is on none. A row
// drawn by its merged lights takes the rectangle holding the hit's emitter
// (minecraft_emitters.hlsl, MINECRAFT_EMITTER_LIGHTS_MERGED), which a masked
// emitter is alone.
uint EmitterLightIndex(SectionHitEntry row, int customIndex, int quad, int triangleInQuad, float3 posW, float2 b)
{
    uint rows;
    t_EmitterLightBases.GetDimensions(rows);
    if (customIndex < 0 || uint(customIndex) >= rows || row.emitterCount <= 0)
        return NEEAT_INVALID_LIGHT_INDEX;
    const uint lightBase = t_EmitterLightBases[customIndex];
    if (lightBase == NEEAT_INVALID_LIGHT_INDEX)
        return NEEAT_INVALID_LIGHT_INDEX;
    const bool merged = (lightBase & MINECRAFT_EMITTER_LIGHTS_MERGED) != 0u;
    const uint base = lightBase & ~MINECRAFT_EMITTER_LIGHTS_MERGED;
    // The quad's first emitter: they are in the order of their quads.
    const uint64_t emitters = SectionEmittersAddress(row);
    const uint count = uint(row.emitterCount);
    uint low = 0;
    uint high = count;
    while (low < high)
    {
        const uint middle = (low + high) / 2;
        if (SectionEmitterQuad(emitters, middle) < quad)
            low = middle + 1;
        else
            high = middle;
    }
    if (low >= count || SectionEmitterQuad(emitters, low) != quad)
        return NEEAT_INVALID_LIGHT_INDEX;
    const SectionEmitter emitter = LoadSectionEmitter(emitters, low);
    if ((uint(emitter.material.x) & kMaterialFlagEmissionMasked) != 0u)
    {
        if (!InEmitterCells(LoadEmitterCells(emitters + uint64_t(uint(emitter.merge.z)), uint(triangleInQuad)), b))
            return NEEAT_INVALID_LIGHT_INDEX;
        return base + 2u * (merged ? uint(emitter.merge.y) : low) + uint(triangleInQuad);
    }
    if (!merged)
        return base + 2u * low + uint(triangleInQuad);
    const uint light = uint(emitter.merge.y);
    const SectionEmitter shape = LoadSectionEmitter(emitters + uint64_t(uint(emitter.merge.x)), light);
    const float3 origin = shape.centerArea.xyz + shape.corners[0].xyz;
    const float3 alongS = shape.corners[1].xyz - shape.corners[0].xyz;
    const float3 alongT = shape.corners[3].xyz - shape.corners[0].xyz;
    const float3 normal = cross(alongS, alongT);
    const float normalLengthSq = dot(normal, normal);
    if (!(normalLengthSq > 0.0))
        return NEEAT_INVALID_LIGHT_INDEX;
    const float3 offset = posW - origin;
    const float s = dot(cross(offset, alongT), normal) / normalLengthSq;
    const float t = dot(cross(alongS, offset), normal) / normalLengthSq;
    const float slack = 1.0e-4;
    if (s >= -slack && s <= 1.0 + slack && t >= -slack && t <= 1.0 + slack)
        return base + 2u * light + (s >= t ? 0u : 1u);
    return NEEAT_INVALID_LIGHT_INDEX;
}

// A hit on the water's surface about the camera (minecraft_water.hlsli,
// rtxpt/water_surface.h): water as the top faces it covers are, at the
// mesh's point, which the waves move, and moving as the mesh did since the
// frame before. Its shading takes the waves as a level face does: the long
// ones the mesh follows at its own scale, and what is finer.
PathTracer::Surface WaterSurfaceHit(const uint triangleIndex, const float2 barycentrics, const float3 rayDir,
    const RayCone rayCone)
{
    float3 p[3];
    float3 before[3];
    WaterSurfaceTriangle(triangleIndex, p, before);
    const float3 posW = p[0] + (p[1] - p[0]) * barycentrics.x + (p[2] - p[0]) * barycentrics.y;
    const float3 lastW = before[0] + (before[1] - before[0]) * barycentrics.x + (before[2] - before[0]) * barycentrics.y;
    const float3 normal = cross(p[1] - p[0], p[2] - p[0]);
    const float3 windingNormal = dot(normal, normal) > 0.0 ? normalize(normal) : float3(0.0, 1.0, 0.0);
    const bool frontFacing = dot(windingNormal, rayDir) < 0.0;
    const float3 faceNormal = frontFacing ? windingNormal : -windingNormal;
    const float3 level = float3(0.0, frontFacing ? 1.0 : -1.0, 0.0);
    // The footprint's geometric mean: the cone's width across the ray and
    // that over the cosine along it, as the water's own faces take it.
    const float footprint = rayCone.getWidth() * g_Minecraft.waveFootprint.x * rsqrt(max(abs(rayDir.y), 0.04));
    const float3 shadingNormal =
        WaterShadingNormal(WaterLevelPoint(posW, rayDir), level, float3(0.0, 1.0, 0.0), -rayDir, 0.0, 0.0, 0.0, footprint);
    const lpfloat3 diffuse = 0;
    const lpfloat roughness = 0;
    const lpfloat specularTransmission = 1;

    ShadingData shadingData = ShadingData::make();
    shadingData.posW = posW;
    shadingData.toPrevPosW = lastW - posW;
    shadingData.V = -rayDir;
    shadingData.N = shadingNormal;
    shadingData.faceNCorrected = faceNormal;
    shadingData.frontFacing = frontFacing;
    shadingData.SetGeometryNormalAndShadowTerminatorK(faceNormal, 0.0);
    shadingData.SetTangentW(float4(0.0, 0.0, 0.0, 0.0));
    shadingData.AdjustShadingNormalAndComputeTangentSpace(true, false);
    shadingData.SetMaterialIDAndPosErrorScale(MINECRAFT_MATERIAL_WATER, max(abs(posW.x), max(abs(posW.y), abs(posW.z))));
    shadingData.shadingFlags = ShadingFlags::make();
    shadingData.shadingFlags.setNestedPriority(1);
    shadingData.shadingFlags.setThinSurface(false);
    shadingData.shadingFlags.setPSDExclude(false);
    shadingData.shadingFlags.setPSDDominantDeltaLobeP1(0);
    shadingData.shadingFlags.setPSDBlockMotionVectorsAtSurface(false);
    shadingData.shadingFlags.setActiveLobes((uint)LobeType::All);
    shadingData.SetIoR(1.0, kWaterIor);
    const lpfloat3 specular = 0;
    const lpfloat metallic = 0;
    const lpfloat3 transmission = 1;
    const StandardBSDF bsdf =
        StandardBSDF::make(StandardBSDFData::make(diffuse, specular, roughness, metallic, transmission, 0, specularTransmission));
    return PathTracer::Surface::make(shadingData, bsdf, NEEAT_INVALID_LIGHT_INDEX, NEEAT_INVALID_LIGHT_INDEX);
}

PathTracer::Surface Bridge::loadSurface(const uint instanceIndex, const uint geometryIndex, const uint triangleIndex, const float2 barycentrics,
    const float3 rayDir, const RayCone rayCone, const int pathVertexIndex, const uint2 pixelPos, DebugContext debug)
{
    g_HitRelief = EmptyReliefHitContext();
    int customIndex = int(InstanceID());
    if (customIndex == kWaterSurfaceCustomIndex)
        return WaterSurfaceHit(triangleIndex, barycentrics, rayDir, rayCone);
    const float3x3 toWorld = (float3x3)ObjectToWorld3x4();
    SectionHitEntry row;
    if (!LoadSectionRow(t_SectionTable, customIndex, row))
        return AbsorbingSurface(WorldRayOrigin() + WorldRayDirection() * RayTCurrent(), rayDir);
    // A hit on a carved face (the BLAS's shells, rtxpt/relief_surface.h)
    // stands for a point of the flat face whose texture it shows: that face's
    // quad, the quad's triangle and the barycentrics on it, whose materials,
    // texture, texture axes and lights it takes. The carving gives the
    // position and the geometric normal; its attributes carry the direction
    // its surface faces and the plane (ReliefIntersection).
    const bool displaced = HitKind() == kReliefHitKind && DisplacedRow(row);
    DisplacedHit displacedHit = (DisplacedHit)0;
    int quad = int(triangleIndex) / 2;
    int triangleInQuad = int(triangleIndex) & 1;
    float2 faceBarycentrics = barycentrics;
    if (displaced)
    {
        if (!LoadReliefHit(row, triangleIndex, asuint(barycentrics.x), barycentrics.y,
                ObjectRayOrigin() + ObjectRayDirection() * RayTCurrent(), MinecraftReliefView().depthUnit,
                displacedHit)
            || !ReliefFlatPoint(row, displacedHit))
            return AbsorbingSurface(WorldRayOrigin() + WorldRayDirection() * RayTCurrent(), rayDir);
        quad = displacedHit.quad;
        triangleInQuad = displacedHit.flatTriangle;
        faceBarycentrics = displacedHit.barycentrics;
    }
    if (quad < 0 || quad >= row.quadCount)
        return AbsorbingSurface(WorldRayOrigin() + WorldRayDirection() * RayTCurrent(), rayDir);
    PackedMaterial material = LoadMaterial(row, quad);
    // A layer and the opaque quad under it are one surface (kMaterialFlagLayer),
    // their corners one over the other (the mesher binds them so): the
    // heights and the texture's axes are the under quad's, the texel the
    // layer's where it is opaque and the under quad's elsewhere, each read at
    // its own UV of the one point (LayerUv). Rays meet the layer, or a
    // carving's rectangle that names the quad under it.
    int underQuad = quad;
    int layerQuad = -1;
    if ((material.flagsLayerAlpha & kMaterialFlagLayer) != 0u && quad > 0)
    {
        underQuad = quad - 1;
        layerQuad = quad;
    }
    else if (displaced && quad + 1 < row.quadCount
        && (LoadMaterial(row, quad + 1).flagsLayerAlpha & kMaterialFlagLayer) != 0u)
        layerQuad = quad + 1;
    const bool layered = layerQuad >= 0;
    PackedMaterial underMaterial = material;
    PackedMaterial layerMaterial = material;
    if (layered)
    {
        underMaterial = LoadMaterial(row, underQuad);
        layerMaterial = LoadMaterial(row, layerQuad);
    }
    const float2 uv = HitUv(row, underQuad, triangleInQuad, faceBarycentrics);
    float2 t0;
    float2 t1;
    float2 t2;
    TriangleCornerUvs(row, underQuad, triangleInQuad, t0, t1, t2);

    // The face's own triangle, whose positions give the texture's axes and
    // footprint: the struck one's as rays met it, or a carved block's flat
    // face's.
    float3 p0;
    float3 p1;
    float3 p2;
    const bool havePositions = displaced ? TrianglePositions(row, quad * 2 + triangleInQuad, p0, p1, p2)
        : HitTrianglePositions(row, quad * 2 + triangleInQuad, p0, p1, p2);
    // The triangle's own normal: the face a quad's model element names is
    // axis-aligned even where the element is rotated. Its position is the
    // triangle's at the barycentrics, carried to world space, which holds
    // the hit on its plane better than the ray's origin and distance do. On a
    // carved block's surface the plane is the struck rectangle's, which its
    // record holds.
    const bool haveHit = havePositions || displaced;
    float3 objectNormal = displaced ? displacedHit.normal
        : (havePositions ? cross(p1 - p0, p2 - p0) : float3(0.0, 0.0, 0.0));
    float3 posW;
    float posErrorScale;
    if (haveHit && dot(objectNormal, objectNormal) > 0.0)
    {
        const float3 objectPosition = displaced ? displacedHit.position
            : p0 + (p1 - p0) * barycentrics.x + (p2 - p0) * barycentrics.y;
        posW = mul(ObjectToWorld3x4(), float4(objectPosition, 1.0));
        // posW's fp32 error scale for ComputeRayOrigin (as the Donut bridge
        // takes it): the larger of |posW| and the triangle's extent through
        // the instance's linear part.
        const float3 objectExtent = displaced ? abs(objectPosition) + 1.0 : max(abs(p0), max(abs(p1), abs(p2)));
        const float3 extentW = mul(abs(toWorld), objectExtent);
        posErrorScale = max(max(abs(posW.x), max(abs(posW.y), abs(posW.z))), max(extentW.x, max(extentW.y, extentW.z)));
    }
    else
    {
        const int quadDirection = MaterialQuadDirection(material);
        objectNormal = NormalFromDirectionCode(quadDirection > 0 ? quadDirection : MaterialSourceFace(material));
        posW = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
        posErrorScale = max(abs(posW.x), max(abs(posW.y), abs(posW.z)));
    }
    // To world space by the inverse transpose of the instance's object to
    // world matrix. It points to the side the triangle's corners wind
    // counter-clockwise from: a face's outside, an emitter's front, the air
    // above a water surface (native/src/mesh/section_fluid_mesher.cpp).
    const float3 windingNormal = normalize(mul(objectNormal, (float3x3)WorldToObject3x4()));
    // A carving is met only where a ray goes into its solid, on a smooth
    // surface's slope too, where the ray may be on its way out of the face.
    const bool frontFacing = displaced || dot(windingNormal, rayDir) < 0.0;
    const float3 faceNormal = frontFacing ? windingNormal : -windingNormal;
    // What the face's texture is laid on: the flat face's normal, which is the
    // geometric one except on a carving's walls.
    float3 surfaceNormal = faceNormal;
    if (displaced && havePositions)
    {
        const float3 flatNormal = cross(p1 - p0, p2 - p0);
        if (dot(flatNormal, flatNormal) > 0.0)
        {
            const float3 flatWinding = normalize(mul(flatNormal, (float3x3)WorldToObject3x4()));
            surfaceNormal = frontFacing ? flatWinding : -flatWinding;
        }
    }

    float3 shadingNormal = surfaceNormal;
    float4 tangent = float4(0.0, 0.0, 0.0, 0.0);
    uint materialID = MINECRAFT_MATERIAL_OPAQUE;
    float interiorIoR = 1.5;
    lpfloat3 diffuse = 0;
    lpfloat3 specular = 0;
    lpfloat roughness = 0;
    lpfloat metallic = 0;
    lpfloat3 transmission = 0;
    lpfloat diffuseTransmission = 0;
    lpfloat specularTransmission = 0;
    bool thinParticle = false;
    float3 emission = 0.0;
    float3 ambient = 0.0;

    const int fluidKind = material.fluidKind & kMaterialFluidKindMask;
    if (fluidKind == kMaterialFluidWater)
    {
        // Water is a smooth dielectric of its own, coloured by the medium
        // under it, its biome's where it lies (minecraft_water.hlsli,
        // WaterMediumAt): its texture says none of that and is not read. Its surface is the wind's waves, as
        // much of them as its body of water keeps, averaged over the ray's
        // footprint, the frame's own pixel whatever the upscale or the
        // textures' bias (MinecraftConstants.waveFootprint; minecraft_water.hlsli); a top
        // or bottom keeps its surface's slope and carries the waves the way
        // it flows, and a side runs them down as much as its water falls,
        // all of which its quad holds at its corners
        // (scene/world_rt_material_layout.h; WaterSurfaceSlope,
        // WaterSurfaceFlow, WaterSurfaceFall).
        materialID = MINECRAFT_MATERIAL_WATER;
        interiorIoR = kWaterIor;
        transmission = 1;
        specularTransmission = 1;
        const bool top = abs(faceNormal.y) >= 0.5;
        const float2 surfaceSlope = top ? WaterSurfaceSlope(row, quad, triangleInQuad, faceBarycentrics) : 0.0;
        const float2 flow = top ? WaterSurfaceFlow(material, triangleInQuad, faceBarycentrics) : 0.0;
        const float fall = top ? 0.0 : WaterSurfaceFall(material, triangleInQuad, faceBarycentrics);
        const float footprint = rayCone.getWidth() * g_Minecraft.waveFootprint.x * rsqrt(max(abs(dot(rayDir, faceNormal)), 0.04));
        shadingNormal = WaterShadingNormal(posW, faceNormal, windingNormal, -rayDir, surfaceSlope, flow, fall, footprint);
    }
    else
    {
        // The ray's cone at the hit (RTXPT's, Akenine-Moller et al. 2021),
        // narrowed by the textures' level of detail bias while Ray
        // Reconstruction upscales the frame, and its footprint on the
        // triangle taken in world space without the instance's translation.
        float2 du = 0.0;
        float2 dv = 0.0;
        const float coneWidth = rayCone.getWidth() * g_Minecraft.textureLodScale;
        const float3 e1 = mul(toWorld, p1 - p0);
        const float3 e2 = mul(toWorld, p2 - p0);
        const float3 areaNormal = cross(e1, e2);
        // A carved block's wall stands square to the face whose texel it
        // shows, which the ray's footprint on the face's plane does not
        // measure; within the carving's zone a texel spans pixels, and the
        // wall reads the texture's own level.
        const bool carvedWall = displaced && abs(dot(faceNormal, surfaceNormal)) < 0.5;
        if (havePositions && !carvedWall && coneWidth > 0.0 && dot(areaNormal, areaNormal) > 0.0)
            TextureFootprint(e1 * faceBarycentrics.x + e2 * faceBarycentrics.y, normalize(areaNormal), normalize(rayDir), coneWidth,
                float3(0.0, 0.0, 0.0), e1, e2, t0, t1, t2, uv, du, dv);
        // The texture's directions on the triangle, for its normal map's
        // tilt and the relief's march; the relief of a pack's height map
        // moves the texels read on camera/delta hits alone (bounce rays see
        // the flat face).
        float3 uAxis = 0.0;
        float3 vAxis = 0.0;
        const bool haveTextureAxes = havePositions && TextureAxes(p0, p1, p2, t0, t1, t2, toWorld, uAxis, vAxis);
        Relief relief = NoRelief(uv);
        HitTexels texels;
        const float2 uvLow = min(t0, min(t1, t2));
        const float2 uvHigh = max(t0, max(t1, t2));
        TextureRecord reliefRecord;
        bool hasReliefRecord = false;
        if (TexturesInStore(row))
        {
#if PATH_TRACER_MODE == PT_REFERENCE
            const bool traceRelief = true;
#else
            // The march traces displacement on primary & first-delta surfaces
            // (mirrors/water/glass layers), alike in the guides' build and the
            // radiance's fill, so that what Ray Reconstruction is told and what
            // it is given are the same surface.
            const bool traceRelief = pathVertexIndex <= 2;
#endif
            // A displaced face is geometry: the march's cavity is there in the
            // BLAS, and the ray has struck it.
            if (traceRelief && !displaced && haveTextureAxes && g_Minecraft.relief.x > 0.0
                && (g_Minecraft.materialFeatures & MINECRAFT_FEATURE_NORMAL_MAPS) != 0u
                && LoadTextureRecord(row, underMaterial.spriteIndex, reliefRecord))
            {
                hasReliefRecord = true;
                relief = ReliefMarch(row, reliefRecord, posW, uv, faceNormal, rayDir, uAxis, vAxis, uvLow, uvHigh);
            }
            // A step's height against the relief's whole range, which the
            // distance fade shrinks with it: a wall at 31 m is as sharp as at 1.
            const float stepShare = relief.stepHeight / max(relief.range, 1.0e-5);
            const bool sharpWall = relief.hitWall && stepShare >= 0.08;
            // A wall shows the texel of the column it bounds, never the blend
            // of the two its plane lies between.
            const float2 texelUv = relief.hitWall ? relief.wallTexelUv : relief.uv;
            const bool repeat = relief.tiles && !sharpWall;
            if (layered)
            {
                // The layer's texel decides, as the any-hit test's cut-out
                // decided it: exactly, at level 0.
                float2 layerDu = du;
                float2 layerDv = dv;
                const float2 layerUv = LayerUv(row, underQuad, layerQuad, texelUv, layerDu, layerDv);
                TextureRecord layerRecord;
                const bool layerShows = LoadTextureRecord(row, layerMaterial.spriteIndex, layerRecord)
                    && TextureImagePresent(layerRecord.albedo)
                    && SampleTextureExact(MakeTextureFrame(layerRecord.albedo, row.textureAnimations, g_Minecraft.textureTicks),
                        layerUv).a >= float(kTerrainAlphaCutoff) / 255.0;
                material = underMaterial;
                if (layerShows)
                {
                    material = layerMaterial;
                    texels = StoreHitTexels(row, material, layerUv, layerDu, layerDv, repeat, sharpWall);
                }
                else
                    texels = StoreHitTexels(row, material, texelUv, du, dv, repeat, sharpWall);
            }
            else
                texels = StoreHitTexels(row, material, texelUv, du, dv, repeat, sharpWall);
        }
        else
            texels = PoolHitTexels(row, material, uv);

        const bool haveAxes = texels.hasNormal && haveTextureAxes;
        // Genuine extruded steps (bricks/cobble/planks >= 3.5 cm) take the
        // crisp 90-degree vertical side-wall normal; 1-3 LSB quantization
        // steps on smooth slopes (< 1.2 cm, e.g. sand dunes) keep the smooth
        // LabPBR normal so they never show black topographic contour rings.
        const float wallBlend = relief.hitWall
            ? smoothstep(0.048, 0.14, relief.stepHeight / max(relief.range, 1.0e-5)) : 0.0;
        const float3 pbrNormal = ApplyPbrNormal(surfaceNormal, haveAxes, uAxis, vAxis, texels);
        if (displaced)
        {
            // A carving is lit by its face's normal map, in the flat face's
            // frame, as shader packs light the heights they march: the
            // pack's own normals are the surface's slopes. Columns light a
            // wall as the wall it is (RELIEF_MODE_COLUMNS).
            const bool wallLit = displacedHit.mode == RELIEF_MODE_COLUMNS
                && displacedHit.direction != displacedHit.faceDirection;
            shadingNormal = wallLit ? faceNormal : pbrNormal;
            if (haveAxes && !wallLit)
                tangent = float4(normalize(uAxis), 1.0);
        }
        else if (wallBlend > 0.0)
        {
            shadingNormal = normalize(lerp(pbrNormal, relief.wallNormal, wallBlend));
            tangent = float4(normalize(wallBlend > 0.5 ? surfaceNormal : (haveAxes ? uAxis : surfaceNormal)), 1.0);
        }
        else
        {
            shadingNormal = pbrNormal;
            if (haveAxes)
                tangent = float4(normalize(uAxis), 1.0);
        }

        if (relief.active && hasReliefRecord && (relief.depth > 1.0e-5 || wallBlend > 0.5))
        {
            const uint ticks = g_Minecraft.textureTicks;
            const TextureFrame nf = MakeTextureFrame(reliefRecord.normal, row.textureAnimations, ticks);
            g_HitRelief.active = true;
            g_HitRelief.tiles = relief.tiles;
            g_HitRelief.hitWall = wallBlend > 0.5;
            g_HitRelief.mip = relief.mip;
            g_HitRelief.normalPage = nf.page;
            g_HitRelief.normalLayer = nf.layer;
            g_HitRelief.normalNextLayer = nf.nextLayer;
            g_HitRelief.normalBlend = nf.blend;
            g_HitRelief.depth = relief.depth;
            g_HitRelief.distance = relief.distance;
            g_HitRelief.range = relief.range;
            g_HitRelief.startUv = relief.cavityStartUv;
            g_HitRelief.planeUv = uv;
            g_HitRelief.uvLow = uvLow;
            g_HitRelief.uvHigh = uvHigh;
            g_HitRelief.planePosW = posW;
            g_HitRelief.macroFaceNormal = faceNormal;
            g_HitRelief.wallNormal = relief.hitWall ? relief.wallNormal : faceNormal;
            g_HitRelief.uAxis = uAxis;
            g_HitRelief.vAxis = vAxis;
        }

        // A texel shows its colour whatever its alpha, as Minecraft's solid
        // pass draws it; what is cut out never reaches this shader.
        float3 albedo = texels.albedoPresent ? texels.albedo.rgb : MissingTextureAlbedo(uv);
        albedo *= MaterialTint(material);
        if (EntityRow(customIndex))
            albedo = EntityOverlay(albedo, material.color);
        const float3 visibleAlbedo = saturate(albedo);

        // An emitting block whose emission maps mark its glowing texels (a
        // torch's flame and hot coal, not its stick) glows there alone, at
        // its light level; any other emitting block glows all over.
        // Elsewhere a pack's LabPBR emission of 100% shines as bright as a
        // level-15 block, and RADSER2's own maps, which only mark, give
        // none. A particle's level is fixed-point 8.8, scaled by its own
        // brightness (native/src/frame/world_rt_particles.cpp).
        const bool emissionMasked = (material.flagsLayerAlpha & kMaterialFlagEmissionMasked) != 0u;
        const float pbrEmissionLevel = emissionMasked || !texels.radser2Specular ? PbrEmission(texels) : 0.0;
        const float levelLuminance = EmitterLuminance(ParticleRow(customIndex)
            ? clamp(float(material.lightEmission) / 256.0, 0.0, 15.0)
            : float(clamp(material.lightEmission, 0, 15)));
        const float emittedLuminance = emissionMasked
            ? pbrEmissionLevel * levelLuminance
            : max(levelLuminance, pbrEmissionLevel * EmitterLuminance(15.0));
        const bool emits = emittedLuminance > 0.0;
        emission = EmittedColour(visibleAlbedo, material.emitterGroup) * (emittedLuminance * EmitterBrightness() * g_Minecraft.preExposure);
        ambient = visibleAlbedo * g_Minecraft.ambientLight.rgb;

        const uint terrainFlags = EntityRow(customIndex) || ParticleRow(customIndex) ? 0u : material.flagsLayerAlpha;
        roughness = lpfloat(PbrPerceptualRoughness(texels, terrainFlags));
        const bool metal = PbrIsMetal(texels);
        const bool translucent = (material.flagsLayerAlpha & kMaterialFlagTranslucent) != 0u
            && !EntityRow(customIndex);
        if (translucent && !emits && fluidKind != kMaterialFluidLava && texels.albedoPresent && texels.albedo.a < 254.5 / 255.0)
        {
            // A see-through texel of a translucent block (glass, ice, honey,
            // slime) is a face of a clear slab tinted as vanilla blends it;
            // its index of refraction is its LabPBR F0's. Vanilla has no
            // rough glass: a pack's roughness stays its own, smooth without
            // a map. A translucent emitter (a nether portal) glows below,
            // and an opaque texel is the block's paint.
            const bool ice = (material.flagsLayerAlpha & kMaterialFlagIce) != 0u;
            materialID = ice ? MINECRAFT_MATERIAL_ICE : MINECRAFT_MATERIAL_GLASS;
            // Fresnel at normal incidence. Preserve authored dielectric F0.
            const float contrast = (MINECRAFT_ICE_IOR - 1.0) / (MINECRAFT_ICE_IOR + 1.0);
            const bool naturalIce = ice && PbrSpecularGreenCode(texels) <= 0;
            const float f0 = naturalIce ? contrast * contrast : GlassSpecularF0(texels);
            interiorIoR = naturalIce ? MINECRAFT_ICE_IOR : DielectricIor(f0);
            transmission = lpfloat3(TranslucentPass(texels.albedo.rgb * MaterialTint(material), texels.albedo.a));
            specularTransmission = 1;
            specular = lpfloat3(f0.xxx);
            // Unmapped ice has a finite spread of microfacet slopes.
            // Perfectly parallel delta mirrors trap entire directions
            // inside a slab until the path depth is exhausted.
            if (!texels.hasSpecular)
                roughness = ice ? lpfloat(0.24) : lpfloat(0.0);
        }
        else if (emits && (material.emitterGroup == kEmitterGroupFlame || translucent))
        {
            // A flame is glowing gas, its soot too sparse to reflect what
            // lights it, and a nether portal a glowing veil, as vanilla draws
            // it: each gives off its own light alone. A pack's smooth specular
            // map had made the portal a mirror over its animated normals, its
            // glints jumping with each frame (owner, 11-05).
        }
        else if (!emits && (material.flagsLayerAlpha & kMaterialFlagParticleThin) != 0u)
        {
            // A non-block particle billboard (bubbles, underwater specks, smoke,
            // splashes, snow) is a thin scattering card: half its diffuse energy
            // reflects and half transmits symmetrically, so backlit billboards
            // viewed from below scatter overhead sky and sunlight instead of
            // turning black while keeping guide albedo equal to visibleAlbedo.
            // In PT_DENOISING_LAYERS_BUILD, only delta lobes and the diffuse
            // albedo estimate (which equals visibleAlbedo either way) are read,
            // so keeping diffuseTransmission=0 and thinSurface=false there lets
            // the compiler dead-code-eliminate the thin-surface delta branches
            // on every glass and water hit.
            diffuse = lpfloat3(visibleAlbedo);
            roughness = lpfloat(1.0);
#if PATH_TRACER_MODE != PT_DENOISING_LAYERS_BUILD
            thinParticle = true;
            transmission = lpfloat3(visibleAlbedo);
            diffuseTransmission = lpfloat(0.5);
#endif
        }
        else
        {
            // A block's face just over open water is wet where the waves wash
            // it (ShoreWetness): its pores filled, it scatters less and
            // reflects more sharply.
            float wet = 0.0;
            if (!EntityRow(customIndex) && !ParticleRow(customIndex))
            {
                wet = ShoreWetness(posW, surfaceNormal);
                const float rainFilm = asfloat(g_Minecraft.rainMap.z) * saturate(surfaceNormal.y);
                if (rainFilm > wet)
                    wet = max(wet, rainFilm * RainFilm(posW + 0.001 * faceNormal));
            }
            diffuse = lpfloat3(metal ? float3(0.0, 0.0, 0.0) : visibleAlbedo * (1.0 - 0.45 * wet));
            specular = lpfloat3(saturate(PbrSpecularF0(texels, visibleAlbedo)));
            metallic = metal ? 1 : 0;
            roughness = lpfloat(lerp(float(roughness), 0.3 * float(roughness), wet));
        }
    }

    // When a ray struck an extruded texel's vertical side wall, that wall's
    // own geometric normal replaces the flat block face normal so BSDF
    // evaluation, NEE and scatter sampling orient to the vertical micro-face.
    const float3 geoNormal = g_HitRelief.hitWall ? g_HitRelief.wallNormal : faceNormal;
    ShadingData shadingData = ShadingData::make();
    shadingData.posW = posW;
    // The world stands still; an entity's quads move as Minecraft posed them
    // the frame before, and a particle's as it flew.
    shadingData.toPrevPosW = EntityRow(customIndex) ? EntityQuadMotion(row, quad, posW)
        : ParticleRow(customIndex) ? ParticleQuadMotion(row, quad) : float3(0.0, 0.0, 0.0);
    shadingData.V = -rayDir;
    shadingData.N = shadingNormal;
    shadingData.faceNCorrected = geoNormal;
    shadingData.frontFacing = g_HitRelief.hitWall ? true : frontFacing;
    shadingData.SetGeometryNormalAndShadowTerminatorK(geoNormal, 0.0);
    shadingData.SetTangentW(tangent);
    // Pulls a normal map's normals that face away from the ray back towards
    // it, as the Donut bridge does, and makes the frame orthonormal.
    shadingData.AdjustShadingNormalAndComputeTangentSpace(true, false);
    shadingData.SetMaterialIDAndPosErrorScale(materialID, posErrorScale);
    shadingData.shadingFlags = ShadingFlags::make();
    // One priority for every medium: each face a path meets is an interface.
    shadingData.shadingFlags.setNestedPriority(1);
    shadingData.shadingFlags.setThinSurface(thinParticle);
    shadingData.shadingFlags.setPSDExclude(false);
    // What one sees through glass or a vertical water wall (waterfalls, bubble
    // columns, aquariums) is what lies behind it: its dominant bounce is the
    // transmission, delta lobe 0 (RTXPT's material setting "Dominant bounce:
    // Transparency", MaterialsBaker.cpp), so the guides follow the layer that
    // goes through it, past the far face too, and rising bubbles carry their
    // own motion vectors instead of ghosting against a still wall. Horizontal
    // water surfaces keep their own surface guides for waves and reflections
    // (moving objects behind them are handled in minecraft_denoising_guides).
    const bool transmitDominant = materialID == MINECRAFT_MATERIAL_GLASS || materialID == MINECRAFT_MATERIAL_ICE
        || (materialID == MINECRAFT_MATERIAL_WATER && abs(faceNormal.y) < 0.5);
    shadingData.shadingFlags.setPSDDominantDeltaLobeP1(transmitDominant ? 1 : 0);
    shadingData.shadingFlags.setPSDBlockMotionVectorsAtSurface(false);
    shadingData.shadingFlags.setActiveLobes((uint)LobeType::All);
    // The air outside; a path inside a medium meets it as RTXPT's interior
    // list says (PathTracer::HandleNestedDielectrics).
    shadingData.SetIoR(1.0, interiorIoR);
    // RTXPT's emitters are one-sided (PolymorphicLight): a face glows from
    // its front, and vanilla gives a sheet seen from both sides two faces.
    uint lightIndex = NEEAT_INVALID_LIGHT_INDEX;
    if (frontFacing && any(emission > 0.0))
    {
        shadingData.SetEmission(emission + ambient);
        if ((material.flagsLayerAlpha & kMaterialFlagSampledLight) != 0u)
            lightIndex = EmitterLightIndex(row, customIndex, quad, triangleInQuad, posW, faceBarycentrics);
    }
    else if (any(ambient > 0.0))
    {
        shadingData.SetEmission(ambient);
    }

    const StandardBSDF bsdf = StandardBSDF::make(
        StandardBSDFData::make(diffuse, specular, roughness, metallic, transmission, diffuseTransmission, specularTransmission));
    return PathTracer::Surface::make(shadingData, bsdf, lightIndex, NEEAT_INVALID_LIGHT_INDEX);
}

// The pixel's depth and motion where its dominant layer ends on a surface
// (Bridge::ExportSurfaceInit): the depth of the point the camera sees the
// surface at through the layer's mirrors, sceneLength along its ray, which
// the Donut bridge exports as a virtual position; and its motion from that
// offset (minecraft_camera.hlsli), the surface's own move turned through the
// mirrors as RTXPT turns it (DenoisingLayersHandleHit, virtualWorldMotion),
// in place of RTXPT's motionVectors from the world's. And in the diffuse albedo
// the pattern of the surface's own light, for the guides pass: its colour at
// its brightest channel, times its luminance over a white texel's of a block
// at level 15 (the emitters' brightness and the pre-exposure taken out), so
// in [0, 1] however bright the light; with in the alpha whether it emits, as
// the GLSL trace marks it for the exposure meter
// (shaders/world_rt_exposure_meter.comp). The guides pass writes the colour
// and keeps the alpha.
void Bridge::ExportSurface(const PathState path, PathTracer::Surface surface, float sceneLength, float3 motionVectors)
{
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_BUILD
    const uint2 pixelPos = path.GetPixelPos();
    const float3 rayDir = Bridge::computeCameraRay(pixelPos).dir;
    // The relief's point lies its march's distance on along the ray.
    const float reliefDistance = g_HitRelief.active ? g_HitRelief.distance : 0.0;
    const float exportLength = sceneLength + reliefDistance;
    u_MotionVectors[pixelPos] =
        MinecraftMotionVector(rayDir * exportLength, mul(path.GetImageXform(), surface.shadingData.toPrevPosW), false);
    u_Depth[pixelPos] = exportLength * dot(rayDir, g_Const.ptConsts.camera.DirectionW);
    const float3 emission = surface.shadingData.GetEmission();
    const float brightest = max(emission.r, max(emission.g, emission.b));
    float4 own = 0.0;
    // Past the lightmap's floor, which is light on a surface and no glow of its own.
    if (brightest > max(g_Minecraft.ambientLight.r, max(g_Minecraft.ambientLight.g, g_Minecraft.ambientLight.b)))
        own = float4(emission / brightest * saturate(dot(emission, kRec709Luminance)
            / (EmitterLuminance(15.0) * EmitterBrightness() * g_Minecraft.preExposure)), 1.0);
    u_RRDiffuseAlbedo[pixelPos] = own;
#endif
}

#endif // PATH_TRACER_SURFACE_BRIDGE_MINECRAFT_HLSLI
