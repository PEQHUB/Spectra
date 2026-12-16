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

// The light the water's surface lets through (GOAL.md G6), for RTXPT's hit
// handling (minecraft_handle_hit.hlsli). The surface is taken as level where
// light crosses it toward a vertex under water: its waves bend the light
// about that, but which way varies within any footprint the light lands on.
// Radiance keeps RTXPT's measure across the surface, which takes no eta^2
// at an interface (BxDF.hlsli, the delta lobe's weight), so a bundle of
// directions takes cos(air) / (eta^2 cos(water)) of the solid angle under
// the surface it took above it (n^2 cos d(omega) holds across, Snell's law
// in solid angle; WaterSurfaceJacobian).

#ifndef MINECRAFT_WATER_LIGHT_HLSLI
#define MINECRAFT_WATER_LIGHT_HLSLI

#include "path_tracer_bridge_minecraft.hlsli"

#if PT_USE_RESTIR_DI
#error ReSTIR DI would light the vertices under water that HandleNEEInWater lights
#endif

namespace PathTracer
{
    // A path whose last scatter left the water through its surface and
    // carries the light sampling of the vertex before
    // (CarryLightThroughWaterSurface). PathFlags leaves its bits from 21 to
    // kPathFlagsBitCount free.
    static const PathFlags kPathFlagLightThroughWater = (PathFlags)(1u << 21);

    bool PathInWater(PathState path)
    {
        return !path.interiorList.isEmpty() && path.interiorList.getTopMaterialID() == MINECRAFT_MATERIAL_WATER;
    }

    // The solid angle a bundle of directions takes under a level water
    // surface over the one it takes above, the light's angles to the
    // vertical cosAir above and cosWater below.
    float WaterSurfaceJacobian(float cosAir, float cosWater)
    {
        return cosAir / (kWaterIor * kWaterIor * cosWater);
    }

    // The scatter pdf a refraction out of the water through its surface
    // carries into the air's measure, or 0 where it carries none: the pdf
    // the path's last vertex, under water, drew it with, while that vertex
    // sampled the lights (HandleNEEInWater). Taken at a level surface, as
    // the light samples bend at one; where a level surface would reflect
    // the path back whole, the samples could not have met what it meets.
    // Before the scatter changes the path.
    float CarryLightThroughWaterSurface(PathState path, const ShadingData shadingData, const BSDFSample bs)
    {
#if PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD
        if (!bs.isLobe(LobeType::DeltaTransmission) || shadingData.MaterialID() != MINECRAFT_MATERIAL_WATER
            || shadingData.frontFacing || !(shadingData.faceNCorrected.y < -0.5) || !PathInWater(path))
            return 0.0;
        const float pdf = path.GetBsdfScatterPdf();
        if (!NEEBSDFMISInfo::Unpack16bit(path.GetPackedMISInfo()).LightSamplingEnabled || !(pdf > 0.0))
            return 0.0;
        const float cosWater = -shadingData.V.y;
        const float sinAirSquared = kWaterIor * kWaterIor * (1.0 - cosWater * cosWater);
        if (!(cosWater > 0.0) || !(sinAirSquared < 1.0))
            return 0.0;
        return pdf * WaterSurfaceJacobian(sqrt(1.0 - sinAirSquared), cosWater);
#else
        return 0.0;
#endif
    }

    // Whether a ray in water from place along direction that leaves the
    // scene goes on in the water past the loaded world. That holds level or
    // down, where no surface lets it out to the sky, from a column the water
    // map holds as open water at place's height: a lake or sea that goes on.
    // The water then takes all of the sky's light along it. Going up, or from
    // water the map does not hold, the sky meets it as before.
    bool WaterGoesOnPastScene(float3 place, float3 direction)
    {
        const uint64_t map = WaterMapAddress();
        if (direction.y > 1.0e-3 || map == 0u)
            return false;
        const uint n = g_Minecraft.waterMap.z;
        const int2 column = int2(floor(place.xz));
        const int2 local = column - g_Minecraft.waterWindow.xy;
        if (any(local < 0) || any(local >= int(n)))
            return false;
        const uint4 cell = WaterMapCell(map, n, column);
        const float surface = asfloat(cell.z);
        return WaterMapCellCurrent(cell, column) && surface > place.y - kWaterWaveReach
            && surface < place.y + abs(asfloat(cell.w)) + 1.0;
    }

    // How long a segment that goes on in the water past the loaded world is
    // taken to be (m; WaterGoesOnPastScene): unbounded. Past 10 km every
    // channel's haze has reached its end (exp(-0.03 x 10^4)).
    static const float kWaterUnboundedSpan = 1.0e4;

#if (PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD && PT_NEE_ENABLED && !NON_PATH_TRACING_PASS) || defined(__INTELLISENSE__)

    bool WaterSurfaceFace(uint customIndex, uint primitive)
    {
        return MinecraftWaterSurfaceFace(customIndex, primitive);
    }

    // How far (m) along ray, from under the water, its first face is, where
    // that face is the water's surface seen from below; kWaterSkyBlocked
    // where it is another, kWaterSkyNoSurface where the ray meets none.
    float WaterSurfaceAlong(RayDesc ray, uint2 pixelPos)
    {
        ShadowPayload payload;
        payload.flags = kShadowModeWaterSurface;
        payload.result = kWaterSkyBlocked;
        payload.pixelPos = pixelPos;
        TraceRay(SceneBVH, RAY_FLAG_NONE, kInstanceMaskAll, 4, 0, 1, ray, payload);
        return payload.result;
    }

    // Whether ray, from just over the water's surface, meets nothing but the
    // water's surface seen from below, which is the one it leaves by: the
    // water map takes a flowing surface as level (WaterMapClearTo), and over
    // the higher of a block's two tilted triangles the way out starts under
    // it, where each block showed a dark triangle under the flashlight
    // (owner, 11-05).
    bool AirVisible(RayDesc ray, uint2 pixelPos)
    {
        ShadowPayload payload;
        payload.flags = kShadowModeAirVisible;
        payload.result = 0.0;
        payload.pixelPos = pixelPos;
        TraceRay(SceneBVH, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
            kInstanceMaskAll, 2, 0, 1, ray, payload);
        return payload.result > 0.5;
    }

    // The height of the water's surface over a place under it, where the
    // water map holds it for the place's column.
    bool WaterMapSurfaceOver(float3 place, out float height)
    {
        height = 0.0;
        const uint64_t map = WaterMapAddress();
        if (map == 0u)
            return false;
        const uint n = g_Minecraft.waterMap.z;
        const int2 column = int2(floor(place.xz));
        const int2 local = column - g_Minecraft.waterWindow.xy;
        if (any(local < 0) || any(local >= int(n)))
            return false;
        const uint4 cell = WaterMapCell(map, n, column);
        height = asfloat(cell.z);
        return WaterMapCellCurrent(cell, column) && height > place.y && height < place.y + abs(asfloat(cell.w)) + 1.0;
    }

    // How far (m) ray, from under the water and leading up, goes to the
    // surface where the water map shows the water clear all the way
    // (minecraft_water.hlsl): every column it crosses below the surface is
    // surveyed water with the same surface, whose first solid face below
    // that lies below the ray where it enters the column. -1 where the map
    // cannot tell. Entities are not in the map, and a block placed in the
    // water shows in it within 64 frames.
    float WaterMapClearTo(RayDesc ray)
    {
        float surface;
        if (!(ray.Direction.y > 1.0e-3) || !WaterMapSurfaceOver(ray.Origin, surface))
            return -1.0;
        const float under = (surface - ray.Origin.y) / ray.Direction.y;
        if (!(under <= ray.TMax))
            return -1.0;
        const uint64_t map = WaterMapAddress();
        const uint n = g_Minecraft.waterMap.z;
        // The columns from the ray's origin to where it meets the surface
        // (Amanatides and Woo 1987), each entered at t.
        int2 column = int2(floor(ray.Origin.xz));
        const float2 along = ray.Direction.xz;
        const int2 stepTo = int2(along.x >= 0.0 ? 1 : -1, along.y >= 0.0 ? 1 : -1);
        const float2 across = float2(abs(along.x) > 1.0e-8 ? 1.0 / abs(along.x) : 1.0e30,
            abs(along.y) > 1.0e-8 ? 1.0 / abs(along.y) : 1.0e30);
        float2 next = float2(
            (along.x >= 0.0 ? float(column.x + 1) - ray.Origin.x : ray.Origin.x - float(column.x)) * across.x,
            (along.y >= 0.0 ? float(column.y + 1) - ray.Origin.z : ray.Origin.z - float(column.y)) * across.y);
        float t = 0.0;
        [loop]
        for (int i = 0; i < 24; ++i)
        {
            const int2 local = column - g_Minecraft.waterWindow.xy;
            if (any(local < 0) || any(local >= int(n)))
                return -1.0;
            const uint4 cell = WaterMapCell(map, n, column);
            const float height = asfloat(cell.z);
            if (!WaterMapCellCurrent(cell, column) || abs(height - surface) > 1.0e-3
                || height - abs(asfloat(cell.w)) > ray.Origin.y + ray.Direction.y * t + 2.0e-3)
                return -1.0;
            const float leave = min(next.x, next.y);
            if (leave >= under)
                return under;
            t = leave;
            if (next.x < next.y)
            {
                column.x += stepTo.x;
                next.x += across.x;
            }
            else
            {
                column.y += stepTo.y;
                next.y += across.y;
            }
        }
        return -1.0;
    }

    // How far along ray, from under the water and leading up, the water's
    // surface is (WaterSurfaceAlong), from the water map where it shows the
    // way clear (WaterMapClearTo), else by tracing the ray.
    float WaterSurfaceUp(RayDesc ray, uint2 pixelPos)
    {
        const float clear = WaterMapClearTo(ray);
        return clear >= 0.0 ? clear : WaterSurfaceAlong(ray, pixelPos);
    }

    // How far (m) light from the sky along toAir travels in the water to the
    // origin of ray, which leads the other way along it, under the surface
    // (RefractedSkyDirection): the first face up the ray must be the
    // water's surface (WaterSurfaceUp), past which the line in air must
    // reach the sky (AirVisible), or something stops the light
    // (kWaterSkyBlocked). A ray that meets nothing found water with no
    // surface over it (kWaterSkyNoSurface).
    float WaterSkyPath(RayDesc ray, float3 toAir, uint2 pixelPos)
    {
        const float under = WaterSurfaceUp(ray, pixelPos);
        if (under < 0.0)
            return under;
        RayDesc air;
        air.Origin = ComputeRayOrigin(ray.Origin + ray.Direction * under, float3(0.0, 1.0, 0.0));
        air.Direction = toAir;
        air.TMin = 0.0;
        air.TMax = DISTANT_LIGHT_DISTANCE;
        return AirVisible(air, pixelPos) ? under : kWaterSkyBlocked;
    }

    // A camera light's way from the air to a place under a level water
    // surface at surfaceHeight (the GLSL trace's cameraLightPath,
    // shaders/world_rt_integrator.glsl; PBRT 4e 12.2): the light comes
    // through where Snell's law, sin(air) = n sin(water), puts the crossing
    // on the line between them, 1 - F of it through, and the refraction
    // spreads it. Its irradiance across the arriving ray per unit intensity
    // is (1 - F) sin(air) / (X cos(water) dX/d(air)), X the crossing's
    // horizontal reach from below the light and h_L, h_P the heights off the
    // surface, dX/d(air) = h_L / cos^2(air) + h_P cos(air) / (n cos^3(water)):
    // (1 - F) / (h_L + h_P / n)^2 straight across it. In RTXPT's measure,
    // which keeps no eta^2 across the surface, 1 / n^2 of that
    // (WaterSurfaceJacobian).
    struct WaterLightPath
    {
        float3 toLight;     // at the place, toward the crossing (unit)
        float3 leaving;     // from the light toward the crossing (unit)
        float3 crossing;
        float underwater;   // its way in the water (m), from the crossing to the place or the light
        float geometry;
    };

    bool WaterLightThroughSurface(float3 light, float3 place, float surfaceHeight, out WaterLightPath path)
    {
        path = (WaterLightPath)0;
        const float hL = light.y - surfaceHeight;
        const float hP = surfaceHeight - place.y;
        if (!(hL > 1.0e-3) || !(hP > 0.0))
            return false;
        const float2 across = place.xz - light.xz;
        const float x = length(across);
        // s, the crossing's horizontal reach from below the light: Snell's
        // s / rL - n (x - s) / rP rises from below 0 at s = 0 to above 0 at
        // s = x, so Newton's steps kept inside the bracket find its root.
        float low = 0.0;
        float high = x;
        float s = x * hL / max(hL + hP, 1.0e-6);
        [unroll]
        for (int i = 0; i < 8; ++i)
        {
            const float rL = sqrt(s * s + hL * hL);
            const float rP = sqrt((x - s) * (x - s) + hP * hP);
            const float f = s / max(rL, 1.0e-9) - kWaterIor * (x - s) / max(rP, 1.0e-9);
            if (f > 0.0)
                high = s;
            else
                low = s;
            const float slope = hL * hL / max(rL * rL * rL, 1.0e-12) + kWaterIor * hP * hP / max(rP * rP * rP, 1.0e-12);
            const float next = s - f / max(slope, 1.0e-12);
            s = next > low && next < high ? next : 0.5 * (low + high);
        }
        const float2 along = x > 1.0e-6 ? across / x : 0.0;
        path.crossing = float3(light.x + along.x * s, surfaceHeight, light.z + along.y * s);
        const float rL = max(sqrt(s * s + hL * hL), 1.0e-6);
        const float rP = max(sqrt((x - s) * (x - s) + hP * hP), 1.0e-6);
        const float cosAir = hL / rL;
        const float cosWater = max(hP / rP, 1.0e-4);
        path.leaving = (path.crossing - light) / rL;
        path.toLight = (path.crossing - place) / rP;
        path.underwater = rP;
        const float spread = hL / max(cosAir * cosAir, 1.0e-8) + hP * cosAir / (kWaterIor * cosWater * cosWater * cosWater);
        const float straightAcross = hL + hP / kWaterIor;
        path.geometry = (1.0 - evalFresnelDielectric(1.0 / kWaterIor, cosAir)) / (kWaterIor * kWaterIor)
            * (x > 1.0e-4 * (hL + hP) ? (s / rL) / (x * cosWater * spread) : 1.0 / (straightAcross * straightAcross));
        return true;
    }

    // One of the camera's lights drawn by its luminance with u: the lights in
    // the main hand and the off hand, which shine evenly all round from where
    // each hand holds it, and the flashlight's beam. False when none shines.
    // A light under a water surface (its position's or direction's w) shines
    // 1 / eta^2 of its intensity in RTXPT's measure (rtxpt_frame.cpp,
    // camera_light_medium_scale); it lights the water straight, as RTXPT's
    // lights do, and the air through the surface (PlanCameraLightOutOfWater),
    // as one in the air lights the water (PlanCameraLight).
    struct CameraLightDraw
    {
        float3 position;
        // Its intensity (cd, rgb), not pre-exposed.
        float3 intensity;
        float probability;
        bool beam;
        bool inWater;
    };

    bool DrawCameraLight(const float u, out CameraLightDraw draw)
    {
        draw = (CameraLightDraw)0;
        const float mainHand = Luminance(g_Minecraft.handLightIntensity[0].rgb);
        const float offHand = Luminance(g_Minecraft.handLightIntensity[1].rgb);
        const float flashlight = Luminance(g_Minecraft.flashlightIntensity.rgb);
        const float total = mainHand + offHand + flashlight;
        if (!(total > 0.0))
            return false;
        const float pick = u * total;
        const uint which = pick < mainHand ? 0u : pick < mainHand + offHand ? 1u : 2u;
        draw.beam = which == 2u;
        draw.position = draw.beam ? g_Minecraft.flashlightPosition.xyz : g_Minecraft.handLightPosition[which].xyz;
        draw.intensity = draw.beam ? g_Minecraft.flashlightIntensity.rgb : g_Minecraft.handLightIntensity[which].rgb;
        draw.inWater = (draw.beam ? g_Minecraft.flashlightDirection.w : g_Minecraft.handLightPosition[which].w) > 0.5;
        draw.probability = (which == 0u ? mainHand : which == 1u ? offHand : flashlight) / total;
        return draw.probability > 0.0;
    }

    // Whether one of the camera's lights that shines stands under a water
    // surface.
    bool CameraLightsInWater()
    {
        return (g_Minecraft.handLightPosition[0].w > 0.5 && any(g_Minecraft.handLightIntensity[0].rgb > 0.0))
            || (g_Minecraft.handLightPosition[1].w > 0.5 && any(g_Minecraft.handLightIntensity[1].rgb > 0.0))
            || (g_Minecraft.flashlightDirection.w > 0.5 && any(g_Minecraft.flashlightIntensity.rgb > 0.0));
    }

    // Whether the camera's light a light sample drew at place, RTXPT's
    // analytic light there, stands under a water surface: the one of them
    // that shines nearest where the sample's light is.
    bool CameraLightSampleInWater(const LightSample lightSample, float3 place)
    {
        const float3 light = place + lightSample.Direction * lightSample.Distance;
        const float3 toMain = light - g_Minecraft.handLightPosition[0].xyz;
        const float3 toOff = light - g_Minecraft.handLightPosition[1].xyz;
        const float3 toBeam = light - g_Minecraft.flashlightPosition.xyz;
        const float mainGap = any(g_Minecraft.handLightIntensity[0].rgb > 0.0) ? dot(toMain, toMain) : 1.0e30;
        const float offGap = any(g_Minecraft.handLightIntensity[1].rgb > 0.0) ? dot(toOff, toOff) : 1.0e30;
        const float beamGap = any(g_Minecraft.flashlightIntensity.rgb > 0.0) ? dot(toBeam, toBeam) : 1.0e30;
        // Another analytic light, the lightning's, stands nowhere near them.
        if (min(mainGap, min(offGap, beamGap)) > 0.25)
            return false;
        if (beamGap <= mainGap && beamGap <= offGap)
            return g_Minecraft.flashlightDirection.w > 0.5;
        return (mainGap <= offGap ? g_Minecraft.handLightPosition[0].w : g_Minecraft.handLightPosition[1].w) > 0.5;
    }

    // One of the camera's lights in the air through the level surface to a
    // place under water (WaterLightThroughSurface): the surface at the height
    // the water map holds over the place's column, or where a ray from
    // origin, off the place, toward the light meets it. It loses what the
    // water takes on its way, the place's water (water: its medium), and the
    // flashlight's beam fades along the way it leaves the light.
    struct CameraLightPlan
    {
        WaterLightPath path;
        float3 light;
        // The pre-exposed irradiance across the way toward the light at the
        // place, unshadowed, over the draw's probability.
        float3 irradiance;
    };

    bool PlanCameraLightFor(const CameraLightDraw draw, float3 place, float3 origin, uint2 pixelPos, WaterMedium water,
        out CameraLightPlan plan)
    {
        plan = (CameraLightPlan)0;
        if (draw.inWater)
            return false;
        plan.light = draw.position;

        float surfaceHeight;
        if (!WaterMapSurfaceOver(place, surfaceHeight))
        {
            RayDesc toward;
            toward.Origin = origin;
            toward.Direction = normalize(plan.light - origin);
            toward.TMin = 0.0;
            toward.TMax = length(plan.light - origin);
            const float t = WaterSurfaceAlong(toward, pixelPos);
            if (!(t >= 0.0))
                return false;
            surfaceHeight = toward.Origin.y + toward.Direction.y * t;
        }
        if (!WaterLightThroughSurface(plan.light, place, surfaceHeight, plan.path))
            return false;
        const float beam = draw.beam ? smoothstep(g_Minecraft.flashlightIntensity.w, g_Minecraft.flashlightPosition.w,
            dot(normalize(g_Minecraft.flashlightDirection.xyz), plan.path.leaving)) : 1.0;
        plan.irradiance = draw.intensity * g_Minecraft.preExposure * beam * plan.path.geometry / draw.probability
            * HomogeneousVolumeSampler::evalTransmittance(water.absorption, plan.path.underwater);
        return any(plan.irradiance > 0.0);
    }

    // PlanCameraLightFor one of the camera's lights drawn by its luminance with u.
    bool PlanCameraLight(float3 place, float3 origin, uint2 pixelPos, float u, WaterMedium water, out CameraLightPlan plan)
    {
        plan = (CameraLightPlan)0;
        CameraLightDraw draw;
        return DrawCameraLight(u, draw) && PlanCameraLightFor(draw, place, origin, pixelPos, water, plan);
    }

    // A camera light's way from under a level water surface at surfaceHeight
    // to a place in the air over it: the GLSL trace's cameraLightPath
    // (shaders/world_rt_integrator.glsl) from the water's side, where Snell's
    // law, n sin(water) = sin(air), puts the crossing on the line between
    // them, 1 - F of it through, and the refraction spreads it. Its
    // irradiance across the arriving ray per unit intensity is (1 - F)
    // sin(water) / (X cos(air) dX/d(water)), X the crossing's horizontal reach
    // from over the light and h_L, h_P the depth and height off the surface,
    // dX/d(water) = h_L / cos^2(water) + h_P n cos(water) / cos^3(air):
    // (1 - F) / (h_L + n h_P)^2 straight across it, the light's cone through
    // the surface widened n^2 into the air. path.underwater is the light's
    // way in the water.
    bool WaterLightOutOfSurface(float3 light, float3 place, float surfaceHeight, out WaterLightPath path)
    {
        path = (WaterLightPath)0;
        const float hL = surfaceHeight - light.y;
        const float hP = place.y - surfaceHeight;
        if (!(hL > 0.0) || !(hP > 1.0e-3))
            return false;
        const float2 across = place.xz - light.xz;
        const float x = length(across);
        // s, the crossing's horizontal reach from over the light: Snell's
        // n s / rL - (x - s) / rP rises from below 0 at s = 0 to above 0 at
        // s = x, so Newton's steps kept inside the bracket find its root.
        float low = 0.0;
        float high = x;
        float s = x * hL / max(hL + hP, 1.0e-6);
        [unroll]
        for (int i = 0; i < 8; ++i)
        {
            const float rL = sqrt(s * s + hL * hL);
            const float rP = sqrt((x - s) * (x - s) + hP * hP);
            const float f = kWaterIor * s / max(rL, 1.0e-9) - (x - s) / max(rP, 1.0e-9);
            if (f > 0.0)
                high = s;
            else
                low = s;
            const float slope = kWaterIor * hL * hL / max(rL * rL * rL, 1.0e-12) + hP * hP / max(rP * rP * rP, 1.0e-12);
            const float next = s - f / max(slope, 1.0e-12);
            s = next > low && next < high ? next : 0.5 * (low + high);
        }
        const float2 along = x > 1.0e-6 ? across / x : 0.0;
        path.crossing = float3(light.x + along.x * s, surfaceHeight, light.z + along.y * s);
        const float rL = max(sqrt(s * s + hL * hL), 1.0e-6);
        const float rP = max(sqrt((x - s) * (x - s) + hP * hP), 1.0e-6);
        const float cosWater = hL / rL;
        const float cosAir = max(hP / rP, 1.0e-4);
        path.leaving = (path.crossing - light) / rL;
        path.toLight = (path.crossing - place) / rP;
        path.underwater = rL;
        const float spread = hL / max(cosWater * cosWater, 1.0e-8) + hP * kWaterIor * cosWater / (cosAir * cosAir * cosAir);
        const float straightAcross = hL + kWaterIor * hP;
        path.geometry = (1.0 - evalFresnelDielectric(1.0 / kWaterIor, cosAir))
            * (x > 1.0e-4 * (hL + hP) ? (s / rL) / (x * cosAir * spread) : 1.0 / (straightAcross * straightAcross));
        return true;
    }

    // One of the camera's lights under water up through the level surface to
    // a place in the air (WaterLightOutOfSurface), where RTXPT's shadow rays
    // stop at the surface: the surface at the height the water map holds over
    // the light's column, or where a ray from the light toward origin, off
    // the place, meets it. Its intensity in the air is eta^2 the one RTXPT's
    // measure gives it in the water (DrawCameraLight), less what the water
    // about the light takes on its way (WaterMediumAt); the flashlight's beam
    // fades along the way it leaves the light.
    bool PlanCameraLightOutOfWater(const CameraLightDraw draw, float3 place, float3 origin, uint2 pixelPos,
        out CameraLightPlan plan)
    {
        plan = (CameraLightPlan)0;
        if (!draw.inWater)
            return false;
        plan.light = draw.position;
        float surfaceHeight;
        if (!WaterMapSurfaceOver(plan.light, surfaceHeight))
        {
            RayDesc toward;
            toward.Origin = plan.light;
            toward.Direction = normalize(origin - plan.light);
            toward.TMin = 0.0;
            toward.TMax = length(origin - plan.light);
            const float t = WaterSurfaceAlong(toward, pixelPos);
            if (!(t >= 0.0))
                return false;
            surfaceHeight = toward.Origin.y + toward.Direction.y * t;
        }
        if (!WaterLightOutOfSurface(plan.light, place, surfaceHeight, plan.path))
            return false;
        const float beam = draw.beam ? smoothstep(g_Minecraft.flashlightIntensity.w, g_Minecraft.flashlightPosition.w,
            dot(normalize(g_Minecraft.flashlightDirection.xyz), plan.path.leaving)) : 1.0;
        plan.irradiance = draw.intensity * (kWaterIor * kWaterIor * g_Minecraft.preExposure * beam * plan.path.geometry
                / draw.probability)
            * HomogeneousVolumeSampler::evalTransmittance(WaterMediumAt(plan.light).absorption, plan.path.underwater);
        return any(plan.irradiance > 0.0);
    }

    // Whether a camera light's way out of the water is clear: in the water
    // from the light up to the surface (WaterSurfaceUp), and in the air from
    // where it crosses to origin (AirVisible).
    bool CameraLightOutOfWaterVisible(const CameraLightPlan plan, float3 origin, uint2 pixelPos)
    {
        RayDesc water;
        water.Origin = plan.light;
        water.Direction = plan.path.leaving;
        water.TMin = 0.0;
        water.TMax = plan.path.underwater + 1.0;
        const float under = WaterSurfaceUp(water, pixelPos);
        if (!(under >= 0.0))
            return false;
        RayDesc air;
        air.Origin = ComputeRayOrigin(plan.light + plan.path.leaving * under, float3(0.0, 1.0, 0.0));
        air.Direction = normalize(origin - air.Origin);
        air.TMin = 0.0;
        air.TMax = length(origin - air.Origin) * 0.9985;
        return AirVisible(air, pixelPos);
    }

    // Whether a planned camera light's way is clear: in the water from
    // origin up to the surface (WaterSurfaceUp), and in the air from where
    // that way meets the surface to the light (AirVisible), as the sky's does
    // (WaterSkyPath).
    bool CameraLightVisible(const CameraLightPlan plan, float3 origin, uint2 pixelPos)
    {
        RayDesc water;
        water.Origin = origin;
        water.Direction = plan.path.toLight;
        water.TMin = 0.0;
        water.TMax = plan.path.underwater + 1.0;
        const float under = WaterSurfaceUp(water, pixelPos);
        if (!(under >= 0.0))
            return false;
        RayDesc air;
        air.Origin = ComputeRayOrigin(origin + plan.path.toLight * under, float3(0.0, 1.0, 0.0));
        air.Direction = normalize(plan.light - air.Origin);
        air.TMin = 0.0;
        air.TMax = length(plan.light - air.Origin) * 0.9985;
        return AirVisible(air, pixelPos);
    }

    // The chance a planned camera light is traced with, where its unshadowed
    // light weighs cameraShare against the light sample's sampleShare: in
    // that proportion, at least 0.1 (Russian roulette, which keeps the light's
    // sum unbiased), so in daylight the camera's lights cost few rays.
    float CameraLightChance(float cameraShare, float sampleShare)
    {
        return cameraShare > 0.0 ? max(cameraShare / (cameraShare + sampleShare), 0.1) : 0.0;
    }

    // The way a light sample's light arrives at a place in the water: the
    // sky's through a level surface (RefractedSkyDirection), none from below
    // the horizon; a nearer light's straight from it, in the water, but for
    // the camera's lights in the air, which PlanCameraLight brings. 0 where
    // none comes this way.
    float3 WaterLightWay(const LightSample lightSample, float3 place)
    {
        if (lightSample.Distance >= 0.5 * DISTANT_LIGHT_DISTANCE)
            return lightSample.Direction.y > 1.0e-3 ? RefractedSkyDirection(lightSample.Direction) : 0.0;
        if (!lightSample.LightSampleableByBSDF && !CameraLightSampleInWater(lightSample, place))
            return 0.0;
        return lightSample.Direction;
    }
    // RTXPT's ProcessLightSample (PathTracerNEE.hlsli) at a vertex under
    // water. A sample of the sky, whose environment holds the sun's and the
    // moon's discs, comes through the surface: toward RefractedSkyDirection
    // from the vertex, 1 - F of it through, into the water's solid angle, and
    // the scatter pdf it is weighed against taken into the air's measure its
    // own pdf is in. Where the way up meets no surface, the
    // water lets the sky's light in straight and keeps all of it, as a path
    // that misses in water going up keeps all it meets. So does the sky below
    // the horizon, which no level surface lets in, but from a lake or sea the
    // water map holds: that water goes on past the loaded world and takes all
    // of it, as it takes all of a path that leaves the scene through it
    // (WaterGoesOnPastScene, PathTracer::HandleMinecraftMiss). A
    // sample of a light nearer than the sky comes straight, as RTXPT's does,
    // from one in the water; the surface stops the shadow ray of one in the
    // air. Each loses what the water absorbs along its way in it, the
    // vertex's water (water: its medium, WaterMediumAt), as a path that meets
    // it does. The camera's lights, RTXPT's analytic ones, come so from under
    // the water, and through the surface from the air (PlanCameraLight): a
    // sample of one in the air brings nothing here, which leaves the samples
    // an unbiased sum of the other lights.
    void ProcessLightSampleInWater(inout NEEResult accum, LightSample lightSample, uint candidateSampleCount, uint fullSamples,
        uint localCount, uint globalCount, const ShadingData shadingData, const WaterMedium water, const ActiveBSDF bsdf,
        const PathState preScatterPath, LightSampler lightSampler, inout UniformSampleSequenceGenerator sampleGenerator,
        const WorkingContext workingContext)
    {
        if (!lightSample.Valid()
            || (!lightSample.LightSampleableByBSDF && !CameraLightSampleInWater(lightSample, shadingData.posW)))
            return;
#if RTXPT_SHARC_TRAIN
        // SHaRC's cache keeps none of the camera's lights (ProcessLightSample).
        if (!lightSample.LightSampleableByBSDF)
            return;
#endif
        const bool sky = lightSample.Distance >= 0.5 * DISTANT_LIGHT_DISTANCE;
        float3 direction = lightSample.Direction;
        float inWater = sky ? 0.0 : lightSample.Distance;
        float measure = 1.0;
        float through = 1.0;
        bool straight = true;
        if (sky && lightSample.Direction.y > 1.0e-3)
        {
            const float3 toAir = lightSample.Direction;
            LightSample bent = lightSample;
            bent.Direction = RefractedSkyDirection(toAir);
            RayDesc ray = ComputeVisibilityRay(bent, shadingData);
            ray.TMax = kMaxSceneDistance;
            const float under = WaterSkyPath(ray, toAir, preScatterPath.GetPixelPos());
            if (under == kWaterSkyBlocked)
                return;
            if (under != kWaterSkyNoSurface)
            {
                straight = false;
                direction = bent.Direction;
                inWater = under;
                measure = WaterSurfaceJacobian(toAir.y, direction.y);
                through = (1.0 - evalFresnelDielectric(1.0 / kWaterIor, toAir.y)) * measure;
            }
        }
        if (sky && straight && WaterGoesOnPastScene(shadingData.posW, lightSample.Direction))
            return;
        if (straight && !Bridge::traceVisibilityRay(ComputeVisibilityRay(lightSample, shadingData), preScatterPath.rayCone,
                preScatterPath.getVertexIndex(), preScatterPath.GetPixelPos(), workingContext.Debug))
            return;

        float fadeOut = 1.0;
        [branch] if( shadingData.ShadowTerminatorK()>0 )
            fadeOut = ComputeLowGrazingAngleFalloff( direction, shadingData.GeometryNormal(), shadingData.ShadowTerminatorK(), 2.0 * shadingData.ShadowTerminatorK() );

        float thisPdf, otherPdf, thisCount, otherCount;
        lightSampler.ComputeLightSelectionPdfs(lightSample, localCount, globalCount, thisPdf, otherPdf, thisCount, otherCount);
        float wrsMIS = EvalMIS(RTXPT_NEE_MIS_HEURISTIC, 1, thisPdf, 1, otherPdf);
        wrsMIS = wrsMIS / float(thisCount);

        float scatterPdfForDir = bsdf.evalPdf(shadingData, direction, kUseBSDFSampling) * measure;
#if RTXPT_USE_APPROXIMATE_MIS
        float pathMIS = lightSampler.ComputeLightVsBSDF_MIS_ForLight_Approx(lightSample, candidateSampleCount, fullSamples, scatterPdfForDir);
#else
        float pathMIS = lightSampler.ComputeLightVsBSDF_MIS_ForLight(shadingData.posW, lightSample, thisPdf, otherPdf, thisCount, otherCount, candidateSampleCount, fullSamples, scatterPdfForDir);
#endif

        lightSample.Li *= fadeOut * wrsMIS * pathMIS / (float)fullSamples * through
            * HomogeneousVolumeSampler::evalTransmittance(water.absorption, inWater);

        float4 bsdfThp = bsdf.eval(shadingData, direction);

        float3 radiance = bsdfThp.rgb * lightSample.Li;
        float radianceAvg = Average(radiance);
        float luminance = Luminance(radiance);
        float specAvg = bsdfThp.w * Average(lightSample.Li);

#if RTXPT_FIREFLY_FILTER
        if( workingContext.PtConsts.fireflyFilterThreshold != 0 )
        {
            const float pdf = lightSample.SelectionPdf * lightSample.SolidAnglePdf;
            float neeFireflyFilterK = ComputeNewScatterFireflyFilterK(preScatterPath.GetFireflyFilterK(), pdf, 1.0);
            const float ffDampening = FireflyFilterShort(radianceAvg, workingContext.PtConsts.fireflyFilterThreshold, neeFireflyFilterK);
            radiance *= ffDampening;
        }
#endif

        float3 preScatterThp = preScatterPath.GetThp();
        float preScatterPathThpAvg = Average(preScatterThp);
        radiance *= preScatterThp;
        specAvg *= preScatterPathThpAvg;
        luminance *= preScatterPathThpAvg;

        accum.AccumulateRadiance( radiance, specAvg );

        if( lightSample.LightIndex != NEEAT_INVALID_LIGHT_INDEX && lightSampler.IsTemporalFeedbackRequired() )
        {
            const float globalPdf = lightSample.FromLocalDistribution ? otherPdf : thisPdf;
            lightSampler.InsertFeedbackFromNEE(lightSample.LightIndex, globalPdf, luminance, sampleNext1D(sampleGenerator));
        }
    }

    // The camera's lights in the air through the surface at a vertex under
    // water (PlanCameraLight), by the chance their light weighs against the
    // light samples' (CameraLightChance). None on SHaRC's training paths,
    // whose cache keeps none of the camera's lights (ProcessLightSample).
    void CameraLightThroughSurface(inout NEEResult result, float sampleShare, const PathState preScatterPath,
        const ShadingData shadingData, const WaterMedium water, const ActiveBSDF bsdf,
        inout UniformSampleSequenceGenerator sampleGenerator)
    {
#if !RTXPT_SHARC_TRAIN
        const float3 offsetNormal = shadingData.shadingFlags.isThinSurface() && shadingData.faceNCorrected.y < 0.0
            ? -shadingData.faceNCorrected : shadingData.faceNCorrected;
        const float3 origin = ComputeRayOrigin(shadingData.posW, offsetNormal, shadingData.PosErrorScale());
        CameraLightPlan plan;
        if (PlanCameraLight(shadingData.posW, origin, preScatterPath.GetPixelPos(), sampleNext1D(sampleGenerator), water,
                plan))
        {
            const float chance = CameraLightChance(
                Average(plan.irradiance) * bsdf.evalPdf(shadingData, plan.path.toLight, kUseBSDFSampling), sampleShare);
            if (sampleNext1D(sampleGenerator) < chance && CameraLightVisible(plan, origin, preScatterPath.GetPixelPos()))
            {
                const float4 bsdfThp = bsdf.eval(shadingData, plan.path.toLight);
                const float3 irradiance = plan.irradiance / chance;
                const float3 preScatterThp = preScatterPath.GetThp();
                result.AccumulateRadiance(bsdfThp.rgb * irradiance * preScatterThp, bsdfThp.w * Average(irradiance) * Average(preScatterThp));
            }
        }
#endif
    }

    // About how much a lightning light brings through the level surface at
    // height surface to place: its light over its distance squared, times how
    // squarely it meets the surface and what the surface lets through there
    // (Schlick). Drawn by its distance alone, the lights low over the water,
    // nearest of all, took most samples and sent next to nothing down, and a
    // pool floor lit by a flash broke into dots (11-30). Never zero, so a
    // surface height off by a block drops no light.
    float LightningShare(const float4 light, const float3 place, const float surface)
    {
        const float3 to = light.xyz - place;
        const float squared = max(dot(to, to), 1.0);
        const float squarely = max(saturate((light.y - surface) / sqrt(squared)), 0.02);
        const float grazing = 1.0 - squarely;
        const float through = 0.98 * (1.0 - grazing * grazing * grazing * grazing * grazing);
        return light.w * squarely * through / squared;
    }

    // One of a lightning flash's lights, drawn by about what it brings to
    // place through the surface (LightningShare) with u, as a light in the air
    // for the surface to bend to place (PlanCameraLightFor). RTXPT's light
    // samples bring none of them through (ProcessLightSampleInWater). False
    // when none flashes.
    bool DrawLightningLight(const float3 place, const float u, out CameraLightDraw draw)
    {
        draw = (CameraLightDraw)0;
        const uint lights = g_Minecraft.boltCounts.x;
        if (lights == 0u || !(g_Minecraft.preExposure > 0.0))
            return false;
        float surface;
        if (!WaterMapSurfaceOver(place, surface))
            surface = place.y + 1.0;
        float total = 0.0;
        for (uint i = 0u; i < lights; ++i)
            total += LightningShare(g_Minecraft.boltLights[i], place, surface);
        if (!(total > 0.0))
            return false;
        float rest = u * total;
        uint picked = 0u;
        float weight = 0.0;
        for (uint i = 0u; i < lights; ++i)
        {
            const float share = LightningShare(g_Minecraft.boltLights[i], place, surface);
            if (!(share > 0.0))
                continue;
            picked = i;
            weight = share;
            rest -= share;
            if (rest <= 0.0)
                break;
        }
        draw.position = g_Minecraft.boltLights[picked].xyz;
        // boltColour is pre-exposed; a camera light's intensity is not.
        draw.intensity = g_Minecraft.boltColour.rgb * (g_Minecraft.boltLights[picked].w / g_Minecraft.preExposure);
        draw.probability = weight / total;
        return draw.probability > 0.0;
    }

    // A lightning flash's light at a vertex under water, through the surface
    // (DrawLightningLight), always traced: it lasts a few frames. None on
    // SHaRC's training paths, whose cache keeps none of it.
    void LightningThroughSurface(inout NEEResult result, const PathState preScatterPath, const ShadingData shadingData,
        const WaterMedium water, const ActiveBSDF bsdf, inout UniformSampleSequenceGenerator sampleGenerator)
    {
#if !RTXPT_SHARC_TRAIN
        if (g_Minecraft.boltCounts.x == 0u)
            return;
        const float3 offsetNormal = shadingData.shadingFlags.isThinSurface() && shadingData.faceNCorrected.y < 0.0
            ? -shadingData.faceNCorrected : shadingData.faceNCorrected;
        const float3 origin = ComputeRayOrigin(shadingData.posW, offsetNormal, shadingData.PosErrorScale());
        CameraLightDraw draw;
        CameraLightPlan plan;
        if (!DrawLightningLight(shadingData.posW, sampleNext1D(sampleGenerator), draw)
            || !PlanCameraLightFor(draw, shadingData.posW, origin, preScatterPath.GetPixelPos(), water, plan))
            return;
        const float4 bsdfThp = bsdf.eval(shadingData, plan.path.toLight);
        if (!any(bsdfThp.rgb > 0.0) || !CameraLightVisible(plan, origin, preScatterPath.GetPixelPos()))
            return;
        const float3 preScatterThp = preScatterPath.GetThp();
        result.AccumulateRadiance(bsdfThp.rgb * plan.irradiance * preScatterThp,
            bsdfThp.w * Average(plan.irradiance) * Average(preScatterThp));
#endif
    }

    // The camera's lights under water through the surface at a vertex in the
    // air (PlanCameraLightOutOfWater), which RTXPT's shadow rays, stopped at
    // the surface, never bring: a torch or the flashlight in a pool lights
    // what stands over it. By the chance their light weighs against the light
    // samples' (CameraLightChance); none on SHaRC's training paths.
    void CameraLightOutOfWater(inout NEEResult result, float sampleShare, const PathState preScatterPath,
        const ShadingData shadingData, const ActiveBSDF bsdf, inout UniformSampleSequenceGenerator sampleGenerator)
    {
#if !RTXPT_SHARC_TRAIN
        if (!CameraLightsInWater())
            return;
        const float3 origin = ComputeRayOrigin(shadingData.posW, shadingData.faceNCorrected, shadingData.PosErrorScale());
        CameraLightDraw draw;
        CameraLightPlan plan;
        if (DrawCameraLight(sampleNext1D(sampleGenerator), draw)
            && PlanCameraLightOutOfWater(draw, shadingData.posW, origin, preScatterPath.GetPixelPos(), plan))
        {
            const float chance = CameraLightChance(
                Average(plan.irradiance) * bsdf.evalPdf(shadingData, plan.path.toLight, kUseBSDFSampling), sampleShare);
            if (sampleNext1D(sampleGenerator) < chance && CameraLightOutOfWaterVisible(plan, origin, preScatterPath.GetPixelPos()))
            {
                const float4 bsdfThp = bsdf.eval(shadingData, plan.path.toLight);
                const float3 irradiance = plan.irradiance / chance;
                const float3 preScatterThp = preScatterPath.GetThp();
                result.AccumulateRadiance(bsdfThp.rgb * irradiance * preScatterThp, bsdfThp.w * Average(irradiance) * Average(preScatterThp));
            }
        }
#endif
    }

    // The random numbers of the light the water scatters toward a path:
    // RTXPT's sample generator under a seed of its own
    // (SampleGenerators.hlsli leaves the seeds from 7 free).
    static const SampleGeneratorEffectSeed kWaterInScatterSeed = (SampleGeneratorEffectSeed)7;

    // Pre-exposed radiance below which the light the water scatters is traced
    // by chance, in proportion (Russian roulette, unbiased): far below what a
    // display shows, so a dim glow spends few shadow rays.
    static const float kInScatterTraceAll = 1.0e-3;

    // The light of the camera's lights that the water scatters once toward a
    // path along a segment of it in the water, from origin along direction
    // for span metres, per unit of the path's throughput at the segment's
    // start: the beam a flashlight draws through the water and the glow about
    // a torch, held in it or shining into it, seen from in the water or from
    // over it. One of the camera's lights is drawn by its luminance
    // (DrawCameraLight), and one place on the segment about it, by angle
    // (Kulla and Fajardo 2012, "Importance Sampling Techniques for Path
    // Tracing in Participating Media", 4.1), the light nearer than 5 cm to
    // the segment taken as 5 cm from it. Its light reaches the place
    // straight from under the water, through the surface from the air
    // (PlanCameraLightFor), and scatters there toward the path by the
    // water's scattering under the delta-Eddington scaling the 10-27 veil
    // used (Joseph, Wiscombe and Weinman 1976: the forward peak, g^2 of the
    // scattering, goes on as light that was never scattered, the rest by
    // Henyey-Greenstein at g / (1 + g)), less what the water takes on both
    // ways (its absorption on the light's, WaterGatheringExtinction on the
    // way back along the segment), past its shadow rays, in the segment's
    // medium (water, WaterSegmentMedium). The water's own light, its sky's and
    // emitters', was the veil's, left out for its cost (owner, 10-28).
    float3 CameraLightInScatter(const PathState path, float3 origin, float3 direction, float span, WaterMedium water,
        const WorkingContext workingContext)
    {
        const float3 scattering = water.scattering;
        if (!any(scattering > 0.0) || !(span > 0.0))
            return 0.0;
        UniformSampleSequenceGenerator sampleGenerator = UniformSampleSequenceGenerator::make(
            SampleGeneratorVertexBase::make(path.GetId(), path.getVertexIndex(), Bridge::getSampleIndex()), kWaterInScatterSeed);
        CameraLightDraw draw;
        if (!DrawCameraLight(sampleNext1D(sampleGenerator), draw))
            return 0.0;
        const float along = dot(draw.position - origin, direction);
        const float reach = max(length(draw.position - (origin + direction * along)), 0.05);
        const float first = atan2(-along, reach);
        const float last = atan2(span - along, reach);
        if (!(last > first))
            return 0.0;
        const float t = clamp(along + reach * tan(lerp(first, last, sampleNext1D(sampleGenerator))), 0.0, span);
        const float3 place = origin + direction * t;
        // The place's pdf along the segment is reach / ((last - first) squared).
        const float squared = reach * reach + (t - along) * (t - along);
        const uint2 pixelPos = path.GetPixelPos();
        CameraLightPlan plan = (CameraLightPlan)0;
        float3 irradiance;
        float3 toward;
        if (draw.inWater)
        {
            const float3 toLight = draw.position - place;
            const float distance = max(length(toLight), 1.0e-4);
            toward = toLight / distance;
            const float beam = draw.beam ? smoothstep(g_Minecraft.flashlightIntensity.w, g_Minecraft.flashlightPosition.w,
                dot(normalize(g_Minecraft.flashlightDirection.xyz), -toward)) : 1.0;
            irradiance = draw.intensity * (g_Minecraft.preExposure * beam / (squared * draw.probability))
                * HomogeneousVolumeSampler::evalTransmittance(water.absorption, distance);
        }
        else
        {
            if (!PlanCameraLightFor(draw, place, place, pixelPos, water, plan))
                return 0.0;
            irradiance = plan.irradiance;
            toward = plan.path.toLight;
        }
        const float g = water.g;
        const float phase = HenyeyGreenstein(dot(toward, direction), g / (1.0 + g));
        float3 light = irradiance * scattering * ((1.0 - g * g) * phase * squared * (last - first) / reach)
            * HomogeneousVolumeSampler::evalTransmittance(WaterGatheringExtinction(water), t);
        const float shown = Luminance(light);
        if (!(shown > 0.0))
            return 0.0;
        if (shown < kInScatterTraceAll)
        {
            const float chance = shown / kInScatterTraceAll;
            if (!(sampleNext1D(sampleGenerator) < chance))
                return 0.0;
            light /= chance;
        }
        if (!draw.inWater)
            return CameraLightVisible(plan, place, pixelPos) ? light : 0.0;
        RayDesc ray;
        ray.Origin = place;
        ray.Direction = toward;
        ray.TMin = 0.0;
        ray.TMax = length(draw.position - place) * 0.9985;
        return Bridge::traceVisibilityRay(ray, path.rayCone, path.getVertexIndex(), pixelPos, workingContext.Debug)
            ? light : 0.0;
    }

#if RTXPT_SHARC_CONSUME
    // The camera's lights at a vertex whose light onward SHaRC's cache brings
    // (SharcQueryHit), which holds none of theirs (ProcessLightSample): their
    // light at the vertex itself, not weighed by the path's throughput, taken
    // live, so a light switched off leaves none of itself behind and one
    // switched on lights at once (owner, 11-05). Their light past the vertex
    // is lost, as a path's past its last bounce is. One of them is drawn by
    // its luminance (DrawCameraLight): one in the vertex's own medium comes
    // straight, one across the surface through it, down into the water
    // (PlanCameraLightFor) or up out of it (PlanCameraLightOutOfWater); it is
    // traced by the chance its unshadowed light weighs against the cache's
    // (CameraLightChance).
    float3 CameraLightAtCacheVertex(const PathState path, const ShadingData shadingData, const ActiveBSDF bsdf,
        const float3 cached, inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
        if (!(Luminance(g_Minecraft.handLightIntensity[0].rgb + g_Minecraft.handLightIntensity[1].rgb
                + g_Minecraft.flashlightIntensity.rgb) > 0.0))
            return 0.0;
        CameraLightDraw draw;
        if (!DrawCameraLight(sampleNext1D(sampleGenerator), draw))
            return 0.0;
        const bool inWater = PathInWater(path);
        if (draw.inWater != inWater)
        {
            const bool flipThin = shadingData.shadingFlags.isThinSurface()
                && (inWater ? shadingData.faceNCorrected.y < 0.0 : shadingData.faceNCorrected.y > 0.0);
            const float3 origin = ComputeRayOrigin(shadingData.posW,
                flipThin ? -shadingData.faceNCorrected : shadingData.faceNCorrected, shadingData.PosErrorScale());
            CameraLightPlan plan;
            if (inWater ? !PlanCameraLightFor(draw, shadingData.posW, origin, path.GetPixelPos(),
                        WaterMediumAt(shadingData.posW), plan)
                    : !PlanCameraLightOutOfWater(draw, shadingData.posW, origin, path.GetPixelPos(), plan))
                return 0.0;
            const float3 radiance = bsdf.eval(shadingData, plan.path.toLight).rgb * plan.irradiance;
            const float chance = CameraLightChance(Average(radiance), Average(cached));
            if (!(sampleNext1D(sampleGenerator) < chance))
                return 0.0;
            const bool visible = inWater ? CameraLightVisible(plan, origin, path.GetPixelPos())
                : CameraLightOutOfWaterVisible(plan, origin, path.GetPixelPos());
            return visible ? radiance / chance : 0.0;
        }
        const bool flipStraight = shadingData.shadingFlags.isThinSurface()
            && dot(shadingData.faceNCorrected, draw.position - shadingData.posW) < 0.0;
        const float3 origin = ComputeRayOrigin(shadingData.posW,
            flipStraight ? -shadingData.faceNCorrected : shadingData.faceNCorrected, shadingData.PosErrorScale());
        const float distance = length(draw.position - origin);
        if (!(distance > 0.0))
            return 0.0;
        const float3 direction = (draw.position - origin) / distance;
        const float beam = draw.beam ? smoothstep(g_Minecraft.flashlightIntensity.w, g_Minecraft.flashlightPosition.w,
            dot(normalize(g_Minecraft.flashlightDirection.xyz), -direction)) : 1.0;
        float fadeOut = 1.0;
        [branch] if (shadingData.ShadowTerminatorK() > 0)
            fadeOut = ComputeLowGrazingAngleFalloff(direction, shadingData.GeometryNormal(), shadingData.ShadowTerminatorK(), 2.0 * shadingData.ShadowTerminatorK());
        float3 irradiance = draw.intensity
            * (g_Minecraft.preExposure * beam * fadeOut / (distance * distance * draw.probability));
        // In the water with the light, the water about the vertex takes its share on the way
        // (ProcessLightSampleInWater).
        if (inWater)
            irradiance *= HomogeneousVolumeSampler::evalTransmittance(WaterMediumAt(shadingData.posW).absorption, distance);
        const float3 radiance = bsdf.eval(shadingData, direction).rgb * irradiance;
        const float chance = CameraLightChance(Average(radiance), Average(cached));
        if (!(sampleNext1D(sampleGenerator) < chance))
            return 0.0;
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.0;
        ray.TMax = distance * 0.9985;
        return Bridge::traceVisibilityRay(ray, path.rayCone, path.getVertexIndex(), path.GetPixelPos(), workingContext.Debug)
            ? radiance / chance : 0.0;
    }
#endif

    // RTXPT's HandleNEE at a vertex under water: its light samples, each
    // through ProcessLightSampleInWater, and the camera's lights through the
    // surface (PlanCameraLight) by the chance their light weighs against the
    // samples' (CameraLightChance), all in the medium of the water about the
    // vertex (WaterMediumAt).
    inline NEEResult HandleNEEInWater(const PathState preScatterPath, const ShadingData shadingData, const ActiveBSDF bsdf,
        inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
        LightSampler lightSampler = Bridge::CreateLightSampler( preScatterPath.GetPixelPos(), preScatterPath.rayCone.getWidth(), preScatterPath.GetSceneLength() );
        SetCloudVertex(shadingData.posW);

        #ifdef RTXPT_NEE_FULL_SAMPLE_COUNT
        const uint fullSamples = RTXPT_NEE_FULL_SAMPLE_COUNT;
        #else
        const uint fullSamples = min(RTXPT_LIGHTING_MAX_SAMPLE_COUNT, workingContext.PtConsts.NEEFullSamples);
        #endif
        #ifdef RTXPT_NEE_TOTAL_CANDIDATE_SAMPLE_COUNT
        const uint candidateSampleCount = RTXPT_NEE_TOTAL_CANDIDATE_SAMPLE_COUNT;
        #else
        const uint candidateSampleCount = workingContext.PtConsts.NEECandidateSamples;
        #endif

        const bool hasNonDeltaLobes = (bsdf.getLobes(shadingData) & (uint)LobeType::NonDelta) != 0;
        if (!hasNonDeltaLobes || lightSampler.IsEmpty() || fullSamples == 0)
            return NEEResult::empty();

        uint localCount, globalCount;
        lightSampler.GetCandidateSampleCounts(candidateSampleCount, localCount, globalCount);

        NEEResult result = NEEResult::empty();
        result.BSDFMISInfo.LightSamplingEnabled = true;
        result.BSDFMISInfo.LightSamplingIsSSC   = lightSampler.IsScreenSpaceCoherent;
        result.BSDFMISInfo.CandidateSamples     = candidateSampleCount;
        result.BSDFMISInfo.FullSamples          = fullSamples;

        const WaterMedium water = WaterMediumAt(shadingData.posW);
        float sampleShare = 0.0;
        [unroll] for (uint sampleIndex = 0; sampleIndex < fullSamples; sampleIndex++)
        {
            LightSample lightSample = GenerateLightSample(workingContext, shadingData, bsdf, candidateSampleCount, localCount, globalCount, sampleGenerator, lightSampler);
            const float3 way = WaterLightWay(lightSample, shadingData.posW);
            if (lightSample.Valid() && any(way != 0.0))
                sampleShare += Average(lightSample.Li) * bsdf.evalPdf(shadingData, way, kUseBSDFSampling) / float(fullSamples);
            ProcessLightSampleInWater(result, lightSample, candidateSampleCount, fullSamples, localCount, globalCount, shadingData, water, bsdf, preScatterPath, lightSampler, sampleGenerator, workingContext);
        }

#if MINECRAFT_DYNAMIC_LIGHTS
        CameraLightThroughSurface(result, sampleShare, preScatterPath, shadingData, water, bsdf, sampleGenerator);
        LightningThroughSurface(result, preScatterPath, shadingData, water, bsdf, sampleGenerator);
#endif
        return result;
    }


#endif

    // Gathers onto the path the light the water scatters once toward its
    // segment from origin along direction for span metres, where the segment
    // is in water before the path's first diffuse bounce (one that loses the
    // scattering's share of the light along it, WaterGatheringExtinction).
    // - The sun's and the sky's (WaterHaze) hold no noise. The build gathers
    //   them on every segment it traces, at every pixel, into the stable light
    //   Ray Reconstruction is given whole. The fill gathers them only past the
    //   build's branches. In the fill, at a quarter of the pixels and 4 times
    //   the weight, they had reached RR as a sparse speckle of the water's
    //   haze (owner, 11-06: "DLSSD is breaking with whatever it is being
    //   fed").
    // - The camera's lights' (CameraLightInScatter), drawn at random, are the
    //   fill's on every segment it traces.
    // Both in the segment's medium (water, WaterSegmentMedium), which its
    // transmittance takes too. SHaRC's training gathers none.
    void GatherWaterInScatter(inout PathState path, float3 origin, float3 direction, float span, WaterMedium water,
        const WorkingContext workingContext)
    {
#if PT_NEE_ENABLED && !NON_PATH_TRACING_PASS && !RTXPT_SHARC_TRAIN
        if (!PathInWater(path) || path.getCounter(PackedCounters::DiffuseBounces) != 0)
            return;
        float3 light = 0.0;
#if PATH_TRACER_MODE!=PT_DENOISING_LAYERS_BUILD && MINECRAFT_DYNAMIC_LIGHTS
        light += CameraLightInScatter(path, origin, direction, span, water, workingContext);
#endif
#if PATH_TRACER_MODE==PT_DENOISING_LAYERS_FILL
        if (!path.hasFlag(PathFlags::denoisingLayerOnBranch))
#endif
            light += WaterHaze(path.GetPixelPos(), origin, direction, span, path.getVertexIndex() == 1, water);
        light *= path.GetThp();
        if (any(light > 0.0))
            AccumulatePathRadiance(workingContext, path, light,
                path.hasFlag(PathFlags::denoisingLayerBaseScatterDiff) ? 0.0 : Average(light), false,
                ShouldCollectGISecondaryRadiance(path));
#endif
    }
}

#endif // MINECRAFT_WATER_LIGHT_HLSLI
