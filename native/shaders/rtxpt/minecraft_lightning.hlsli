// The lightning flashing now (native/src/frame/world_rt_lightning.h) where
// the paths need it past RTXPT's analytic lights, which light every surface
// the paths sample lights at: a bolt's channel as a ray off water or glass
// sees it, which the camera's own view of it (shaders/world_rt_bolt.comp,
// drawn on Ray Reconstruction's output) cannot give, and its light where a
// path reads SHaRC's cache, which keeps none of it (minecraft_nee.hlsli,
// ProcessLightSample), so a flash's light is gone with the flash.

#ifndef MINECRAFT_LIGHTNING_HLSLI
#define MINECRAFT_LIGHTNING_HLSLI

namespace PathTracer
{
#if !RTXPT_SHARC_TRAIN
    // Whether a path's segment toward direction shows the channels: past the
    // camera's own, off mirrors and through panes alone, and turned from the
    // camera's ray, as what runs straight on the camera's view draws.
    bool LightningMirrored(const PathState path, const float3 direction)
    {
        return g_Minecraft.boltCounts.y > 1u && path.getVertexIndex() > 1 && path.isDeltaOnlyPath()
            && !PathInWater(path)
            && dot(direction, Bridge::computeCameraRay(path.GetPixelPos()).dir) < 1.0 - 1.0e-6;
    }

    // The channels' light (pre-exposed) along such a segment from origin, not
    // past reach (m), after travelled metres of the camera's path, whose
    // pixel's cone spreads by spread (rad). A piece of I cd a metre, D metres
    // from the camera as its reflection stands, spread over a Gaussian of
    // angle sigma, gives I / (D sqrt(2 pi) sigma) at its middle line; the
    // brightest piece counts, and the Gaussian ends at three sigma.
    float3 LightningAlongRay(const float3 origin, const float3 direction, const float travelled, const float reach,
        const float spread)
    {
        const float edge = exp(-4.5);
        float brightest = 0.0;
        const uint points = g_Minecraft.boltCounts.y;
        for (uint i = 0u; i + 1u < points; ++i)
        {
            const float4 from = g_Minecraft.boltPoints[i];
            if (!(from.w > 0.0))
                continue;
            const float3 start = from.xyz - origin;
            const float3 piece = g_Minecraft.boltPoints[i + 1u].xyz - from.xyz;
            // The piece's point nearest the segment's line.
            const float along = dot(piece, direction);
            const float apart = dot(piece, piece) - along * along;
            const float share = apart > 1.0e-6
                ? saturate((along * dot(start, direction) - dot(start, piece)) / apart)
                : 0.0;
            const float3 nearest = start + piece * share;
            const float ahead = dot(nearest, direction);
            if (!(ahead > 0.0 && ahead < reach))
                continue;
            const float distance = travelled + ahead;
            const float sigma = max(0.7 * spread, 0.05 / distance);
            const float off = length(nearest - direction * ahead) / (distance * sigma);
            if (off >= 3.0)
                continue;
            brightest = max(brightest,
                from.w * (exp(-0.5 * off * off) - edge) / ((1.0 - edge) * distance * 2.5066283 * sigma));
        }
        return g_Minecraft.boltColour.rgb * brightest;
    }
#endif

#if RTXPT_SHARC_CONSUME
    // The flashes' light at a vertex whose light onward SHaRC's cache brings,
    // taken live from one of their lights, drawn by its light there; as the
    // camera's lights come there (CameraLightAtCacheVertex), the vertex's own,
    // not weighed by the path's throughput; under water through the surface
    // (DrawLightningLight).
    float3 LightningAtCacheVertex(const PathState path, const ShadingData shadingData, const ActiveBSDF bsdf,
        inout UniformSampleSequenceGenerator sampleGenerator, const WorkingContext workingContext)
    {
        const uint lights = g_Minecraft.boltCounts.x;
        if (lights == 0u)
            return 0.0;
        const float3 origin = ComputeRayOrigin(shadingData.posW, shadingData.faceNCorrected, shadingData.PosErrorScale());
        if (PathInWater(path))
        {
            CameraLightDraw draw;
            CameraLightPlan plan;
            if (!DrawLightningLight(shadingData.posW, sampleNext1D(sampleGenerator), draw)
                || !PlanCameraLightFor(draw, shadingData.posW, origin, path.GetPixelPos(),
                    WaterMediumAt(shadingData.posW), plan))
                return 0.0;
            const float3 through = bsdf.eval(shadingData, plan.path.toLight).rgb * plan.irradiance;
            if (!any(through > 0.0) || !CameraLightVisible(plan, origin, path.GetPixelPos()))
                return 0.0;
            return through;
        }
        float total = 0.0;
        for (uint i = 0u; i < lights; ++i)
        {
            const float3 to = g_Minecraft.boltLights[i].xyz - origin;
            total += g_Minecraft.boltLights[i].w / max(dot(to, to), 1.0);
        }
        if (!(total > 0.0))
            return 0.0;
        float rest = sampleNext1D(sampleGenerator) * total;
        float4 light = g_Minecraft.boltLights[0];
        for (uint i = 0u; i < lights; ++i)
        {
            light = g_Minecraft.boltLights[i];
            const float3 to = light.xyz - origin;
            rest -= light.w / max(dot(to, to), 1.0);
            if (rest <= 0.0)
                break;
        }
        const float3 to = light.xyz - origin;
        const float squared = dot(to, to);
        if (!(squared > 0.0))
            return 0.0;
        const float distance = sqrt(squared);
        const float3 direction = to / distance;
        float fadeOut = 1.0;
        [branch] if (shadingData.ShadowTerminatorK() > 0)
            fadeOut = ComputeLowGrazingAngleFalloff(direction, shadingData.GeometryNormal(), shadingData.ShadowTerminatorK(), 2.0 * shadingData.ShadowTerminatorK());
        // The light's I / d^2 over its chance, its weight's share of the total;
        // the two differ only within a metre of it.
        const float irradiance = total * max(squared, 1.0) / squared * fadeOut;
        const float3 radiance = bsdf.eval(shadingData, direction).rgb * g_Minecraft.boltColour.rgb * irradiance;
        if (!any(radiance > 0.0))
            return 0.0;
        float3 reliefExitPosW;
        if (g_HitRelief.active && ReliefShadowOccluded(g_HitRelief, direction, reliefExitPosW))
            return 0.0;
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.0;
        ray.TMax = distance * 0.9985;
        if (g_HitRelief.active)
            ray = ReliefVisibilityRay(reliefExitPosW, g_HitRelief.macroFaceNormal, shadingData.PosErrorScale(),
                origin, direction, distance);
        return Bridge::traceVisibilityRay(ray, path.rayCone, path.getVertexIndex(), path.GetPixelPos(), workingContext.Debug)
            ? radiance : 0.0;
    }
#endif
}

#endif // MINECRAFT_LIGHTNING_HLSLI
