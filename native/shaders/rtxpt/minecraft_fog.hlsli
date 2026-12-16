// The fog of the place a ray meets. The camera's own ray takes it in the
// guides pass (minecraft_denoising_guides.hlsl) and every ray past it where
// it hits (minecraft_handle_hit.hlsli), by where the surface stands rather
// than how far the ray ran, so a reflection fades as what it reflects does.

#ifndef MINECRAFT_FOG_HLSLI
#define MINECRAFT_FOG_HLSLI

#include "minecraft_bindings.hlsli"

// Minecraft's linear_fog_value (include/fog.glsl); an end of 0 is no such fog.
float LinearFogValue(const float distance, const float fogStart, const float fogEnd)
{
    if (fogEnd <= 0.0 || distance <= fogStart)
        return 0.0;
    return distance >= fogEnd ? 1.0 : (distance - fogStart) / (fogEnd - fogStart);
}

// How much of a surface this far from the camera the end of the loaded world
// hides, as Minecraft's core shaders take it: fog_cylindrical_distance against
// the render distance's fog.
float WorldEdgeFog(const float3 fromCamera)
{
    return LinearFogValue(max(length(fromCamera.xz), abs(fromCamera.y)), g_Minecraft.fogDistances.z, g_Minecraft.fogDistances.w);
}

// How much of the fog's colour vanilla's sky disc shows along a camera ray
// (SkyRenderer's disc, sky.vsh and sky.fsh): a fan 16 blocks over the camera
// out to a rim 512 blocks round, whose fog is linear in the distance its
// vertices carry, 16 at its middle and sqrt(512^2 + 16^2) at its rim, from 0
// to the sky's fog end (FogData.skyEnd). The ray meets the disc's plane
// 16 / tan(elevation) out; past the rim and below the horizon only the clear
// colour, the fog's, shows. 0 without a fog end (MinecraftConstants
// fogSkyFade).
float SkyDiscFog(const float3 rayDir, const float skyEnd)
{
    if (skyEnd <= 0.0)
        return 0.0;
    const float reach = 16.0 * length(rayDir.xz);
    if (rayDir.y * 512.0 <= reach)
        return 1.0;
    const float rim = sqrt(512.0 * 512.0 + 16.0 * 16.0);
    return saturate((16.0 + (rim - 16.0) * (reach / rayDir.y) / 512.0) / skyEnd);
}

#endif // MINECRAFT_FOG_HLSLI
