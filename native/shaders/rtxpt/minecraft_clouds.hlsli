// The clouds the paths see past the camera's own rays (GOAL.md: photoreal
// clouds), as the GLSL trace's passes made them this frame before RTXPT's
// (frame/world_rt_frame_graph.h, record_world_rt_clouds; shaders/
// world_rt_clouds.glsl): the camera's own rays see them in the overlay the
// GLSL trace lays over the radiance (shaders/world_rt.rgen, OVERLAY), and
// every other ray that leaves the scene, and every light sample of the sky,
// sees them here (CloudedSky):
// - the sky's map (CLOUD_ENV under RTXPT): along each direction from the
//   camera the clouds' own light (cd/m^2) and what they let through of what
//   lies past them, read toward where its clouds stand, so that they keep
//   their place seen from elsewhere;
// - the sun's or moon's disc, whichever lights the clouds, takes in place of
//   the map's what the clouds over the vertex let through toward it: the
//   shadow volume and far map's optical depth and the cirrus' veil
//   (CloudTransmittance), their shadows on the world.
// The sky cube holds the sky and the discs before any cloud
// (shaders/world_rt_sky_cube.comp), as the camera's rays see it.

#ifndef MINECRAFT_CLOUDS_HLSLI
#define MINECRAFT_CLOUDS_HLSLI

#include "minecraft_bindings.hlsli"

// The clouds' images (frame/world_rt_clouds.h), in GENERAL, bound while the
// frame has clouds (MinecraftConstants.cloudShadow.w): the optical depth
// toward the body over the shadow volume and far map, each as log(1 +
// depth) and exp(-depth). The flat maps also store ice transmittance and
// the height of the upper occupied sample, computed with the camera model.
Texture3D<float2>                                   t_CloudShadow           : register(t20);
Texture2D<float4>                                   t_CloudFarShadow        : register(t21);
Texture2D<float4>                                   t_CloudEnvironment      : register(t23);
Texture2D<float2>                                   t_CloudEnvironmentHeight : register(t24);
// The camera's own clouds as the last frame left them, at High cloud quality
// (frame/world_rt_clouds.h, view_states): their light and what they let
// through; where along each ray they begin and how far it reached, its first
// hit (65504 m for the sky).
Texture2D<float4>                                   t_CloudView             : register(t25);
Texture2D<float2>                                   t_CloudViewDepth        : register(t27);
SamplerState                                        s_CloudClamp            : register(s4);
SamplerState                                        s_CloudEnvironment      : register(s6);

// Altitudes count from Minecraft's sea level.
static const float kCloudSeaLevel = 63.0;
static const float kCloudPi = 3.14159265358979;

// Where the vertex whose light samples NEE takes stands
// (minecraft_nee.hlsli, HandleNEE; minecraft_water_light.hlsli): the
// environment's light samples (EnvironmentQuadLight::SampleLocalSpace)
// are taken from there (CloudedSkyAtVertex). And what the clouds over it
// let through toward the body that lights them, worked out once a vertex
// where a sample first falls in the body's disc (negative before): NEE-AT
// draws the sun's disc for most of a vertex's candidates in daylight.
static float3 g_CloudVertex = float3(0.0, 0.0, 0.0);
static bool g_CloudVertexSet = false;
static float g_CloudVertexThrough = -1.0;

void SetCloudVertex(const float3 position)
{
    g_CloudVertex = position;
    g_CloudVertexSet = true;
    g_CloudVertexThrough = -1.0;
}

bool CloudsEnabled()
{
    return g_Minecraft.cloudShadow.w > 0.5;
}

// The far map (the image's left square) or the ground's (the square to its
// right, from the top) at uv over the map (world_rt_clouds.glsl,
// cloudFlatShadow).
float4 CloudFlatShadow(float2 uv, bool groundMap)
{
    uint width;
    uint height;
    t_CloudFarShadow.GetDimensions(width, height);
    const float2 size = float2(width, height);
    const float side = groundMap ? size.x - size.y : size.y;
    const float2 texel = clamp(uv * side, 0.5, side - 0.5) + float2(groundMap ? size.y : 0.0, 0.0);
    return t_CloudFarShadow.SampleLevel(s_CloudClamp, texel / size, 0.0);
}

// The same transmission as world_rt_clouds.glsl, evaluated once per
// shadow texel. A ground hit needs just one filtered sample in most views.
float CloudTransmittance(float3 p, float3 toBody)
{
    if (!CloudsEnabled() || toBody.y <= 0.0)
        return 1.0;
    const float baseY = g_Minecraft.cloudLayer.x + kCloudSeaLevel;
    const float2 under = p.xz + toBody.xz * ((baseY - p.y) / max(toBody.y, 0.001));
    const float2 uv = (under - g_Minecraft.cloudGroundShadow.xz) / max(g_Minecraft.cloudGroundShadow.y, 1.0);
    const float2 edge = min(uv, 1.0 - uv);
    const float weight = g_Minecraft.cloudGroundShadow.y > 0.0 ? smoothstep(0.0, 0.1, min(edge.x, edge.y)) : 0.0;
    float4 map = 0.0;
    if (weight > 0.0)
        map = CloudFlatShadow(uv, true);
    if (weight < 1.0)
        map = lerp(CloudFlatShadow((under - g_Minecraft.cloudFarShadow.xz) / g_Minecraft.cloudFarShadow.y, false),
            map, weight);
    const float ice = g_Minecraft.cloudLayer.w > 0.0 && p.y < g_Minecraft.cloudLayer.z + kCloudSeaLevel ? map.z : 1.0;
    if (p.y <= baseY)
        return map.y * ice;
    if (p.y >= g_Minecraft.cloudLayer.y + kCloudSeaLevel)
        return ice;
    const float2 at = (p.xz - g_Minecraft.cloudShadow.xz) / g_Minecraft.cloudShadow.y;
    const float h = (p.y - baseY) / max(g_Minecraft.cloudLayer.y - g_Minecraft.cloudLayer.x, 1.0);
    const float t = all(at > 0.0) && all(at < 1.0)
        ? t_CloudShadow.SampleLevel(s_CloudClamp, float3(at.x, h, at.y), 0).y
        : exp(-(exp(map.x) - 1.0) * (1.0 - h));
    return ice * t;
}

// The sky's map: equirectangular, u the azimuth from -x through +z, v from
// the zenith down to the nadir (world_rt_clouds.glsl, cloudEnvironmentUv).
float2 CloudEnvironmentUv(float3 direction)
{
    return float2(frac(atan2(direction.z, direction.x) / (2.0 * kCloudPi) + 0.5),
        acos(clamp(direction.y, -1.0, 1.0)) / kCloudPi);
}

// The camera's own clouds where it saw the point toCloud (from the camera,
// m) in the last frame, at its render's sharpness: the point taken into
// that frame's view by its offset from that camera (minecraft_camera.hlsli's
// way, no world coordinates), read from the clouds it left there where its
// ray reached past the point (no terrain before it); how much of it to take
// in weight, 0 off the image, behind terrain or with no view bound, fading
// over the image's outer 5%.
float4 CloudViewed(float3 toCloud, out float weight)
{
    weight = 0.0;
    if (!(g_Minecraft.cloudView.z > 0.5))
        return 0.0;
    const float3 fromPrevious = toCloud + g_Minecraft.cameraMoved.xyz;
    const float4 clip = mul(float4(fromPrevious, 0.0), g_Const.previousView.matWorldToClipNoOffset);
    if (!(clip.w > 0.0))
        return 0.0;
    const float2 screen = float2(0.5, -0.5) * (clip.xy / clip.w) + 0.5;
    const float inside = min(min(screen.x, 1.0 - screen.x), min(screen.y, 1.0 - screen.y));
    if (!(inside > 0.0))
        return 0.0;
    const float2 uv = screen * g_Minecraft.cloudView.xy;
    const float reached = t_CloudViewDepth.SampleLevel(s_CloudClamp, uv, 0.0).y;
    if (!(reached > 0.95 * length(fromPrevious)))
        return 0.0;
    weight = saturate(inside * 20.0);
    return t_CloudView.SampleLevel(s_CloudClamp, uv, 0.0);
}

// The clouds along direction from origin as the sky's map holds them: rgb
// their own light (cd/m^2), a what they let through. The map looks out from
// the camera: the ray goes out to the height its clouds hide the sky at,
// and the map is read toward that point; the columns this frame did not
// remake (cloudGroundShadow.w the parts it is made by, cloudFarShadow.w the
// frame's part; RtxptClouds::environment_parts) look out from where the
// camera was the frame before, or up to three frames before: a camera
// flying 30 m/s moves some 1.3 m in three frames, a twelfth of a texel at
// the clouds' 1.3 km. sharp: a ray that left
// the scene, whose clouds a mirror shows: where that point lay in the
// camera's own view the frame before, its clouds come from there instead
// (CloudViewed), as sharp as the camera sees them, blended in at the view's
// edges (owner, 11-06: "Cloud reflections are low resolution. They must be
// 1 to 1"); the map's texel is some 0.7 degrees, twenty pixels of 4K.
float4 CloudEnvironment(float3 origin, float3 direction, bool sharp)
{
    float2 uv = CloudEnvironmentUv(direction);
    const float2 height = t_CloudEnvironmentHeight.SampleLevel(s_CloudEnvironment, uv, 0.0);
    float viewedWeight = 0.0;
    float4 viewed = 0.0;
    if (height.y > 1.0e-3 && direction.y > 0.01)
    {
        const float t = (height.x / height.y - origin.y) / direction.y;
        if (t > 0.0)
        {
            const float3 cloud = origin + direction * t;
            uv = CloudEnvironmentUv(normalize(cloud - g_Minecraft.cloudCamera.xyz));
            const uint parts = max(uint(g_Minecraft.cloudGroundShadow.w), 1u);
            uint width;
            uint height;
            t_CloudEnvironment.GetDimensions(width, height);
            if (g_Minecraft.cloudCamera.w > 0.5
                && uint(floor(frac(uv.x) * float(width))) % parts != uint(g_Minecraft.cloudFarShadow.w) % parts)
                uv = CloudEnvironmentUv(normalize(cloud - g_Minecraft.cloudPreviousCamera.xyz));
            if (sharp)
                viewed = CloudViewed((origin - g_Const.ptConsts.camera.PosW) + direction * t, viewedWeight);
        }
    }
    const float4 mapped = t_CloudEnvironment.SampleLevel(s_CloudEnvironment, uv, 0.0);
    return viewedWeight > 0.0 ? lerp(mapped, viewed, viewedWeight) : mapped;
}

// Whether direction falls in the drawn disc of the body that lights the
// clouds, as far as the sky cube holds its light (MinecraftConstants.cloudBody).
bool InCloudBodyDisc(float3 direction)
{
    return dot(direction, g_Minecraft.cloudBody.xyz) > g_Minecraft.cloudBody.w;
}

// The sky given what the sky cube holds (sky, the path tracer's radiance):
// the clouds' own light, half floats' as the overlay keeps it, and through
// of the sky.
float3 CloudedSkyLight(float4 clouds, float through, float3 sky)
{
    return min(max(clouds.rgb, 0.0), 65000.0) * g_Minecraft.preExposure + through * sky;
}

// The sky along direction from origin, a vertex past the camera's own ray,
// given what the sky cube holds there: the clouds before it, and what they
// let through of it. Within the disc of the body that lights the clouds,
// what lets its light through is what lies over origin toward it: the
// clouds' shadow there, where the map holds the camera's sight of the disc.
float3 CloudedSky(float3 origin, float3 direction, float3 sky)
{
    if (!CloudsEnabled())
        return sky;
    const float4 clouds = CloudEnvironment(origin, direction, true);
    const float through = InCloudBodyDisc(direction) ? CloudTransmittance(origin, g_Minecraft.cloudBody.xyz)
                                                     : saturate(clouds.a);
    return CloudedSkyLight(clouds, through, sky);
}

// CloudedSky from the vertex NEE takes its light samples at
// (SetCloudVertex), whose shadow toward the body it works out once.
float3 CloudedSkyAtVertex(float3 direction, float3 sky)
{
    if (!CloudsEnabled() || !g_CloudVertexSet)
        return sky;
    const float4 clouds = CloudEnvironment(g_CloudVertex, direction, false);
    float through = saturate(clouds.a);
    if (InCloudBodyDisc(direction))
    {
        if (g_CloudVertexThrough < 0.0)
            g_CloudVertexThrough = CloudTransmittance(g_CloudVertex, g_Minecraft.cloudBody.xyz);
        through = g_CloudVertexThrough;
    }
    return CloudedSkyLight(clouds, through, sky);
}

#endif // MINECRAFT_CLOUDS_HLSLI
