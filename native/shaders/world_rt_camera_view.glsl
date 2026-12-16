// What the camera's rays and the clouds in front of them share between
// world_rt.rgen's passes and world_rt_cloud_march.comp. The including shader
// declares pc (the push constants' camera vectors), includes
// world_rt_sky.glsl, world_rt_random.glsl and world_rt_clouds.glsl first, and
// declares kSkyDistance.

const float kFirstHitDebug = kSkyDistance + 2.0;

// The camera ray's direction through a point of the render image, in render
// pixels from its top left corner.
vec3 cameraDirection(vec2 samplePosition, vec2 size) {
    const vec2 uv = (samplePosition / size) * 2.0 - 1.0;
    const float tanHalfFov = tan(radians(max(pc.cameraForward.w, 1.0)) * 0.5);
    const float aspect = max(pc.cameraOrigin.w, 0.01);
    return normalize(
        pc.cameraForward.xyz
        + pc.cameraRight.xyz * (uv.x * tanHalfFov * aspect)
        - pc.cameraUp.xyz * (uv.y * tanHalfFov));
}

// PG §3.7.2, §3.7.3: the jitter shifts the projection, moving the image by
// +currentJitter render pixels (y down, the motion vectors' axes), so the
// pixel's centre samples the unjittered screen at its centre minus the
// jitter. The jitter is zero unless Ray Reconstruction runs. The sign is
// unverified on hardware.
vec2 cameraSamplePosition(uvec2 pixel) {
    return vec2(pixel) + vec2(0.5) - cameraHistory.currentJitter.xy;
}

#if OVERLAY || CLOUD_MARCH
// The clouds along a pixel's camera ray out to its first hit: their light
// and what they let through; and how far along the ray they begin, at most
// kSkyDistance.
vec4 overlayClouds(uvec2 pixel, vec2 renderSize, float firstHit, out float front) {
    front = kSkyDistance;
    if (cameraHistory.visuals.info.x != 0 || firstHit == kFirstHitDebug) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    const uint frameIndex = uint(max(cameraHistory.presentTiming.y, 0.0));
    uint seed = hashSeed(pixel.x * 1973u + pixel.y * 9277u + hashSeed(frameIndex) + 4241u);
    const vec3 direction = cameraDirection(cameraSamplePosition(pixel), renderSize);
    // Most of the ground meets the scene before the layer. The sky's
    // radiance (both bodies' passes) is worked out only where the march meets
    // a cloud, which hazes toward it. High-altitude ice clouds are composited
    // at native resolution in OVERLAY, so this pass marches only low/mid layers.
    const float marchLimit = firstHit >= kSkyDistance - 4.0 ? 1.0e9 : firstHit;
    if (!cloudsAlongVolumetric(pc.cameraOrigin.xyz, direction, marchLimit)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    const CloudSample clouds = traceClouds(pc.cameraOrigin.xyz, direction, marchLimit, cloudStepsCamera(),
        vec3(-1.0), nextRandom(seed), false);
    front = clouds.front < 1.0e20 ? min(clouds.front, 65000.0) : kSkyDistance;
    return vec4(min(clouds.radiance, vec3(65000.0)), clouds.transmittance);
}

// The pixel of each 2 x 2 block the march by twos takes this frame, each
// of the four in turn, diagonals first.
uvec2 cloudViewPixel(uvec2 block) {
    const uint phase = uint(max(cameraHistory.presentTiming.y, 0.0)) & 3u;
    return block * 2u + uvec2(phase == 1u || phase == 2u ? 1u : 0u, phase == 1u || phase == 3u ? 1u : 0u);
}
#endif
