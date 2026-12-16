// The camera frame's particles (native/src/frame/world_rt_particles.h,
// GOAL.md G6): their quads' records, which the particle light pass lights
// without noise for RTXPT's sheets pass (shaders/rtxpt/
// minecraft_particle_sheets.hlsl) to draw into Ray Reconstruction's
// transparency layer. world_rt.rgen includes it after the section table,
// the camera history, the sky and the shadow rays.

// The TLAS instance masks: every instance of the scene but the sheets and
// the camera's hands, and the sheets (kWorldRtSceneMask, kWorldRtSheetMask);
// every ray here leaves out the camera's first-person hands
// (kWorldRtViewModelMask), which RTXPT's camera rays alone meet.
const uint kRayMaskScene = 0x01u;

// A particle quad's record (WorldRtParticleQuadGpuData).
struct ParticleQuadRecord {
    // xyz: its centre in world space; w: vanilla's sky light, 0-15.
    vec4 centreSky;
    // xyz: its centre in the previous frame less now (blocks); w: vanilla's
    // block light, 0-15.
    vec4 motionBlock;
    // rgb: the light it scatters per unit albedo (cd/m^2), the particle
    // light pass's.
    vec4 light;
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer ParticleQuadRecords {
    ParticleQuadRecord v[];
};

// A particle row's quad records, emittersOffset bytes past its materials.
ParticleQuadRecords particleRecords(SectionHitEntry row) {
    uint carry;
    const uint low = uaddCarry(row.materials.x, row.emittersOffset, carry);
    return ParticleQuadRecords(uvec2(low, row.materials.y + carry));
}

// world_rt_material.glsl's emitterLuminance: a white texel glowing at a
// light level (cd/m^2).
float particleLevelLuminance(float level) {
    const float relative = level / 15.0;
    return 133334.0 * 5.0 / 21.0 * relative * relative;
}

// The light a sheet scatters per unit albedo, for the particle light pass:
// the sun or the moon, whichever brings more light now, through one shadow
// ray from its centre; the sky's light over its upper hemisphere, as much as
// vanilla's sky light lets in; and the blocks' light, a source at the
// distance vanilla's block light falls off over, in the flame's colour. A
// thin sheet facing any way scatters on average evenly in all directions,
// so it shows their sum over 4 pi. No random number is drawn: the light
// does not flicker.
const int kParticleSkyDirections = 16;

vec3 particleLight(ParticleQuadRecord record) {
    const vec3 centre = record.centreSky.xyz;
    vec3 fluence = vec3(0.0);
    const float sun = celestialPickWeight(cameraHistory.sky.sunDirection, cameraHistory.sky.sunIlluminance);
    const float moon = celestialPickWeight(cameraHistory.sky.moonDirection, cameraHistory.sky.moonIlluminance);
    const vec4 bodyDirection = sun >= moon ? cameraHistory.sky.sunDirection : cameraHistory.sky.moonDirection;
    const vec4 bodyIlluminance = sun >= moon ? cameraHistory.sky.sunIlluminance : cameraHistory.sky.moonIlluminance;
    if (max(sun, moon) > 0.0 && bodyDirection.y > 0.0) {
        fluence += bodyGroundLight(bodyDirection, bodyIlluminance)
            * shadowTransmittance(centre, bodyDirection.xyz, sceneRayMaximum(centre))
            * cloudTransmittance(centre, bodyDirection.xyz);
    }
    // The upper hemisphere's sky radiance, 4 rings of 4, each direction the
    // centre of an equal solid angle.
    vec3 sky = vec3(0.0);
    for (int index = 0; index < kParticleSkyDirections; ++index) {
        const float ring = (float(index / 4) + 0.5) / 4.0;
        const float azimuth = 2.0 * kPi * (float(index % 4) + 0.125 * float(index / 4)) / 4.0;
        const float cosTheta = 1.0 - ring;
        const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
        sky += skyRadiance(vec3(sinTheta * cos(azimuth), cosTheta, sinTheta * sin(azimuth)));
    }
    fluence += sky * (2.0 * kPi / float(kParticleSkyDirections)) * clamp(record.centreSky.w / 15.0, 0.0, 1.0);
    // A level-L spot lies 15 - L blocks from a level-15 source; a block face
    // at that distance and a half fills about 1 / r^2 of a steradian.
    const float block = clamp(record.motionBlock.w, 0.0, 15.0);
    if (block > 0.0) {
        const float reach = 16.5 - block;
        const vec4 flame = emitterGroupColour(1);
        fluence += (flame.w > 0.5 ? flame.rgb : vec3(1.0)) * particleLevelLuminance(15.0) / (reach * reach);
    }
    return fluence / (4.0 * kPi);
}
