// The light Minecraft's emitting blocks give off, as the bridge's hits see
// it (minecraft_material.hlsli) and as NEE-AT's triangle lights carry it
// (minecraft_emitters.hlsl): the HLSL twin of world_rt_emission.glsl. The
// including file declares g_Minecraft before it.

#ifndef MINECRAFT_EMISSION_HLSLI
#define MINECRAFT_EMISSION_HLSLI

float3 RgbFromPacked(uint packed)
{
    return float3(float((packed >> 16) & 255u), float((packed >> 8) & 255u), float(packed & 255u)) / 255.0;
}

// The luminance of linear Rec.709: the Y row of its RGB to XYZ matrix (SMPTE
// RP 177-1993, as native/src/material/cie_colour.cpp builds it).
static const float3 kRec709Luminance = float3(0.2126, 0.7152, 0.0722);

// The luminance of a white texel of a block that emits at level 15, 5/21 of
// the luminous solar constant's lux, as native/src/scene/section_hit_blob.h
// gives it (cd/m^2).
static const float kFullLevelLuminance = 133334.0 * 5.0 / 21.0;

// The luminance of a white texel of a block that emits light at a level.
float EmitterLuminance(float level)
{
    const float relative = level / 15.0;
    return kFullLevelLuminance * relative * relative;
}

// The black-body group of flames (material/black_body_emitters.h).
static const int kEmitterGroupFlame = 1;

float4 EmitterGroupColour(int emitterGroup)
{
    return emitterGroup > 0 && emitterGroup < 8 ? g_Minecraft.emitterGroups[emitterGroup] : float4(0.0, 0.0, 0.0, 0.0);
}

// The brightness of every emitting block (Spectra's Emitters > Brightness),
// in slot 0's w; 1 before any settings arrive.
float EmitterBrightness()
{
    const float brightness = g_Minecraft.emitterGroups[0].w;
    return brightness > 0.0 ? brightness : 1.0;
}

// The colour a texel gives its light off in, times its group's brightness:
// its quad's black body's at the texel's luminance, or its own while the
// group keeps its texture's colour (or it has no group).
float3 EmittedColour(float3 visibleAlbedo, int emitterGroup)
{
    const float4 group = EmitterGroupColour(emitterGroup);
    if (group.w > 0.0)
        return group.rgb * (group.w * dot(visibleAlbedo, kRec709Luminance));
    return group.w < 0.0 ? visibleAlbedo * -group.w : visibleAlbedo;
}

// An emitter's colour at unit luminance times its group's brightness, from
// its packed mean (GpuSectionEmitter material.y): its black body's while the
// group glows as one, else its texels' mean, whose luminance the emitter's
// intensity carries. With that luminance it is EmittedColour's mean over the
// emitter's texels.
float3 EmitterLightColour(int colour)
{
    const float4 group = EmitterGroupColour(int(uint(colour) >> 24u));
    if (group.w > 0.0)
        return group.rgb * group.w;
    const float3 mean = RgbFromPacked(uint(colour));
    return mean / max(dot(mean, kRec709Luminance), 1.0e-6) * (group.w < 0.0 ? -group.w : 1.0);
}

#endif // MINECRAFT_EMISSION_HLSLI
