// The auto exposure's shared definitions: the state the resolve carries from
// frame to frame, whose exposure the present pass multiplies by; the
// histogram the meter fills each frame; and the histogram's luminance scale.
// world_rt_exposure_meter.comp, world_rt_exposure_resolve.comp and
// world_rt_present.comp include it after enabling GL_EXT_buffer_reference
// and GL_EXT_buffer_reference_uvec2.
// Design credits: native/src/frame/world_rt_exposure.h.

#ifndef WORLD_RT_EXPOSURE_GLSL
#define WORLD_RT_EXPOSURE_GLSL

// The histogram's populations, by what the primary ray found: a surface that
// only reflects, nothing (sky, sun, moon, stars), or a surface that emits.
const uint kExposureSurface = 0u;
const uint kExposureEnvironment = 1u;
const uint kExposureEmissive = 2u;

// Each population has kExposureBins bins over log2 luminance (cd/m^2) in
// [-20, 16) at 8 bins per stop, from a moonless night surface (about
// 2^-17 cd/m^2) to sunlit snow (about 2^15): bin i covers
// [-20 + i / 8, -20 + (i + 1) / 8). Population p's bin i is at 288 p + i
// (kWorldRtExposureBinsPerPopulation, kWorldRtExposureHistogramBins).
const uint kExposureBins = 288u;
const uint kExposureHistogramBins = 3u * kExposureBins;
// After the bins, two words: the samples' eye-field weights in 1/256, and
// those weights times their light's scotopic over photopic ratio (in 1/64 to
// 1023/64, which holds any light's, BT.709's red 0.21 to blue 13.57; then in
// 1/1024 of the weight, so that no sample's exceeds its weight), each frame's
// total under 2^32 as the bins' is.
const uint kExposureScotopicWeight = kExposureHistogramBins;
const uint kExposureScotopicRatio = kExposureHistogramBins + 1u;
// Then the eye's field (psychov-research research/14-radser2-psychovisual-
// change-report.md, P1): the light the eye adapts to, apart from the camera's
// photographic policy. Its kExposureBins bins over the same scale take each
// sample's own luminance, with no cloud discount and no population caps,
// weighted by the eye's field weight in 1/65535 (16 bits, so that a
// Watson-derived weight keeps its periphery: in 1/255 it drops 15.8% of the
// weight, research/13 §5). A weight w adds w / 256 to the high bin and w mod
// 256 to the low one, each at most 255 a sample, so both stay under 2^32 as
// the populations' bins do; the bin's weight is 256 high + low.
const uint kExposureFieldHigh = kExposureHistogramBins + 2u;
const uint kExposureFieldLow = kExposureFieldHigh + kExposureBins;
const uint kExposureHistogramWords = kExposureFieldLow + kExposureBins;
const uint kExposureFieldUniform = 1u;
const uint kExposureFieldWatson = 2u;
// Scotopic over photopic luminance of linear BT.709: world_rt_eye.glsl's rod
// excitations kNightRod, times D65's ratio 2.47 over white's excitation
// 0.517336, so that white gives 2.47.
const vec3 kExposureScotopicRgb = vec3(0.00932417853, 0.302843264, 0.205168304) * (2.47 / 0.517336);
const int kExposureLowestStop = -20;
const int kExposureBinsPerStop = 8;
// 2^-20 cd/m^2: this and anything darker, 0 included, goes to bin 0.
const float kExposureLowestLuminance = 1.0 / 1048576.0;

// std430 mirror of WorldRtExposureState (240 bytes). The meter writes only the
// centre probe; the resolve writes the rest.
layout(buffer_reference, std430, buffer_reference_align = 16) buffer ExposureState {
    // The meter's sample at the ring's centre: its radiance (cd/m^2) with
    // negative components raised to 0, and its population as a float.
    vec4 centreProbe;
    // What the present pass multiplies radiance by.
    float exposure;
    // 1 once a resolve has metered a frame; the host clears the state to 0.
    uint initialized;
    float ev100;
    float log2Target;
    float log2Applied;
    // The weighted counts of the lowest and the highest bin, over the
    // metered weight (at least 1).
    float clipLowFraction;
    float clipHighFraction;
    // The host's reset sequence the applied exposure adapted under.
    uint resetSequence;
    // The scales the caps left the environment and the emitters, and their
    // scaled shares of the metered weight.
    float environmentScale;
    float environmentFraction;
    float emissiveScale;
    float emissiveFraction;
    // The adaptation law's compensation (EV), never above 0.
    float compensation;
    // The histogram's total after the caps' scales, in 1/256 of a centre
    // sample's weight.
    float meteredWeight;
    // PsychoVisual's eye (world_rt_eye.glsl), 1 when the last resolve ran it:
    // the neural adapting luminance (log2 cd/m^2), the cone pigment left
    // unbleached, the pupil (mm), the retinal illuminance (td) and the
    // bleaching after-effect (log10).
    uint eyeActive;
    float eyeLog2Neural;
    float eyePigment;
    float eyePupilMm;
    float eyeTrolands;
    float eyeAfterEffect;
    // The scene light's scotopic over photopic luminance, the rods' bleached
    // fraction (opsin), their fast and slow memories (log10 scotopic td) and
    // loss (log10), and the deficit the display shows (log10, the better of
    // the cone and the rod path).
    float eyeScotopicRatio;
    float eyeRodOpsin;
    float eyeRodFast;
    float eyeRodSlow;
    float eyeRodLoss;
    float eyeDeficit;
    // The eye reset sequence the eye's state belongs to, and the slow
    // adaptation stage's light (log2 cd/m^2).
    uint eyeResetSequence;
    float eyeLog2Slow;
    // Colour adaptation (world_rt_eye.glsl, eyeColourAdaptation): the matrix
    // on linear BT.709 rows, the two filters' log gains (CAT16 RGB, xyz), and
    // the adopted white: chromaticity xy, white luminance (cd/m^2), confidence.
    vec4 eyeWhite[3];
    vec4 eyeChromaticFast;
    vec4 eyeChromaticSlow;
    vec4 eyeAdoptedWhite;
    // The eye's field (kExposureFieldHigh), which its state adapts to: x its
    // trimmed mean luminance (log2 cd/m^2) and y its weight (in samples); z
    // the camera window's mean light (log2 cd/m^2), which the eye meters the
    // night by, and w how far into the night the eye's law is (0 to 1).
    vec4 eyeField;
};

// Each meter workgroup's sums over its lit surfaces (CIE XYZ of their
// irradiance, and their count), for the adopted white; the resolve adds them
// in order, so the sum is the same every run.
layout(buffer_reference, std430, buffer_reference_align = 16) buffer ExposureAdoptedWhite {
    vec4 groups[];
};
const uint kExposureMaxMeterGroups = 131072u;

// One frame's histogram: each sample adds its centre weight, a whole number
// of 1/256, to one bin, so every bin is an exact integer sum.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer ExposureHistogram {
    uint bins[];
};

// ITU-R BT.709-6, item 3.2: the luminance of linear BT.709 RGB.
float exposureLuminance(vec3 rgb) {
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}

// Whether a value is neither infinite nor NaN, read from its exponent bits,
// which no fast-math assumption about NaN can fold away.
bool exposureIsFinite(float value) {
    return (floatBitsToUint(value) & 0x7F800000u) != 0x7F800000u;
}

bool exposureIsFinite(vec3 value) {
    return all(notEqual(floatBitsToUint(value) & 0x7F800000u, uvec3(0x7F800000u)));
}

// The mantissa fields m at which 1 + m / 2^23 reaches 2^(j / 8), j = 1 to 7:
// ceil((2^(j / 8) - 1) 2^23). Each product lies at least 0.06 from an
// integer, so any double-precision evaluation finds the same ceilings.
const uint kExposureEighthStopMantissas[7] = uint[](
    759234u, 1587185u, 2490071u, 3474676u, 4548395u, 5719293u, 6996167u);

// The bin of a luminance, floor(8 (log2 y + 20)) clamped to [0, 287], exact
// for every float rather than to log2's rounding. A normal float y is
// (1 + m / 2^23) 2^(e - 127), so floor(log2 y) is e - 127, and the eighth of
// a stop is the count of 2^(j / 8) that 1 + m / 2^23 reaches. y at or below
// 2^-20, 0 included, is bin 0; log2 y at or above 16, infinity included, is
// bin 287.
uint exposureBin(float luminance) {
    if (!(luminance > kExposureLowestLuminance)) {
        return 0u;
    }
    const uint bits = floatBitsToUint(luminance);
    const int stop = int(bits >> 23) - 127;
    const uint mantissa = bits & 0x007FFFFFu;
    int eighth = 0;
    for (int j = 0; j < 7; ++j) {
        eighth += mantissa >= kExposureEighthStopMantissas[j] ? 1 : 0;
    }
    return uint(clamp(
        (stop - kExposureLowestStop) * kExposureBinsPerStop + eighth,
        0,
        int(kExposureBins) - 1));
}

// A bin's representative log2 luminance: the centre of its interval.
float exposureBinCentre(uint bin) {
    return float(kExposureLowestStop) + (float(bin) + 0.5) / float(kExposureBinsPerStop);
}

#endif
