// Portions of this file are translated from the Prague sky model's reference
// implementation (PragueSkyModel.cpp), Copyright 2022 Charles University,
// under the Apache License 2.0 (LICENSES/Apache-2.0.txt). Changes: C++ ported
// to GLSL over RADSER2's GPU layout of the dataset; each translated part names
// the reference function it follows.
// The sky's light, for the path tracer in the raygen shader where a path
// leaves the scene.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

#include "world_rt_camera_history.glsl"

const float kPi = 3.14159265359;

// The Prague sky model (native/src/sky/prague_sky.h), evaluated for every ray
// as its reference implementation does (PragueSkyModel::evaluateModel and
// transmittance), from the dataset's coefficients read through the buffer's
// device address, its sums regrouped: the transmittance's summed when
// loaded, the sky's each frame (shaders/world_rt_sky_tables.comp).
// The reference's observer 50 m above a planet of radius 6378 km under an
// atmosphere 100 km deep, and its DIST_TO_EDGE (m).
const float kPraguePlanetRadius = 6378000.0;
const float kPragueObserverAltitude = 50.0;
const float kPragueAtmosphereDepth = 100000.0;
const float kPragueDistanceToEdge = 1571524.413613;

// The frame's tables of the sky's sums (shaders/world_rt_sky_tables.comp).
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer PragueTables {
    float values[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer PragueValues {
    float values[];
};

// The bright stars' table (native/src/sky/bright_stars.h): per cell of the
// cube about the equatorial frame the word its star indices start at and
// their count, then the indices; per star its direction and its light above
// the atmosphere over the sun's.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer BrightStarWords {
    uint words[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer BrightStarVectors {
    vec4 vectors[];
};

// kBrightStarCells and kBrightStarReachDegrees (sky/bright_stars.h).
const uint kBrightStarCells = 32u;
const float kBrightStarReach = 0.5 * kPi / 180.0;
// Rec.709's luminance weights.
const vec3 kStarLuminance709 = vec3(0.2126, 0.7152, 0.0722);

// The moon's albedo map (native/src/sky/moon_albedo.h), four bytes a word.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer MoonAlbedoWords {
    uint words[];
};

// The End's sky (native/src/sky/end_sky.h): a cell's radiance (rgb, cd/m^2).
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer EndSkyCells {
    vec4 cells[];
};

// The End's sky along d as vanilla draws it (SkyRenderer.buildEndSky): a cube
// about the camera whose face the larger axis of d picks, each face's UVs 0 to
// 16 by its rotation of the quad at y = -100, and the texture repeating, its
// nearest cell taken.
vec3 endSkyRadiance(vec3 d) {
    const vec3 a = abs(d);
    vec2 uv;
    if (a.y >= a.x && a.y >= a.z) {
        uv = d.y < 0.0 ? vec2(1.0 + d.x / a.y, 1.0 + d.z / a.y) : vec2(1.0 + d.x / a.y, 1.0 - d.z / a.y);
    } else if (a.z >= a.x) {
        uv = d.z < 0.0 ? vec2(1.0 + d.x / a.z, 1.0 - d.y / a.z) : vec2(1.0 + d.x / a.z, 1.0 + d.y / a.z);
    } else {
        uv = d.x > 0.0 ? vec2(1.0 + d.y / a.x, 1.0 + d.z / a.x) : vec2(1.0 - d.y / a.x, 1.0 + d.z / a.x);
    }
    const uint cells = cameraHistory.sky.endSky.z;
    const uvec2 cell = min(uvec2(fract(8.0 * uv) * float(cells)), uvec2(cells - 1u));
    return EndSkyCells(cameraHistory.sky.endSky.xy).cells[cell.y * cells + cell.x].rgb;
}

// The angle between unit vectors, accurate near 0 and pi where acos of their
// dot product is not: 2 atan(|a - b| / |a + b|).
float unitAngle(vec3 a, vec3 b) {
    return 2.0 * atan(length(a - b), length(a + b));
}

// The reference's getInterpolationParameter over the count breaks from first:
// the break below the value (clamped to the breaks) and the fraction of the
// way to the next, 0 at the last.
void pragueInterpolation(
    PragueValues data,
    uint first,
    uint count,
    float value,
    out uint index,
    out float factor) {
    const float clamped = clamp(value, data.values[first], data.values[first + count - 1u]);
    // upper_bound over breaks 1 to count - 1.
    uint low = 1u;
    uint high = count;
    while (low < high) {
        const uint middle = (low + high) >> 1u;
        if (clamped < data.values[first + middle]) {
            high = middle;
        } else {
            low = middle + 1u;
        }
    }
    index = low - 1u;
    factor = 0.0;
    if (low < count) {
        const float below = data.values[first + index];
        factor = (clamped - below) / (data.values[first + low] - below);
    }
}

// The reference's evalPL: the piecewise-linear function between a break's
// coefficient and the next's.
float pragueLinear(PragueValues data, uint at, uint next, float factor) {
    const float low = data.values[at];
    return (data.values[at + next] - low) * factor + low;
}

// The sky one body lights along a view, as linear Rec.709 radiance: per
// configuration of the body's elevation, the reference's reconstruct (the
// rank-9 sum of sun and zenith functions times the emphasis, not below 0)
// for each channel, weighted. computeParameters gives the angles: gamma to
// the body along the view itself, alpha and zero along the altitude-corrected
// view, alpha from the shadow direction while the body is below the horizon.
// The configurations and the shadow direction take the body's geometric
// elevation, the model knowing no refraction; gamma is measured from the
// disc where it appears, so the aureole stays around it (body.direction; in
// twilight past the dataset, the body lifted to its lowest elevation, whose
// sky dims with the twilight: frame/world_rt_sky.cpp). The reference
// interpolates each function between its breaks before the sum, which is
// the same as interpolating, between the four pairs of breaks around gamma
// and alpha, the sums the frame's tables hold (table: the body's first,
// one for each configuration).
vec3 pragueSkyRadiance(
    PragueValues data,
    PragueTables tables,
    uint table,
    vec3 view,
    vec3 corrected,
    float zero,
    uint zeroIndex,
    float zeroFactor,
    WorldRtSkyBody body) {
    if (!(max(max(body.weights.x, body.weights.y), max(body.weights.z, body.weights.w)) > 0.0)) {
        return vec3(0.0);
    }
    const uint sunBreaks = cameraHistory.sky.prague.z;
    const uint zenithBreaks = cameraHistory.sky.prague.w;
    const float gamma = unitAngle(view, body.direction.xyz);
    const float alpha = body.shadow.w > 0.5 ? unitAngle(corrected, body.shadow.xyz) : zero;
    uint gammaIndex;
    float gammaFactor;
    pragueInterpolation(data, 0u, sunBreaks, gamma, gammaIndex, gammaFactor);
    uint alphaIndex;
    float alphaFactor;
    pragueInterpolation(data, sunBreaks, zenithBreaks, alpha, alphaIndex, alphaFactor);
    // A table holds each sun break's row of each zenith break's channels. At
    // the last break the factor is 0 and the entry itself stands in for the
    // next.
    const uint tableFloats = sunBreaks * zenithBreaks * uint(kPragueChannels);
    const uint sunNext = gammaIndex + 1u < sunBreaks ? zenithBreaks * uint(kPragueChannels) : 0u;
    const uint zenithNext = alphaIndex + 1u < zenithBreaks ? uint(kPragueChannels) : 0u;
    const uint emphasisNext = zeroIndex + 1u < cameraHistory.sky.pragueLayout.x ? uint(kPragueChannels) : 0u;
    vec3 radiance = vec3(0.0);
    for (int k = 0; k < 4; ++k) {
        const float weight = body.weights[k];
        if (!(weight > 0.0)) {
            continue;
        }
        const uint sums = (table + uint(k)) * tableFloats + (gammaIndex * zenithBreaks + alphaIndex) * uint(kPragueChannels);
        const uint emphasisRow = body.blocks[k] + cameraHistory.sky.pragueLayout.z + zeroIndex * uint(kPragueChannels);
        for (uint channel = 0u; channel < uint(kPragueChannels); ++channel) {
            const float atZenith = tables.values[sums + channel];
            const float nextZenith = tables.values[sums + zenithNext + channel];
            const float low = atZenith + (tables.values[sums + sunNext + channel] - atZenith) * gammaFactor;
            const float high = nextZenith + (tables.values[sums + sunNext + zenithNext + channel] - nextZenith) * gammaFactor;
            const float sum = low + (high - low) * alphaFactor;
            const float emphasis = pragueLinear(data, emphasisRow + channel, emphasisNext, zeroFactor);
            radiance += (weight * max(sum * emphasis, 0.0)) * cameraHistory.sky.channelRec709[channel].rgb;
        }
    }
    return radiance;
}

// The sky's radiance along direction d, without the sun's and the moon's
// discs. Below the horizon, where the world has no ground, the horizon's.
vec3 skyRadiance(vec3 d) {
    const vec3 background = cameraHistory.sky.background.rgb;
    if (cameraHistory.sky.endSky.z != 0u) {
        return endSkyRadiance(d);
    }
    if (cameraHistory.sky.background.w <= 0.5) {
        return background;
    }
    const float horizontal = length(d.xz);
    const vec3 view = d.y >= 0.0
        ? d
        : (horizontal > 1.0e-6 ? vec3(d.x / horizontal, 0.0, d.z / horizontal) : vec3(1.0, 0.0, 0.0));
    // computeParameters: the view from 50 m above the ground, c up.
    const vec3 corrected = normalize(view + vec3(0.0, cameraHistory.sky.pragueView.x, 0.0));
    const float zero = unitAngle(corrected, vec3(0.0, 1.0, 0.0));
    PragueValues data = PragueValues(cameraHistory.sky.prague.xy);
    PragueTables tables = PragueTables(cameraHistory.sky.pragueTables.xy);
    uint zeroIndex;
    float zeroFactor;
    pragueInterpolation(
        data,
        cameraHistory.sky.prague.z + cameraHistory.sky.prague.w,
        cameraHistory.sky.pragueLayout.x,
        zero,
        zeroIndex,
        zeroFactor);
    // The moon's sky is the sun's at the moon's place, scaled by its light.
    const vec3 scattered =
        pragueSkyRadiance(data, tables, 0u, view, corrected, zero, zeroIndex, zeroFactor, cameraHistory.sky.sunSky)
        + pragueSkyRadiance(data, tables, 4u, view, corrected, zero, zeroIndex, zeroFactor, cameraHistory.sky.moonSky);
    const vec3 radiance = background + max(scattered, vec3(0.0));
    // Minecraft's rain and thunder blend its sky to grey (WorldRtRainSky); a
    // bolt's flash comes after them, as vanilla's flash layer does.
    return cameraHistory.sky.pragueView.y * radiance
        + cameraHistory.sky.pragueView.z * dot(radiance, vec3(0.2126, 0.7152, 0.0722))
        + cameraHistory.sky.flash.rgb;
}

// The sun's light that reaches the observer along d, a unit direction above
// the horizon: in each channel its light above the atmosphere (channelSun)
// times the atmosphere's transmittance from the observer to space along d, as
// the reference's transmittance computes it for an unbounded distance
// (prague_transmittance in native/src/sky/prague_sky.cpp is the same on the
// CPU). Linear Rec.709 illuminance (lux) on a plane facing the light.
vec3 transmittedSunlight(vec3 d) {
    // toTransmittanceParams and isectToAltitudeDistance: from r0 = R + 50 m
    // the ray leaves the atmosphere after t = D / (r0 mu + sqrt(r0^2 mu^2 +
    // D)), D = (R + 100 km)^2 - r0^2, at (h t, r0 + mu t) from the earth's
    // centre (mu, h: the direction's vertical and horizontal lengths). R
    // times the angle at the centre is its distance along the ground; the
    // fourth root of that over DIST_TO_EDGE, at most 1, is its parameter,
    // u its fourth power.
    const float mu = clamp(d.y, 0.0, 1.0);
    const float horizontal = length(d.xz);
    const float r0 = kPraguePlanetRadius + kPragueObserverAltitude;
    const float depth = (kPragueAtmosphereDepth - kPragueObserverAltitude)
        * (2.0 * kPraguePlanetRadius + kPragueAtmosphereDepth + kPragueObserverAltitude);
    const float rise = r0 * mu;
    const float t = depth / (rise + sqrt(rise * rise + depth));
    const float u = min(atan(horizontal * t, r0 + mu * t) * (kPraguePlanetRadius / kPragueDistanceToEdge), 1.0);
    // getInterpolationParameterTrans(parameter, distances, 4): the node below
    // and nonlerp's factor, (u - a^4) / (b^4 - a^4) between the nodes'
    // parameters a and b; 0 at the last node.
    const uint distances = cameraHistory.sky.transmittance.nodes.x;
    const uint index = min(uint(sqrt(sqrt(u)) * float(distances)), distances - 1u);
    float factor = 0.0;
    if (index + 1u < distances) {
        const float a = float(index) / float(distances);
        const float b = float(index + 1u) / float(distances);
        const float a4 = (a * a) * (a * a);
        factor = clamp((u - a4) / ((b * b) * (b * b) - a4), 0.0, 1.0);
    }
    const uint next = index + 1u < distances ? uint(kPragueChannels) : 0u;
    PragueValues data = PragueValues(cameraHistory.sky.prague.xy);
    // reconstructTrans: each configuration's rank-12 sum at the two distance
    // nodes, interpolated and not below 0; the blocks hold the sums
    // (sky::PragueSky).
    float root[kPragueChannels];
    for (int channel = 0; channel < kPragueChannels; ++channel) {
        root[channel] = 0.0;
    }
    for (uint k = 0u; k < 4u; ++k) {
        const float weight = cameraHistory.sky.transmittance.weights[k];
        if (!(weight > 0.0)) {
            continue;
        }
        const uint sums = cameraHistory.sky.transmittance.blocks[k] + index * uint(kPragueChannels);
        for (int channel = 0; channel < kPragueChannels; ++channel) {
            const float low = data.values[sums + uint(channel)];
            root[channel] += weight * max(low + (data.values[sums + next + uint(channel)] - low) * factor, 0.0);
        }
    }
    // The dataset stores the transmittance's square root.
    vec3 light = vec3(0.0);
    for (int channel = 0; channel < kPragueChannels; ++channel) {
        light += (root[channel] * root[channel]) * cameraHistory.sky.channelSun[channel].rgb;
    }
    return light;
}

// How much a body counts in picking the one next-event estimation draws
// (world_rt_celestial.glsl, pickCelestialBody) and the one that lights the
// clouds and particles: its light above the atmosphere while any of its disc
// is above the horizon, else 0.
float celestialPickWeight(vec4 bodyDirection, vec4 bodyIlluminance) {
    const float sinRadius = sqrt(max(bodyDirection.w * (2.0 - bodyDirection.w), 0.0));
    return bodyIlluminance.x > 0.0 && bodyDirection.y > -sinRadius ? bodyIlluminance.x : 0.0;
}

// The frame's sky values every ray reads alike, made once a frame before the
// rays by world_rt.rgen's SKY_CONSTANTS pass and kept after the tables, at
// pragueTables.z floats (0 for none): the zenith's sky radiance, the
// sun's and the moon's light at the ground on a plane facing them, their
// light above the atmosphere through transmittedSunlight along the disc's
// centre, and the sky's mean radiance over its dome, weighted by the cosine
// from the zenith: the light it brings a level plane, over pi. Without them
// each is worked out where it is read.
const uint kSkyConstantZenith = 0u;
const uint kSkyConstantSun = 4u;
const uint kSkyConstantMoon = 8u;
const uint kSkyConstantDome = 12u;
const uint kSkyConstantSunwardHorizon = 16u;
const uint kSkyConstantAntiSolarHorizon = 20u;
const uint kSkyConstantCloudSunMid = 24u;
const uint kSkyConstantCloudSunHigh = 28u;

vec3 skyConstant(uint at) {
    PragueTables tables = PragueTables(cameraHistory.sky.pragueTables.xy);
    const uint base = cameraHistory.sky.pragueTables.z + at;
    return vec3(tables.values[base], tables.values[base + 1u], tables.values[base + 2u]);
}

// Curved-Earth Rayleigh + Mie + Ozone transmittance along unit direction d
// from altitudeKm above sea level to space (km units, R = 6371 km). Used once
// a frame in SKY_CONSTANTS for altitude-dependent cloud sunlight and twilight
// alpenglow, and anchored to Prague's ground transmittance above the horizon.
vec3 atmosphericSolarTransmittance(vec3 d, float altitudeKm, float hazePerMetre) {
    const float R = 6371.0;
    const float H = 100.0;
    const float r0 = R + max(altitudeKm, 0.0);
    const float mu = clamp(d.y, -1.0, 1.0);
    // Closest approach to Earth's surface when looking slightly downward in
    // twilight; refraction (~0.6 deg) + solar disc width (~0.27 deg) soften
    // the Earth's shadow limb over ~1.5 km.
    float limb = 1.0;
    if (mu < 0.0) {
        const float rMin = r0 * sqrt(max(1.0 - mu * mu, 0.0));
        const float hMin = rMin - R;
        limb = smoothstep(-1.4, 0.4, hMin);
        if (limb <= 0.0) {
            return vec3(0.0);
        }
    }
    const float topR = R + H;
    const float disc = max(r0 * r0 * (mu * mu - 1.0) + topR * topR, 0.0);
    const float pathLen = max(-r0 * mu + sqrt(disc), 0.0);
    const float mieGround = clamp(hazePerMetre * 1000.0 * 0.72, 0.004, 0.8);
    const vec3 betaRayleigh = vec3(5.8e-3, 13.5e-3, 33.1e-3);
    const vec3 betaMie = vec3(1.0, 1.08, 1.18) * mieGround;
    // Ozone Chappuis band (1/km at peak 25 km): absorbs green/yellow strongly
    // at grazing sunset/twilight paths, giving real pink/magenta alpenglow.
    const vec3 betaOzone = vec3(0.65e-3, 1.88e-3, 0.085e-3);
    vec3 opticalDepth = vec3(0.0);
    const int kSteps = 16;
    const float ds = pathLen / float(kSteps);
    for (int i = 0; i < kSteps; ++i) {
        const float s = (float(i) + 0.5) * ds;
        const float z = sqrt(r0 * r0 + 2.0 * r0 * mu * s + s * s) - R;
        const float zPos = max(z, 0.0);
        const float rhoR = exp(-zPos / 8.0);
        const float rhoM = exp(-zPos / 1.2);
        const float rhoO = max(0.0, 1.0 - abs(zPos - 25.0) / 15.0);
        opticalDepth += (betaRayleigh * rhoR + betaMie * rhoM + betaOzone * rhoO) * ds;
    }
    return exp(-opticalDepth) * limb;
}

vec3 extraterrestrialSunLux() {
    vec3 sum = vec3(0.0);
    for (int channel = 0; channel < kPragueChannels; ++channel) {
        sum += cameraHistory.sky.channelSun[channel].rgb;
    }
    return sum;
}

// Direct light from the body at altitudeKm (km above sea level): anchored to
// Prague's ground transmittance above the horizon, and seamlessly extending
// into civil twilight over the curved Earth when the sun sits between 0 and
// -6.5 degrees.
vec3 bodyLightAtAltitude(vec4 bodyDirection, vec4 bodyIlluminance, float altitudeKm, float hazePerMetre) {
    const float weight = bodyIlluminance.z > 0.0 ? bodyIlluminance.z : bodyIlluminance.x;
    if (!(weight > 0.0)) {
        return vec3(0.0);
    }
    const vec3 analyticAtH = atmosphericSolarTransmittance(bodyDirection.xyz, altitudeKm, hazePerMetre);
    const vec3 analyticLight = weight * extraterrestrialSunLux() * analyticAtH;
    if (bodyDirection.y <= 0.02 || !(bodyIlluminance.x > 0.0)) {
        return analyticLight;
    }
    const vec3 groundPrague = bodyIlluminance.x * transmittedSunlight(bodyDirection.xyz);
    const vec3 analyticGround = max(atmosphericSolarTransmittance(bodyDirection.xyz, 0.05, hazePerMetre), vec3(1.0e-4));
    const vec3 ratio = clamp(analyticAtH / analyticGround, vec3(0.5), vec3(6.0));
    const vec3 anchored = groundPrague * ratio;
    return mix(analyticLight, anchored, smoothstep(0.02, 0.12, bodyDirection.y));
}

vec3 zenithSkyRadiance() {
    return cameraHistory.sky.pragueTables.z != 0u
        ? skyConstant(kSkyConstantZenith)
        : skyRadiance(vec3(0.0, 1.0, 0.0));
}

vec3 horizonSkyRadianceSampled(vec3 bodyDir, float towardSign) {
    vec2 h = bodyDir.xz;
    const float len = length(h);
    h = len > 1.0e-4 ? (h / len) * towardSign : vec2(towardSign, 0.0);
    // 14 degrees above horizon: captures rich golden solar glow or cool Belt
    // of Venus without touching ground extinction.
    const vec3 dir = normalize(vec3(h.x, 0.25, h.y));
    return skyRadiance(dir);
}

vec3 sunwardHorizonSkyRadiance() {
    if (cameraHistory.sky.pragueTables.z != 0u) {
        return skyConstant(kSkyConstantSunwardHorizon);
    }
    return horizonSkyRadianceSampled(cameraHistory.sky.sunDirection.xyz, 1.0);
}

vec3 antiSolarHorizonSkyRadiance() {
    if (cameraHistory.sky.pragueTables.z != 0u) {
        return skyConstant(kSkyConstantAntiSolarHorizon);
    }
    return horizonSkyRadianceSampled(cameraHistory.sky.sunDirection.xyz, -1.0);
}

// The dome's mean, by twelve directions spread by the cosine from the zenith
// (Malley's method: uniform over the disc below them), in three rings of
// four, each ring turned from the last.
vec3 domeSkyRadianceSampled() {
    vec3 sum = vec3(0.0);
    for (int ring = 0; ring < 3; ++ring) {
        const float sine = sqrt((float(ring) + 0.5) / 3.0);
        for (int around = 0; around < 4; ++around) {
            const float phi = (float(around) + 0.5 * float(ring % 2) + 0.25) * 0.5 * kPi;
            sum += skyRadiance(vec3(sine * cos(phi), sqrt(1.0 - sine * sine), sine * sin(phi)));
        }
    }
    return sum / 12.0;
}

vec3 domeSkyRadiance() {
    return cameraHistory.sky.pragueTables.z != 0u ? skyConstant(kSkyConstantDome) : domeSkyRadianceSampled();
}

// The light the sun or the moon, as cameraHistory.sky gives it, brings the
// ground along its disc's centre.
vec3 bodyGroundLight(vec4 bodyDirection, vec4 bodyIlluminance) {
    if (cameraHistory.sky.pragueTables.z != 0u) {
        return skyConstant(bodyDirection == cameraHistory.sky.sunDirection ? kSkyConstantSun : kSkyConstantMoon);
    }
    return bodyIlluminance.x * transmittedSunlight(bodyDirection.xyz);
}

// The far boundary of the atmosphere, shared by the environment cube
// and the rain layer. Horizontal sight traverses the same diffuse light
// that illuminates the rain. Downward rays traverse a shorter air column.
vec3 atmosphereRadiance(vec3 direction) {
    const vec3 sky = skyRadiance(direction);
    const float storm = 1.0 - cameraHistory.sky.pragueView.w;
    if (storm <= 0.0 || direction.y > 0.22 || cameraHistory.sky.pragueTables.z == 0u
        || cameraHistory.visuals.clouds.sheets[2].z <= 0.0) return sky;
    const vec3 sun = skyConstant(kSkyConstantSun) * max(cameraHistory.sky.sunDirection.y, 0.0);
    const vec3 moon = skyConstant(kSkyConstantMoon) * max(cameraHistory.sky.moonDirection.y, 0.0);
    const float skyScale = max(cameraHistory.sky.pragueView.y + cameraHistory.sky.pragueView.z, 0.04);
    const vec3 irradiance = (sun + moon) / kPi + skyConstant(kSkyConstantDome) / skyScale;
    const vec3 diffuse = irradiance * cameraHistory.visuals.clouds.form.w;
    const float path = max(cameraHistory.currentOrigin.y - 63.0, 0.0) / max(-direction.y, 0.001);
    const float falloff = 1.0 - exp(-path * cameraHistory.visuals.weather.extinction.x);
    const float under = smoothstep(0.0, 0.24, -direction.y);
    const vec3 air = diffuse * mix(0.52, 0.14 + 0.38 * falloff, under);
    return mix(sky, air + cameraHistory.sky.flash.rgb, storm * (1.0 - smoothstep(0.0, 0.22, direction.y)));
}

// The cube cell an equatorial direction falls in (sky/bright_stars.cpp,
// cube_cell).
uint brightStarCell(vec3 e) {
    const vec3 a = abs(e);
    uint face;
    vec2 place;
    if (a.x >= a.y && a.x >= a.z) {
        face = e.x > 0.0 ? 0u : 1u;
        place = e.yz / a.x;
    } else if (a.y >= a.z) {
        face = e.y > 0.0 ? 2u : 3u;
        place = e.xz / a.y;
    } else {
        face = e.z > 0.0 ? 4u : 5u;
        place = e.xy / a.z;
    }
    const uvec2 index = min(uvec2(max((place * 0.5 + 0.5) * float(kBrightStarCells), vec2(0.0))),
        uvec2(kBrightStarCells - 1u));
    return (face * kBrightStarCells + index.y) * kBrightStarCells + index.x;
}

// A light beyond the clouds along d, as the eye sees it with PsychoVisual
// on (starSight): looking at the sky it adapts to the sky there as the ray
// meets it, the clouds' own light and what of the sky shows through them
// (cloudy: cloudEnvironmentRadiance, its a the clouds' transmittance),
// which its night/day law shows at key 2^c; the light that comes through
// the clouds and that sky together show at key 2^c ((L_sky + T L) /
// L_sky)^exponent, the brightness law of a point source (Stevens's 1/2) or
// an extended one (1/3), whatever exposure the lit scenery around sets.
// Returned before the clouds, which the caller lays over it (T), and never
// dimmer than its own light, which is all it shows by day. Behind a storm's
// deck T L is next to nothing against the deck's own light, so the moon and
// the stars stay hidden, in view and in reflections alike.
vec3 seenAgainstSky(vec3 light, float exponent, vec4 cloudy) {
    const vec4 sight = cameraHistory.sky.starSight;
    const float through = dot(kStarLuminance709, light) * clamp(cloudy.a, 0.0, 1.0);
    if (!(sight.x > 0.0) || !(through > 0.0)) {
        return light;
    }
    const float sky = max(dot(kStarLuminance709, cloudy.rgb), 1.0e-9);
    const float law = clamp(sight.y * (log2(sky) - sight.z), min(sight.w, 0.0), 0.0);
    const float seen = sight.x * exp2(law) * (pow(1.0 + through / sky, exponent) - 1.0);
    return light * max(seen / through, 1.0);
}

// The bright stars' light along d above the horizon (linear Rec.709
// radiance, cd/m^2). Each star's light E spreads over the view by a
// Gaussian of standard deviation half the pixel's angle `spread` (radians),
// E exp(-t^2 / 2 s^2) / (2 pi s^2) at an angle t from it, so the picture
// holds all of it wherever the pixel's rays fall, and comes down through the
// atmosphere as the sun's light along d does (transmittedSunlight): the
// stars' light is held over the sun's.
//
// With PsychoVisual's eye on, as the eye sees them (seenAgainstSky), a
// point source's brightness growing as the square root of its light
// (Stevens 1957, "On the psychophysical law", Psychological Review 64:
// 153-181: exponent 0.5 for a point source): one light of a village does
// not put out the stars above it, and a star fainter than its sky stays
// lost in it.
vec3 starRadiance(vec3 d, float spread, vec4 cloudy) {
    const uvec4 stars = cameraHistory.sky.stars;
    if ((stars.x == 0u && stars.y == 0u) || d.y <= 0.0) {
        return vec3(0.0);
    }
    const vec3 e = vec3(dot(cameraHistory.sky.starFrame[0].xyz, d), dot(cameraHistory.sky.starFrame[1].xyz, d),
        dot(cameraHistory.sky.starFrame[2].xyz, d));
    BrightStarWords words = BrightStarWords(stars.xy);
    BrightStarVectors vectors = BrightStarVectors(stars.zw);
    const uint cell = brightStarCell(e);
    const uint first = words.words[2u * cell];
    const uint count = words.words[2u * cell + 1u];
    // Not past the reach the stars are filed by.
    const float sigma = clamp(0.5 * spread, 1.0e-6, kBrightStarReach / 3.5);
    const float falloff = 0.5 / (sigma * sigma);
    vec3 light = vec3(0.0);
    for (uint k = 0u; k < count; ++k) {
        const uint star = words.words[first + k];
        const vec3 place = vectors.vectors[2u * star].xyz;
        // sin^2 t, which holds its precision at the small angles a pixel
        // spans, where 1 - cos t does not.
        const vec3 across = cross(e, place);
        const float weight = exp(-dot(across, across) * falloff);
        if (dot(e, place) > 0.0 && weight > 1.0e-4) {
            light += weight * vectors.vectors[2u * star + 1u].rgb;
        }
    }
    if (!(max(light.r, max(light.g, light.b)) > 0.0)) {
        return vec3(0.0);
    }
    return seenAgainstSky(cameraHistory.sky.pragueView.w * light * (falloff / kPi) * transmittedSunlight(d), 0.5, cloudy);
}

// The moon's albedo where its surface faces `normal`, over the near side's
// mean (1 without the map): its face turned to the earth along towardEarth,
// its north up (moonNorth), its east to the right as seen from the earth
// with north up; longitude 0 at the map's centre, sampled bilinearly,
// wrapping in longitude.
float moonAlbedo(vec3 normal, vec3 towardEarth) {
    const uvec4 map = cameraHistory.sky.moonMap;
    if (map.z == 0u || map.w == 0u) {
        return 1.0;
    }
    const vec3 north = cameraHistory.sky.moonNorth.xyz;
    vec3 up = north - dot(north, towardEarth) * towardEarth;
    up = dot(up, up) > 1.0e-8 ? normalize(up) : vec3(0.0, 1.0, 0.0);
    const vec3 east = cross(up, towardEarth);
    const float longitude = atan(dot(normal, east), dot(normal, towardEarth));
    const float latitude = asin(clamp(dot(normal, up), -1.0, 1.0));
    const vec2 texel = vec2(0.5 + longitude / (2.0 * kPi), 0.5 - latitude / kPi) * vec2(map.zw) - 0.5;
    const vec2 base = floor(texel);
    const vec2 f = texel - base;
    MoonAlbedoWords words = MoonAlbedoWords(map.xy);
    float corners[4];
    for (int corner = 0; corner < 4; ++corner) {
        const int x = (int(base.x) + (corner & 1) + int(map.z)) % int(map.z);
        const int y = clamp(int(base.y) + (corner >> 1), 0, int(map.w) - 1);
        const uint index = uint(y) * map.z + uint(x);
        corners[corner] = float((words.words[index >> 2u] >> ((index & 3u) * 8u)) & 0xffu) / 255.0;
    }
    const float value = mix(mix(corners[0], corners[1], f.x), mix(corners[2], corners[3], f.x), f.y);
    return value / max(cameraHistory.sky.moonNorth.w, 1.0e-3);
}

// The sun's disc as drawn along d (sunDisc): the real sun's surface, its
// light on the world spread over its real disc, over the drawn one. The
// earth hides the part below the horizon, which the transmittance does not.
vec3 sunDiscRadiance(vec3 d) {
    const vec4 sun = cameraHistory.sky.sunDirection;
    const float drawn = cameraHistory.sky.sunDisc.x;
    if (!(cameraHistory.sky.sunIlluminance.x > 0.0) || !(drawn > 0.0) || d.y < 0.0 || 1.0 - dot(d, sun.xyz) > drawn) {
        return vec3(0.0);
    }
    return cameraHistory.sky.sunIlluminance.x * transmittedSunlight(d) / (kPi * sun.w * (2.0 - sun.w));
}

// The moon's disc as drawn along d (moonDisc), a sphere seen from afar: at
// the point of it d meets, its face (moonAlbedo) under its phase's sun by
// the Lommel-Seeliger law, 2 mu0 / (mu0 + mu) over its lit part's mean, so
// the disc sends the real moon's light from its real disc's lit share
// (bodyRadiance's), and its dark side under the earth's light; in the
// moon's colour, brought down through the air, and as the eye sees it
// against its sky with Stevens's exponent for an extended source, 1/3;
// then Spectra's Moon brightness on what is seen.
vec3 moonDiscRadiance(vec3 d, vec4 cloudy) {
    const vec4 moon = cameraHistory.sky.moonDirection;
    const vec4 disc = cameraHistory.sky.moonDisc;
    if (!(disc.x > 0.0) || d.y < 0.0) {
        return vec3(0.0);
    }
    const float cosine = dot(d, moon.xyz);
    if (1.0 - cosine > disc.x) {
        return vec3(0.0);
    }
    const vec3 offset = (d - cosine * moon.xyz) * inversesqrt(disc.x * (2.0 - disc.x));
    const float mu = sqrt(max(1.0 - dot(offset, offset), 0.0));
    const vec3 normal = offset - mu * moon.xyz;
    const float mu0 = dot(normal, cameraHistory.sky.moonSunward.xyz);
    const vec4 light = cameraHistory.sky.moonIlluminance;
    const float lit = mu0 > 0.0 && light.x > 0.0 && light.y > 0.0
        ? light.x * disc.y / (kPi * moon.w * (2.0 - moon.w) * light.y) * 2.0 * mu0 / (mu0 + mu) * disc.w
        : 0.0;
    const float surface = (lit + disc.z) * moonAlbedo(normal, -moon.xyz);
    if (!(surface > 0.0)) {
        return vec3(0.0);
    }
    return seenAgainstSky(surface * cameraHistory.sky.moonTint.rgb * transmittedSunlight(d), 1.0 / 3.0, cloudy)
        * cameraHistory.sky.moonTint.w;
}

