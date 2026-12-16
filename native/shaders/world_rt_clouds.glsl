// The sky's clouds (GOAL.md G6, V4): volumetric clouds at real altitudes,
// which the camera sees from below, flies into and looks down on, and a
// cirrus veil above them, independent of Minecraft's clouds. A cloud is
// water droplets, and its density is worked out wherever a ray asks, each
// frame, so the clouds drift and grow without steps (Schneider 2015, "The
// Real-time Volumetric Cloudscapes of Horizon Zero Dawn"; 2022, "Nubis,
// Evolved"):
// - where they stand: the cloud map (world_rt.rgen, CLOUD_SHADOW launched
//   one texel deep), made each frame in the air the wind carries: a field
//   that swells over cloudy country and between, kilometres across and
//   smaller, and drifts as it swells, so that clouds gather, merge and
//   dissolve, of every size; where it stands above the level the cover
//   leaves, cumulus stand, yesterday's regime's and today's each at its own
//   base, and the regimes' and the rain's sheets of cells at their own
//   heights;
// - their shape: a flat base at the condensation level, the sides narrowing
//   as they rise to where the field's swell tops out, pressed out and in by
//   the noise's bubbles (CLOUD_NOISE: Worley cells) from 400 m down to tens
//   of metres, a cumulus' cauliflower, wispy where a cloud evaporates about
//   its lower sides and billowing where it rises at its top, the finer
//   turned by the coarser as turbulence turns it, and all rising slowly
//   through the cloud as convection churns it;
// - their light: the sun's or moon's through the cloud between, scattered
//   once and many times (Wrenninge et al. 2013, "Oz: The Great and
//   Volumetric": each later order attenuated less and spread wider), through
//   Jendersie and d'Eon's fit to the droplets' Lorenz-Mie phase function
//   ("An Approximate Mie Scattering Function for Fog and Cloud Rendering",
//   SIGGRAPH 2023 talk); the sky's from above and the ground's from below.
// The camera's rays are marched through every pixel after the paths
// (world_rt.rgen, OVERLAY), out to what each meets, from a jittered start
// that Ray Reconstruction resolves; the paths' other rays read the sky's map
// (CLOUD_ENV), and the sun's and moon's light on the world the shadow
// passes' optical depths (CLOUD_SHADOW). The Earth's curvature lowers the
// clouds toward the horizon. The including shader declares cloudNoise,
// cloudShadow, cloudEnvironment, cloudFarShadow, cloudEnvironmentHeight and
// cloudMap (bindings 16, 17, 20, 22, 24 and 26) and the push constants'
// camera origin, and includes world_rt_sky.glsl first. Where CLOUD_ENV is
// set it also takes the subgroup extensions (basic, ballot and shuffle).

// Minecraft's sea level: altitudes count from it, a block a metre.
const float kSeaLevel = 63.0;
const float kEarthRadius = 6371000.0;
// The noise's tiles (m), four of its coarsest Worley cells across each: a
// cumulus' cauliflower, bubbles on bubbles, towers of 400 m, lumps of 120 m
// on them and of 35 m on those.
// The cumulus' field (the cloud map): where it stands above the level the
// cover leaves clouds over, they stand on their base, and they narrow as
// they rise, the level climbing this much more to the layer's top, so that
// the field's swells stand tallest.
const float kCloudFieldRise = 0.12;
// The furthest the bubbles press a cloud's surface out (m) at Spectra's
// size and puffiness of 1: towers 180, lumps 45 (cloudDensity). The layer's
// top in world_rt_clouds.cpp keeps the same reach above the swells' tops.
const float kCloudBubbleReach = 225.0;
// How far a fraying cumulus' wisps reach beyond its surface (m) at
// Spectra's wisps of 1.
const float kCloudWispReach = 70.0;
// Over how much of a cumulus' sides and base their corner rounds (m) at
// Spectra's size of 1.
const float kCloudBaseRounding = 400.0;
const float kCloudTowerTile = 1600.0;
const float kCloudLumpTile = 480.0;
const float kCloudDetailTile = 140.0;
// How fast convection carries the billows up through a cloud (m per second of
// the clouds' clock, world_rt_weather.cpp, kCloudTimeScale). Every size rises
// as one: finer detail rising twice as fast as the lumps it stood on slid
// over them like a moving texture.
const float kCloudRise = 0.3;

struct CloudParameters {
    float base;          // the lowest base and highest top of any cloud
    float top;           // (m above sea level)
    vec2 drift;          // the wind's carry, wrapped (the cirrus)
    float evolution;     // the cirrus' turn of the noise's third axis
    float cirrusCoverage;
    float extinction;
    vec4 phase;          // g_HG, g_D, alpha, w_D
    float haze;          // 1/m: the air's attenuation of the view (Koschmieder)
    float cirrusAltitude;
    bool enabled;
    vec3 shadowCorner;   // xz the volume's corner, y its extent (m)
    vec3 farCorner;      // xz the far map's corner, y its extent (m)
    vec3 groundCorner;   // xz the ground's map's corner, y its extent (m)
    vec2 air;            // the air's travel (m): air xz = world xz - air
    vec4 map;            // the cloud map's corner in the air, extent, clock (s)
    vec4 cumulus[2];     // yesterday's and today's: base, depth (m), cover
    vec4 sheets[3];      // base, thickness (m), cover, cells (m)
    float size;          // Spectra's: the cumulus' size across, their
    float puffiness;     // bubbles' reach and their wisps' reach, each
    float wisps;         // times the weather's
    vec2 days;           // where yesterday's and today's fields lie
    vec2 lean;           // how far the towers lean downwind per m of height
    float underDeck;     // the share of the sky's light under the rain's deck
    vec4 high;           // cirrus, cirrostratus, cirrocumulus shares; lower cover
    vec4 sheetStyle;     // sheets[0..1] genus, sheets[2] storminess, front strength
    vec4 jet;            // xy jet unit (cos, sin), zw wrapped jet drift (m)
};

// The part of the sky's map this frame remakes (CLOUD_ENV) when it remakes
// parts, modulo the parts (frame/world_rt_clouds.h, kWorldRtCloudShadowParts):
// the columns u whose index is it modulo the parts.
uint cloudEnvironmentPart() {
    return uint(cameraHistory.visuals.clouds.shadow.w);
}

CloudParameters cloudParameters() {
    const WorldRtCloudGpuData data = cameraHistory.visuals.clouds;
    CloudParameters clouds;
    clouds.base = data.air.z;
    clouds.top = data.air.w;
    clouds.drift = data.wind.xy;
    clouds.evolution = data.wind.z;
    clouds.cirrusCoverage = data.wind.w;
    clouds.extinction = data.optics.x;
    clouds.phase = vec4(data.optics.yzw, data.optics2.x);
    clouds.haze = data.optics2.y;
    clouds.cirrusAltitude = data.optics2.z;
    clouds.enabled = data.optics2.w > 0.5;
    clouds.shadowCorner = data.shadow.xyz;
    clouds.farCorner = data.farShadow.xyz;
    clouds.groundCorner = data.groundShadow.xyz;
    clouds.air = data.air.xy;
    clouds.map = data.map;
    clouds.cumulus[0] = data.cumulus[0];
    clouds.cumulus[1] = data.cumulus[1];
    clouds.sheets[0] = data.sheets[0];
    clouds.sheets[1] = data.sheets[1];
    clouds.sheets[2] = data.sheets[2];
    clouds.size = data.form.x;
    clouds.puffiness = data.form.y;
    clouds.wisps = data.form.z;
    clouds.days = data.days.xy;
    clouds.lean = data.days.zw;
    clouds.underDeck = data.form.w;
    clouds.high = data.high;
    clouds.sheetStyle = data.sheetStyle;
    clouds.jet = data.jet;
    return clouds;
}

float cloudRemap(float value, float low, float high, float newLow, float newHigh) {
    return newLow + (value - low) / max(high - low, 1.0e-5) * (newHigh - newLow);
}

// The lesser of a and b, the corner where they meet rounded over k (Quilez's
// polynomial smooth minimum).
float cloudSmoothMin(float a, float b, float k) {
    const float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// The noise at `at` (in tiles) through a cubic B-spline over its texels,
// eight trilinear reads weighted (Sigg and Hadwiger 2005, "Fast Third-Order
// Texture Filtering", GPU Gems 2, ch. 20): its slope continuous, where the
// trilinear filter's bends at every texel, which the towers' strong press
// draws out, rule a cloud's faces with rungs and stripes.
vec4 cloudNoiseSmooth(vec3 at) {
    const float size = float(textureSize(cloudNoise, 0).x);
    const vec3 st = at * size - 0.5;
    const vec3 i = floor(st);
    const vec3 f = st - i;
    const vec3 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    const vec3 w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    const vec3 w3 = f * f * f / 6.0;
    const vec3 g0 = w0 + w1;
    const vec3 h0 = (i - 0.5 + w1 / g0) / size;
    const vec3 h1 = (i + 1.5 + w3 / (1.0 - g0)) / size;
    const vec4 near = mix(
        mix(textureLod(cloudNoise, vec3(h1.x, h1.y, h0.z), 0.0), textureLod(cloudNoise, vec3(h0.x, h1.y, h0.z), 0.0),
            g0.x),
        mix(textureLod(cloudNoise, vec3(h1.x, h0.y, h0.z), 0.0), textureLod(cloudNoise, h0, 0.0), g0.x), g0.y);
    const vec4 far = mix(
        mix(textureLod(cloudNoise, h1, 0.0), textureLod(cloudNoise, vec3(h0.x, h1.y, h1.z), 0.0), g0.x),
        mix(textureLod(cloudNoise, vec3(h1.x, h0.y, h1.z), 0.0), textureLod(cloudNoise, vec3(h0.x, h0.y, h1.z), 0.0),
            g0.x),
        g0.y);
    return mix(far, near, g0.z);
}

// A point's height above the sea (m): the Earth curves away under the
// camera, so a cloud kilometres off stands lower in its view.
float cloudAltitude(vec3 p) {
    const vec2 across = p.xz - pc.cameraOrigin.xz;
    return p.y - kSeaLevel + dot(across, across) / (2.0 * kEarthRadius);
}

// The haze's optical depth over [s0, s1] of a ray from height y0 rising dy
// a metre: its extinction `haze` at sea level and below, thinning
// exponentially over 1.2 km of height above; the ray's stretches below and
// above sea level integrated apart, a stretch rising less than a metre by
// its middle's density. The one air the clouds and the scene are seen
// through (traceClouds, world_rt_weather.glsl's hazeOverlay and airOverlay).
float hazeDepth(float haze, float y0, float dy, float s0, float s1) {
    const float scale = 1200.0;
    if (!(s1 > s0)) {
        return 0.0;
    }
    if (abs(dy * (s1 - s0)) < 1.0) {
        return haze * exp(-max(y0 + dy * 0.5 * (s0 + s1) - kSeaLevel, 0.0) / scale) * (s1 - s0);
    }
    const float crossing = clamp((kSeaLevel - y0) / dy, s0, s1);
    const float above0 = dy > 0.0 ? crossing : s0;
    const float above1 = dy > 0.0 ? s1 : crossing;
    const float below = (s1 - s0) - (above1 - above0);
    const float thinning = haze * scale / dy
        * (exp(-(y0 + dy * above0 - kSeaLevel) / scale) - exp(-(y0 + dy * above1 - kSeaLevel) / scale));
    return haze * below + max(thinning, 0.0);
}

// Wavelength-dependent curved-Earth Rayleigh + Mie transmittance from origin
// along direction over distance s (m): distant sunlit clouds warm slightly as
// blue scatters out, while shadowed parts take on cool blue/violet airlight
// rather than neutral grey. 2-point Gauss-Legendre quadrature over [0, s].
vec3 cloudAerialTransmittance(float haze, float y0, float dy, float s) {
    if (!(s > 0.0)) {
        return vec3(1.0);
    }
    const float h0 = y0 - kSeaLevel;
    const float horz2 = max(1.0 - dy * dy, 0.0) / (2.0 * kEarthRadius);
    const float t0 = s * 0.211324865;
    const float t1 = s * 0.788675135;
    const float z0 = max(h0 + dy * t0 + horz2 * t0 * t0, 0.0);
    const float z1 = max(h0 + dy * t1 + horz2 * t1 * t1, 0.0);
    const float pathR = 0.5 * s * (exp(-z0 / 8000.0) + exp(-z1 / 8000.0));
    const float pathM = 0.5 * s * (exp(-z0 / 1200.0) + exp(-z1 / 1200.0));
    const vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
    const vec3 betaM = vec3(1.0, 1.07, 1.16) * (haze * 0.85);
    return exp(-(betaR * pathR + betaM * pathM));
}

// The cloud map where the air is at xz: for each day's cumulus, the
// field's level less a half and how steeply it climbs (per km), the field
// sinking toward the map's edge, so that the clouds thin out there. Smooth:
// through a cubic B-spline over its texels, four bilinear reads weighted
// (Sigg and Hadwiger 2005, "Fast Third-Order Texture Filtering", GPU Gems
// 2, ch. 20), so that the clouds' sides do not break at the texels' edges
// into ledges, as straight interpolation between them does.
vec4 cloudMapAt(CloudParameters clouds, vec2 air, bool smooth_) {
    const vec2 uv = (air - clouds.map.xy) / clouds.map.z;
    const vec2 edge = abs(uv - 0.5);
    const vec4 sinking = vec4(0.5, 0.0, 0.5, 0.0) * smoothstep(0.42, 0.5, max(edge.x, edge.y));
    if (!smooth_) {
        return textureLod(cloudMap, uv, 0.0) - sinking;
    }
    const vec2 size = vec2(textureSize(cloudMap, 0));
    const vec2 st = uv * size - 0.5;
    const vec2 i = floor(st);
    const vec2 f = st - i;
    const vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    const vec2 w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    const vec2 w3 = f * f * f / 6.0;
    const vec2 g0 = w0 + w1;
    const vec2 g1 = 1.0 - g0;
    const vec2 h0 = (i - 0.5 + w1 / g0) / size;
    const vec2 h1 = (i + 1.5 + w3 / g1) / size;
    return g0.y * (g0.x * textureLod(cloudMap, h0, 0.0) + g1.x * textureLod(cloudMap, vec2(h1.x, h0.y), 0.0))
        + g1.y * (g0.x * textureLod(cloudMap, vec2(h0.x, h1.y), 0.0) + g1.x * textureLod(cloudMap, h1, 0.0))
        - sinking;
}

// Volumetric layered cloud genera (sheets 0 and 1) and the rain/thunderstorm
// deck (sheet 2).
// - style = 0.0: Altocumulus undulatus — synoptic patches & clear corridors
//   populated with jet-aligned gravity-wave billow rolls broken into 3D puffy
//   domed cloudlets.
// - style = 0.5: Altostratus — vast semi-translucent undulating fibrous mid
//   veil producing a frosted-glass sun.
// - style = 1.0: Stratocumulus — low heavy convective rolling cellular deck
//   with deep sculpted undersides, billowing tops and crepuscular-ray cracks.
// - sheet 2 (deck): Nimbostratus with undulating storm base, ragged low scud
//   (pannus) & hanging virga curtains, plus towering cumulonimbus cores and
//   sheared tropopause anvils when storminess (sheetStyle.z) > 0.
const float kDeckDrop = 60.0;

vec2 cloudSheetJetAir(CloudParameters clouds, vec2 air, int s) {
    const vec2 jetDir = clouds.jet.xy;
    const vec2 jetPerp = vec2(-jetDir.y, jetDir.x);
    const float saltOff = float(s) * 23170.0;
    return vec2(dot(air, jetDir), dot(air, jetPerp)) + vec2(saltOff, -saltOff * 0.618);
}

// Fast 2-tap synoptic macro envelope for a regime sheet (0-1). Used both to
// carve realistic clear-sky corridors between cloud bands and to let
// cloudClearance skip empty sky inside a sheet's altitude span.
float cloudSheetMacro(CloudParameters clouds, vec2 jAir, float frontStrength) {
    const float m0 = textureLod(cloudHighNoise, jAir / 54000.0 + vec2(0.11, 0.27), 1.0).a;
    const vec2 rotAir = mat2(0.8, -0.6, 0.6, 0.8) * jAir;
    const float m1 = textureLod(cloudHighNoise, rotAir / 22000.0 + vec2(0.43, 0.19), 1.0).a;
    float macro = 0.62 * m0 + 0.38 * m1;
    if (frontStrength > 0.001) {
        const float front = textureLod(cloudHighNoise, jAir / 120000.0 + vec2(0.31, 0.67), 2.0).a;
        macro = clamp(macro + (front - 0.5) * 0.28 * frontStrength, 0.0, 1.0);
    }
    return macro;
}

// Evaluate a regime's layered sheet (base, thickness, cover, cell) with genus
// `style` (0 Altocumulus, 0.5 Altostratus, 1 Stratocumulus).
// Returns: x = body density (0-1), y = normalized height in cloud (0-1),
// z = 1 if cloud may exist within `pad` metres, w = density scale / slab weight.
vec4 cloudSheetAt(CloudParameters clouds, vec4 sheet, float style, int s, vec2 air, float altitude, float pad,
                  float footprint, out float outSlab) {
    outSlab = 0.75;
    const vec2 jAir = cloudSheetJetAir(clouds, air, s);
    const float macro = cloudSheetMacro(clouds, jAir, clouds.sheetStyle.w);
    const float tStyle = clamp(style, 0.0, 1.0);
    const float wAc = max(1.0 - 2.0 * tStyle, 0.0);
    const float wAs = 1.0 - abs(2.0 * tStyle - 1.0);
    const float wSc = max(2.0 * tStyle - 1.0, 0.0);

    // Synoptic patch gating: Altocumulus opens genuine blue-sky lanes between
    // wave-train patches; Altostratus spreads broadly; Stratocumulus forms a
    // heavy deck with organic bright breaks.
    const float cover = clamp(sheet.z, 0.0, 1.0);
    const float acGate = smoothstep(clamp(0.92 - cover * 1.12, 0.02, 0.90),
        clamp(1.16 - cover * 1.12, 0.12, 0.98), macro);
    const float asGate = smoothstep(clamp(0.75 - cover * 0.95, 0.0, 0.85),
        clamp(1.08 - cover * 0.95, 0.15, 1.0), macro * 0.82 + 0.18);
    const float scGate = smoothstep(clamp(0.96 - cover * 1.06, 0.0, 0.88),
        clamp(1.14 - cover * 1.06, 0.08, 0.98), macro);
    const float macroGate = wAc * acGate + wAs * asGate + wSc * scGate;
    const float padBoost = clamp(pad / max(sheet.w * 6.0, 900.0), 0.0, 0.25);
    if (wAs <= 0.001 && macroGate <= 0.001 && macro + padBoost < 0.90 - cover * 1.05) {
        return vec4(0.0);
    }

    const float evo = clouds.map.w / 14400.0;
    const float thickness = max(sheet.y, 40.0);
    const float hLayer = (altitude - sheet.x) / thickness;
    const float scale = clamp(clouds.size, 0.5, 2.0);
    const float puff = clamp(clouds.puffiness, 0.25, 1.8);
    const float wisp = clamp(clouds.wisps, 0.0, 2.0);
    const vec3 lifted = vec3(air.x, altitude - clouds.map.w * (0.25 * kCloudRise), air.y);

    float body = 0.0;
    float hCloud = clamp(hLayer, 0.0, 1.0);
    float densityScale = 0.0;
    float slab = 0.0;
    bool near = false;

    // 1) Altocumulus stratiformis / undulatus: cohesive sweeping mid-level
    // synoptic patches of closely-packed, softly merged 3D mottled pillows
    // bridged by a delicate wispy veil — zero swirling domain-warp distortion.
    if (wAc > 0.001) {
        // As the march steps grow, sample the mipped cell field at
        // the segment scale (metres / metres per texel).
        const float cellLod = log2(max(1.0, footprint * float(textureSize(cloudHighNoise, 0).x) / (6200.0 * scale)));
        const float dapMackerel = textureLod(cloudHighNoise, jAir / (6200.0 * scale) + vec2(evo * 0.08, 0.0), cellLod).b;
        const float puffBroad = textureLod(cloudNoise,
            vec3(jAir.x * 0.88, lifted.y * 1.4, jAir.y) / (2400.0 * scale) + vec3(0.19, 0.31, 0.47), 0.0).r;
        const float puffMid = textureLod(cloudNoise, lifted / (980.0 * scale) + vec3(0.57, 0.23, 0.81), 0.0).g;
        const float billow = clamp((puffBroad * 0.50 + dapMackerel * 0.34 + puffMid * 0.16) * acGate, 0.0, 1.0);
        const float acThresh = mix(0.45, 0.24, cover);
        const float acEdge = mix(0.24, 0.48, clamp(wisp * 0.5, 0.0, 1.0));
        const float acShape = smoothstep(acThresh, acThresh + acEdge, billow);
        // Delicate semi-translucent connecting fleece bridging neighboring
        // cloudlets inside each synoptic patch.
        const float fleeceVeil = smoothstep(0.40, 0.85, acGate)
            * smoothstep(acThresh - 0.12, acThresh + 0.18, billow) * (0.26 * clamp(wisp, 0.0, 1.6));
        const float acField = max(pow(acShape, 1.15), fleeceVeil);
        const float acBot = clamp(0.14 + 0.16 * puff * (1.0 - puffBroad), 0.02, 0.45);
        const float acTop = clamp(acBot + 0.14 + 0.62 * acField * (0.76 + 0.24 * puffMid * puff), acBot + 0.06, 1.0);
        const float acH = clamp((hLayer - acBot) / max(acTop - acBot, 0.05), 0.0, 1.0);
        const float acEnv = smoothstep(0.0, 0.36, acH) * (1.0 - smoothstep(0.44, 1.0, acH));
        const float acBody = acEnv * acField;
        body += wAc * acBody;
        hCloud = wAc > 0.5 ? acH : mix(hCloud, acH, wAc);
        densityScale += wAc * 0.46;
        slab += wAc * 0.28;
        const float padH = pad / thickness;
        near = near || (billow > acThresh - 0.16 - padBoost && hLayer > acBot - padH && hLayer < acTop + padH);
    }

    // 2) Altostratus: vast silky, smoothly undulating semi-translucent mid
    // veil producing a warm milky frosted-glass sun.
    if (wAs > 0.001) {
        const vec2 jRot = mat2(0.86, -0.51, 0.51, 0.86) * jAir;
        const float veilBroad = textureLod(cloudHighNoise, jAir / (38000.0 * scale) + vec2(evo * 0.06, 0.17), 1.0).a;
        const float veilSilk = 0.55 * textureLod(cloudHighNoise, jAir / (22000.0 * scale) + vec2(0.51, evo * 0.05), 1.0).r
            + 0.45 * textureLod(cloudHighNoise, jRot / (16000.0 * scale) + vec2(0.23, 0.61), 1.0).g;
        const float softVol = textureLod(cloudNoise, lifted / (3400.0 * scale) + vec3(0.41, 0.23, 0.67), 0.0).r;
        const float undul = 0.10 * puff * (veilBroad - 0.5);
        const float hRel = clamp((hLayer - undul) / 0.88, 0.0, 1.0);
        const float vertical = smoothstep(0.0, 0.34, hRel) * (1.0 - smoothstep(0.52, 1.0, hRel));
        const float veil = (0.35 + 0.65 * asGate) * (0.64 + 0.22 * veilBroad + 0.14 * veilSilk * clamp(0.4 + 0.6 * wisp, 0.2, 1.5))
            * (0.76 + 0.36 * softVol);
        const float asBody = clamp(vertical * veil, 0.0, 1.0);
        body += wAs * asBody;
        hCloud = wAs > 0.5 ? hRel : mix(hCloud, hRel, wAs);
        densityScale += wAs * 0.24;
        slab += wAs * 0.90;
        const float padH = pad / thickness;
        near = near || (hLayer > -0.15 - padH && hLayer < 1.05 + padH);
    }

    // 3) Stratocumulus stratiformis / perlucidus: broad, connected 3D rolling
    // boundary-layer pillow banks (1.5-4 km wide) with sculpted lumpy
    // cauliflower undersides, brooding shadow contrast and glowing rifts.
    if (wSc > 0.001) {
        const vec3 scCoord = vec3(jAir.x * 0.78, altitude - clouds.map.w * (0.30 * kCloudRise), jAir.y);
        const vec4 bankCoarse = textureLod(cloudNoise, scCoord / (5200.0 * scale) + vec3(0.17, 0.43, 0.29), 0.0);
        const vec4 bankMid = textureLod(cloudNoise, scCoord / (2100.0 * scale) + vec3(0.61, 0.19, 0.73), 0.0);
        const float bump3d = textureLod(cloudNoise, lifted / (720.0 * scale) + vec3(0.37, 0.83, 0.11), 0.0).g;
        const float bank = clamp(bankCoarse.r * 0.56 + bankMid.r * 0.30 + bankMid.g * 0.14, 0.0, 1.0);
        const float deckField = bank * (0.58 + 0.42 * scGate);
        const float scThresh = mix(0.49, 0.25, cover);
        const float scEdge = mix(0.22, 0.46, clamp(wisp * 0.5, 0.0, 1.0));
        const float scShape = smoothstep(scThresh, scThresh + scEdge, deckField);
        // Sculpted 3D billowing underside: thick brooding pillow cores hang
        // lower with genuine lumpy cauliflower relief while thinner rifts rise
        // and glow warmly with forward multi-scattered light.
        const float scBot = clamp(0.05 + (0.32 * (1.0 - bankMid.r) + 0.16 * (1.0 - bump3d)) * puff - 0.09 * scShape, 0.0, 0.58);
        const float scTop = clamp(scBot + 0.14 + 0.76 * scShape * (0.72 + 0.28 * bump3d * puff), scBot + 0.06, 1.0);
        const float scH = clamp((hLayer - scBot) / max(scTop - scBot, 0.05), 0.0, 1.0);
        const float scEnv = smoothstep(0.0, 0.24, scH) * (1.0 - smoothstep(0.42, 1.0, scH));
        const float scBody = scEnv * pow(scShape, 0.94);
        body += wSc * scBody;
        hCloud = wSc > 0.5 ? scH : mix(hCloud, scH, wSc);
        densityScale += wSc * 1.06;
        slab += wSc * 0.28;
        const float padH = pad / thickness;
        near = near || (deckField > scThresh - 0.14 - padBoost && hLayer > scBot - padH && hLayer < scTop + padH);
    }

    outSlab = slab;
    return vec4(clamp(body, 0.0, 1.0), clamp(hCloud, 0.0, 1.0), near ? 1.0 : 0.0, densityScale);
}

// A rain front is one advected layer. Coverage controls condensate across
// the whole bank. A broad gradient closes the sky before convection lifts
// its top, so a shower cannot grow a separate set of small detached towers.
// Heights are metres above sea level, extinction is applied by the integrator.
vec4 cloudDeckAt(CloudParameters clouds, vec4 sheet, vec2 air, float altitude, float pad, out float outSlab) {
    const vec2 xy = air / clouds.size;
    const vec2 jet = clouds.jet.xy;
    const vec2 uv = vec2(dot(xy, jet), dot(xy, vec2(-jet.y, jet.x)));
    const float evolution = clouds.map.w / 14400.0;
    const vec4 front = textureLod(cloudHighNoise, uv / vec2(34000.0, 61000.0) + vec2(0.34, evolution), 1.0);
    const vec4 bank = textureLod(cloudNoise, vec3(xy.x / 13500.0, 0.41 + evolution, xy.y / 13500.0), 0.0);
    const float progress = sheet.z;
    // Optical depth grows faster than coverage. Close the broad banks
    // individually, not every noise maximum at the same instant.
    // Optical depth, not droplet concentration, drives perceptual onset.
    // Invert the 1/(1+tau) transmission curve to interpolate clear to
    // overcast. The maximum vertical optical depth comes from this layer.
    const float wet = clamp(progress + 2.6 * progress * (1.0 - progress) * (front.a - 0.5), 0.0, 1.0);
    const float dense = max(1.0, 0.5 * clouds.extinction * min(sheet.y, 3100.0));
    const float gate = wet / (1.0 + dense * (1.0 - wet));
    const float storm = clouds.sheetStyle.z;
    const float swell = 0.64 * bank.r + 0.36 * front.a;
    const vec3 lifted = vec3(xy.x, altitude - clouds.map.w * kCloudRise, xy.y);
    const vec4 rolls = textureLod(cloudNoise, lifted / 3800.0 + vec3(0.42, 0.17, 0.54), 0.0);
    const float bulge = (rolls.r - 0.5) * clouds.puffiness;
    const float base = sheet.x + 100.0 * (front.a - 0.5) + 120.0 * bulge - 40.0 * storm * bank.g;
    const float bodyDepth = min(sheet.y, 3100.0);
    const float lid = sheet.x + bodyDepth * clamp(0.72 + 0.40 * (swell - 0.5) + 0.24 * bulge, 0.38, 0.98);
    const float h = clamp((altitude - sheet.x) / max(sheet.y, 1.0), 0.0, 1.0);
    float top = lid;
    if (storm > 0.0 && sheet.y > bodyDepth) {
        const float shear = smoothstep(0.62, 0.95, h);
        const vec2 upwind = xy - jet * (shear * 1100.0);
        const float plume = textureLod(cloudNoise, vec3(upwind.x, 5500.0, upwind.y) / 13500.0, 0.0).r;
        const float core = mix(swell, plume, 0.38 * shear) + 0.12 * bulge;
        const float ascent = smoothstep(0.46, 0.69, core + 0.03 * shear);
        top += (sheet.x + sheet.y - lid) * ascent * storm;
    }
    const float depth = max(top - base, 10.0);
    const float relative = clamp((altitude - base) / depth, 0.0, 1.0);
    const float bottom = mix(105.0, 325.0, clamp(clouds.wisps * 0.5, 0.0, 1.0));
    const float profile = smoothstep(-0.25 * bottom, bottom, altitude - base)
        * smoothstep(0.0, min(depth * 0.4, 420.0), top - altitude);
    const float scale = gate;
    const float body = profile * clamp(0.76 + (swell - 0.5) * 0.68 + bulge * 0.42, 0.2, 1.0);
    outSlab = 2.0 * (1.0 - smoothstep(0.38, 0.86, relative));
    const bool near = altitude >= base - 0.25 * bottom - pad && altitude <= top + pad;
    return vec4(body, relative, near ? 1.0 : 0.0, scale);
}

// The altitudes a sheet's cloud may stand between: the storm deck's scud and
// virga hang up to 3 * kDeckDrop (180 m) below its nominal base.
vec2 cloudSheetSpan(vec4 sheet, int s) {
    return vec2(sheet.x - (s == 2 ? 3.0 * kDeckDrop : 0.0), sheet.x + sheet.y);
}

// Each day's cumulus envelope where the air is at `air` (the map read
// there) and at `altitude`: how far the field stands above the cover's
// level, less the level's climb to that height, over how steeply the two
// climb, is how far inside it the point lies (m); and the swell's top, where
// the level meets it (m above the base). When cumulus.w (anvil) > 0, deep
// convective cores keep steeper towers and flare horizontally downwind along
// clouds.jet.xy near the tropopause into a sheared cumulonimbus anvil while
// smaller flanking swells remain classic cauliflower cumulus.
float cloudEnvelope(CloudParameters clouds, vec2 air, float altitude, bool smooth_, out float envelope[2],
                    out float tops[2]) {
    envelope = float[2](-1.0e4, -1.0e4);
    tops = float[2](0.0, 0.0);
    float nearest = -1.0e4;
    // The towers lean downwind as they rise, the wind aloft outrunning the
    // air below: at a height, the field the air at the base made there.
    const vec2 leanedAir = air - clouds.lean * max(altitude - clouds.base, 0.0);
    const vec4 map = cloudMapAt(clouds, leanedAir, smooth_);
    for (int day = 0; day < 2; ++day) {
        const vec4 cumulus = clouds.cumulus[day];
        if (cumulus.z <= 0.0) {
            continue;
        }
        const vec2 field = day == 0 ? map.xy : map.zw;
        const float cover = clamp(cumulus.z, 0.02, 0.98);
        const float threshold = 0.048 * log((1.0 - cover) / cover);
        const float raw = field.x - threshold;
        const float excess = raw > 0.0 ? kCloudFieldRise * tanh(raw / kCloudFieldRise) : raw;
        const float slope = max(field.y, 0.05) * 1.0e-3;
        const float depth = cumulus.y;
        const float anvil = cumulus.w;
        const float h = max(altitude - cumulus.x, 0.0) / depth;
        // When cumulonimbus anvils are active, only the broadest deep
        // supercell updraft cores (excess > 0.065) surge to tropopause height
        // while surrounding flanking clouds stay natural fair-weather cumulus.
        const float heightBoost = anvil > 0.001
            ? mix(1.95, 0.92, smoothstep(0.055, 0.108, max(excess, 0.0)))
            : 1.0;
        const float hEff = h * heightBoost;
        const float climb = 2.0 * kCloudFieldRise * heightBoost * hEff / depth;
        float dist = (excess - kCloudFieldRise * hEff * hEff) / sqrt(slope * slope + climb * climb);
        // Directly flare deep supercell towers outward at the tropopause lid
        // from their own connected core (`raw > 0.080` AND `dist > -160 m`) so
        // the flat-topped anvil umbrella is guaranteed attached with zero pods.
        if (anvil > 0.001 && h > 0.62 && h < 1.04) {
            const float anvilShelf = anvil * smoothstep(0.72, 0.87, h) * (1.0 - smoothstep(0.92, 1.02, h));
            const float coreReach = smoothstep(0.080, 0.118, raw) * smoothstep(-160.0, 220.0, dist);
            const float flareDist = dist + anvilShelf * 1900.0 * coreReach;
            const float verticalCap = (0.99 - h) * depth * 1.10;
            dist = max(dist, cloudSmoothMin(flareDist, verticalCap, 320.0));
        }
        envelope[day] = dist;
        tops[day] = (depth / heightBoost) * sqrt(max(excess / kCloudFieldRise, 0.0));
        nearest = max(nearest, dist);
    }
    return nearest;
}

// Whether p lies in a sheet's layer.
bool cloudSheeted(CloudParameters clouds, float altitude) {
    bool sheeted = false;
    for (int s = 0; s < 3; ++s) {
        const vec2 span = cloudSheetSpan(clouds.sheets[s], s);
        sheeted = sheeted || (clouds.sheets[s].z > 0.0 && altitude > span.x && altitude < span.y);
    }
    return sheeted;
}

// How far a ray may go from p along direction before any cloud could begin (m):
// conservative across both cumulus envelopes and every active sheet layer, so
// multi-tier skies never skip across a thin mid-level sheet or slice a
// cumulonimbus tower while crossing empty air cleanly down to cloud seas.
float cloudClearance(CloudParameters clouds, vec3 p, vec3 direction) {
    const float altitude = cloudAltitude(p);
    if (!(altitude > clouds.base && altitude < clouds.top)) {
        return 0.0;
    }
    const vec2 air = p.xz - clouds.air;
    float clearance = 2400.0;

    // 1) Cumulus clearance (if any cumulus is active).
    const bool anyCumulus = clouds.cumulus[0].z > 0.0 || clouds.cumulus[1].z > 0.0;
    if (anyCumulus) {
        float envelope[2];
        float tops[2];
        const float nearest = cloudEnvelope(clouds, air, altitude, false, envelope, tops);
        const bool hasAnvil = clouds.cumulus[0].w > 0.0 || clouds.cumulus[1].w > 0.0;
        const float factor = hasAnvil ? 0.35 : 0.5;
        clearance = min(clearance, clamp(factor * (-nearest - kCloudBubbleReach * clouds.size * clouds.puffiness
            - kCloudWispReach * clouds.wisps - 60.0), 0.0, 1000.0));
    }
    if (clearance <= 0.0) {
        return 0.0;
    }

    // 2) Active sheet layers: directional vertical distance when outside a
    // layer's altitude span (eliminating Zeno's paradox on shallow rays while
    // staying conservative on a curved Earth) and Lipschitz-conservative
    // horizontal distance around storm cumulonimbus towers.
    for (int s = 0; s < 3; ++s) {
        const vec4 sheet = clouds.sheets[s];
        if (!(sheet.z > 0.0 && sheet.y > 0.0)) {
            continue;
        }
        const vec2 span = cloudSheetSpan(sheet, s);
        if (altitude <= span.x) {
            const float gap = max(span.x - altitude - 60.0, 0.0);
            const float rayGap = direction.y > 0.02 ? min(gap / direction.y, 2000.0) : gap;
            clearance = min(clearance, rayGap);
        } else if (altitude >= span.y) {
            const float gap = max(altitude - span.y - 45.0, 0.0);
            const float rayGap = direction.y < -0.01 ? min(gap / (-direction.y), 2400.0) : 2400.0;
            clearance = min(clearance, rayGap);
        } else if (s == 2) {
            // The search and the density use the very same front.
            return 0.0;
        } else {
            const vec2 jAir = cloudSheetJetAir(clouds, air, s);
            const float macro = cloudSheetMacro(clouds, jAir, clouds.sheetStyle.w);
            const float style = clamp(clouds.sheetStyle[s], 0.0, 1.0);
            // Altostratus covers softly everywhere; Altocumulus & Stratocumulus
            // have crisp clear corridors where macro sits far below cover gate.
            const float gate = mix(0.92 - sheet.z * 1.12, 0.96 - sheet.z * 1.06, style);
            const float asWeight = 1.0 - abs(2.0 * style - 1.0);
            if (asWeight > 0.25 || macro > gate - 0.14) {
                return 0.0;
            }
            clearance = min(clearance, 280.0);
        }
    }
    return clearance;
}

// What cloudDensity gives: the exact density, every detail and the wisps,
// as the camera sees it; a bound on it from above, which the march's search
// takes, so that no cloud or wisp slips between its long steps; the clouds'
// bodies alone, without their detail or wisps, which the shadows take; and
// the exact density as the light's first steps take it, the towers' noise
// read straight rather than smoothly, as the light's depth shows none of its
// bends and the smooth read takes eight.
const int kCloudExact = 0;
const int kCloudBound = 1;
const int kCloudCoarse = 2;
const int kCloudLit = 3;

// Cloud density at p, 0-1: the extinction there is this times
// clouds.extinction. footprint: the length a sample stands for (m), over
// which finer detail averages out. height: where p stands in its cloud, 0 at
// the base and 1 at the top. sheet: slab lighting blend (0 cumulus / Cb tower,
// 0.5-1.0 layered sheet, 2.0 storm nimbostratus deck).
float cloudDensity(CloudParameters clouds, vec3 p, int mode, float footprint, out float height, out float sheet) {
    height = 0.5;
    sheet = 0.0;
    const float altitude = cloudAltitude(p);
    if (!(altitude > clouds.base && altitude < clouds.top)) {
        return 0.0;
    }
    const vec2 air = p.xz - clouds.air;
    // The map, smooth where the camera's rays and their search read it; not
    // read at all with no cumulus about, as under a storm's deck.
    float envelope[2] = float[2](-1.0e4, -1.0e4);
    float tops[2] = float[2](0.0, 0.0);
    const bool anyCumulus = clouds.cumulus[0].z > 0.0 || clouds.cumulus[1].z > 0.0;
    const float nearest = anyCumulus
        ? cloudEnvelope(clouds, air, altitude, mode != kCloudCoarse, envelope, tops)
        : -1.0e4;
    // Further out than the bubbles, the wisps and the search's padding
    // reach, no cumulus: their noise need not be read.
    const bool nearCumulus = nearest >= -(kCloudBubbleReach * clouds.size * clouds.puffiness
        + kCloudWispReach * clouds.wisps + (mode == kCloudBound ? 30.0 + 3.0 * footprint : 0.0));
    if (!nearCumulus && !cloudSheeted(clouds, altitude)) {
        return 0.0;
    }
    const vec3 lifted = vec3(air.x, altitude - clouds.map.w * kCloudRise, air.y);
    const float bubbleScale = clouds.size * clouds.puffiness;
    vec4 n = vec4(0.5);
    float carved = -1.0e4;
    float above = 0.0;
    float anvilFibrous = 0.0;
    if (nearCumulus) {
        const vec3 towerAt = lifted / (kCloudTowerTile * clouds.size);
        n = mode == kCloudExact ? cloudNoiseSmooth(towerAt) : textureLod(cloudNoise, towerAt, 0.0);
        const float towers = 0.3 * tanh((n.g - 0.48) / 0.3);
        const float tower = 600.0 * bubbleScale * (towers > 0.0 ? towers : 0.6 * towers);
        const float resolved = 1.0 - smoothstep(55.0, 190.0, footprint);
        const vec3 lumpAt = lifted / (kCloudLumpTile * clouds.size) + vec3(0.37, 0.11, 0.73);
        const float lumpCells = resolved <= 0.0 ? 0.48
            : bubbleScale > 1.3
            ? 0.5 * (textureLod(cloudNoise, lumpAt, 0.0).g + textureLod(cloudNoise, lumpAt + vec3(0.5 / 128.0), 0.0).g)
            : textureLod(cloudNoise, lumpAt, 0.0).g;
        const float lumps = 150.0 * bubbleScale * resolved * 0.3 * tanh((lumpCells - 0.48) / 0.3);
        for (int day = 0; day < 2; ++day) {
            const vec4 cumulus = clouds.cumulus[day];
            if (cumulus.z <= 0.0) {
                continue;
            }
            const float hLayer = clamp((altitude - cumulus.x) / max(cumulus.y, 1.0), 0.0, 1.0);
            const float anvilTop = cumulus.w * smoothstep(0.68, 0.88, hLayer);
            // Soften cauliflower bump amplitude in the fibrous ice anvil so the
            // anvil spreads smoothly instead of looking lumpy.
            const float bumpAtten = 1.0 - 0.55 * anvilTop;
            const float towered = envelope[day] + tower * bumpAtten;
            // Scale base rounding and base waviness to the local cloud's height
            // so small cumulus humilis keep crisp flat condensation-level bases
            // while huge congestus keep their rich rounded shoulders.
            const float localTop = max(tops[day], 140.0);
            const float localRounding = clamp(0.28 * localTop, 45.0, kCloudBaseRounding * clouds.size);
            const float baseWave = min(85.0, 0.10 * localTop) * ((n.r - 0.49) * 0.70 + (lumpCells - 0.48) * 0.30);
            const float below = cloudSmoothMin(
                towered + lumps * bumpAtten * (lumps > 0.0 ? smoothstep(-40.0, 0.0, towered) : 1.0),
                altitude - cumulus.x - baseWave, localRounding);
            if (below > carved) {
                carved = below;
                above = altitude - cumulus.x;
                height = clamp(above / max(max(tops[day], cumulus.w > 0.0 ? cumulus.y * 0.85 : 0.0), 50.0), 0.0, 1.0);
                anvilFibrous = anvilTop;
            }
        }
    }
    // The layered sheets (altocumulus, altostratus, stratocumulus) and the
    // storm deck (nimbostratus + cumulonimbus + scud + virga).
    float sheets = 0.0;
    float sheetScale = 1.0;
    float sheetKind = 0.0;
    float sheetsNear = 0.0;
    const float sheetPad = mode == kCloudBound ? 30.0 + 3.0 * footprint : 0.0;
    for (int s = 0; s < 3; ++s) {
        const vec4 layer = clouds.sheets[s];
        const vec2 span = cloudSheetSpan(layer, s);
        if (layer.z <= 0.0 || layer.y <= 0.0 || altitude <= span.x - sheetPad || altitude >= span.y + sheetPad) {
            continue;
        }
        float slabKind = 1.0;
        const vec4 at = s == 2
            ? cloudDeckAt(clouds, layer, air, altitude, sheetPad, slabKind)
            : cloudSheetAt(clouds, layer, clouds.sheetStyle[s], s, air, altitude, sheetPad, footprint, slabKind);
        sheetsNear = max(sheetsNear, at.z);
        if (at.x * at.w > sheets * sheetScale) {
            sheets = at.x;
            sheetScale = at.w;
            sheetKind = slabKind;
            if (carved <= 0.0) {
                height = at.y;
            }
        }
    }
    if (carved <= -150.0 && sheets <= 0.0 && (mode != kCloudBound || sheetsNear <= 0.0)) {
        return 0.0;
    }
    const float rising = smoothstep(0.1, 0.5, height);
    // Wider turbulent vapor transition shell + soft condensation mist on LCL
    // bases so clouds read as real suspended water droplets with luminous
    // translucent fringes rather than razor-sharp matte clay silhouettes.
    const float reach = mix(kCloudWispReach * clouds.wisps * 1.25, mix(26.0, 85.0, anvilFibrous), rising)
        * (0.35 + 0.65 * smoothstep(0.0, 45.0, above));
    const float fill = mix(95.0, mix(42.0, 75.0, anvilFibrous), rising);
    const float profile = clamp((carved + reach) / (fill + reach), 0.0, 1.0);
    if (mode == kCloudBound) {
        const float pad = 30.0 + 10.0 * bubbleScale + 3.0 * footprint;
        return max(clamp((carved + reach + pad) / (fill + reach + pad), 0.0, 1.0), sheetsNear);
    }
    if (mode == kCloudCoarse) {
        const float edge = fill + 0.25 * reach;
        return max(clamp((carved - 0.5 * (fill - 0.25 * reach)) / max(edge, 2.0 * footprint) + 0.5, 0.0, 1.0),
            clamp(sheets, 0.0, 1.0) * sheetScale);
    }
    if (profile <= 0.0 && sheets <= 0.0) {
        return 0.0;
    }
    const vec3 q = lifted / (kCloudDetailTile * clouds.size) + (n.gba - 0.5) * mix(0.55, 0.24, rising);
    const vec4 d = textureLod(cloudNoise, q, 0.0);
    // Boost the finer 70 m (d.b) and 35 m (d.a) Worley octaves already inside
    // `d` when close to camera so cloud fringes fray into delicate vapor wisps
    // with zero extra texture fetch.
    const float wispResolved = 1.0 - smoothstep(14.0, 52.0, footprint);
    float fine = mix(d.g * 0.60 + d.b * 0.25 + d.a * 0.15, d.g * 0.42 + d.b * 0.32 + d.a * 0.26, wispResolved);
    // Upper cumulonimbus anvils shear into silky wind-aligned ice fibres
    // instead of coarse puffy cauliflower droplets, feathering softly at edges.
    float anvilAtten = 1.0;
    if (anvilFibrous > 0.02) {
        const vec2 jAir = cloudSheetJetAir(clouds, air, 0);
        const float anvilStreak = 0.60 * textureLod(cloudHighNoise, jAir / 14000.0 + vec2(0.19, 0.43), 0.0).r
            + 0.40 * textureLod(cloudHighNoise, jAir / 8000.0 + vec2(0.61, 0.17), 0.0).g;
        fine = mix(fine, 0.30 + 0.70 * anvilStreak, anvilFibrous * 0.80);
        anvilAtten = mix(1.0, 0.34 + 0.72 * anvilStreak, anvilFibrous * 0.88);
    }
    const float unresolved = smoothstep(32.0, 120.0, footprint);
    const float erosion = mix(clamp(1.15 * (1.0 - fine) - mix(0.08, 0.18, rising), 0.0, 0.88), mix(0.46, 0.36, rising),
        unresolved);
    // Concave-up density ramp (power > 1) at vapor edges lets sunlight
    // penetrate and glow warmly through thin fringes and cloud wisps.
    const float baseSoft = 0.48 + 0.52 * smoothstep(0.0, 110.0, above);
    const float rawDensity = clamp((profile - erosion) / max(1.0 - erosion, 0.08), 0.0, 1.0);
    const float density = pow(rawDensity, mix(1.42, 1.15, rising)) * baseSoft * anvilAtten;
    // Altostratus (slab near 0.90) uses silky minimal erosion; sculpted
    // altocumulus/stratocumulus/storm clouds use wispy volumetric detail.
    const float sheetErodeAmt = sheetKind > 0.82 && sheetKind < 1.15 ? 0.12
        : (sheetKind < 0.50 ? 0.38 : 0.30);
    // Apply the same resolution limit to sheet erosion as to cumulus.
    const float sheetRaw = clamp(cloudRemap(sheets, sheetErodeAmt * mix(1.0 - fine, 0.5, unresolved),
        1.0, 0.0, 1.0), 0.0, 1.0);
    const float sheetDensity = pow(sheetRaw, sheetKind > 0.82 ? 1.0 : 1.25) * sheetScale;
    sheet = sheetDensity > density ? sheetKind : 0.0;
    return max(density, sheetDensity);
}

float cloudDensity(CloudParameters clouds, vec3 p, int mode, float footprint) {
    float height;
    float sheet;
    return cloudDensity(clouds, p, mode, footprint, height, sheet);
}

// Jendersie and d'Eon's droplet phase function: Henyey-Greenstein's forward
// peak blended with Draine's, at cosTheta between the light's travel and the
// view's (1: looking into the light). eccentricity scales both g.
float cloudPhase(vec4 phase, float cosTheta, float eccentricity) {
    const float gHg = phase.x * eccentricity;
    const float gD = phase.y * eccentricity;
    const float alpha = phase.z;
    const float weight = phase.w;
    const float hgDenominator = 1.0 + gHg * gHg - 2.0 * gHg * cosTheta;
    const float hg = (1.0 - gHg * gHg) / (4.0 * kPi * hgDenominator * sqrt(max(hgDenominator, 1.0e-6)));
    const float dDenominator = 1.0 + gD * gD - 2.0 * gD * cosTheta;
    const float draine = (1.0 - gD * gD) / (4.0 * kPi * dDenominator * sqrt(max(dDenominator, 1.0e-6)))
        * (1.0 + alpha * cosTheta * cosTheta) / (1.0 + alpha * (1.0 + 2.0 * gD * gD) / 3.0);
    return mix(hg, draine, weight);
}

// The far map (the image's left square, as wide as the image is high) or
// the ground's (the square to its right, from the top) at uv over the map,
// kept half a texel inside its square, so that the filter never reads past
// it.
vec4 cloudFlatShadow(sampler2D maps, vec2 uv, bool groundMap) {
    const vec2 size = vec2(textureSize(maps, 0));
    const float side = groundMap ? size.x - size.y : size.y;
    const vec2 texel = clamp(uv * side, vec2(0.5), vec2(side - 0.5)) + vec2(groundMap ? size.y : 0.0, 0.0);
    return textureLod(maps, texel / size, 0.0);
}

// A shadow image's texel for an optical depth: the depth as log(1 + depth)
// and exp(-depth), each read back filtered in its own measure
// (cloudSunShadow).
vec4 cloudShadowTexel(float depth) {
    return vec4(log(1.0 + depth), exp(-depth), 0.0, 0.0);
}

// cloudSunShadow past the ground's map: the volume's, or the far map's.
vec2 cloudSunShadowPast(CloudParameters clouds, vec3 p, vec3 toLight, float baseY, float h) {
    // Cross-fade across a far-map texel instead of switching shadow
    // representations at the edge of the moving local volume.
    const vec2 at = (p.xz - clouds.shadowCorner.xz) / clouds.shadowCorner.y;
    const vec2 edge = min(at, 1.0 - at);
    const float farTexel = clouds.farCorner.y / float(textureSize(cloudFarShadow, 0).y);
    const float localWeight = smoothstep(0.0, farTexel, min(edge.x, edge.y) * clouds.shadowCorner.y);
    vec2 local = vec2(0.0);
    if (localWeight > 0.0) {
        // The pass marched from each slice's centre, (i + 0.5) / N up the
        // layer: the height is the texture's own coordinate, read through a
        // cubic B-spline along it, two trilinear reads weighted (Sigg and
        // Hadwiger 2005; cloudFieldNoise). Straight between slices the
        // depth bends at each and bands the clouds' shade; a read moved
        // within a slice by the pixel's and frame's jitter spread the bands
        // into noise that changed every frame.
        const float size = float(textureSize(cloudShadow, 0).y);
        const float st = clamp(h, 0.0, 1.0) * size - 0.5;
        const float i = floor(st);
        const float f = st - i;
        const float w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
        const float w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
        const float w3 = f * f * f / 6.0;
        const float g0 = w0 + w1;
        const float h0 = (i - 0.5 + w1 / g0) / size;
        const float h1 = (i + 1.5 + w3 / (1.0 - g0)) / size;
        const vec2 shadow = mix(texture(cloudShadow, vec3(at.x, h1, at.y)).rg,
            texture(cloudShadow, vec3(at.x, h0, at.y)).rg, g0);
        local = vec2(exp(shadow.x) - 1.0, shadow.y);
        if (localWeight >= 1.0) return local;
    }
    const vec3 toward = normalize(vec3(toLight.x, max(toLight.y, 1.0e-3), toLight.z));
    const vec2 base = p.xz - toward.xz * ((p.y - baseY) / toward.y);
    const vec4 shadow = cloudFlatShadow(cloudFarShadow, (base - clouds.farCorner.xz) / clouds.farCorner.y, false);
    const float thickness = shadow.w / max(1.0 - shadow.y, 1.0e-5);
    const float above = 1.0 - clamp((p.y - baseY) / max(thickness, 1.0), 0.0, 1.0);
    const float depth = (exp(shadow.x) - 1.0) * above;
    // Dark columns can round all the way to zero in FP16. Use the
    // stored optical depth there to keep the top limit continuous.
    const float through = shadow.y > 0.0 ? pow(shadow.y, above) : exp(-depth);
    return mix(vec2(depth, through), local, localWeight);
}


// From p toward the light to the clouds' top: x the optical depth, y the
// light let through; from the shadow pass's images alone, which a grazing
// light follows through at most 40 km of the layer: for a point at or under
// the base, the ground's map where it reaches; the volume about the camera
// where it reaches; past it the far map, at the base of the light's line
// through p, the part of the layer above p taking its share of it. The
// paths' sun and moon light takes this, never a march. Between texels whose
// depths differ by hundreds, as about a storm deck's edges, the depth
// filtered straight would put the whole edge's shade into the texel nearest
// the light, ruling the shade into a staircase of texels: so the depth is
// filtered in its logarithm, as the clouds' light falls with it, as 1 / (1 +
// depth) does, and the light let through as it is.
vec2 cloudSunShadow(CloudParameters clouds, vec3 p, vec3 toLight) {
    const float baseY = kSeaLevel + clouds.base;
    const float h = (p.y - baseY) / max(clouds.top - clouds.base, 1.0);
    if (h >= 1.0) {
        return vec2(0.0, 1.0);
    }
    // A point at or under the base, as the shadows on the world are read,
    // within the ground's map: its texel, across the map's last tenth
    // blended into what lies past it, which gives the same depth coarser.
    float ground = 0.0;
    vec2 groundShadow = vec2(0.0);
    if (h <= 1.0e-3 && clouds.groundCorner.y > 0.0) {
        const vec3 toward = normalize(vec3(toLight.x, max(toLight.y, 1.0e-3), toLight.z));
        const vec2 at = (p.xz - toward.xz * ((p.y - baseY) / toward.y) - clouds.groundCorner.xz) / clouds.groundCorner.y;
        const vec2 edge = min(at, 1.0 - at);
        ground = smoothstep(0.0, 0.1, min(edge.x, edge.y));
        if (ground > 0.0) {
            const vec2 shadow = cloudFlatShadow(cloudFarShadow, at, true).xy;
            groundShadow = vec2(exp(shadow.x) - 1.0, shadow.y);
            if (ground >= 1.0) {
                return groundShadow;
            }
        }
    }
    const vec2 past = cloudSunShadowPast(clouds, p, toLight, baseY, h);
    return mix(past, groundShadow, ground);
}

// The light a body brings the clouds at ground level (sun or moon, whichever
// is brighter): kept for weather/haze callers that sit near the ground.
vec3 cloudBodyLight(out vec3 toBody) {
    const float sun = celestialPickWeight(cameraHistory.sky.sunDirection, cameraHistory.sky.sunIlluminance);
    const float moon = celestialPickWeight(cameraHistory.sky.moonDirection, cameraHistory.sky.moonIlluminance);
    const vec4 direction = sun >= moon ? cameraHistory.sky.sunDirection : cameraHistory.sky.moonDirection;
    const vec4 illuminance = sun >= moon ? cameraHistory.sky.sunIlluminance : cameraHistory.sky.moonIlluminance;
    toBody = direction.xyz;
    if (!(max(sun, moon) > 0.0) || direction.y <= 0.0) {
        return vec3(0.0);
    }
    return bodyGroundLight(direction, illuminance);
}

// Altitude-aware body light for clouds (0-12 km above sea level), extending
// seamlessly into civil twilight (down to ~-6.5 deg) over the curved Earth so
// mid and high clouds catch sunset/sunrise alpenglow after ground sunset.
void cloudBodyLightLevels(float haze, out vec3 toBody, out vec3 groundLight, out vec3 midLight, out vec3 highLight) {
    const bool sunActive = cameraHistory.sky.sunIlluminance.z > 0.0;
    const float moonWeight = celestialPickWeight(cameraHistory.sky.moonDirection, cameraHistory.sky.moonIlluminance);
    vec3 sunMid = vec3(0.0);
    vec3 sunHigh = vec3(0.0);
    vec3 sunGround = vec3(0.0);
    if (sunActive) {
        if (cameraHistory.sky.pragueTables.z != 0u) {
            sunGround = cameraHistory.sky.sunDirection.y > 0.0 ? skyConstant(kSkyConstantSun) : vec3(0.0);
            sunMid = skyConstant(kSkyConstantCloudSunMid);
            sunHigh = skyConstant(kSkyConstantCloudSunHigh);
        } else {
            sunGround = cameraHistory.sky.sunDirection.y > 0.0
                ? bodyGroundLight(cameraHistory.sky.sunDirection, cameraHistory.sky.sunIlluminance)
                : vec3(0.0);
            sunMid = bodyLightAtAltitude(cameraHistory.sky.sunDirection, cameraHistory.sky.sunIlluminance, 4.0, haze);
            sunHigh = bodyLightAtAltitude(cameraHistory.sky.sunDirection, cameraHistory.sky.sunIlluminance, 10.0, haze);
        }
    }
    const float sunLum = dot(sunHigh, vec3(0.2126, 0.7152, 0.0722));
    vec3 moonGround = vec3(0.0);
    if (moonWeight > 0.0 && cameraHistory.sky.moonDirection.y > 0.0) {
        moonGround = bodyGroundLight(cameraHistory.sky.moonDirection, cameraHistory.sky.moonIlluminance);
    }
    const float moonLum = dot(moonGround, vec3(0.2126, 0.7152, 0.0722));
    if (sunLum >= moonLum && sunLum > 0.0) {
        toBody = cameraHistory.sky.sunDirection.xyz;
        groundLight = sunGround;
        midLight = sunMid;
        highLight = sunHigh;
    } else if (moonLum > 0.0) {
        toBody = cameraHistory.sky.moonDirection.xyz;
        groundLight = moonGround;
        midLight = moonGround * 1.15;
        highLight = moonGround * 1.30;
    } else {
        toBody = cameraHistory.sky.sunDirection.xyz;
        groundLight = vec3(0.0);
        midLight = vec3(0.0);
        highLight = vec3(0.0);
    }
}

vec3 cloudLightAtHeight(vec3 groundLight, vec3 midLight, vec3 highLight, float altitude) {
    if (altitude <= 4000.0) {
        return mix(groundLight, midLight, clamp(altitude / 4000.0, 0.0, 1.0));
    }
    return mix(midLight, highLight, clamp((altitude - 4000.0) / 6000.0, 0.0, 1.0));
}

// High-altitude ice cloud density at world xz: jet-aligned cirrus filaments, smooth
// cirrostratus veil, and cirrocumulus gravity-wave ripples organized into
// sweeping synoptic jet bands with real clear-sky breaks.
void highCloudSampleAt(CloudParameters clouds, vec2 xz, float footprint, out float cirrus, out float stratus, out float cc) {
    const float coverage = clouds.cirrusCoverage;
    if (!(coverage > 0.0)) {
        cirrus = 0.0;
        stratus = 0.0;
        cc = 0.0;
        return;
    }
    // One footprint in metres, converted to texels of each noise band.
    // A fixed mip across 11 km and 36 km tiles undersamples the ripples.
    const float scale = clamp(clouds.size, 0.5, 2.0);
    const float logSpan = log2(max(1.0, footprint * float(textureSize(cloudHighNoise, 0).x) / scale));
    const vec2 jetDir = clouds.jet.xy;
    const vec2 jetUv = vec2(
        xz.x * jetDir.x + xz.y * jetDir.y - clouds.jet.z,
        -xz.x * jetDir.y + xz.y * jetDir.x - clouds.jet.w) / scale;
    const float evo = clouds.evolution;
    const vec2 macroUv = jetUv / vec2(90000.0, 60000.0) + vec2(evo * 0.25, evo * 0.15);
    const float macroA = textureLod(cloudHighNoise, macroUv, max(1.2, logSpan - log2(60000.0))).a;
    const float macroB = textureLod(cloudHighNoise,
        jetUv / vec2(180000.0, 120000.0) + vec2(0.37, 0.71), max(2.0, logSpan - log2(120000.0))).a;
    const float band = clamp(0.62 * macroA + 0.38 * macroB, 0.0, 1.0);
    const float bandMask = smoothstep(clamp(0.76 - coverage * 0.88, 0.0, 0.92),
        clamp(1.00 - coverage * 0.55, 0.05, 1.0), band);
    const vec4 mainN = textureLod(cloudHighNoise, jetUv / 36000.0 + vec2(evo * 0.4, 0.0), max(0.0, logSpan - log2(36000.0)));
    const vec4 fineN = textureLod(cloudHighNoise,
        jetUv / 16000.0 + vec2(0.41, 0.29) - vec2(evo * 0.25, 0.0), max(0.0, logSpan - log2(16000.0)));
    const float rawFil = mainN.r * 0.60 + fineN.g * 0.40;
    const float filaments = clamp(cloudRemap(rawFil,
        0.92 - clamp(coverage * 1.10, 0.0, 1.0) * (0.32 + 0.64 * bandMask), 0.96, 0.0, 1.0), 0.0, 1.0);
    cirrus = pow(filaments, 1.45) * (0.14 + 0.86 * bandMask) * clouds.high.x * 0.78;
    stratus = smoothstep(clamp(0.60 - coverage * 0.64, 0.0, 0.92), 0.96, band)
        * (0.68 + 0.32 * mainN.r) * clouds.high.y * 0.26;
    const float ccMask = smoothstep(clamp(0.70 - coverage * 0.68, 0.0, 0.92), 0.95, band);
    const float ccWave = textureLod(cloudHighNoise, jetUv / 11000.0 + vec2(0.19, 0.63), max(0.0, logSpan - log2(11000.0))).b;
    cc = smoothstep(0.46 - 0.16 * coverage, 0.86, ccWave) * ccMask * clouds.high.z * 0.62;
}

// Shadow the same two ice layers (and the same wind shear) that the view
// resolves. Compute once per shadow-map texel, not at every path vertex.
float iceTransmission(CloudParameters clouds, vec3 base, vec3 toward, float texelWidth) {
    if (clouds.cirrusCoverage <= 0.0) return 1.0;
    float tau = 0.0;
    for (int layer = 0; layer < 2; ++layer) {
        const float dy = clouds.cirrusAltitude + (layer == 0 ? -550.0 : 550.0) - (base.y - kSeaLevel);
        if (dy <= 0.0) continue;
        const float localSin = sqrt(toward.y * toward.y + 2.0 * dy / kEarthRadius);
        const float along = 2.0 * dy / (localSin + toward.y);
        const vec2 xz = base.xz + along * toward.xz - (layer == 0 ? clouds.jet.xy * 2200.0 : vec2(0.0));
        float c, s, cc;
        highCloudSampleAt(clouds, xz, texelWidth, c, s, cc);
        const float vertical = layer == 0 ? c * 0.52 + s * 0.85 + cc * 0.25 : c * 0.85 + s * 0.28 + cc * 0.95;
        tau += vertical * min(1.0 / localSin, 5.5) * (1.0 - smoothstep(230000.0, 360000.0, along));
    }
    return exp(-tau * clamp(clouds.extinction / 0.068, 0.25, 2.5));
}

// Normalized Henyey-Greenstein phase function.
float cloudHg(float cosTheta, float g) {
    const float d = max(1.0 + g * g - 2.0 * g * cosTheta, 1.0e-5);
    return (1.0 - g * g) / (4.0 * kPi * d * sqrt(d));
}

// Hexagonal ice-crystal phase function (randomly oriented columns/plates):
// strong forward diffraction peak, broad side/backscatter plateau (preventing
// dark anti-solar smudges), anti-solar backscatter, and a physically dispersive
// 22-degree halo weighted by haloWeight (strongest in cirrostratus/cirrus).
vec3 iceCloudPhase(float cosTheta, float haloWeight) {
    const float base = 0.40 * cloudHg(cosTheta, 0.87)
        + 0.34 * cloudHg(cosTheta, 0.35)
        + 0.20 * cloudHg(cosTheta, -0.35)
        + 0.06 / (4.0 * kPi);
    vec3 phase = vec3(base);
    if (haloWeight > 0.005 && cosTheta > 0.84 && cosTheta < 0.96) {
        const float theta = acos(clamp(cosTheta, -1.0, 1.0));
        // Ice prism minimum deviation: n_red=1.307 (21.65 deg = 0.3779 rad),
        // n_green=1.311 (21.95 deg = 0.3831 rad), n_blue=1.317 (22.35 deg = 0.3901 rad).
        const vec3 thetaMin = vec3(0.3779, 0.3831, 0.3901);
        const vec3 inner = smoothstep(thetaMin - 0.010, thetaMin + 0.005, vec3(theta));
        const vec3 outer = exp(-max(vec3(theta) - (thetaMin + 0.005), vec3(0.0)) / 0.036);
        phase += inner * outer * (0.24 * haloWeight);
    }
    return phase;
}

// How much of a body's light reaches p through the clouds (and the cirrus
// above them), along toBody: their shadow on the world.
vec3 cloudTransmittance(vec3 p, vec3 toBody) {
    const CloudParameters clouds = cloudParameters();
    if (!clouds.enabled || toBody.y <= 0.0) return vec3(1.0);
    const float baseY = clouds.base + kSeaLevel;
    const vec2 under = p.xz + toBody.xz * ((baseY - p.y) / max(toBody.y, 0.001));
    const vec2 uv = (under - clouds.groundCorner.xz) / max(clouds.groundCorner.y, 1.0);
    const vec2 edge = min(uv, 1.0 - uv);
    const float weight = clouds.groundCorner.y > 0.0 ? smoothstep(0.0, 0.1, min(edge.x, edge.y)) : 0.0;
    vec4 sample_ = vec4(0.0);
    if (weight > 0.0) sample_ = cloudFlatShadow(cloudFarShadow, uv, true);
    if (weight < 1.0) {
        const vec2 farUv = (under - clouds.farCorner.xz) / clouds.farCorner.y;
        sample_ = mix(cloudFlatShadow(cloudFarShadow, farUv, false), sample_, weight);
    }
    const float ice = clouds.cirrusCoverage > 0.0 && p.y < clouds.cirrusAltitude + kSeaLevel ? sample_.z : 1.0;
    if (p.y <= baseY) return vec3(sample_.y * ice);
    return vec3(ice * cloudSunShadow(clouds, p, toBody).y);
}

// The droplets' mean scattering cosine in the visible (Mie theory for
// 10-20 um droplets: 0.85-0.87).
const float kCloudMeanCosine = 0.86;
// The lightning's channel (m): the stroke Minecraft draws, 8 segments of 16
// blocks (world_rt_weather.cpp, kBoltChannel), and the channel in the cloud
// it ends, an intracloud flash's few kilometres; and how deep in the deck
// that channel's light diffuses from.
const float kCloudBoltChannel = 128.0;
const float kCloudFlashChannel = 5000.0;
const float kCloudFlashDepth = 500.0;
// The depth toward a flash at which the cloud's lumps give the smooth
// diffusion's light as it is (cloudFlashLight).
const float kCloudFlashShadeDepth = 3.0;
// The share of a body's light that diffuses through a thick cloud's lit
// side, as radiance E / pi: a thick non-absorbing cloud gives back nearly
// all the light it takes, less what leaves once scattered (counted apart)
// and the sun's slant.
const float kCloudDiffuseShare = 0.8;
// The share of it the low orders carry, a few scatterings in from the lit
// surface, which fade as Wrenninge et al.'s first octave does, as exp(-tau
// / 2), so that a bulge turned from the light is lit less, as a cauliflower
// shows; the rest diffuses deep through the cloud.
const float kCloudNearShare = 0.7;

// The march's steps: the camera's rays, which the image shows, as many as
// Spectra says, and the sky's map, which the paths' other rays see the
// clouds in as light.
int cloudStepsCamera() {
    return clamp(cameraHistory.visuals.quality.x, 8, 128);
}
const int kCloudStepsEnvironment = 32;

#if CLOUD_ENV
// The sky's map is marched by this many lanes of a subgroup to a texel
// (world_rt.rgen, CLOUD_ENV; kWorldRtCloudEnvironmentLanes in
// frame/world_rt_clouds.h): a power of two that divides 32, so that a texel's
// lanes share a word of the ballot in a subgroup of 32 lanes, NVIDIA's, or of
// 64, AMD's default, which a ray tracing stage cannot ask to be 32 (Vulkan's
// requiredSubgroupSizeStages). One lane to a texel, each step of its march
// waiting on the reads of the one before, the pass used 18-27% of the SMs'
// issue slots with 25% of their lanes resident, and took 0.77 ms for an eighth
// of the texels against 0.83 for a half; the lanes of a texel take several of
// its steps at once (traceClouds).
const int kCloudLanes = 4;
// Where a texel's lanes sit in the subgroup's ballot, as a mask from its
// first lane.
const uint kCloudLaneMask = 0xffffffffu >> (32 - kCloudLanes);

// The lanes of the texel whose first lane is `texel` that `ballot` holds, as
// kCloudLaneMask lays them out: from the ballot's word that holds that lane,
// the first on a subgroup of 32.
uint cloudTexelLanes(uvec4 ballot, uint texel) {
    return (ballot[texel >> 5u] >> (texel & 31u)) & kCloudLaneMask;
}

// What a lane found at the search step it took (traceClouds): nothing, the
// end of the march, the gap below the layer, clear air to skip, or cloud.
const int kCloudStepPlain = 0;
const int kCloudStepEnd = 1;
const int kCloudStepGap = 2;
const int kCloudStepSkip = 3;
const int kCloudStepCloud = 4;
#endif

// What lights the clouds along one ray (traceClouds).
struct CloudRayLight {
    vec3 toBody;
    // Altitude-dependent body light (ground, 4 km mid, 10 km high) and the
    // cosine between the ray and the way to it.
    vec3 bodyGround;
    vec3 bodyMid;
    vec3 bodyHigh;
    float cosTheta;
    // Directional sky light (zenith, sunward horizon, anti-solar horizon) and
    // ground bounce from below.
    vec3 skyZenith;
    vec3 skySunward;
    vec3 skyAntiSolar;
    vec3 ground;
    // The lightning's flash in the clouds, its channel's intensity (cd),
    // where its stroke ended, and the altitude it shines from; the ray's
    // direction.
    vec3 flash;
    vec2 boltXz;
    float flashAltitude;
    vec3 ray;
};

// A lightning flash's light at a dense cloud sample p: the channel in the
// cloud lights it from a point kCloudFlashDepth above the lowest base over
// the strike, spread by the droplets as the diffusion of a half-space from
// that depth (traceClouds' flash), shaped by the cloud toward the source:
// its optical depth over four steps, 8 m growing two and a half times each
// (203 m), the first two with the detail and jittered, taken as the sun's
// diffused light takes it, so that lumps shade one another and the thin
// parts glow; and the light scattered once toward the eye, which rims the
// thin edges of lumps before the source. Where the flash adds little to what
// lights the sample already (lit, its green), the smooth light alone.
vec3 cloudFlashLight(CloudParameters clouds, CloudRayLight light, vec3 p, float lit, float lightJitter) {
    const vec2 across = p.xz - light.boltXz;
    const float height = cloudAltitude(p) - light.flashAltitude;
    const float rise = max(abs(height), kCloudFlashDepth);
    const float squared = dot(across, across) + rise * rise;
    const vec3 smoothLight = light.flash * ((2.0 / kPi) * kCloudFlashDepth) / (squared * sqrt(squared));
    if (smoothLight.g < 0.02 * lit) {
        return smoothLight;
    }
    const vec3 toSource = vec3(-across.x, -height, -across.y);
    const float distance_ = max(length(toSource), 1.0);
    const vec3 way = toSource / distance_;
    float depth = 0.0;
    float along = 0.0;
    float length_ = 8.0;
    for (int k = 0; k < 4 && along < distance_; ++k) {
        const float step_ = min(length_, distance_ - along);
        depth += cloudDensity(clouds, p + way * (along + (k < 2 ? lightJitter : 0.5) * step_),
            k < 2 ? kCloudLit : kCloudCoarse, 0.5 * step_) * step_;
        along += step_;
        length_ *= 2.5;
    }
    depth *= clouds.extinction;
    const float shade = mix(1.0 / (1.0 + (1.0 - kCloudMeanCosine) * depth), 1.5 * exp(-0.5 * depth), kCloudNearShare);
    const float shadeTypical = mix(1.0 / (1.0 + (1.0 - kCloudMeanCosine) * kCloudFlashShadeDepth),
        1.5 * exp(-0.5 * kCloudFlashShadeDepth), kCloudNearShare);
    // The channel's few kilometres as one point, taken no nearer than the
    // depth it diffuses from.
    const vec3 once = light.flash / max(distance_ * distance_, kCloudFlashDepth * kCloudFlashDepth)
        * (cloudPhase(clouds.phase, dot(light.ray, way), 1.0) * exp(-depth));
    return smoothLight * (shade / shadeTypical) + once;
}

// The light a dense cloud sample at p (the density cloudDensity gave, with h
// and slab, how high it stands in its cloud and what kind of cloud it lies
// in) scatters toward the ray's origin, per unit of what it lets go.
// The body's light on it: six steps toward it, each twice the last; beyond
// them, what the shadow pass marched. The first two with the detail, each
// sampled anywhere in its step by lightJitter (the pixel's and the frame's, a
// golden-ratio sequence from one sample to the next, which Ray Reconstruction
// resolves); the four long ones at their middles through the bodies alone,
// each standing for the share of its step the body fills. A fixed sample of a
// long step jumps as it crosses a cloud's edge and bands the light; a
// jittered one leaks it, its mean transmittance far above that of the step's
// mean depth (Astra's review). In the rain's deck, a slab hundreds of optical
// depths thick whose light is its diffusion alone, the shadow pass's depth
// from the point stands for all six: they had cost six density reads a
// sample.
// The body's light scattered once, through the droplets' Mie phase after the
// cloud between the point and the body, darkened where too little cloud lies
// sunward to have scattered it toward the eye: the edges a viewer with the
// sun behind sees grey (Schneider 2015's powder). And scattered many times,
// spread evenly over directions: the low orders' share near the lit surface,
// normalised so that a face turned to the light gives back the whole share,
// and the rest as deep as Bohren's two-stream transmission of a non-absorbing
// slab carries it, 1 / (1 + (1 - g) tau / 2) (Bohren 1987, "Multiple
// scattering of light and some of its observable consequences", Am. J. Phys.
// 55(6)), twice as steeply: a cumulus is no slab, and the light diffusing in
// from its sunlit side also leaks out of its others. White sunlit sides,
// shaded creases, grey bases. A sheet and the rain's deck are slabs, and pass
// on what Bohren's transmission gives of the optical depth above the point
// (the depth toward the body times its sine), of the light falling on their
// lit tops; the cumulus' twice-as-steep fall had left a deck's base with a
// ninth of that, lit more by the sky's blue than by the sun. Light scatters
// many times only where there is cloud about the point to scatter it: as
// much as 40 m of its density holds, 1 - exp(-tau), so that a lone wisp,
// which light crosses having scattered once, does not glow as a cloud's body
// does.
vec3 cloudSampleLight(CloudParameters clouds, CloudRayLight light, vec3 p, float density, float h, float slab,
                      float lightJitter) {
    float depth = 0.0;
    const vec3 shadowDir = normalize(vec3(light.toBody.x, max(light.toBody.y, 0.03), light.toBody.z));
    if (slab > 1.5) {
        // Thick storm deck: 2 local detail steps for sculpted brooding base
        // relief plus the precomputed shadow volume/map beyond.
        float along = 0.0;
        float length_ = 24.0;
        for (int k = 0; k < 2; ++k) {
            depth += cloudDensity(clouds, p + shadowDir * (along + lightJitter * length_),
                kCloudLit, 0.5 * length_) * length_;
            along += length_;
            length_ *= 2.8;
        }
        depth = depth * clouds.extinction + cloudSunShadow(clouds, p + shadowDir * along, shadowDir).x;
    } else {
        float along = 0.0;
        float length_ = 8.0;
        for (int k = 0; k < 6; ++k) {
            depth += cloudDensity(clouds, p + shadowDir * (along + (k < 2 ? lightJitter : 0.5) * length_),
                k < 2 ? kCloudLit : kCloudCoarse, 0.5 * length_) * length_;
            along += length_;
            length_ *= 2.0;
        }
        const float shadowAdvance = along;
        depth = depth * clouds.extinction + cloudSunShadow(clouds, p + shadowDir * shadowAdvance, shadowDir).x;
    }
    const float sampleAlt = cloudAltitude(p);
    const vec3 bodyLight = cloudLightAtHeight(light.bodyGround, light.bodyMid, light.bodyHigh, sampleAlt);
    const float extinction = density * clouds.extinction;
    const float mu = max(light.toBody.y, 0.0);
    // High-altitude anvil tops (above 5 km) transition toward ice crystals
    // with broader side/backscatter than warm liquid droplets.
    const float iceMix = smoothstep(4800.0, 6400.0, sampleAlt);
    const vec3 phase = mix(vec3(cloudPhase(clouds.phase, light.cosTheta, 1.0)),
        iceCloudPhase(light.cosTheta, 0.0), iceMix);
    // Multi-octave anisotropic multiple scattering (Wrenninge 2013 "Oz" /
    // Hillaire 2016 Frostbite): 1st..3rd scattering orders preserve real
    // forward-peaked silver & golden linings through thin lobes and rifts
    // while penetrating progressively deeper into the cloud volume, joined
    // smoothly to Bohren two-stream deep diffusion inside thick cores.
    const float msPresence = 1.0 - exp(-max(36.0 * extinction, 0.25 * depth));
    const float p1 = cloudHg(light.cosTheta, 0.56);
    const float p2 = cloudHg(light.cosTheta, 0.28);
    const float p3 = mix(1.0 / (4.0 * kPi), cloudHg(light.cosTheta, 0.08), 0.75);
    const float msBuild = mix(0.64 + 0.36 * (1.0 - exp(-1.6 * depth)), 1.0, 0.5 + 0.5 * light.cosTheta);
    const float msAniso = (
          1.75 * p1 * exp(-0.42 * depth)
        + 1.25 * p2 * exp(-0.16 * depth)
        + 0.85 * p3 * exp(-0.055 * depth)) * msBuild;
    const float bohrenDeep = (mix(0.36, 0.65, min(slab, 1.0)) / kPi)
        * mix(1.0 / (1.0 + (1.0 - kCloudMeanCosine) * depth * 0.85),
              max(mu, 0.14) / (1.0 + 0.5 * (1.0 - kCloudMeanCosine) * depth * max(mu, 0.18)),
              min(slab, 1.0));
    // Thick precipitating nimbostratus/cumulonimbus undersides (slab > 1.2)
    // lose extra flux to droplet absorption and deep optical thickness so
    // midday rain and storm bellies stay brooding slate grey matching the
    // storm horizon while sunlit storm tops (slab -> 0) and clear-day clouds
    // stay untouched.
    const float stormUnder = mix(1.0, clouds.underDeck, smoothstep(1.0, 2.0, slab));
    vec3 inScattered = bodyLight * (phase * exp(-depth) + vec3(msPresence * (msAniso + bohrenDeep) * stormUnder));
    // Vertical sky occlusion from cloud height and local sun-ray optical depth
    // (zero extra density reads): overhangs and deep cores shade authentically
    // in cool blue-grey while thin rifts and tops glow with sky light.
    const float skyVis = mix(0.20, 1.0,
        clamp(pow(h, 0.85) * (0.45 + 0.55 * exp(-0.12 * depth)) + 0.24 * exp(-0.35 * depth), 0.0, 1.0));
    const float skyFactor = clamp(cameraHistory.sky.pragueView.y + cameraHistory.sky.pragueView.z, 0.04, 1.0);
    const float underDeck = mix(clouds.underDeck, 1.0, smoothstep(0.1, 0.9, h));
    const float sunExposure = exp(-0.18 * depth);
    const vec3 horizSky = mix(light.skyAntiSolar, light.skySunward,
        (0.5 + 0.5 * light.cosTheta) * (0.30 + 0.70 * sunExposure));
    const vec3 dirSky = mix(horizSky, light.skyZenith, 0.42 + 0.40 * skyVis);
    inScattered += dirSky * ((0.22 + 0.68 * skyVis) * (underDeck / skyFactor))
        + light.ground * ((1.0 - 0.80 * h) * (0.55 + 0.45 * skyVis) * underDeck);
    if (light.flash.g > 0.0) {
        inScattered += cloudFlashLight(clouds, light, p, inScattered.g, lightJitter);
    }
    return inScattered;
}

// The sky's map (CLOUD_ENV): equirectangular, u the azimuth from -x through
// +z, v from the zenith down to the nadir.
vec3 cloudEnvironmentDirection(vec2 uv) {
    const float phi = (uv.x - 0.5) * 2.0 * kPi;
    const float theta = uv.y * kPi;
    return vec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
}

struct CloudSample {
    vec3 radiance;      // the clouds' light toward the ray's origin
    float transmittance;  // what of what lies behind them shows through
    // The heights at which the clouds hide what lies behind, weighted by
    // what each part hides, and that weight's sum.
    vec2 height;
    // How far along the ray the first cloud begins (m); 1e30 with none.
    float front;
};

// Where a ray from origin is between the clouds' lowest base and highest
// top, the Earth curving away beneath it: t's at which its height crosses
// h, a(t^2) + b t + c = 0, solved without cancellation; false if never.
bool cloudCrossings(float h0, vec3 direction, float h, out float near, out float far) {
    const float a = (1.0 - direction.y * direction.y) / (2.0 * kEarthRadius);
    const float b = direction.y;
    const float c = h0 - h;
    const float disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return false;
    }
    const float q = -0.5 * (b + (b >= 0.0 ? 1.0 : -1.0) * sqrt(disc));
    const float t0 = abs(q) > 1.0e-12 ? c / q : -1.0e9;
    // Straight up or down the equation is linear: an upward ray's other
    // crossing lies behind it, a downward one's past the horizon.
    const float t1 = abs(a) > 1.0e-15 ? q / a : (b > 0.0 ? -1.0e9 : 1.0e9);
    near = min(t0, t1);
    far = max(t0, t1);
    return true;
}

bool cloudSpan(CloudParameters clouds, vec3 origin, vec3 direction, out float start, out float end) {
    start = 0.0;
    end = 0.0;
    const float h0 = origin.y - kSeaLevel;
    float near;
    float far;
    // Below the top: from now until the ray rises through it; above it:
    // from where the ray comes down through it, if it does, until it climbs
    // back out beyond the horizon.
    if (!cloudCrossings(h0, direction, clouds.top, near, far)) {
        return false;
    }
    if (h0 < clouds.top) {
        start = 0.0;
        end = far;
    } else {
        if (far < 0.0) {
            return false;
        }
        start = max(near, 0.0);
        end = far;
    }
    // Below the base, the ray first rises to it.
    if (h0 < clouds.base && cloudCrossings(h0, direction, clouds.base, near, far)) {
        start = max(start, far);
    } else if (h0 < clouds.base) {
        return false;
    }
    return end > start;
}

// How far along a ray the clouds reach (m): the cloud map's half extent
// (131 km) for low cumulus, extended to the curved-Earth horizon (245 km)
// whenever a mid-level sheet or storm deck is active so high layers and
// above-cloud seas meet the horizon seamlessly.
float cloudReach(CloudParameters clouds) {
    const bool extended = (clouds.sheets[0].z > 0.0 && clouds.sheets[0].x > 2000.0)
        || (clouds.sheets[1].z > 0.0 && clouds.sheets[1].x > 2000.0)
        || (clouds.sheets[2].z > 0.0);
    return extended ? 245000.0 : 0.5 * clouds.map.z;
}

// Whether the volumetric low/mid cloud march can meet anything along a ray
// out to maxDistance (excludes high-altitude ice clouds composited separately).
bool cloudsAlongVolumetric(vec3 origin, vec3 direction, float maxDistance) {
    const CloudParameters clouds = cloudParameters();
    if (!clouds.enabled || !(clouds.top > clouds.base)) {
        return false;
    }
    float start;
    float end;
    return cloudSpan(clouds, origin, direction, start, end) && start < min(maxDistance, cloudReach(clouds));
}

// Whether traceClouds (with high clouds) can meet anything along a ray.
bool cloudsAlong(vec3 origin, vec3 direction, float maxDistance) {
    const CloudParameters clouds = cloudParameters();
    if (!clouds.enabled) {
        return false;
    }
    if (cloudsAlongVolumetric(origin, direction, maxDistance)) {
        return true;
    }
    if (!(clouds.cirrusCoverage > 0.0)) {
        return false;
    }
    float near;
    float far;
    if (!cloudCrossings(origin.y - kSeaLevel, direction, clouds.cirrusAltitude, near, far)) {
        return false;
    }
    const float t = (origin.y - kSeaLevel) < clouds.cirrusAltitude ? far : near;
    return t > 0.0 && (maxDistance >= 65500.0 || t < maxDistance);
}

// Project the pixel cone onto the ice layer. For the same curved shell as
// cloudCrossings, dh/dt = d.y + t |d.xz|^2 / R. Differentiating its
// horizontal range with respect to elevation gives |dr/dtheta| = t/|dh/dt|
// in metres per radian. See Akenine-Moller et al., JCGT 10(1), 2021.
float iceFootprint(vec3 direction, float distance) {
#if CLOUD_ENV
    const float angle = kPi / float(imageSize(cloudEnvironmentImage).y);
#else
    const float angle = 2.0 * tan(0.5 * radians(max(pc.cameraForward.w, 1.0)))
        * max(dot(direction, pc.cameraForward.xyz), 0.0) / float(max(pc.info.y, 1));
#endif
    const float incidence = abs(direction.y + distance * dot(direction.xz, direction.xz) / kEarthRadius);
    return distance * angle / max(incidence, 1.0e-4);
}

// Curved-Earth 2-level high-altitude ice cloud evaluation (cirrus fibratus &
// uncinus with sheared fallstreak curtains, smooth milky cirrostratus with
// dispersive 22-degree halo, and rippled cirrocumulus). Returns rgb radiance
// (cd/m^2) and alpha transmittance. Never clips at 65.5 km on sky rays.
vec4 traceHighClouds(vec3 origin, vec3 direction, float maxDistance, vec3 sky) {
    const CloudParameters clouds = cloudParameters();
    if (!clouds.enabled || !(clouds.cirrusCoverage > 0.0)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    const float h0 = origin.y - kSeaLevel;
    const float altTop = clouds.cirrusAltitude + 550.0;
    const float altBot = max(clouds.cirrusAltitude - 550.0, 3500.0);
    float nearBot, farBot, nearTop, farTop;
    const bool hitBot = cloudCrossings(h0, direction, altBot, nearBot, farBot);
    const bool hitTop = cloudCrossings(h0, direction, altTop, nearTop, farTop);
    const float tBot = hitBot ? (h0 < altBot ? farBot : nearBot) : -1.0;
    const float tTop = hitTop ? (h0 < altTop ? farTop : nearTop) : -1.0;
    const bool skyRay = maxDistance >= 65500.0;
    const bool validBot = tBot > 0.0 && (skyRay || tBot < maxDistance);
    const bool validTop = tTop > 0.0 && (skyRay || tTop < maxDistance);
    if (!validBot && !validTop) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    // Smoothly fade near the curved-Earth horizon (~357 km at 10 km altitude)
    // so there is never an abrupt edge.
    const float tRef = validBot ? tBot : tTop;
    const float horizonFade = 1.0 - smoothstep(230000.0, 360000.0, tRef);
    if (horizonFade <= 0.001) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    vec3 toBody, bodyGround, bodyMid, bodyHigh;
    cloudBodyLightLevels(clouds.haze, toBody, bodyGround, bodyMid, bodyHigh);
    const float cosTheta = dot(direction, toBody);
    const float skyFactor = clamp(cameraHistory.sky.pragueView.y + cameraHistory.sky.pragueView.z, 0.04, 1.0);
    const vec3 skyDome = domeSkyRadiance() / skyFactor;
    const vec3 skyZenith = zenithSkyRadiance() / skyFactor;
    const vec3 skySunward = sunwardHorizonSkyRadiance() / skyFactor;
    const vec3 skyAntiSolar = antiSolarHorizonSkyRadiance() / skyFactor;
    const vec3 dirSky = mix(mix(skyAntiSolar, skySunward, 0.5 + 0.5 * cosTheta), skyZenith, 0.45);

    // Lower hemisphere upward illumination on ice-cloud undersides: scattered
    // sky + planetary surface albedo + bounce off sunlit lower clouds.
    const float sunMu = max(toBody.y, 0.0);
    const vec3 earthBounce = bodyGround * sunMu * ((0.16 + 0.28 * clouds.high.w) / kPi) + skyDome * 0.36;
    const vec3 ambientHigh = dirSky * 0.50 + earthBounce;

    // Local elevation sine at the spherical shell: on a curved Earth, even a
    // horizontal ray enters a 10 km shell at ~3.2 deg (sin ~ 0.056), never 0.
    const float localSin = sqrt(max(direction.y * direction.y + 2.0 * max(clouds.cirrusAltitude - h0, 0.0) / kEarthRadius,
        0.004));
    const float slant = min(1.0 / max(localSin, 0.12), 5.5);

    // Sample upper generating layer (crisp cirrus heads + cirrocumulus) and
    // lower wind-sheared fallstreak curtain + milky cirrostratus veil.
    float topCirrus = 0.0, topStratus = 0.0, topCc = 0.0;
    if (validTop) {
        const vec2 xzTop = (origin + direction * tTop).xz;
        highCloudSampleAt(clouds, xzTop, iceFootprint(direction, tTop), topCirrus, topStratus, topCc);
    }
    float botCirrus = 0.0, botStratus = 0.0, botCc = 0.0;
    float upperShadowDepth = 0.0;
    if (validBot) {
        // Ice crystals falling 1.1 km out of cirrus heads trail ~2.2 km upwind
        // in upper-tropospheric wind shear (uncinus virga fallstreaks).
        const vec2 shearOffset = -clouds.jet.xy * 2200.0;
        const vec2 xzBot = (origin + direction * tBot).xz;
        const float footprint = iceFootprint(direction, tBot);
        highCloudSampleAt(clouds, xzBot + shearOffset, footprint, botCirrus, botStratus, botCc);
        // Real vertical self-shadowing: upper generating head shadowing lower
        // fallstreak along the solar direction.
        if ((botCirrus + botStratus) > 0.001 && toBody.y > -0.08) {
            const vec2 sunShift = toBody.xz * (1100.0 / max(toBody.y, 0.12));
            float shC, shS, shCc;
            highCloudSampleAt(clouds, xzBot + sunShift, footprint, shC, shS, shCc);
            upperShadowDepth = (shC * 0.72 + shCc * 0.85 + shS * 0.35) / max(toBody.y, 0.15);
        }
    }

    const float densityBoost = clamp(clouds.extinction / 0.068, 0.25, 2.5);
    const float tauTop = (topCirrus * 0.85 + topCc * 0.95 + topStratus * 0.28) * horizonFade * densityBoost;
    const float tauBot = (botCirrus * 0.52 + botStratus * 0.85 + botCc * 0.25) * horizonFade * densityBoost;
    if (tauTop + tauBot <= 1.0e-4) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    // 22-degree halo is strongest in smooth cirrostratus and crystalline cirrus
    // when the sun is well above the horizon; fades out naturally at twilight.
    const float haloWeight = clamp(
        (topStratus + botStratus) * 3.0 + (topCirrus + botCirrus) * 0.55, 0.0, 1.0)
        * smoothstep(0.03, 0.22, toBody.y);
    const vec3 phase = iceCloudPhase(cosTheta, haloWeight);
    const float sunEffectiveMu = max(toBody.y, 0.06);

    // Front-to-back compositing of the two curved spherical ice layers (order
    // flips automatically when flying above 10 km looking down).
    const bool botFirst = h0 < clouds.cirrusAltitude;
    float trans = 1.0;
    vec3 rad = vec3(0.0);
    vec3 hazeShare = vec3(0.0);

    for (int pass = 0; pass < 2; ++pass) {
        const bool isTop = botFirst ? (pass == 1) : (pass == 0);
        const float tau = isTop ? tauTop : tauBot;
        const float t = isTop ? tTop : tBot;
        if (tau <= 1.0e-4 || t <= 0.0) {
            continue;
        }
        const float optical = tau * slant;
        const float veil = 1.0 - exp(-optical);
        const float selfSunDepth = (isTop ? 0.0 : upperShadowDepth) + tau * (isTop ? 0.40 : 0.72) / max(toBody.y, 0.14);
        const float multiScatter = (sunEffectiveMu / kPi)
            * (0.42 + 0.54 * (1.0 - exp(-2.2 * (tauTop + tauBot))));
        const vec3 direct = bodyHigh * (phase * exp(-selfSunDepth) + multiScatter * exp(-0.22 * selfSunDepth));
        // Upper generating heads catch brighter direct sun & zenith light;
        // lower fallstreaks carry soft self-shadowing and warm/cool depth.
        const vec3 layerAmbient = ambientHigh * (isTop ? 1.05 : mix(0.88, 0.98, exp(-0.4 * upperShadowDepth)));
        const vec3 scatter = direct + layerAmbient;
        const vec3 airRgb = cloudAerialTransmittance(clouds.haze, origin.y, direction.y, t);
        rad += trans * veil * scatter * airRgb;
        hazeShare += trans * veil * (vec3(1.0) - airRgb);
        trans *= 1.0 - veil;
    }

    if (max(max(hazeShare.r, hazeShare.g), hazeShare.b) > 0.0) {
        const vec3 skyColor = sky.x < 0.0 ? skyRadiance(direction) : sky;
        rad += skyColor * hazeShare;
    }
    return vec4(min(rad, vec3(65000.0)), trans);
}

// Volumetric sky crepuscular shafts (god-rays) below broken cloud layers:
// computes the sunlit-vs-shadowed Mie forward-scattering differential along
// the air column below the clouds so clear skies are untouched (0.0) while
// cloud gaps cast luminous shafts and cloud shadows carve subtle dark lanes.
vec3 cloudCrepuscularShafts(vec3 origin, vec3 direction, float cloudFront) {
    const CloudParameters clouds = cloudParameters();
    if (!clouds.enabled || !(clouds.top > clouds.base) || direction.y < -0.05) {
        return vec3(0.0);
    }
    vec3 toBody;
    const vec3 bodyLight = cloudBodyLight(toBody);
    if (!(max(bodyLight.r, max(bodyLight.g, bodyLight.b)) > 0.0) || toBody.y <= 0.01) {
        return vec3(0.0);
    }
    const float cosTheta = dot(direction, toBody);
    // Crepuscular shafts are strongest in the forward Mie cone toward the sun,
    // fading softly away from it so anti-solar sky stays fast and clean.
    const float cone = smoothstep(-0.1, 0.5, cosTheta);
    if (cone <= 0.001) {
        return vec3(0.0);
    }
    const float extent = min(cloudFront, 16000.0);
    if (!(extent > 80.0)) {
        return vec3(0.0);
    }
    const float h0 = origin.y - kSeaLevel;
    // Keep the integration intervals fixed in metres along the view
    // ray. Moving a cloud edge only changes the last partial interval.
    // Quadratic spacing concentrates samples in the denser, near air.
    const int kShaftSteps = 8;
    float weightSum = 0.0;
    float litSum = 0.0;
    float litSquared = 0.0;
    const float baseY = clouds.base + kSeaLevel;
    float begin = 0.0;
    for (int i = 1; i <= kShaftSteps && begin < extent; ++i) {
        const float u = float(i) / float(kShaftSteps);
        const float end = min(extent, 16000.0 * u * u);
        const float t = (begin + end) * 0.5;
        const vec3 p = origin + direction * t;
        const float z = max(h0 + direction.y * t, 0.0);
        const float weight = (end - begin) * exp(-z / 1200.0);
        const vec3 entry = p + toBody * (max(baseY - p.y, 0.0) / toBody.y);
        const float sh = entry.y < clouds.top + kSeaLevel ? cloudSunShadow(clouds, entry, toBody).y : 1.0;
        weightSum += weight;
        litSum += weight * sh;
        litSquared += weight * sh * sh;
        begin = end;
    }
    if (weightSum <= 1.0e-5) {
        return vec3(0.0);
    }
    const float litMean = litSum / weightSum;
    // Strictly non-negative crepuscular Mie shafts through sunlit cloud gaps:
    // zero in clear sky, zero under uniform overcast or solid rain decks.
    const float cloudShadowPresence = clamp(clouds.high.w * 1.4, 0.0, 1.0);
    const float deckSuppress = 1.0 - smoothstep(0.35, 0.80, clouds.sheets[2].z);
    if (cloudShadowPresence <= 0.02 || deckSuppress <= 0.01 || litMean <= 0.02) {
        return vec3(0.0);
    }
    // Twice the weighted standard deviation spans [0,1] for transmission
    // in [0,1]. A short or high-altitude interval cannot dominate contrast.
    const float variance = max(0.0, litSquared / weightSum - litMean * litMean);
    const float contrast = smoothstep(0.06, 0.38, 2.0 * sqrt(variance));
    const float optical = clouds.haze * weightSum * 0.55;
    const float miePhase = min(cloudHg(cosTheta, 0.68), 3.5);
    const float shaft = litMean * (0.22 + 0.78 * contrast) * cone * cloudShadowPresence * deckSuppress;
    return bodyLight * (miePhase * min(optical, 0.35) * shaft * 0.32);
}

// For an observer below the front the whole rain column is visible on
// sky rays. Integrate the same advected density in height, including the
// slant distance on the curved shell. This avoids hundreds of empty search
// steps when the layer first condenses. Inside and above it, use the volume.
bool rainColumn(CloudParameters clouds, vec3 origin, vec3 direction, float limit,
        CloudRayLight light, vec3 dome, out CloudSample layer) {
    const vec4 deck = clouds.sheets[2];
    const float altitude = origin.y - kSeaLevel;
    if (deck.z <= 0.0 || altitude > deck.x - 3.0 * kDeckDrop) return false;
    // A ray below the geometric horizon cannot see the far side of
    // the atmosphere. In particular it must not march clouds behind it.
    if (direction.y < 0.0 && direction.y * direction.y >= 2.0 * max(0.0, altitude) / kEarthRadius) {
        layer = CloudSample(vec3(0.0), 1.0, vec2(0.0), 1.0e30);
        return true;
    }
    float near_, baseT, topT;
    if (!cloudCrossings(altitude, direction, deck.x, near_, baseT) || limit < baseT
        || !cloudCrossings(altitude, direction, deck.x + deck.y, near_, topT) || limit < topT) return false;
    const float thickness = topT - baseT;
    const float stepLength = thickness * 0.125;
    float column = 0.0;
    float mass = 0.0;
    float slab;
    // Fixed midpoints keep optical depth invariant to the RR jitter sequence.
    for (int i = 0; i < 8; ++i) {
        const float t = baseT + stepLength * (float(i) + 0.5);
        const vec3 p = origin + direction * t;
        const vec4 d = cloudDeckAt(clouds, deck, p.xz - clouds.air, cloudAltitude(p), 0.0, slab);
        const float a = d.x * d.w;
        column += a;
        mass += a * float(i);
    }
    const float tau = column * stepLength * clouds.extinction;
    const float vertical = column * deck.y * 0.125 * clouds.extinction;
    const float through = exp(-tau);
    const float t = baseT + stepLength * (0.5 + mass / max(column, 1.0e-6)) / (1.0 + tau);
    const vec3 p = origin + direction * t;
    // The base is lit by the overlying column's diffuse transmission
    // (Bohren 1987), modulated by the turbulent condensation surface.
    const vec3 air = vec3(p.x - clouds.air.x, p.y - clouds.map.w * kCloudRise, p.z - clouds.air.y);
    const vec3 pos = air / clouds.size;
    const vec4 drift = textureLod(cloudNoise, pos / 6400.0, 0.0);
    const vec4 rolls = textureLod(cloudNoise, pos / 2300.0 + 0.23 * drift.gba, 0.0);
    const vec4 wisps = textureLod(cloudNoise, pos / 950.0 + 0.18 * rolls.gba, 0.0);
    const float structure = (drift.r - 0.5) * 1.45 + (rolls.r - 0.5) * 1.12
        + (wisps.g - 0.5) * 0.42 * clouds.wisps;
    const float depth = vertical * exp(structure * clouds.puffiness);
    const float diffuse = 1.0 / (1.0 + 0.5 * (1.0 - kCloudMeanCosine) * depth);
    const float mu = max(light.toBody.y, 0.0);
    const float skyScale = max(0.04, cameraHistory.sky.pragueView.y + cameraHistory.sky.pragueView.z);
    const vec3 direct = light.bodyGround * (mu / kPi);
    const vec3 sky = dome / skyScale;
    // Forward radiance at low depth transitions to the diffuse solution
    // as the sun disappears behind the bank.
    const float sunPath = depth / max(mu, 0.03);
    const float lit = exp(-sunPath);
    const vec3 scattered = (direct * (1.0 - lit) + sky) * diffuse
        + light.bodyGround * (cloudPhase(clouds.phase, light.cosTheta, 1.0) * lit);
    // Use the very same horizon as the sky cube at grazing angles.
    vec3 airLight = mix(light.skyAntiSolar, light.skySunward, 0.5 + 0.5 * light.cosTheta);
    if (direction.y < 0.16) airLight = mix(atmosphereRadiance(direction), airLight, smoothstep(0.0, 0.16, direction.y));
    const vec3 airTrans = cloudAerialTransmittance(clouds.haze, origin.y, direction.y, t);
    const vec3 flash = light.flash.g > 0.0 ? cloudFlashLight(clouds, light, p, scattered.g, 0.5) : vec3(0.0);
    layer.radiance = (1.0 - through) * (mix(airLight, scattered + flash, airTrans) + cameraHistory.sky.flash.rgb);
    layer.transmittance = through;
    layer.front = baseT;
    layer.height = vec2(p.y, 1.0) * (1.0 - through);
    return true;
}

float cloudStepSize(float dist) {
    return clamp(4.0 + dist * 0.0045 + max(dist - 14000.0, 0.0) * 0.009, 6.0, 950.0);
}

// Volumetric cloud ray march: searched in long steps against a bound padded by
// half a step, skipping at once the empty air the envelope's distance clears,
// then marched finely through cloud, from a jittered start, nearest first,
// until they hide what lies behind; optionally followed by the high-altitude
// ice clouds when includeHigh is true (CLOUD_ENV).
CloudSample traceClouds(vec3 origin, vec3 direction, float maxDistance, int steps, vec3 sky, float jitter,
                        bool includeHigh) {
    CloudSample result;
    result.radiance = vec3(0.0);
    result.transmittance = 1.0;
    result.height = vec2(0.0);
    result.front = 1.0e30;
    CloudParameters clouds = cloudParameters();
    if (!clouds.enabled) {
        return result;
    }
    vec3 toBody, bodyGround, bodyMid, bodyHigh;
    cloudBodyLightLevels(clouds.haze, toBody, bodyGround, bodyMid, bodyHigh);
    const float cosTheta = dot(direction, toBody);
    const vec3 skyZenith = zenithSkyRadiance();
    const vec3 skySunward = sunwardHorizonSkyRadiance();
    const vec3 skyAntiSolar = antiSolarHorizonSkyRadiance();
    const vec3 skyDome = domeSkyRadiance();
    const vec3 groundLight = bodyGround * max(toBody.y, 0.0) * (0.14 / kPi) + skyDome * 0.08;
    vec3 hazeShare = vec3(0.0);
    const vec4 bolt = cameraHistory.visuals.weather.lightning;
    const vec3 flash = bolt.w > 0.0
        ? cameraHistory.visuals.weather.lightningIntensity.rgb * bolt.w * (kCloudFlashChannel / kCloudBoltChannel)
        : vec3(0.0);
    const CloudRayLight light = CloudRayLight(toBody, bodyGround, bodyMid, bodyHigh, cosTheta,
        skyZenith, skySunward, skyAntiSolar, groundLight, flash, bolt.xz,
        clouds.base + kCloudFlashDepth, direction);
    CloudSample front;
    const bool below = rainColumn(clouds, origin, direction, maxDistance, light, skyDome, front);
    if (below) {
        if (front.transmittance <= 0.01) return front;
        clouds.sheets[2].z = 0.0;
        // Rebuild only the active envelope. Keeping the 600 m rain base
        // for a 4 km clear layer would exhaust the clear march in the gap.
        clouds.base = 1.0e9;
        clouds.top = 0.0;
        for (int i = 0; i < 2; ++i) {
            const vec4 cumulus = clouds.cumulus[i];
            const vec4 sheet = clouds.sheets[i];
            if (cumulus.z > 0.0) {
                clouds.base = min(clouds.base, cumulus.x);
                clouds.top = max(clouds.top, cumulus.x + cumulus.y + kCloudBubbleReach * clouds.size * clouds.puffiness);
            }
            if (sheet.z > 0.0) {
                clouds.base = min(clouds.base, sheet.x);
                clouds.top = max(clouds.top, sheet.x + sheet.y);
            }
        }
    }
    float transmittance = 1.0;
    vec3 radiance = vec3(0.0);
    vec2 height = vec2(0.0);
    float start;
    float end;
    if (clouds.top > clouds.base && cloudSpan(clouds, origin, direction, start, end)) {
        end = min(end, min(maxDistance, cloudReach(clouds)));
        float gapStart = 1.0e30;
        float gapEnd = 1.0e30;
        float baseNear;
        float baseFar;
        if (origin.y - kSeaLevel >= clouds.base
            && cloudCrossings(origin.y - kSeaLevel, direction, clouds.base, baseNear, baseFar) && baseNear > start) {
            if (baseFar >= end) {
                end = min(end, baseNear);
            } else {
                gapStart = baseNear;
                gapEnd = baseFar;
            }
        }
        // A near cumulus edge can consume the fine step allowance before
        // the ray reaches a higher sheet, exposing clear sky in a blue rim.
        // Account for the whole stratified interval, including the gap.
        const bool layered = clouds.sheets[2].z > 0.0
            || clouds.sheets[0].z > 0.0 || clouds.sheets[1].z > 0.0;
        const int budget = 4 * steps + (layered ? int(ceil(max(end - start, 0.0) / cloudStepSize(start))) : 0);
        const float first = start + jitter * cloudStepSize(start);
        float t = first;
        float furthest = first;
        bool searching = true;
        int clearSteps = 0;
#if CLOUD_ENV
        const int lane = int(gl_SubgroupInvocationID) % kCloudLanes;
        const uint texel = gl_SubgroupInvocationID - uint(lane);
        int step = 0;
        while (step < budget && t < end && transmittance > 0.01) {
            if (searching) {
                float at = t;
                for (int i = 0; i < lane; ++i) {
                    at += 3.0 * cloudStepSize(at);
                }
                const int laneStep = step + lane;
                const float stepLength = cloudStepSize(at);
                const float searchStep = 3.0 * stepLength;
                int found = kCloudStepPlain;
                float next = at + searchStep;
                if (laneStep >= budget || at >= end) {
                    found = kCloudStepEnd;
                } else if (at >= gapStart && at < gapEnd) {
                    found = kCloudStepGap;
                    next = gapEnd;
                } else {
                    const vec3 p = origin + direction * at;
                    const float clearance = cloudClearance(clouds, p, direction);
                    if (clearance > searchStep) {
                        found = kCloudStepSkip;
                        next = at + clearance;
                    } else if (cloudDensity(clouds, p, kCloudBound, searchStep / 6.0) > 0.0) {
                        found = kCloudStepCloud;
                        next = max(at - 0.5 * searchStep
                            - (2.0 - fract(jitter + 0.618034 * float(laneStep))) * stepLength, furthest);
                    }
                }
                const uint events = cloudTexelLanes(subgroupBallot(found != kCloudStepPlain), texel);
                if (events == 0u) {
                    t = subgroupShuffle(next, texel + uint(kCloudLanes - 1));
                    step += kCloudLanes;
                    continue;
                }
                const uint event = texel + uint(findLSB(events));
                const int met = subgroupShuffle(found, event);
                t = subgroupShuffle(next, event);
                step += int(event - texel) + 1;
                if (met == kCloudStepEnd) {
                    break;
                }
                if (met == kCloudStepCloud) {
                    searching = false;
                    clearSteps = 0;
                }
                continue;
            }
            float at = t;
            for (int i = 0; i < lane; ++i) {
                at += cloudStepSize(at);
            }
            const int laneStep = step + lane;
            const float stepLength = cloudStepSize(at);
            bool dense = false;
            float stepTransmittance = 1.0;
            vec3 inScattered = vec3(0.0);
            float pointHeight = 0.0;
            if (laneStep < budget && at < end && !(at >= gapStart && at < gapEnd)) {
                const vec3 p = origin + direction * at;
                float h;
                float slab;
                const float density = cloudDensity(clouds, p, kCloudExact, 0.5 * stepLength, h, slab);
                if (density > 0.0) {
                    dense = true;
                    const float segment = min(stepLength, end - at + jitter * stepLength);
                    const float extinction = density * clouds.extinction;
                    inScattered = cloudSampleLight(clouds, light, p, density, h, slab,
                        fract(jitter + 0.618034 * float(laneStep)));
                    stepTransmittance = exp(-extinction * segment);
                    pointHeight = p.y;
                }
            }
            const uint denseLanes = cloudTexelLanes(subgroupBallot(dense), texel);
            bool finished = false;
            [[unroll]] for (int k = 0; k < kCloudLanes; ++k) {
                const float sampleDistance = subgroupShuffle(at, texel + uint(k));
                if (!(step < budget && sampleDistance < end && transmittance > 0.01)) {
                    finished = true;
                    break;
                }
                if (sampleDistance >= gapStart && sampleDistance < gapEnd) {
                    t = gapEnd;
                    searching = true;
                    ++step;
                    break;
                }
                const float sampleLength = cloudStepSize(sampleDistance);
                t = sampleDistance + sampleLength;
                ++step;
                if ((denseLanes & (1u << k)) == 0u) {
                    searching = ++clearSteps > 6;
                    if (searching) {
                        furthest = max(furthest, t);
                        break;
                    }
                    continue;
                }
                clearSteps = 0;
                result.front = min(result.front, sampleDistance - 0.5 * sampleLength);
                const float sampleTransmittance = subgroupShuffle(stepTransmittance, texel + uint(k));
                const vec3 sampleLight = vec3(subgroupShuffle(inScattered.x, texel + uint(k)),
                    subgroupShuffle(inScattered.y, texel + uint(k)), subgroupShuffle(inScattered.z, texel + uint(k)));
                const vec3 airRgb = cloudAerialTransmittance(clouds.haze, origin.y, direction.y, sampleDistance);
                radiance += transmittance * (1.0 - sampleTransmittance) * sampleLight * airRgb;
                hazeShare += transmittance * (1.0 - sampleTransmittance) * (vec3(1.0) - airRgb);
                height += transmittance * (1.0 - sampleTransmittance)
                    * vec2(subgroupShuffle(pointHeight, texel + uint(k)), 1.0);
                transmittance *= sampleTransmittance;
            }
            if (finished) {
                break;
            }
        }
#else
        for (int step = 0; step < budget && t < end && transmittance > 0.01; ++step) {
            if (t >= gapStart && t < gapEnd) {
                t = gapEnd;
                searching = true;
                continue;
            }
            const float stepLength = cloudStepSize(t);
            const vec3 p = origin + direction * t;
            if (searching) {
                const float searchStep = 3.0 * stepLength;
                const float clearance = cloudClearance(clouds, p, direction);
                if (clearance > searchStep) {
                    t += clearance;
                    continue;
                }
                if (cloudDensity(clouds, p, kCloudBound, searchStep / 6.0) > 0.0) {
                    searching = false;
                    clearSteps = 0;
                    t = max(t - 0.5 * searchStep - (2.0 - fract(jitter + 0.618034 * float(step))) * stepLength,
                        furthest);
                } else {
                    t += searchStep;
                }
                continue;
            }
            float h;
            float slab;
            const float density = cloudDensity(clouds, p, kCloudExact, 0.5 * stepLength, h, slab);
            const float segment = min(stepLength, end - t + jitter * stepLength);
            const float sampleDistance = t;
            t += stepLength;
            if (density <= 0.0) {
                if (++clearSteps > 6) {
                    searching = true;
                    furthest = max(furthest, t);
                }
                continue;
            }
            clearSteps = 0;
            result.front = min(result.front, sampleDistance - 0.5 * stepLength);
            const float extinction = density * clouds.extinction;
            const vec3 inScattered =
                cloudSampleLight(clouds, light, p, density, h, slab, fract(jitter + 0.618034 * float(step)));
            const float stepTransmittance = exp(-extinction * segment);
            const vec3 airRgb = cloudAerialTransmittance(clouds.haze, origin.y, direction.y, sampleDistance);
            radiance += transmittance * (1.0 - stepTransmittance) * inScattered * airRgb;
            hazeShare += transmittance * (1.0 - stepTransmittance) * (vec3(1.0) - airRgb);
            height += transmittance * (1.0 - stepTransmittance) * vec2(p.y, 1.0);
            transmittance *= stepTransmittance;
        }
#endif
    }
    vec3 skyColor = sky;
    if (max(max(hazeShare.r, hazeShare.g), hazeShare.b) > 0.0) {
        if (skyColor.x < 0.0) {
            skyColor = skyRadiance(direction);
        }
        radiance += skyColor * hazeShare;
    }
    if (includeHigh && clouds.cirrusCoverage > 0.0 && transmittance > 0.01) {
        const vec4 high = traceHighClouds(origin, direction, maxDistance, skyColor);
        const float highVeil = 1.0 - high.a;
        radiance += transmittance * high.rgb;
        height += transmittance * highVeil * vec2(clouds.cirrusAltitude + kSeaLevel, 1.0);
        transmittance *= high.a;
    }
    radiance += cameraHistory.sky.flash.rgb * max(vec3(1.0 - transmittance) - hazeShare, vec3(0.0));
    result.radiance = radiance;
    result.transmittance = transmittance;
    result.height = height;
    if (below) {
        result.radiance = front.radiance + front.transmittance * radiance;
        result.transmittance *= front.transmittance;
        result.height = front.height + front.transmittance * height;
        if (front.transmittance < 1.0) result.front = min(result.front, front.front);
    }
    return result;
}
