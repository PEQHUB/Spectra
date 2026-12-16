// PsychoVisual's eye (the Spectra "PsychoVisual" toggle): the observer whose
// adaptation, night vision and glare the exposure resolve and the present pass
// simulate before output_modes.hlsl's display transform. Pure functions;
// world_rt_exposure_resolve.comp and world_rt_present.comp include it. The
// design and its human-data basis are research/11-evidence-audit.md in the
// psychov-research repository; harness/psychov_eye.py, psychov_night.py and
// proto_glare_centred.py there are the float64 mirrors these functions are
// checked against. Their parameters are Spectra's PsychoVisual controls, whose
// defaults (frame/world_rt_present_pass.h, WorldRtEyeSettings) are the data's.

#ifndef WORLD_RT_EYE_GLSL
#define WORLD_RT_EYE_GLSL

const float kEyePi = 3.14159265358979;
const vec3 kEyeLuminance709 = vec3(0.2126, 0.7152, 0.0722);

// Night/day brightness. The display shows a scene's adapting luminance at
// key * 2^c with c = clamp(slope (EV_eff - EV_ref), floor, 0) EV, where EV_ref
// is the EV100 of a scene whose mean is the key times the reference white
// (WorldRtEyeSettings: slope 0.165 / 0.41 from LUTCHI and Stevens, white
// 843 cd/m^2, LUTCHI's brightest).
float eyeLawCompensation(float ev100Effective, float referenceEv100, float slope, float floorEv) {
    return min(max(slope * (ev100Effective - referenceEv100), floorEv), 0.0);
}

// Retinal ganglion cell receptive-field density: Watson 2014, "A formula for
// human retinal ganglion cell receptive field density as a function of visual
// field location", J. Vis. 14(7):15, Eq. 8 with Table 1's (a, r2, re) for each
// meridian of the visual field and r_m = 41.03 degrees, over the foveal peak
// (29,609.2 cells/deg^2, which normalised weights cancel). Constants as
// psychov-research harness/compare_spatial_meters.py checks them against the
// paper (research/13 §3).
const vec3 kEyeWatsonTemporal = vec3(0.9851, 1.058, 22.14);
const vec3 kEyeWatsonSuperior = vec3(0.9935, 1.035, 16.35);
const vec3 kEyeWatsonNasal = vec3(0.9729, 1.084, 7.633);
const vec3 kEyeWatsonInferior = vec3(0.9960, 0.9932, 12.13);

float eyeMeridianDensity(float eccentricity, vec3 meridian) {
    const float near = 1.0 + eccentricity / meridian.y;
    return (meridian.x / (near * near) + (1.0 - meridian.x) * exp(-eccentricity / meridian.z))
        / (1.0 + eccentricity / 41.03);
}

// Both eyes' mean density (Eq. 16) at a visual-field point (degrees; x either
// way, y up), each eye's between its meridians by Eq. 15, the harmonic mix
// r^2 / (x^2 / d_x + y^2 / d_y), over the foveal peak. One eye's temporal
// field is the other's nasal, so the mean takes each once.
float eyeFieldDensity(vec2 field) {
    const float r2 = dot(field, field);
    if (!(r2 > 0.0)) {
        return 1.0;
    }
    const float r = sqrt(r2);
    const float x2 = field.x * field.x;
    const float vertical = field.y * field.y
        / eyeMeridianDensity(r, field.y >= 0.0 ? kEyeWatsonSuperior : kEyeWatsonInferior);
    return 0.5 * r2 * (1.0 / (x2 / eyeMeridianDensity(r, kEyeWatsonTemporal) + vertical)
        + 1.0 / (x2 / eyeMeridianDensity(r, kEyeWatsonNasal) + vertical));
}

// The pupil: Watson & Yellott 2012, "A unified formula for light-adapted pupil
// size", J. Vis. 12(10):12, Eq. 21 with both eyes (M = 1): D_SD of the
// luminance (cd/m^2) over a field of fieldDeg2 square degrees, plus the age
// term (y - 28.58)(0.02132 - 0.009562 D_SD), valid for ages 20 to 83.
// Diameter in mm.
float eyePupilMm(float luminance, float fieldDeg2, float age) {
    const float x = pow(max(luminance, 0.0) * fieldDeg2 / 846.0, 0.41);
    const float standard = 7.75 - 5.75 * x / (x + 2.0);
    return standard + (age - 28.58) * (0.02132 - 0.009562 * standard);
}

// Cone pigment: Hollins & Alpern 1973, J. Gen. Physiol. 62(4):430-447,
// first-order Rushton kinetics dp/dt = (1 - p) / t0 - I p / (I0 t0) with
// I0 = 3.0e4 td half-bleaching the L cones' pigment and t0 their regeneration
// time (105 s). Retinal illuminance in photopic trolands, without the
// Stiles-Crawford factor (audit R8). eyePigmentStep is the exact solution over
// `seconds` at constant I, so it composes over any split of the time.
const float kEyePigmentHalfBleach = 3.0e4;

float eyePigmentSteady(float trolands) {
    return kEyePigmentHalfBleach / (kEyePigmentHalfBleach + trolands);
}

float eyePigmentStep(float pigment, float trolands, float seconds, float regeneration) {
    const float steady = eyePigmentSteady(trolands);
    const float rate = (1.0 + trolands / kEyePigmentHalfBleach) / regeneration;
    return steady + (pigment - steady) * exp(-rate * seconds);
}

// The bleaching after-effect. Dowling-Rushton: log10 threshold elevation
// alpha (1 - p) - log10 p, alpha ~ 3 for cones (Hollins & Alpern). After a
// bleach, cone responses shift like a neutral-density filter (Geisler 1981,
// J. Physiol. 312:413-434), so the elevation above the steady state at the
// present light acts as an input loss (log10), scaled by `strength` (1 the
// data, 0 off). Only recovery has data; while pigment bleaches, nothing is
// added (audit R4, R6).
const float kEyeDowlingRushtonAlpha = 3.0;

float eyeElevation(float pigment) {
    // log10(p) = log2(p) log10(2).
    return kEyeDowlingRushtonAlpha * (1.0 - pigment) - 0.30103 * log2(max(pigment, 1.0e-6));
}

float eyeAfterEffect(float pigment, float trolands, float strength) {
    return strength * max(eyeElevation(pigment) - eyeElevation(eyePigmentSteady(trolands)), 0.0);
}

// Rods (psychov-research research/audit/I-dark-adaptation.md §1). Their
// pigment follows Lamb & Pugh 2006, IOVS 47(12):5138, Eqs. 5-6: bleaching at
// I_s / Q of what is left (Q = 10^7 scotopic td s, Alpern 1971), regeneration
// limited by one step, v (1 + K_m) B / (K_m + B) with v = 0.094 per minute and
// K_m = 0.17. That gives the straight-line recovery after a full bleach that
// first-order kinetics cannot; with no fitted constant it predicts Hecht,
// Haig & Chase 1937's rod times to 1.9 min RMS.
const float kRodRegeneration = 0.094 / 60.0;
const float kRodSemisaturation = 0.17;
const float kRodPhotosensitivity = 1.0e7;
// Opsin acts as a dim real light (Lamb & Pugh's equivalent background): the
// rods' level is E = log10(1 + (I_s + kappa B) / I_0), I_0 = 0.0023 scotopic
// td (Bierings 2018) and kappa = 57 per unit bleach (with Hecht 1937), and
// their threshold rises with it by Weber's n_W = 0.9 (Lamb & Pugh). Two neural
// memories rise with E at once and relax by 6.9 s and 7.1 min, the slow one
// held to 0.89 (fitted to all 15 of Hecht's rod curves, 0.27 log RMS; Lamb
// 1981 measured some 5 s and 7 min). Just after a near-total bleach the rods
// sit behind the cones: -log10(1 - (B / 0.97)^2).
const float kRodKnee = 0.0022755;
const float kRodOpsinLight = 57.13;
const float kRodWeber = 0.9;
const float kRodFastSeconds = 6.946;
const float kRodSlowSeconds = 427.29;
const float kRodSlowCap = 0.8941;
const float kRodHidden = 0.97;

// The steady bleached fraction under I_s: the root in [0, 1) of
// (I_s / Q)(1 - B)(K_m + B) = v (1 + K_m) B, as 2c / (-b + sqrt(b^2 - 4ac)),
// which does not cancel in the dark.
float rodOpsinSteady(float scotopicTrolands) {
    const float a = scotopicTrolands / kRodPhotosensitivity;
    if (!(a > 0.0)) {
        return 0.0;
    }
    const float b = a * (1.0 - kRodSemisaturation) - kRodRegeneration * (1.0 + kRodSemisaturation);
    return 2.0 * a * kRodSemisaturation / (-b + sqrt(b * b + 4.0 * a * a * kRodSemisaturation));
}

// B after `seconds` at constant I_s: an exponential integrator on the
// regeneration rate frozen at each step's midpoint, in steps of at most a
// second (exact to 1.3e-6 even over 10 s; audit I §5).
float rodOpsinStep(float opsin, float scotopicTrolands, float seconds) {
    const int steps = int(clamp(ceil(seconds), 1.0, 64.0));
    const float h = seconds / float(steps);
    const float a = scotopicTrolands / kRodPhotosensitivity;
    float b = opsin;
    for (int step = 0; step < steps; ++step) {
        float g = kRodRegeneration * (1.0 + kRodSemisaturation) / (kRodSemisaturation + b);
        float target = a / (a + g);
        const float middle = target + (b - target) * exp(-0.5 * (a + g) * h);
        g = kRodRegeneration * (1.0 + kRodSemisaturation) / (kRodSemisaturation + middle);
        target = a / (a + g);
        b = target + (b - target) * exp(-(a + g) * h);
    }
    return b;
}

float rodLevel(float scotopicTrolands, float opsin) {
    return 0.30103 * log2(1.0 + (scotopicTrolands + kRodOpsinLight * opsin) / kRodKnee);
}

// A memory: up with the level at once, down by `tau` exactly over `seconds`;
// held, either way, while no time passes (a menu holds the eye's clock).
float rodMemoryStep(float memory, float level, float seconds, float tau) {
    return level >= memory && seconds > 0.0 ? level : level + (memory - level) * exp(-seconds / tau);
}

float rodHidden(float opsin) {
    const float x = opsin / kRodHidden;
    return -0.30103 * log2(1.0 - min(x * x, 0.999));
}

// The rods' loss (log10) against their steady state under I_s.
float rodLoss(float opsin, float fast, float slow, float scotopicTrolands) {
    const float steadyOpsin = rodOpsinSteady(scotopicTrolands);
    const float level = rodLevel(scotopicTrolands, opsin);
    const float steady = rodLevel(scotopicTrolands, steadyOpsin);
    return max(kRodWeber * (max(level, max(fast, slow)) - steady) + rodHidden(opsin) - rodHidden(steadyOpsin),
        0.0);
}

// The deficit a scene of luminance L shows while the eye adapts (log10; audit
// I §2): van den Brink 1962's brightness matches as the better of two paths,
// each losing its own input (cone, rod) and then falling short of adapted
// vision by g |log10(L_eff / 0.078)| on its wrong side of 0.078 cd/m^2 (cones
// below it, rods above), g = 2.1; all 89 matches to 0.29 log. Less the
// adapted eye's own shortfall, so 0 in the steady state.
const float kEyePathSlope = 2.1015;
const float kEyeRodConeLight = 0.07783;

float eyeShortfall(float ratio) {
    return max(kEyePathSlope * 0.30103 * log2(max(ratio, 1.0e-30)), 0.0);
}

float eyeDeficit(float luminance, float coneLoss, float rodLoss) {
    const float light = max(luminance, 1.0e-12);
    const float cone = coneLoss + eyeShortfall(kEyeRodConeLight / (light * exp2(-3.32193 * coneLoss)));
    const float rod = rodLoss + eyeShortfall(light * exp2(-3.32193 * rodLoss) / kEyeRodConeLight);
    const float adapted = min(eyeShortfall(kEyeRodConeLight / light), eyeShortfall(light / kEyeRodConeLight));
    return max(min(cone, rod) - adapted, 0.0);
}

// Colour adaptation (psychov-research research/audit/E-chromatic-adaptation.md,
// B4): the eye's per-cone gains, a two-step CAT16 through Fairchild 2020's
// sky-blue baseline (u'v' 0.185, 0.425) with degrees D_LM = 0.831 + 0.100 l
// and D_S = 0.379 + 0.142 l, l = log10(L_w / 100), held at L_w = 15 cd/m^2
// below (no data). Fitted to Breneman 1987's corresponding colours to
// 0.0095 u'v', within the observers' own 0.008-0.014; it predicts his
// held-out luminance-only shifts, which CAM16's D cannot.
// Linear BT.709 to CAT16's RGB, and back.
const vec3 kCat16From709[3] = vec3[](vec3(0.302744836, 0.602343787, 0.0704469338),
    vec3(0.15378357, 0.777332809, 0.0853665707), vec3(0.0279764694, 0.147873282, 0.909136597));
const vec3 k709FromCat16[3] = vec3[](vec3(5.4470279, -4.21583464, -0.0262172574),
    vec3(-1.07846851, 2.14454934, -0.117801905), vec3(0.00779648437, -0.219084108, 1.11991226));
// The baseline (Y = 1) in CAT16's RGB.
const vec3 kCat16Baseline = vec3(0.954050572, 1.03873389, 1.69806816);
// Linear BT.709 to CIE XYZ.
const vec3 kXyzFrom709[3] = vec3[](vec3(0.412390799, 0.357584339, 0.180480788),
    vec3(0.212639006, 0.715168679, 0.0721923154), vec3(0.0193308187, 0.11919478, 0.950532152));

vec3 eyeCat16(vec3 rgb709) {
    return vec3(dot(kCat16From709[0], rgb709), dot(kCat16From709[1], rgb709), dot(kCat16From709[2], rgb709));
}

// The Planckian locus in CIE 1960 (u, v) at T kelvin: Krystek 1985's rational
// fit, 1000 to 15000 K, within 1.3e-4 of the integrated black body.
vec2 eyePlanckianUv(float kelvin) {
    const float t = kelvin;
    return vec2((0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t)
            / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t),
        (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t)
            / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t));
}

// The correlated colour temperature (K) of a white of BT.709 colour: the
// locus point nearest it in CIE 1960 (u, v), by golden-section search over
// the reciprocal temperature from 1000 to 15000 K (to 0.01 mired).
float eyeCorrelatedKelvin(vec3 white709) {
    const vec3 xyz = vec3(dot(kXyzFrom709[0], white709), dot(kXyzFrom709[1], white709),
        dot(kXyzFrom709[2], white709));
    const float denominator = xyz.x + 15.0 * xyz.y + 3.0 * xyz.z;
    if (!(denominator > 0.0)) {
        return 6504.0;
    }
    const vec2 uv = vec2(4.0 * xyz.x, 6.0 * xyz.y) / denominator;
    const float golden = 0.618034;
    float low = 1.0e6 / 15000.0;
    float high = 1.0e6 / 1000.0;
    float a = high - golden * (high - low);
    float b = low + golden * (high - low);
    vec2 offset = uv - eyePlanckianUv(1.0e6 / a);
    float fa = dot(offset, offset);
    offset = uv - eyePlanckianUv(1.0e6 / b);
    float fb = dot(offset, offset);
    for (int iteration = 0; iteration < 24; ++iteration) {
        if (fa < fb) {
            high = b;
            b = a;
            fb = fa;
            a = high - golden * (high - low);
            offset = uv - eyePlanckianUv(1.0e6 / a);
            fa = dot(offset, offset);
        } else {
            low = a;
            a = b;
            fa = fb;
            b = low + golden * (high - low);
            offset = uv - eyePlanckianUv(1.0e6 / b);
            fb = dot(offset, offset);
        }
    }
    return 2.0e6 / (low + high);
}

// The share of B4's degrees that holds under light of correlated colour
// temperature T. B4 is fitted at Breneman's 2856 K, and no complex-field data
// exist below it (audit E §1.3): small and dark-surround fields give 0.1-0.45
// at 2000 K, and Kuriki & Uchikawa find constancy lost under 1000 K. So below
// 2856 K the degrees follow Zhai, Luo, Hanselaer & Smet 2016's D' = D0 (1 -
// T0 / T), T0 = 1091 K (memory colours, 70 degree field), over its value at
// 2856 K: 0.74 at 2000 K, 0.65 at a flame's 1819 K, 0.30 at lava's 1343 K and
// 0 at 1091 K. Their fit covers 2000 K and up; below, this extrapolates it.
float eyeWarmLightShare(float kelvin) {
    return clamp((1.0 - 1091.0 / kelvin) / (1.0 - 1091.0 / 2856.0), 0.0, 1.0);
}

// The gains that adapt to a white of BT.709 colour `white` and luminance
// whiteLuminance (cd/m^2): D (Y_w / Y_bi)(RGB_bi / RGB_w) + 1 - D, B4's
// degrees times the warm light's share.
vec3 eyeAdaptationGain(vec3 white709, float whiteLuminance) {
    const float l = 0.30103 * log2(max(whiteLuminance, 15.0) / 100.0);
    const vec3 degree = eyeWarmLightShare(eyeCorrelatedKelvin(white709))
        * clamp(vec3(0.831 + 0.100 * l, 0.831 + 0.100 * l, 0.379 + 0.142 * l), 0.0, 1.0);
    const float y = dot(kXyzFrom709[1], white709);
    return degree * y * kCat16Baseline / max(eyeCat16(white709), vec3(1.0e-12)) + 1.0 - degree;
}

// Contrast sensitivity: castleCSF (Ashraf, Mantiuk, Chapiro & Wuerger 2024,
// J. Vis. 24(4):5; code at gfxdisp/castleCSF f4b0b722), its sustained
// achromatic channel, static, foveal, on 1 deg^2 as Kim et al. 2025 use it:
// S(rho, Y) = S_max(Y) lowpass(rho, Y) rho sqrt(A_c / (1 + A_c)) at rho cpd
// on a background of Y cd/m^2; the threshold is 1/S Michelson. Its
// high-luminance factor 1 - (1 + k4/Y)^-k5 as 1 - exp(-k4 k5 / Y), which
// float32 keeps (the literal form rounds to 0 over 9.4 cd/m^2). The light is
// held at 1000 cd/m^2 above, where the sensitivity peaks (634-1180 cd/m^2
// from 0.5 to 32 cpd): that factor lowers every frequency alike, to 0.54x at
// 7000 cd/m^2 and 0.24x at 20,000, but castleCSF's own HDR data (hdr_csf,
// 200-10,000 cd/m^2) stay flat at 2-6 cpd and fall only at 0.5-1 cpd, by
// 30-45%; past them it is extrapolation. Within 1e-5 log10 of the float64
// model from 1e-6 to 1000 cd/m^2 (psychov-research research/data/
// contrast_csf/radser2_csf_port_check.py).
float eyeContrastSensitivity(float rho, float luminance) {
    const float inverse = 1.0 / clamp(luminance, 1.0e-6, 1.0e3);
    const float peak = 56.4947 * exp2(-0.144532 * log2(1.0 + 7.54726 * inverse))
        * (1.0 - exp(-5398.39 * inverse));
    const float centre = 1.78119 * exp2(-0.256682 * log2(1.0 + 91.5718 * inverse));
    const float ratio = (log2(rho) - log2(centre)) * 0.30103;
    float lowpass = exp2(-(ratio * ratio) * (3.32193 / 1.000147687));
    if (rho < centre) {
        lowpass = max(lowpass, 0.899793);
    }
    const float x = rho / 0.702338;
    const float area = 157.103 / (1.0 + x * x);
    return peak * lowpass * rho * sqrt(area / (1.0 + area));
}

// Log contrast (Wanat & Mantiuk 2014) of a Michelson contrast, unbounded at 1.
float eyeLogContrast(float michelson) {
    return michelson < 1.0 ? 0.5 * 0.30103 * log2((1.0 + michelson) / (1.0 - michelson)) : 1.0e30;
}

// castleCSF's colour-opponent mechanisms (Ashraf et al. 2024, CSF_castleCSF
// get_lms2acc): A = L + M, RG = L - 2.3112 M, YV = 50.9875 S - L - M on CIE
// 2006 LMS (castleCSF's xyz2lms2006) of linear BT.709 (this file's
// kXyzFrom709); white has A = 1.051 Y and RG, YV 0.4% and 1.0% of it
// (psychov-research research/audit/H-contrast-csf-night.md §2).
const vec3 kOpponentA709 = vec3(0.233164052, 0.728847583, 0.0890172207);
const vec3 kOpponentRG709 = vec3(0.127598272, -0.0870873025, -0.0367888738);
const vec3 kOpponentYV709 = vec3(-0.214784699, -0.626248111, 0.851790852);
// The BT.709 change of a change in RG, and in YV, at constant A.
const vec3 k709OpponentRG = vec3(6.44947932, -2.07549478, 0.10034715);
const vec3 k709OpponentYV = vec3(0.18170245, -0.190044162, 1.08009156);
// CIE 2006 LMS of linear BT.709, rows, and white's.
const vec3 kLms709[3] = vec3[](vec3(0.201282626, 0.482430911, 0.0510231115),
    vec3(0.0318814268, 0.246416673, 0.0379941092), vec3(0.000360467834, 0.00201224756, 0.0184517396));
const vec3 kLmsWhite = vec3(0.7347366485, 0.316292209, 0.0208244550);
const float kOpponentWhiteA = 1.0510288565;

// castleCSF's chromatic channels, as eyeContrastSensitivity's achromatic one
// (static, foveal, 1 deg^2): S(rho, Y) = k1 (1 + k2 / Y)^-k3 lowpass(rho)
// rho sqrt(A_c / (1 + A_c)), A_c = A_0 / (1 + (rho / f_0)^2), the lowpass 1
// below f_max and 10^(-log10(rho / f_max)^2 / 2^bw) above; the threshold is
// 1/S in cone contrast (the mechanism's change over A). RG: k 681.434,
// 38.0038, 0.480386, f_max 0.0178364, bw 2.42104, A_0 2816.44, f_0
// 0.0711058; YV: k 166.683, 62.8974, 0.41193, f_max 0.00425753, bw 2.68197,
// A_0 2.82789e7, f_0 0.000635093. Their data stop at 0.02 cd/m^2 (H §2);
// below, the power law. Within 1e-5 log10 of the float64 model
// (psychov-research research/data/contrast_csf/radser2_csf_port_check.py).
vec2 eyeChromaSensitivity(float rho, float luminance) {
    const float y = clamp(luminance, 1.0e-6, 1.0e5);
    const vec2 peak = vec2(681.434, 166.683)
        * exp2(-vec2(0.480386, 0.41193) * log2(1.0 + vec2(38.0038, 62.8974) / y));
    const vec2 ratio = (log2(rho) - log2(vec2(0.0178364, 0.00425753))) * 0.30103;
    const vec2 lowpass = mix(vec2(1.0), exp2(-(ratio * ratio) * (3.32193 / vec2(5.355570, 6.417316))),
        greaterThanEqual(vec2(rho), vec2(0.0178364, 0.00425753)));
    const vec2 x = rho / vec2(0.0711058, 0.000635093);
    const vec2 area = vec2(2816.44, 2.82789e7) / (1.0 + x * x);
    return peak * lowpass * rho * sqrt(area / (1.0 + area));
}

// Night vision: Wanat & Mantiuk 2014, "Simulating and compensating changes in
// appearance between day and night vision", ACM TOG 33(4):147, Eqs. 20-26,
// two-sided: the scene observer adapted to Ys, the viewer to Yv.
// Cone and rod excitations of linear Rec.709 (their M_E, Eq. 21): Smith &
// Pokorny 1975 cone fundamentals and the CIE 1951 scotopic V'(lambda), each
// with peak 1, integrated against the light. The scene's spectra are unknown,
// so each primary is Mallett & Yuksel 2019's sRGB basis reflectance under D65.
// Scaled so white's L + M is 1 (a common scale cancels in Eq. 24).
const vec3 kNightConeL = vec3(0.145781664, 0.360309709, 0.0327910481);
const vec3 kNightConeM = vec3(0.0459414963, 0.365853789, 0.0493222933);
const vec3 kNightConeS = vec3(0.00760395219, 0.0393360016, 0.289552492);
const vec3 kNightRod = vec3(0.00932417853, 0.302843264, 0.205168304);
// The rows of the cone matrix's inverse.
const vec3 kNightConeInverse0 = vec3(9.93203453, -9.84082342, 0.551506761);
const vec3 kNightConeInverse1 = vec3(-1.23464827, 4.00763616, -0.542839035);
const vec3 kNightConeInverse2 = vec3(-0.0930974169, -0.286011118, 3.51286731);

// Rod input to the L and M (k1) and S (k2) channels (their Eq. 22), from Cao,
// Pokorny, Smith & Zele 2008, Vision Res. 48(26):2586-2592: k1 = 0.173, 0.0173,
// 0 and k2 = 0.357, 0.0101, 0 at 0.1, 0.62 and 10 cd/m^2, linear in Y between
// and held outside.
vec2 nightRodWeights(float luminance) {
    const float y = clamp(luminance, 0.1, 10.0);
    return y < 0.62
        ? mix(vec2(0.173, 0.357), vec2(0.0173, 0.0101), (y - 0.1) / 0.52)
        : mix(vec2(0.0173, 0.0101), vec2(0.0), (y - 0.62) / 9.38);
}

// Their Eq. 26, s(Y) = Y / (Y + 0.108), fitted to matches from 0.062 to
// 6.6 cd/m^2; held below `floor` (by default that 0.062), since colour persists
// in the dark (Shin, Yaguchi & Shioiri 2004; Pokorny et al. 2006; audit R13).
float nightSaturation(float luminance, float floor) {
    const float y = max(luminance, floor);
    return y / (y + 0.108);
}

// Their Eq. 24 without its luminance ratio, which the exposure supplies:
// (M_C(kv) M_E)^-1 M_C(ks) M_E c, inverting the rank-one update by
// Sherman-Morrison.
vec3 nightRodMix(vec3 c, vec2 ks, vec2 kv) {
    const vec3 cones = vec3(dot(kNightConeL, c), dot(kNightConeM, c), dot(kNightConeS, c))
        + vec3(ks.x, ks.x, ks.y) * dot(kNightRod, c);
    const vec3 base = vec3(
        dot(kNightConeInverse0, cones), dot(kNightConeInverse1, cones), dot(kNightConeInverse2, cones));
    const vec3 rods = vec3(kv.x, kv.x, kv.y);
    const vec3 u = vec3(
        dot(kNightConeInverse0, rods), dot(kNightConeInverse1, rods), dot(kNightConeInverse2, rods));
    return base - u * (dot(kNightRod, base) / (1.0 + dot(kNightRod, u)));
}

// The colour step for linear Rec.709 radiance c (cd/m^2): sceneAdapt is the
// scene observer's local adaptation, rodAdapt what sets the rods' input and
// viewAdapt the viewer's adaptation to the display, all cd/m^2. Their Eq. 25:
// the exponent s(Ys) / s(Yv) on luminance-normalised RGB, at most 1 (RADSER2
// does not compensate dim displays). colourLoss raises that exponent to its
// power and rodTint scales both observers' rod weights; 1 is the data.
vec3 nightColour(vec3 c, float sceneAdapt, float rodAdapt, float viewAdapt, float colourLoss, float rodTint,
                 float floor) {
    const float luminance = dot(kEyeLuminance709, c);
    if (!(luminance > 0.0)) {
        return c;
    }
    // Past 10 cd/m^2 both observers' rod weights are 0 (nightRodWeights); when
    // sceneAdapt >= viewAdapt the saturation ratio clamps to 1 and the power
    // is identity, so daylight skips the cone/rod matrix solve and all pow()s.
    const bool noRods = rodTint == 0.0 || (rodAdapt >= 10.0 && viewAdapt >= 10.0);
    const bool noDesat = colourLoss == 0.0 || (sceneAdapt >= viewAdapt && floor >= 0.0);
    if (noRods && noDesat) {
        return max(c, vec3(0.0));
    }
    const vec3 mixed = noRods
        ? c
        : nightRodMix(c, rodTint * nightRodWeights(rodAdapt), rodTint * nightRodWeights(viewAdapt));
    if (noDesat) {
        return max(mixed, vec3(0.0));
    }
    const float exponent = pow(
        min(nightSaturation(sceneAdapt, floor) / nightSaturation(viewAdapt, floor), 1.0), colourLoss);
    return luminance * pow(max(mixed, vec3(0.0)) / luminance, vec3(exponent));
}

// The display the eye compares the scene's observer with (present::EyeDisplay):
// the selected PsychoV's response to grey, taken as PsychoV35's (test35.hlsl
// psycho35_ResponseLogs on equal cones). y display units show as
// peak sigma^(1/h), sigma the logistic of logit(k) + n ln(y / anchor), and then
// as a gamma 2.2 display shows their sRGB code where SDR shaping is on
// (output_modes.hlsl SdrEotfEmulation).
struct EyeDisplay {
    float peak;
    float anchorReciprocal;
    float logitWeight;
    float exponent;
    float compressionReciprocal;
    bool shaping;
};

// The response's logistic at y display units; 0 at none.
float eyeDisplaySigma(float y, EyeDisplay display) {
    if (!(y > 0.0)) {
        return 0.0;
    }
    const float latent = display.logitWeight + display.exponent * log(y * display.anchorReciprocal);
    return exp(min(latent, 0.0) - log(1.0 + exp(-abs(latent))));
}

// IEC sRGB's encoding (output_modes.hlsl EncodeSrgb).
float eyeEncodeSrgb(float value) {
    return value <= 0.0031308 ? 12.92 * value : 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
}

float eyeDisplayTone(float y, EyeDisplay display) {
    const float shown = display.peak * pow(eyeDisplaySigma(y, display), display.compressionReciprocal);
    return display.shaping ? pow(eyeEncodeSrgb(shown), 2.2) : shown;
}

// Its log-log slope d ln T / d ln y: (n / h)(1 - sigma), times SDR shaping's,
// d ln E(t)^2.2 / d ln t of the sRGB encoding E: 2.2 on its linear part, else
// 2.2 (1.055 / 2.4) t^(1/2.4) / E(t).
float eyeDisplaySlope(float y, EyeDisplay display) {
    const float sigma = eyeDisplaySigma(y, display);
    float slope = display.exponent * display.compressionReciprocal * (1.0 - sigma);
    if (display.shaping) {
        const float shown = display.peak * pow(sigma, display.compressionReciprocal);
        slope *= shown <= 0.0031308 ? 2.2 : 2.2 * (1.055 / 2.4) * pow(shown, 1.0 / 2.4) / eyeEncodeSrgb(shown);
    }
    return slope;
}

// The light of an exposed pixel X (ring units) that the display does not show
// above the input anchor a: X (1 - T(Y) a / (Y T(a))) with Y in display units,
// what the response compresses beyond its own scale at the anchor. The eye
// scatters it and the viewer's eye cannot, so its scatter is the glare to add
// (Spencer et al. 1995, SIGGRAPH; Yoshida et al. 2008, APGV; audit R10). Below
// the anchor the response's contrast darkens the shadows, which no eye
// scatters.
vec3 glareExcess(vec3 exposed, float ringToDisplay, EyeDisplay display) {
    const float luminance = dot(kEyeLuminance709, exposed) * ringToDisplay;
    const float anchor = 1.0 / display.anchorReciprocal;
    if (!(luminance > anchor)) {
        return vec3(0.0);
    }
    const float shown = eyeDisplayTone(luminance, display) * anchor / (luminance * eyeDisplayTone(anchor, display));
    return exposed * max(1.0 - shown, 0.0);
}

#endif
