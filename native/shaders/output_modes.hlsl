#include "tonemap/psychov/customtest31.hlsli"
#include "psychov32.hlsli"
#include "tonemap/psychov/test35.hlsl"

// The host ring holds exposed radiance in RGB.
[[vk::binding(0, 0)]] Texture2D<float4> scene;
[[vk::binding(1, 0)]] SamplerState scene_sampler;

// Ten 16-byte records, mirrored by present::OutputControls. PsychoV31's defaults come from Luma
// Includes/Psycho.hlsl, DefaultPsychoV31Settings/PsychoV31Tonemap; PsychoV35's from
// test35.hlsl's psychotm_test35. Linear BT.709 uses 1 = reference white (203 nits); SDR peak is 1.
// The selected PsychoV draws every picture; PsychoVisual's eye works in the present pass before it
// (world_rt_present.comp).
struct OutputControls {
    float4 tone;        // peak, exposure, highlights, shadows: 1, 1, 1, 1
    float4 contrast;    // contrast, flare, highlight/shadow contrast: 1, 0, 1, 1
    float4 colour;      // purity, highlight saturation, dechroma, SDR EOTF: 1, 1, 0, 0 (SDR shaping off)
    float4 adaptive;    // adaptive BT.709 anchor, gamut compression: .18, .18, .18, 0
    float4 background;  // background BT.709 anchor, HDR10 gamut mode (SDR: BT.709): .18, .18, .18, 1
    float4 shoulder;    // compression, MeanA2 shadow/midgray/highlight: 1.5, 1, .5, 0
    // Source boundary, awareness, composite count and initial target alpha.
    // With frame generation, both the direct and deferred paths start at zero.
    float4 source;
    // PsychoV's version (35 the default, 31, or 32 the experimental PsychoV32), by which the
    // native side picks the composite pipeline (composite_psychov), and PsychoV32's hue retention,
    // shadow grade range (stops) and highlight grade range (stops, 0 automatic): 35, .5, 4, 0
    float4 psychov32;
    // PsychoV32: cone response exponent, neutral chroma, hue cancel radius, roll-off power
    // (0 automatic): 1, .001, .001, 1
    float4 psychov32Response;
    // PsychoV35: response compression (0 automatic), cone response exponent, target fit (0 none,
    // 1 RGB clip, 2 exact, 3 smooth, 4 contrast trade, plus 8 with human-boundary conditioning
    // and 16 with gamut fill), fit power (0 exact): 0, 1, 2, 0
    float4 psychov35;
};
[[vk::push_constant]] OutputControls controls;

struct FullscreenVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

FullscreenVertex FullscreenVS(uint vertex : SV_VertexID) {
    FullscreenVertex result;
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    result.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    // Positive Vulkan viewport height; Minecraft's main target is bottom-up.
    result.uv = float2(uv.x, 1.0 - uv.y);
    return result;
}

// IEC sRGB, https://registry.color.org/rgb-registry/srgb (linear -> encoded).
float EncodeSrgb(float value) {
    return value <= 0.0031308
        ? 12.92 * value
        : 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
}

// The SDR display match. Caustica shows its exposed image through the ACES 2.0
// SDR output transform, which puts scene 0.18 at c_d = 10.013 cd/m^2 of a
// 100 cd/m^2 display (aces-core lib/Lib.Academy.Tonescale.ctl). Psycho is the
// identity below its 0.18 anchor, and with SDR shaping on its EOTF emulation
// (customtest31.hlsli, sdr_eotf_emulation) shows scene x as
// sRGB_encode(x)^2.2, which is 0.10013 at x = 0.101273; so mid grey is scaled
// by 0.101273 / 0.18 = 2^-0.82975 to show as in Caustica. HDR keeps
// 1 = 203 cd/m^2 until it has a calibration of its own.
static const float kSdrDisplayMatch = 0.101273 / 0.18;

// customtest31.hlsli's SDR EOTF emulation, sRGB_encode(y)^2.2 of each channel's magnitude with
// its sign kept, here on linear BT.709.
float3 SdrEotfEmulation(float3 value) {
    const float3 magnitude = abs(value);
    return sign(value) * pow(float3(EncodeSrgb(magnitude.r), EncodeSrgb(magnitude.g), EncodeSrgb(magnitude.b)), 2.2);
}

// PsychoV32's parameters (test32_frontend.hlsl PsychoV32Params). It shares PsychoV31's peak,
// exposure, grades, contrast, purity, anchors, gamut compression and source controls, held to the
// domains PsychoV32 accepts (highlights and shadows 0-2, contrast 0.125-8, purity 0-4), and has its
// own roll-off power, hue retention, grade ranges and cone response; its retained target-solve
// controls keep their defaults. It fits only BT.709 or BT.2020, so HDR10's Display P3 and
// Samsung G80SD targets take BT.2020; SDR takes BT.709 as PsychoV31 does.
renodx::tonemap::psychov::PsychoV32Params PsychoV32Settings(bool hdr) {
    renodx::tonemap::psychov::PsychoV32Params params = renodx::tonemap::psychov::psycho32_Defaults();
    params.peak_value = controls.tone.x;
    params.exposure = controls.tone.y;
    params.highlights = clamp(controls.tone.z, 0.0, 2.0);
    params.shadows = clamp(controls.tone.w, 0.0, 2.0);
    params.contrast = clamp(controls.contrast.x, 0.125, 8.0);
    params.purity_scale = clamp(controls.colour.x, 0.0, 4.0);
    params.cone_response_exponent = controls.psychov32Response.x;
    params.gamut_compression = controls.adaptive.w;
    params.compression = controls.psychov32Response.w;
    params.source_awareness = controls.source.y;
    params.gamut_compression_mode = hdr && int(controls.background.w) != 0 ? 1 : 0;
    params.source_boundary = int(controls.source.x);
    params.adaptive_state = controls.adaptive.xyz;
    params.background_state = controls.background.xyz;
    params.shadow_range_stops = controls.psychov32.z;
    params.highlight_range_stops = controls.psychov32.w;
    params.hue_source_weight = controls.psychov32.y;
    params.neutral_chroma = controls.psychov32Response.y;
    params.cancel_radius = controls.psychov32Response.z;
    return params;
}

// PsychoV35 (test35.hlsl psychotm_test35) with PsychoV31's peak, exposure, grades, contrast,
// purity, anchors, gamut compression and source gamut, and its own response compression, cone
// response exponent and target fit. Its arguments reserved for compatibility keep their defaults.
// It fits BT.709 (mode 0) or BT.2020 only, so HDR10's Display P3 and Samsung G80SD take BT.2020;
// SDR takes BT.709.
float3 PsychoV35(float3 radiance, bool hdr, bool conditioning) {
    const uint fit = uint(controls.psychov35.z);
    return renodx::tonemap::psychov::psychotm_test35(radiance, controls.tone.x, controls.tone.y, controls.tone.z,
        controls.tone.w, controls.contrast.x, controls.colour.x, 1.0, 100.0, 1.0, 1.0, 0, controls.psychov35.y,
        controls.adaptive.xyz, controls.background.xyz, controls.adaptive.w, hdr && int(controls.background.w) != 0 ? 1 : 0,
        1.0, controls.psychov35.x, int(controls.source.x), conditioning, (fit & 16u) != 0u, int(fit & 7u),
        controls.psychov35.w);
}

// The PsychoV version the composite pipeline draws (31, 32 or 35): each has pipelines of its own
// the native side makes (present/present_context.cpp), so none holds another's code. Those made
// without a specialization draw PsychoV31.
[[vk::constant_id(1)]] const uint composite_psychov = 31u;

// PsychoV for an SDR or HDR10 output. SDR is 8-bit sRGB, so it targets BT.709 (gamut mode 0)
// whatever the setting: solved against BT.2020, 7.2% of saturated colours left BT.709 by a median
// 7% and up to 50% in a channel and were clipped there (psychov-research research/08-design.md,
// R0). HDR10 takes the setting.
//
// PsychoV35 (test35.hlsl) is the default; PsychoV31 (customtest31.hlsli) is the previous one and
// PsychoV32 (psychov32.hlsli) is experimental. PsychoV32 and PsychoV35 have no SDR EOTF emulation
// of their own, so SDR shaping applies PsychoV31's to their output rather than to their cone
// input: at and below the anchor, where every version is near the identity, mid grey shows where
// kSdrDisplayMatch puts it either way. A configuration PsychoV32 refuses (psycho32_ValidConfig: an
// anchor too near the peak, an automatic roll-off without a power in 1-32) shows PsychoV31 rather
// than black. A pixel whose human-boundary conditioning PsychoV35 leaves undefined (its quiet NaN:
// a cone input outside the response's domain) shows its colour without the conditioning.
float3 CompositeColour(float3 radiance, bool hdr) {
    // The host ring stores radiance times the frame's auto exposure
    // (native/src/frame/world_rt_exposure.h); Psycho's own exposure comes on
    // top.
    if (controls.colour.w != 0.0) {
        radiance *= kSdrDisplayMatch;
    }
    if (composite_psychov == 35u) {
        // test35 takes each cone's logarithm, which a negative channel (the ring's rounding)
        // could leave undefined: below zero counts as zero. BT.709's primaries all give positive
        // cones, so what remains stays in the response's domain.
        const float3 light = max(radiance, 0.0);
        const bool conditioning = (uint(controls.psychov35.z) & 8u) != 0u;
        float3 mapped = PsychoV35(light, hdr, conditioning);
        if (conditioning && any(isnan(mapped))) {
            mapped = PsychoV35(light, hdr, false);
        }
        return controls.colour.w != 0.0 ? SdrEotfEmulation(mapped) : mapped;
    }
    if (composite_psychov == 32u) {
        uint flags;
        const float3 mapped = renodx::tonemap::psychov::psychotm_test32(radiance, PsychoV32Settings(hdr), flags);
        if ((flags & renodx::tonemap::psychov::PSYCHO32_INVALID_CONFIG) == 0u) {
            return controls.colour.w != 0.0 ? SdrEotfEmulation(mapped) : mapped;
        }
    }
    return renodx::tonemap::psychov::custom_psychotm_test31(
        radiance, controls.tone.x, controls.tone.y, controls.tone.z, controls.tone.w,
        controls.contrast.x, controls.contrast.y, controls.contrast.z, controls.contrast.w,
        controls.colour.x, controls.colour.y, controls.colour.z, controls.adaptive.xyz, controls.background.xyz,
        controls.colour.w, controls.adaptive.w, hdr ? int(controls.background.w) : 0,
        controls.shoulder.x, controls.shoulder.y, controls.shoulder.z, controls.shoulder.w,
        int(controls.source.x), controls.source.y);
}

// Triangular-PDF dither of +-1 code value, added before a target rounds to
// its codes. With it, the rounding error is independent of the signal, so
// slow gradients such as the sky do not break into bands (Lipshitz,
// Wannamaker and Vanderkooy 1992, "Quantization and dither: a theoretical
// survey", J. Audio Eng. Soc. 40(5):355-375). The noise is the pcg3d hash of
// the pixel and the composite's count (controls.source.z), so it turns each
// frame and the eye averages it out rather than seeing a fixed grain
// (Jarzynski and Olano 2020, "Hash Functions for GPU Rendering", JCGT 9(3));
// no noise texture is read. Within a code of black or of the ceiling its
// amplitude is the room left there: a full code would be clipped on one side
// there, which lifted black by up to half a code and left a fixed speckle of
// code-1 pixels over dark scenes.
uint3 Pcg3d(uint3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// A pixel's dither for a target with `levels` codes above zero (255 for 8
// bits, 1023 for 10): per channel, the sum of two uniform variables less 1,
// in [-1, 1) codes. Each uniform keeps the top 24 bits of its hash, which a
// float holds exactly, so it stays below 1.
float3 TriangularDither(float2 position, float levels) {
    const uint2 pixel = uint2(position);
    const uint frame = uint(max(controls.source.z, 0.0)) * 2u;
    const float3 a = float3(Pcg3d(uint3(pixel, frame)) >> 8u) * (1.0 / 16777216.0);
    const float3 b = float3(Pcg3d(uint3(pixel, frame + 1u)) >> 8u) * (1.0 / 16777216.0);
    return (a + b - 1.0) / levels;
}

// The dither's amplitude for an encoded value in [0, ceiling]: a code where
// there is a code of room on both sides, less within a code of either end.
float3 DitherRoom(float3 encoded, float ceiling, float levels) {
    return saturate(min(encoded, ceiling - encoded) * levels);
}

float4 CompositePS(FullscreenVertex input) : SV_Target0 {
    const float4 ring = scene.SampleLevel(scene_sampler, input.uv, 0.0);
    const float3 mapped = CompositeColour(ring.rgb, false);
    const float3 encoded = float3(EncodeSrgb(mapped.r), EncodeSrgb(mapped.g), EncodeSrgb(mapped.b));
    // The SDR target is 8-bit UNORM (present/present_context.cpp). Black and
    // white get no noise, so they stay exact. The test is on the linear value,
    // since EncodeSrgb(1) can round to just below 1.
    const float3 inside = float3(mapped > 0.0) * float3(mapped < 1.0);
    return float4(encoded + inside * DitherRoom(encoded, 1.0, 255.0) * TriangularDither(input.position.xy, 255.0),
        controls.source.w);
}

float4 CompositeHdrPS(FullscreenVertex input) : SV_Target0 {
    const float4 ring = scene.SampleLevel(scene_sampler, input.uv, 0.0);
    const float3 mapped = CompositeColour(ring.rgb, true);
    // Signed extension of the IEC sRGB function cited above: E(-L)=-E(L).
    // Display-referred BT.709, unclamped; encoded white 1 is paper white.
    float3 magnitude = abs(mapped);
    return float4(sign(mapped) * float3(EncodeSrgb(magnitude.r), EncodeSrgb(magnitude.g), EncodeSrgb(magnitude.b)), controls.source.w);
}

// The composite also keeps the world alone, before Minecraft's hand and HUD,
// for DLSS Frame Generation's HUD-less input (present/dxgi_presenter.cpp).
// Both targets have the main target's format, so their colours are equal.
// The main target's alpha starts at 0: Minecraft's hand and HUD draw with
// BlendFunction.TRANSLUCENT, whose alpha equation (ONE, ONE_MINUS_SRC_ALPHA)
// accumulates their coverage over it, and its colour equation (SRC_ALPHA,
// ONE_MINUS_SRC_ALPHA) leaves Final = UI + (1 - coverage) World: the UI alpha
// Streamline asks for (ProgrammingGuideDLSS_G.md §5.1). Opaque draws write 1.
// Screenshots force alpha opaque (Screenshot.takeScreenshot, BenchScreenshot).
struct CompositeTargets {
    float4 main : SV_Target0;
    float4 hudless : SV_Target1;
};

CompositeTargets CompositeHudlessPS(FullscreenVertex input) {
    CompositeTargets result;
    result.hudless = CompositePS(input);
    result.main = result.hudless;
    return result;
}

CompositeTargets CompositeHdrHudlessPS(FullscreenVertex input) {
    CompositeTargets result;
    result.hudless = CompositeHdrPS(input);
    result.main = result.hudless;
    return result;
}

[[vk::constant_id(0)]] const bool present_hdr = false;

// Signed IEC sRGB decode: https://registry.color.org/rgb-registry/srgb
// Keep negative BT.709 components until after the primary conversion.
float DecodeSrgb(float encoded) {
    float magnitude = abs(encoded);
    return sign(encoded) * (magnitude <= 0.04045 ? magnitude / 12.92
        : pow((magnitude + 0.055) / 1.055, 2.4));
}

float EncodePq(float nits) {
    // ITU-R BT.2100-2, Table 4 (ST 2084 inverse EOTF), absolute cd/m^2:
    // https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-2-201807-S!!PDF-E.pdf
    const float m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0, c3 = 2392.0 / 128.0;
    // Final display-domain guard only. NaN/Inf become black; finite values
    // are bounded by the selected display peak and PQ's 10,000-nit domain.
    nits = isfinite(nits) ? clamp(nits, 0.0, min(controls.tone.x * 203.0, 10000.0)) : 0.0;
    float y = pow(nits / 10000.0, m1);
    return pow((c1 + c2 * y) / (1.0 + c3 * y), m2);
}

float4 PresentEncode(float3 encoded, float2 position) {
    if (!present_hdr) return float4(encoded, 1.0); // SDR: already encoded, unchanged.
    // ITU-R BT.2408-8 section 2.1/Table 1: HDR reference white = 203 cd/m^2.
    // https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-8-2024-PDF-E.pdf
    float3 nits709 = float3(DecodeSrgb(encoded.r), DecodeSrgb(encoded.g), DecodeSrgb(encoded.b)) * 203.0;
    // ITU-R BT.2087-0 Annex 1 section 2, matrix times a column vector:
    // https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2087-0-201510-I!!PDF-E.pdf
    // Rows round to (.6274,.3293,.0433), (.0691,.9195,.0114), (.0164,.0880,.8956).
    // The vendor derives the higher-precision matrix from the same D65 XYZ
    // primaries. Columns map the three primaries; row sums preserve white.
    float3 nits2020 = mul(renodx::color::BT709_TO_BT2020_MAT, nits709);
    float3 pq = float3(EncodePq(nits2020.r), EncodePq(nits2020.g), EncodePq(nits2020.b));
    // The HDR10 swapchain is 10-bit UNORM (present/dxgi_presenter.cpp).
    // Black, and the non-finite values EncodePq turns black, get no noise.
    // The result stays at or below the last code under the selected peak, so
    // EncodePq's peak guard still holds.
    const float ceiling = floor(1023.0 * EncodePq(controls.tone.x * 203.0)) / 1023.0;
    const float3 lit = float3(nits2020 > 0.0) * float3(isfinite(nits2020));
    const float3 dithered = pq + lit * DitherRoom(pq, ceiling, 1023.0) * TriangularDither(position, 1023.0);
    return float4(min(dithered, ceiling), 1.0);
}

float4 PresentPS(FullscreenVertex input) : SV_Target0 {
    return PresentEncode(scene.SampleLevel(scene_sampler, input.uv, 0.0).rgb, input.position.xy);
}

// The world as the composite left it, before Minecraft's hand and HUD.
[[vk::binding(2, 0)]] Texture2D<float4> world_only;

// DLSS Frame Generation's inputs beside the frame (Streamline
// ProgrammingGuideDLSS_G.md §5.1): the HUD-less colour in the back buffer's
// encoding, and the UI alpha, the coverage the hand and HUD left in the main
// target's alpha (CompositeTargets). Both images hold the composite's exact
// colours, so the comparisons are exact.
//
// Minecraft's vignette darkens the world without adding coverage (its blend,
// RGB (ZERO, ONE_MINUS_SRC_COLOR) and alpha (ZERO, ONE), keeps the
// destination alpha): Final = (1 - v) World. That is a black layer of alpha v
// under the HUD, which the UI model holds exactly with UI colour 0. Over all
// layers the alpha is the smallest that keeps the UI colour
// Final - (1 - alpha) World of every channel's sign, 1 - min(Final / World),
// taken by magnitude so the signed HDR main's negative channels count, and
// only over channels the main target resolves well (above 8 codes of 8 bits),
// so a dark channel's rounding cannot claim the pixel. A HUD colour over the
// vignette raises its own channels only, so the darkest channel still bounds
// it. A change that darkens no resolved channel and adds no coverage counts
// as opaque UI: alpha 1 makes the UI colour the frame's own.
static const float kResolvedWorld = 8.0 / 255.0;

float DarkeningAlpha(float3 frame, float3 world) {
    const float3 magnitude = abs(world);
    const bool3 resolved = magnitude >= kResolvedWorld;
    const float3 ratio = select(and(resolved, sign(frame) == sign(world)), abs(frame) / max(magnitude, kResolvedWorld),
        select(resolved, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)));
    return saturate(1.0 - min(ratio.r, min(ratio.g, ratio.b)));
}
struct PresentTargets {
    float4 colour : SV_Target0;
    float4 hudless : SV_Target1;
    float ui_alpha : SV_Target2;
};

PresentTargets PresentFrameGenerationPS(FullscreenVertex input) {
    const float4 frame = scene.SampleLevel(scene_sampler, input.uv, 0.0);
    const float4 world = world_only.SampleLevel(scene_sampler, input.uv, 0.0);
    PresentTargets result;
    result.colour = PresentEncode(frame.rgb, input.position.xy);
    result.hudless = PresentEncode(world.rgb, input.position.xy);
    // The late world snapshot includes the selection's own coverage W.
    // Porter-Duff source-over gives F = U + (1-U) W. Recover only U.
    // Opaque world draws leave no alpha information: use the RGB fallback
    // below, just as for effects which preserve the destination alpha.
    const float coverage = world.a < 1.0 ? saturate((frame.a - world.a) / (1.0 - world.a)) : 0.0;
    const bool changed = any(frame.rgb != world.rgb);
    const float darkening = changed ? DarkeningAlpha(frame.rgb, world.rgb) : 0.0;
    result.ui_alpha = coverage > 0.0 ? max(coverage, darkening)
        : !changed ? 0.0
        : darkening > 0.0 ? darkening
        : 1.0;
    return result;
}
