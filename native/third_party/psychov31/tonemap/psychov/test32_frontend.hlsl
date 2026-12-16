#ifndef RENODX_SHADERS_TONEMAP_PSYCHOV_TEST32_FRONTEND_HLSL_
#define RENODX_SHADERS_TONEMAP_PSYCHOV_TEST32_FRONTEND_HLSL_

// Experimental engineering corrections, not fitted physiological responses.
namespace renodx {
namespace tonemap {
namespace psychov {

static const uint PSYCHO32_INVALID_CONFIG = 1u;
static const uint PSYCHO32_NONFINITE_INPUT = 2u;
static const uint PSYCHO32_NONFINITE_MATH = 4u;
static const uint PSYCHO32_SIGNED_PATH = 8u;
static const uint PSYCHO32_SOURCE_CAGE_FALLBACK = 16u;
static const uint PSYCHO32_TARGET_GUARD = 32u;
static const uint PSYCHO32_NONPOSITIVE_TARGET_YF = 64u;
static const uint PSYCHO32_TARGET_SOLVE_FAILED = 128u;

struct PsychoV32Params {
  float peak_value;
  float exposure;
  float highlights;
  float shadows;
  float contrast;
  float purity_scale;
  float cone_response_exponent;
  float gamut_compression;
  float compression;
  float source_awareness;
  int gamut_compression_mode;
  int source_boundary;
  float3 adaptive_state;
  float3 background_state;
  float shadow_range_stops;
  float highlight_range_stops;
  float hue_source_weight;
  float neutral_chroma;
  float cancel_radius;
  float yf_support_q;
  float yf_dynamic_face_gap;
  float yf_dynamic_mix;
  float yf_generalized_mix;
};

PsychoV32Params psycho32_Defaults() {
  PsychoV32Params p;
  p.peak_value = 1000.f / 203.f;
  p.exposure = 1.f;
  p.highlights = 1.f;
  p.shadows = 1.f;
  p.contrast = 1.f;
  p.purity_scale = 1.f;
  p.cone_response_exponent = 1.f;
  p.gamut_compression = 1.f;
  p.compression = 1.f;
  p.source_awareness = 1.f;
  p.gamut_compression_mode = 1;
  p.source_boundary = PSYCHO30_SOURCE_BOUNDARY_BT709;
  p.adaptive_state = 0.18f;
  p.background_state = 0.18f;
  p.shadow_range_stops = 4.f;
  p.highlight_range_stops = 0.f;
  p.hue_source_weight = 0.5f;
  p.neutral_chroma = 0.001f;
  p.cancel_radius = 0.001f;
  p.yf_support_q = PSYCHO29_INFINITY_SUPPORT_Q;
  p.yf_dynamic_face_gap = 0.01f;
  p.yf_dynamic_mix = 0.f;
  p.yf_generalized_mix = 1.f;
  return p;
}

bool psycho32_Finite(float x) { return !isnan(x) && !isinf(x); }
bool psycho32_Finite3(float3 x) { return !any(isnan(x)) && !any(isinf(x)); }
bool psycho32_InRange(float x, float lo, float hi) {
  return psycho32_Finite(x) && x >= lo && x <= hi;
}

bool psycho32_ValidConfig(PsychoV32Params p) {
  bool valid = psycho32_InRange(p.peak_value, 1e-4f, 1e4f)
    && psycho32_Finite(p.exposure) && p.exposure >= 0.f
    && psycho32_InRange(p.highlights, 0.f, 2.f)
    && psycho32_InRange(p.shadows, 0.f, 2.f)
    && psycho32_InRange(p.contrast, 0.125f, 8.f)
    && psycho32_InRange(p.purity_scale, 0.f, 4.f)
    && psycho32_InRange(p.cone_response_exponent, 0.125f, 8.f)
    && psycho32_InRange(p.gamut_compression, 0.f, 1.f)
    && psycho32_InRange(p.source_awareness, 0.f, 1.f)
    && psycho32_Finite(p.compression)
    && (p.compression == 0.f || (p.compression >= 0.125f && p.compression <= 32.f))
    && (p.gamut_compression_mode == 0 || p.gamut_compression_mode == 1)
    && p.source_boundary >= 0 && p.source_boundary <= 3
    && psycho32_Finite3(p.adaptive_state) && psycho32_Finite3(p.background_state)
    && psycho32_InRange(p.shadow_range_stops, 0.25f, 32.f)
    && psycho32_Finite(p.highlight_range_stops)
    && (p.highlight_range_stops == 0.f
        || (p.highlight_range_stops >= 0.25f && p.highlight_range_stops <= 32.f))
    && psycho32_InRange(p.hue_source_weight, 0.f, 1.f)
    && psycho32_InRange(p.neutral_chroma, 1e-6f, 0.25f)
    && psycho32_InRange(p.cancel_radius, 1e-6f, 0.25f)
    && psycho32_InRange(p.yf_support_q, 1.f, PSYCHO29_INFINITY_SUPPORT_Q)
    && psycho32_InRange(p.yf_dynamic_face_gap, 1e-6f, 1.f)
    && psycho32_InRange(p.yf_dynamic_mix, 0.f, 1.f)
    && psycho32_InRange(p.yf_generalized_mix, 0.f, 1.f);
  if (!valid) return false;
  float3 input_anchor = mul(PSYCHO30_BT709_TO_LMS_MAT, p.adaptive_state);
  float3 output_anchor = mul(PSYCHO30_BT709_TO_LMS_MAT, p.background_state);
  float3 ratio = output_anchor / (PSYCHO30_D65_WHITE_LMS * p.peak_value);
  float3 target_anchor = p.gamut_compression_mode == 0 ? p.background_state
    : mul(renodx::color::BT709_TO_BT2020_MAT, p.background_state);
  if (!psycho32_Finite3(input_anchor) || !all(input_anchor > 0.f)
      || !psycho32_Finite3(ratio) || !all(ratio > 0.f) || !all(ratio < 0.9999f)
      || !psycho32_Finite3(target_anchor) || !all(target_anchor >= -1e-6f * p.peak_value)
      || !all(target_anchor < p.peak_value)) return false;
  if (p.compression == PSYCHO30_AUTO_COMPRESSION_SENTINEL) {
    float limit = psycho30_TargetNeutralYfLimit(p.peak_value, input_anchor, p.gamut_compression_mode);
    float anchor_yf = renodx::color::yf::from::LMS(output_anchor);
    if (!psycho32_Finite(limit) || limit <= anchor_yf) return false;
    float auto_h = psycho30_AutoCompressionPower(anchor_yf, limit);
    if (!psycho32_InRange(auto_h, 1.f, 32.f)) return false;
  }
  return true;
}

// Integral of the clamped quintic smoothstep. Its derivative is in [0,1].
float psycho32_IntegratedRamp(float u) {
  if (u <= 0.f) return 0.f;
  if (u >= 1.f) return u - 0.5f;
  float u2 = u * u;
  return u2 * u2 * (u2 - 3.f * u + 2.5f);
}

// Integral of a positive log-log slope: 1+(gamma-1)*smoothstep.
// Thus g(0)=0, g(anchor)=anchor, anchor slope=1, and g is strictly increasing.
float psycho32_GradeScalar(float x, float anchor, float control,
                          float range_stops, bool shadow_side) {
  if (x <= 0.f) return 0.f;
  if (control == 1.f) return x;
  float t = log2(x) - log2(anchor);
  float distance = shadow_side ? -t : t;
  if (distance <= 0.f) return x;
  float gamma = exp2(shadow_side ? 1.f - control : control - 1.f);
  float correction = range_stops * psycho32_IntegratedRamp(distance / range_stops);
  float graded_t = shadow_side ? t - (gamma - 1.f) * correction
                              : t + (gamma - 1.f) * correction;
  return exp2(log2(anchor) + graded_t);
}

float psycho32_HighlightsScalar(float x, float control, float anchor, float range_stops) {
  float span = range_stops == 0.f
    ? max(log2(PSYCHO30_D65_WHITE_YF) - log2(anchor), 0.25f)
    : range_stops;
  return psycho32_GradeScalar(x, anchor, control, span, false);
}
float psycho32_ShadowsScalar(float x, float control, float anchor, float range_stops) {
  return psycho32_GradeScalar(x, anchor, control, range_stops, true);
}

float3 psycho32_ResponseInputQ(float3 source_lms, float3 anchor_lms,
                              float highlights, float shadows, float purity_delta,
                              float shadow_range_stops, float highlight_range_stops) {
  float3 graded = source_lms;
  if (highlights != 1.f || shadows != 1.f) {
    float magnitude_yf = renodx::color::yf::from::LMS(abs(source_lms));
    float anchor_yf = renodx::color::yf::from::LMS(anchor_lms);
    if (magnitude_yf > 0.f) {
      float grade_yf = psycho32_HighlightsScalar(
        magnitude_yf, highlights, anchor_yf, highlight_range_stops);
      grade_yf = psycho32_ShadowsScalar(grade_yf, shadows, anchor_yf, shadow_range_stops);
      graded *= grade_yf / magnitude_yf;
    }
  }
  return psycho30_ApplyAdaptiveRelativePurity(graded, anchor_lms, purity_delta);
}

float psycho32_Softplus2(float x) {
  return max(x, 0.f) + log2(1.f + exp2(-abs(x)));
}

// 1-exp2(log_k), avoiding cancellation when a valid anchor approaches peak.
float psycho32_OneMinusExp2(float log_k) {
  if (log_k < -0.25f) return 1.f - exp2(log_k);
  float z = log_k * 0.6931471805599453f;
  return -z * (1.f + z * (0.5f + z * (1.f / 6.f + z * (1.f / 24.f
      + z * (1.f / 120.f + z / 720.f)))));
}

// Same anchored finite-G family as original31; log evaluation avoids k underflow.
// Odd extension for signed transport is an engineering rule, not negative light.
float psycho32_FiniteResponseChannel(float q, float ratio, float power, float h) {
  if (q == 0.f) return 0.f;
  float log_k = h * log2(ratio);
  float one_minus_k = psycho32_OneMinusExp2(log_k);
  float beta = power * h / one_minus_k;
  float drive = log2(one_minus_k) - log_k - beta * log2(abs(q));
  float value = exp2(-psycho32_Softplus2(drive) / h);
  return q < 0.f ? -value : value;
}
float3 psycho32_FiniteResponseUFromQ(float3 q, float3 ratio, float power, float h) {
  return float3(psycho32_FiniteResponseChannel(q.x, ratio.x, power, h),
                psycho32_FiniteResponseChannel(q.y, ratio.y, power, h),
                psycho32_FiniteResponseChannel(q.z, ratio.z, power, h));
}

// Normalize bounded relative vectors before subtraction to avoid squared-q overflow.
// A disappearing source hue continuously loses authority. Antipodal direction
// cancellation passes through zero chroma instead of selecting an arbitrary hue.
float3 psycho32_HueResponseFromQ(
    float3 source_q, float3 ratio, float power, float h, float source_weight,
    float neutral_chroma, float cancel_radius, out float response_yf) {
  float3 u = psycho32_FiniteResponseUFromQ(source_q, ratio, power, h);
  float scale = max(renodx::math::Max(abs(source_q)), 1e-30f);
  float3 relative_q = source_q / scale;
  float2 source_dt = float2(relative_q.x - relative_q.y,
                           2.f * relative_q.z - relative_q.x - relative_q.y);
  float2 response_dt = float2(u.x - u.y, 2.f * u.z - u.x - u.y);
  float source_radius = sqrt(psycho30_ScaledA2Radius6(source_dt));
  float response_radius = sqrt(psycho30_ScaledA2Radius6(response_dt));
  float confidence = psycho30_GradeQuinticUnitRamp(source_radius / neutral_chroma);
  float weight = source_weight * confidence;
  float2 source_direction = source_dt / max(source_radius, 1e-30f);
  float2 response_direction = response_dt / max(response_radius, 1e-30f);
  float2 mean = lerp(response_direction, source_direction, weight);
  float mean_radius = sqrt(psycho30_ScaledA2Radius6(mean));
  float2 authored_dt = mean * (response_radius / max(mean_radius, cancel_radius));
  response_yf = PSYCHO30_D65_ALPHA_L * u.x + PSYCHO30_D65_ALPHA_M * u.y;
  return float3(authored_dt.x, u.x + u.y + u.z, authored_dt.y);
}

}  // namespace psychov
}  // namespace tonemap
}  // namespace renodx
#endif
