#ifndef RENODX_SHADERS_TONEMAP_PSYCHOV_TEST29_HLSL_
#define RENODX_SHADERS_TONEMAP_PSYCHOV_TEST29_HLSL_

#include "../../color/macleod_boynton.hlsl"
#include "../neutwo.hlsl"

/*
 * Copyright (C) 2026 Carlos Lopez
 * SPDX-License-Identifier: MIT
 */

namespace renodx {
namespace tonemap {
namespace psychov {

// PsychoV29 Mean-A2 response
// ===========================
//
// Test29 is a standalone formulation with one response and one target map:
//
//   input LMS / adaptation LMS
//     -> sign-preserving common cone power
//     -> finite per-cone G toward selected peak white
//     -> equal-direction mean of source and post-G A2 directions
//     -> two-sided Neutwo target support
//     -> hard physiological-Yf ceiling
//
// A2 uses the orthonormal chromatic axes of peak-normalized cone load:
//
//   X = (uL-uM)/sqrt(2)
//   Z = (2uS-uL-uM)/sqrt(6)
//
// The response radius and physiological Yf come from post-G LMS. Mean-A2
// replaces only the X/Z direction. Target fitting then finds the nearest point
// in the complete orthonormal cone metric at that locked direction. Its radial
// limit is the conservative Neutwo combination of all black-side and
// white-side target RGB channel pressures. The search interval enforces
// Yf_out <= Yf_response.

static const float PSYCHO29_EPSILON = 1e-6f;
static const float PSYCHO29_EPSILON2 = PSYCHO29_EPSILON * PSYCHO29_EPSILON;
static const float PSYCHO29_MAX_FINITE_INPUT = 65504.f;
static const float PSYCHO29_MIN_COMPRESSION_POWER = 1e-6f;
static const float PSYCHO29_AUTO_COMPRESSION_SENTINEL = 0.f;
static const float PSYCHO29_LARGE_SUPPORT = 1e20f;
static const float PSYCHO29_REFERENCE_SIMULTANEOUS_RANGE_LOG10 = 3.7f;
static const float PSYCHO29_HIGHLIGHT_GRADE_REFERENCE_WHITE = 1.f;
static const float PSYCHO29_SHADOW_GRADE_RANGE_STOPS = 4.f;
static const int PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS = 32;
static const int PSYCHO29_NEUTWO_SUPPORT_REFINE_STEPS = 20;
static const int PSYCHO29_DYNAMIC_Q_REFINE_STEPS = 12;
static const float PSYCHO29_MIN_SUPPORT_Q = 2.f;
// The terminal q value is an exact L-infinity shortcut, not a finite-q
// approximation. Intermediate Lq Amount and Hue-q Mix values remain finite.
static const float PSYCHO29_INFINITY_SUPPORT_Q = 2048.f;
static const float PSYCHO29_MAX_SUPPORT_Q = PSYCHO29_INFINITY_SUPPORT_Q;
static const int PSYCHO29_YF_MODE_NEUTWO = 0;
static const int PSYCHO29_YF_MODE_EXACT_ORTHONORMAL = 1;
static const int PSYCHO29_YF_MODE_COUNT = 2;
static const int PSYCHO29_SOURCE_GAMUT_BT709 = 0;
static const int PSYCHO29_SOURCE_GAMUT_BT2020 = 1;
static const int PSYCHO29_SOURCE_GAMUT_AP1 = 2;
static const int PSYCHO29_SOURCE_GAMUT_AP0 = 3;
static const int PSYCHO29_SOURCE_GAMUT_COUNT = 4;

static const float3x3 PSYCHO29_BT709_TO_LMS_MAT = mul(
  renodx::color::macleod_boynton::XYZ_TO_LMS_MAT,
  renodx::color::BT709_TO_XYZ_MAT);
static const float3x3 PSYCHO29_LMS_TO_BT709_MAT = mul(
  renodx::color::XYZ_TO_BT709_MAT,
  renodx::color::macleod_boynton::LMS_TO_XYZ_MAT);
static const float3x3 PSYCHO29_BT2020_TO_LMS_MAT = mul(
  renodx::color::macleod_boynton::XYZ_TO_LMS_MAT,
  renodx::color::BT2020_TO_XYZ_MAT);
static const float3x3 PSYCHO29_LMS_TO_BT2020_MAT = mul(
  renodx::color::XYZ_TO_BT2020_MAT,
  renodx::color::macleod_boynton::LMS_TO_XYZ_MAT);
static const float3x3 PSYCHO29_AP0_TO_LMS_MAT = mul(
  renodx::color::macleod_boynton::XYZ_TO_LMS_MAT,
  mul(
    renodx::color::D60_TO_D65_MAT,
    renodx::color::AP0_TO_XYZ_MAT));
static const float3x3 PSYCHO29_AP1_TO_LMS_MAT = mul(
  renodx::color::macleod_boynton::XYZ_TO_LMS_MAT,
  mul(
    renodx::color::D60_TO_D65_MAT,
    renodx::color::AP1_TO_XYZ_MAT));

float psycho29_YfFromLMS(float3 lms) {
  return mad(
    lms.x,
    renodx::color::macleod_boynton::LMS_WEIGHTS.x,
    lms.y * renodx::color::macleod_boynton::LMS_WEIGHTS.y);
}

float psycho29_FiniteEndpoint(
  float x,
  float anchor,
  float peak,
  float h) {
  h = max(h, PSYCHO29_MIN_COMPRESSION_POWER);
  peak = max(peak, PSYCHO29_EPSILON);
  float safe_anchor = clamp(
    anchor,
    PSYCHO29_EPSILON,
    peak * (1.f - PSYCHO29_EPSILON));
  float anchor_power = max(pow(safe_anchor / peak, h), 1e-37f);
  float slope_normalization = max(1.f - anchor_power, PSYCHO29_EPSILON);
  float normalized_input = max(x / safe_anchor, 0.f);
  if (!(normalized_input > 0.f)) return 0.f;

  float u = pow(normalized_input, h / slope_normalization);
  float scaled_u = max(u * anchor_power, 1e-37f);
  float encoded = rcp(1.f + (1.f - anchor_power) / scaled_u);
  return peak * pow(max(encoded, 0.f), rcp(h));
}

float psycho29_AutoCompressionPower(float anchor_yf, float peak_yf) {
  float above_adaptation_range = log10(
    max(peak_yf, PSYCHO29_EPSILON)
    / max(anchor_yf, PSYCHO29_EPSILON));
  return max(
    (PSYCHO29_REFERENCE_SIMULTANEOUS_RANGE_LOG10 * 0.5f)
      / max(above_adaptation_range, PSYCHO29_EPSILON),
    1.f);
}

float3 psycho29_SourceYfWeights() {
  float3 source_yf_coefficients = mul(
    float3(
      renodx::color::macleod_boynton::LMS_WEIGHTS.x,
      renodx::color::macleod_boynton::LMS_WEIGHTS.y,
      0.f),
    PSYCHO29_BT709_TO_LMS_MAT);
  float3 contributions = max(
    source_yf_coefficients,
    float3(0.f, 0.f, 0.f));
  return contributions / max(
    contributions.x + contributions.y + contributions.z,
    PSYCHO29_EPSILON);
}

// Preserve the positive source-energy bookkeeping while retaining the source
// RGB direction as far as its first lower RGB-cube boundary. This keeps finite
// signed/wide-gamut inputs defined without clamping each input channel.
float3 psycho29_AnchorSourceEnergyToYf(float3 source_rgb) {
  float source_energy = dot(
    max(source_rgb, float3(0.f, 0.f, 0.f)),
    psycho29_SourceYfWeights());
  if (!(source_energy > PSYCHO29_EPSILON)
    || isnan(source_energy)
    || isinf(source_energy)) {
  return float3(0.f, 0.f, 0.f);
  }

  float3 residual = source_rgb - source_energy;
  float3 lower_fraction = renodx::math::Select(
    residual < float3(-PSYCHO29_EPSILON, -PSYCHO29_EPSILON, -PSYCHO29_EPSILON),
    source_energy / max(
      -residual,
      float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON)),
    float3(PSYCHO29_LARGE_SUPPORT, PSYCHO29_LARGE_SUPPORT, PSYCHO29_LARGE_SUPPORT));
  float boundary_fraction = min(1.f, renodx::math::Min(lower_fraction));
  float3 bounded_lms = mul(
    PSYCHO29_BT709_TO_LMS_MAT,
    source_energy + residual * boundary_fraction);
  float normalized_yf = psycho29_YfFromLMS(bounded_lms)
            / max(
              psycho29_YfFromLMS(mul(
                PSYCHO29_BT709_TO_LMS_MAT,
                float3(1.f, 1.f, 1.f))),
              PSYCHO29_EPSILON);
  return normalized_yf > PSYCHO29_EPSILON
    && !isnan(normalized_yf)
    && !isinf(normalized_yf)
      ? bounded_lms * (source_energy / normalized_yf)
      : mul(
        PSYCHO29_BT709_TO_LMS_MAT,
        float3(source_energy, source_energy, source_energy));
}

float psycho29_GradeQuinticUnitRamp(float t) {
  t = saturate(t);
  return t * t * t * (t * (t * 6.f - 15.f) + 10.f);
}

float psycho29_HighlightsScalar(
  float x,
  float highlights,
  float adapted_anchor_yf) {
  if (highlights == 1.f) return x;

  float t = 0.f;
  if (x > adapted_anchor_yf) {
  t = saturate(
    log2(x / max(adapted_anchor_yf, PSYCHO29_EPSILON))
    / max(
      log2(
        PSYCHO29_HIGHLIGHT_GRADE_REFERENCE_WHITE
        / max(adapted_anchor_yf, PSYCHO29_EPSILON)),
      PSYCHO29_EPSILON));
  }
  t = psycho29_GradeQuinticUnitRamp(t);

  float ratio = max(
    x / max(adapted_anchor_yf, PSYCHO29_EPSILON),
    PSYCHO29_EPSILON);
  if (highlights > 1.f) {
  return lerp(
    x,
    adapted_anchor_yf * pow(ratio, highlights),
    t);
  }

  float compressed = adapted_anchor_yf * pow(ratio, 2.f - highlights);
  return renodx::math::DivideSafe(
    x * x,
    lerp(x, compressed, t),
    x);
}

float psycho29_ShadowsScalar(
  float x,
  float shadows,
  float adapted_anchor_yf) {
  if (shadows == 1.f) return x;

  float ratio = max(
    renodx::math::DivideSafe(x, adapted_anchor_yf, 0.f),
    0.f);
  float base_term = x * adapted_anchor_yf;
  float base_scale = renodx::math::DivideSafe(base_term, ratio, 0.f);
  float shadow_floor = adapted_anchor_yf
             * exp2(-PSYCHO29_SHADOW_GRADE_RANGE_STOPS);
  float t = x > shadow_floor
    ? saturate(
      log2(x / max(adapted_anchor_yf, PSYCHO29_EPSILON))
      / log2(
        shadow_floor
        / max(adapted_anchor_yf, PSYCHO29_EPSILON)))
    : 1.f;
  t = psycho29_GradeQuinticUnitRamp(t);

  if (shadows > 1.f) {
  float raised = x * (
    1.f + renodx::math::DivideSafe(
      base_term,
      pow(max(ratio, PSYCHO29_EPSILON), shadows),
      0.f));
  return x + (raised - x * (1.f + base_scale)) * t;
  }

  float lowered = x * (
    1.f - renodx::math::DivideSafe(
      base_term,
      pow(max(ratio, PSYCHO29_EPSILON), 2.f - shadows),
      0.f));
  return x + (lowered - x * (1.f - base_scale)) * t;
}

float2 psycho29_AdaptiveNeutralMB() {
  float lm_weight_sum =
    renodx::color::macleod_boynton::LMS_WEIGHTS.x
    + renodx::color::macleod_boynton::LMS_WEIGHTS.y;
  return float2(
       renodx::color::macleod_boynton::LMS_WEIGHTS.x,
       renodx::color::macleod_boynton::LMS_WEIGHTS.z)
     / lm_weight_sum;
}

float3 psycho29_LMSFromYfOpponent(
  float yf,
  float rg,
  float bv,
  float3 safe_anchor_lms) {
  float2 neutral_mb = psycho29_AdaptiveNeutralMB();
  float lm_anchor_mix = mad(
    safe_anchor_lms.x,
    neutral_mb.x,
    safe_anchor_lms.y * (1.f - neutral_mb.x));
  float denominator = renodx::math::DivideSafe(
    yf - (safe_anchor_lms.x - safe_anchor_lms.y) * rg,
    lm_anchor_mix,
    0.f);
  float3 relative_weighted = float3(
    neutral_mb.x * denominator + rg,
    (1.f - neutral_mb.x) * denominator - rg,
    neutral_mb.y * denominator + bv);
  return renodx::color::macleod_boynton::UnweighLMS(
    relative_weighted * safe_anchor_lms);
}

float3 psycho29_LMSFromPhysicalYfMB(
  float yf,
  float2 mb,
  float3 safe_anchor_lms) {
  float2 neutral_mb = psycho29_AdaptiveNeutralMB();
  float2 offset = mb - neutral_mb;
  float lm_anchor_mix = mad(
    safe_anchor_lms.x,
    neutral_mb.x,
    safe_anchor_lms.y * (1.f - neutral_mb.x));
  float anchor_delta = safe_anchor_lms.x - safe_anchor_lms.y;
  float relative_denominator = renodx::math::DivideSafe(
    yf,
    lm_anchor_mix + anchor_delta * offset.x,
    0.f);
  return psycho29_LMSFromYfOpponent(
    yf,
    relative_denominator * offset.x,
    relative_denominator * offset.y,
    safe_anchor_lms);
}

float psycho29_TargetNeutralYfLimit(
  float target_rgb_peak,
  float3 safe_anchor_lms,
  float3x3 lms_to_target) {
  float3 rgb_per_yf = mul(
    lms_to_target,
    psycho29_LMSFromYfOpponent(
      1.f,
      0.f,
      0.f,
      safe_anchor_lms));
  if (any(rgb_per_yf < float3(
      -PSYCHO29_EPSILON,
      -PSYCHO29_EPSILON,
      -PSYCHO29_EPSILON))) {
  return 0.f;
  }

  float3 support = renodx::math::Select(
    rgb_per_yf > float3(
      PSYCHO29_EPSILON,
      PSYCHO29_EPSILON,
      PSYCHO29_EPSILON),
    target_rgb_peak / max(
      rgb_per_yf,
      float3(
        PSYCHO29_EPSILON,
        PSYCHO29_EPSILON,
        PSYCHO29_EPSILON)),
    float3(
      PSYCHO29_LARGE_SUPPORT,
      PSYCHO29_LARGE_SUPPORT,
      PSYCHO29_LARGE_SUPPORT));
  return max(renodx::math::Min(support), 0.f);
}

float3 psycho29_ApplyAdaptiveMBPurity(
  float3 input_lms,
  float3 adaptive_lms,
  float purity_delta) {
  if (abs(purity_delta - 1.f) <= 1e-5f) return input_lms;

  float3 safe_adaptive_lms = renodx::math::CopySign(
    max(
      abs(adaptive_lms),
      float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON)),
    adaptive_lms);
  float3 relative_weighted =
    renodx::color::macleod_boynton::WeighLMS(input_lms)
    / safe_adaptive_lms;
  float3 mb = renodx::color::macleod_boynton::from::WeightedLMS(
    relative_weighted);
  float2 scaled_mb = lerp(
    psycho29_AdaptiveNeutralMB(),
    mb.xy,
    purity_delta);
  return renodx::color::macleod_boynton::UnweighLMS(
    renodx::color::macleod_boynton::WeightedLMSFromMacleodBoynton(
      float3(scaled_mb, mb.z))
    * safe_adaptive_lms);
}

float3 psycho29_MBYfFromRelativeLMS(
  float3 relative_lms,
  out uint valid) {
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  float3 weighted_lms = relative_lms * weights;
  float yf = weighted_lms.x + weighted_lms.y;
  valid = yf > PSYCHO29_EPSILON
      && !isnan(yf)
      && !isinf(yf)
      && !any(isnan(weighted_lms))
      && !any(isinf(weighted_lms))
    ? 1u
    : 0u;
  if (valid == 0u) {
    return float3(psycho29_AdaptiveNeutralMB(), 0.f);
  }
  float inverse_yf = rcp(yf);
  return float3(
    weighted_lms.x * inverse_yf,
    weighted_lms.z * inverse_yf,
    yf);
}

float3 psycho29_RelativeLMSFromMBYf(float3 mbyf) {
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  return float3(mbyf.x, 1.f - mbyf.x, mbyf.y) * mbyf.z / weights;
}

float3 psycho29_LogConeFromMBYf(float3 mbyf) {
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  float m_fraction = max(1.f - mbyf.x, PSYCHO29_EPSILON);
  float inverse_m_fraction = rcp(m_fraction);
  return log2(float3(
    max(
      mbyf.x * weights.y * inverse_m_fraction / weights.x,
      PSYCHO29_EPSILON),
    max(
      mbyf.y * weights.y * inverse_m_fraction / weights.z,
      PSYCHO29_EPSILON),
    max(
      m_fraction * mbyf.z / weights.y,
      PSYCHO29_EPSILON)));
}

float3 psycho29_MBYfFromLogCone(float3 log_cone) {
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  float3 q = exp2(log_cone);
  float lm_ratio = (weights.x / weights.y) * q.x;
  float sm_ratio = (weights.z / weights.y) * q.y;
  float denominator = 1.f + lm_ratio;
  float inverse_denominator = rcp(denominator);
  return float3(
    lm_ratio * inverse_denominator,
    sm_ratio * inverse_denominator,
    weights.y * q.z * denominator);
}

float3 psycho29_ApplySignedConeResponseFallback(
  float3 source_relative_lms,
  float response_power) {
  return sign(source_relative_lms) * pow(
    abs(source_relative_lms),
    float3(response_power, response_power, response_power));
}

float3 psycho29_ApplyConeResponsePrestep(
  float3 source_relative_lms,
  float response_power,
  out float3 source_mbyf,
  out float3 response_mbyf,
  out uint valid) {
  float p = max(response_power, PSYCHO29_EPSILON);
  uint source_valid;
  source_mbyf = psycho29_MBYfFromRelativeLMS(
    source_relative_lms,
    source_valid);

  if (abs(p - 1.f) <= PSYCHO29_EPSILON) {
    response_mbyf = source_mbyf;
    valid = source_valid;
    return source_relative_lms;
  }

  if (source_valid != 0u
    && all(source_relative_lms > float3(
      PSYCHO29_EPSILON,
      PSYCHO29_EPSILON,
      PSYCHO29_EPSILON))) {
    response_mbyf = psycho29_MBYfFromLogCone(
      psycho29_LogConeFromMBYf(source_mbyf) * p);
    float3 response_relative_lms = psycho29_RelativeLMSFromMBYf(response_mbyf);
    valid = !any(isnan(response_relative_lms))
        && !any(isinf(response_relative_lms))
      ? 1u
      : 0u;
    return valid != 0u
      ? response_relative_lms
      : float3(0.f, 0.f, 0.f);
  }

  float3 response_relative_lms = psycho29_ApplySignedConeResponseFallback(
    source_relative_lms,
    p);
  uint response_valid;
  response_mbyf = psycho29_MBYfFromRelativeLMS(response_relative_lms, response_valid);
  valid = source_valid != 0u && response_valid != 0u ? 1u : 0u;
  return !any(isnan(response_relative_lms))
      && !any(isinf(response_relative_lms))
    ? response_relative_lms
    : float3(0.f, 0.f, 0.f);
}

float3 psycho29_NormalizedPsychoCoordFromLMS(
  float3 lms,
  float3 peak_lms) {
  float3 safe_peak_lms = max(
    abs(peak_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float3 u = lms / safe_peak_lms;
  return float3(
    (u.x - u.y) * rsqrt(2.f),
    psycho29_YfFromLMS(lms)
      / max(psycho29_YfFromLMS(safe_peak_lms), PSYCHO29_EPSILON),
    (2.f * u.z - u.x - u.y) * rsqrt(6.f));
}

float3 psycho29_LMSFromNormalizedPsychoCoord(
  float3 coord,
  float3 peak_lms) {
  float3 safe_peak_lms = max(
    abs(peak_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float peak_yf = max(psycho29_YfFromLMS(safe_peak_lms), PSYCHO29_EPSILON);
  float alpha_l = renodx::color::macleod_boynton::LMS_WEIGHTS.x
          * safe_peak_lms.x / peak_yf;
  float alpha_m = renodx::color::macleod_boynton::LMS_WEIGHTS.y
          * safe_peak_lms.y / peak_yf;
  float alpha_sum = max(alpha_l + alpha_m, PSYCHO29_EPSILON);
  alpha_l /= alpha_sum;
  alpha_m /= alpha_sum;

  float difference = sqrt(2.f) * coord.x;
  float u_m = coord.y - alpha_l * difference;
  float u_l = coord.y + alpha_m * difference;
  float u_s = 0.5f * (sqrt(6.f) * coord.z + u_l + u_m);
  return float3(u_l, u_m, u_s) * safe_peak_lms;
}

float3 psycho29_OrthonormalConeCoordFromLMS(
  float3 lms,
  float3 peak_lms) {
  float3 u = lms / max(
    abs(peak_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  return float3(
    (u.x - u.y) * rsqrt(2.f),
    (u.x + u.y + u.z) * rsqrt(3.f),
    (2.f * u.z - u.x - u.y) * rsqrt(6.f));
}

float3 psycho29_LMSFromOrthonormalConeCoord(
  float3 coord,
  float3 peak_lms) {
  float common = coord.y * rsqrt(3.f);
  float x_term = coord.x * rsqrt(2.f);
  float z_term = coord.z * rsqrt(6.f);
  return float3(
       common + x_term - z_term,
       common - x_term - z_term,
       common + 2.f * z_term)
     * max(
       abs(peak_lms),
       float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
}

float3 psycho29_MeanA2Response(
  float3 input_lms,
  float3 anchor_in_lms,
  float3 anchor_out_lms,
  float3 peak_lms,
  float response_power,
  float response_h,
  out float response_yf,
  out uint valid) {
  float3 safe_anchor_in = max(
    abs(anchor_in_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float3 safe_anchor_out = max(
    abs(anchor_out_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float3 safe_peak = max(
    abs(peak_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float3 source_q = input_lms / safe_anchor_in;
  float3 source_mbyf;
  float3 response_mbyf;
  uint prestep_valid;
  float3 powered_lms = safe_anchor_out * psycho29_ApplyConeResponsePrestep(
    source_q,
    response_power,
    source_mbyf,
    response_mbyf,
    prestep_valid);

  // G is physically defined on positive cone responses. Signed stress-domain
  // values retain the exact sign-preserving cone response instead of becoming
  // invalid or black.
  valid = all(powered_lms > float3(0.f, 0.f, 0.f))
      && all(safe_peak > safe_anchor_out + PSYCHO29_EPSILON)
      && !any(isnan(source_q))
      && !any(isinf(source_q))
      && !any(isnan(powered_lms))
      && !any(isinf(powered_lms))
    ? 1u
    : 0u;
  if (valid == 0u) {
    response_yf = 0.f;
    return float3(0.f, 0.f, 0.f);
  }

  float3 response_lms = float3(
    psycho29_FiniteEndpoint(
      powered_lms.x,
      safe_anchor_out.x,
      safe_peak.x,
      response_h),
    psycho29_FiniteEndpoint(
      powered_lms.y,
      safe_anchor_out.y,
      safe_peak.y,
      response_h),
    psycho29_FiniteEndpoint(
      powered_lms.z,
      safe_anchor_out.z,
      safe_peak.z,
      response_h));
  valid = !any(isnan(response_lms)) && !any(isinf(response_lms)) ? 1u : 0u;
  if (valid == 0u) {
    response_yf = 0.f;
    return float3(0.f, 0.f, 0.f);
  }

  float3 response_coord = psycho29_NormalizedPsychoCoordFromLMS(
    response_lms,
    safe_peak);
  float2 source_a2 = float2(
    (source_q.x - source_q.y) * rsqrt(2.f),
    (2.f * source_q.z - source_q.x - source_q.y) * rsqrt(6.f));
  float2 response_a2 = response_coord.xz;
  float source_radius2 = dot(source_a2, source_a2);
  float response_radius2 = dot(response_a2, response_a2);

  if (source_radius2 > PSYCHO29_EPSILON2
    && response_radius2 > PSYCHO29_EPSILON2) {
  float2 mean_direction = source_a2 * rsqrt(source_radius2)
              + response_a2 * rsqrt(response_radius2);
  float mean_radius2 = dot(mean_direction, mean_direction);
  if (mean_radius2 > PSYCHO29_EPSILON2) {
    response_coord.xz = mean_direction
              * rsqrt(mean_radius2)
              * sqrt(response_radius2);
  }
  }

  response_yf = response_coord.y;
  float3 raw_ortho = psycho29_OrthonormalConeCoordFromLMS(
    response_lms,
    safe_peak);
  float raw_radius = length(raw_ortho.xz);
  float authored_radius2 = dot(response_coord.xz, response_coord.xz);
  float2 authored_direction = authored_radius2 > PSYCHO29_EPSILON2
    ? response_coord.xz * rsqrt(authored_radius2)
    : (raw_radius > PSYCHO29_EPSILON
      ? raw_ortho.xz / raw_radius
      : float2(1.f, 0.f));
  float3 desired_ortho = float3(
    authored_direction.x * raw_radius,
    raw_ortho.y,
    authored_direction.y * raw_radius);
  valid = !isnan(response_yf)
      && !isinf(response_yf)
      && !any(isnan(desired_ortho))
      && !any(isinf(desired_ortho))
    ? 1u
    : 0u;
  return valid != 0u ? desired_ortho : float3(0.f, 0.f, 0.f);
}

struct Psycho29Exact2DLine {
  float axis;
  float radius;
  float boundary;
};

void psycho29_OrthonormalTargetAxisRadiusCoefficients(
  float2 direction,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out float3 axis_rgb,
  out float3 radius_rgb,
  out uint valid) {
  axis_rgb = mul(
    lms_to_target,
    psycho29_LMSFromOrthonormalConeCoord(
      float3(0.f, 1.f, 0.f),
      peak_lms)) / max(target_rgb_peak, PSYCHO29_EPSILON);
  radius_rgb = mul(
    lms_to_target,
    psycho29_LMSFromOrthonormalConeCoord(
      float3(direction.x, 0.f, direction.y),
      peak_lms)) / max(target_rgb_peak, PSYCHO29_EPSILON);
  valid = !any(isnan(axis_rgb))
      && !any(isinf(axis_rgb))
      && !any(isnan(radius_rgb))
      && !any(isinf(radius_rgb))
    ? 1u
    : 0u;
}

bool psycho29_OrthonormalAxisRadiusFeasible(
  float2 axis_radius,
  float3 axis_rgb,
  float3 radius_rgb) {
  if (axis_radius.y < -PSYCHO29_EPSILON) return false;
  float3 rgb = axis_rgb * axis_radius.x + radius_rgb * axis_radius.y;
  return all(rgb >= float3(
        -PSYCHO29_EPSILON,
        -PSYCHO29_EPSILON,
        -PSYCHO29_EPSILON))
      && all(rgb <= float3(
        1.f + PSYCHO29_EPSILON,
        1.f + PSYCHO29_EPSILON,
        1.f + PSYCHO29_EPSILON));
}

Psycho29Exact2DLine psycho29_OrthonormalConstraintLine(
  int index,
  float3 axis_rgb,
  float3 radius_rgb) {
  Psycho29Exact2DLine constraint;
  if (index == 0) {
    constraint.axis = 0.f;
    constraint.radius = 1.f;
    constraint.boundary = 0.f;
  } else {
    int channel = (index - 1) / 2;
    bool upper = ((index - 1) & 1) != 0;
    constraint.axis = axis_rgb[channel];
    constraint.radius = radius_rgb[channel];
    constraint.boundary = upper ? 1.f : 0.f;
  }
  return constraint;
}

float2 psycho29_OrthonormalYfCoefficients(
  float2 direction,
  float3 peak_lms) {
  float3 safe_peak = max(
    abs(peak_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  float peak_yf = max(psycho29_YfFromLMS(safe_peak), PSYCHO29_EPSILON);
  float alpha_l = renodx::color::macleod_boynton::LMS_WEIGHTS.x
          * safe_peak.x / peak_yf;
  float alpha_m = renodx::color::macleod_boynton::LMS_WEIGHTS.y
          * safe_peak.y / peak_yf;
  float alpha_sum = max(alpha_l + alpha_m, PSYCHO29_EPSILON);
  alpha_l /= alpha_sum;
  alpha_m /= alpha_sum;
  return float2(
    rsqrt(3.f),
    (alpha_l - alpha_m) * direction.x * rsqrt(2.f)
      - direction.y * rsqrt(6.f));
}

bool psycho29_OrthonormalYfCeilingFeasible(
  float2 axis_radius,
  float3 axis_rgb,
  float3 radius_rgb,
  float2 yf_coefficients,
  float response_yf) {
  return psycho29_OrthonormalAxisRadiusFeasible(
        axis_radius,
        axis_rgb,
        radius_rgb)
      && dot(axis_radius, yf_coefficients)
        <= response_yf + PSYCHO29_EPSILON;
}

Psycho29Exact2DLine psycho29_OrthonormalYfCeilingConstraintLine(
  int index,
  float3 axis_rgb,
  float3 radius_rgb,
  float2 yf_coefficients,
  float response_yf) {
  if (index < 7) {
    return psycho29_OrthonormalConstraintLine(
      index,
      axis_rgb,
      radius_rgb);
  }
  Psycho29Exact2DLine constraint;
  constraint.axis = yf_coefficients.x;
  constraint.radius = yf_coefficients.y;
  constraint.boundary = response_yf;
  return constraint;
}

void psycho29_OrthonormalYfCeilingConsiderCandidate(
  float2 candidate,
  float2 desired,
  float3 axis_rgb,
  float3 radius_rgb,
  float2 yf_coefficients,
  float response_yf,
  inout float best_cost,
  inout float2 best_axis_radius) {
  if (!psycho29_OrthonormalYfCeilingFeasible(
        candidate,
        axis_rgb,
        radius_rgb,
        yf_coefficients,
        response_yf)) {
    return;
  }
  float2 delta = candidate - desired;
  float cost = dot(delta, delta);
  if (cost < best_cost) {
    best_cost = cost;
    best_axis_radius = candidate;
  }
}

float3 psycho29_OrthonormalYfCeilingSolve(
  float3 desired_coord,
  float response_yf,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out uint valid) {
  valid = !any(isnan(desired_coord))
      && !any(isinf(desired_coord))
      && !isnan(response_yf)
      && !isinf(response_yf)
    ? 1u
    : 0u;
  if (valid == 0u) return float3(0.f, 0.f, 0.f);

  float desired_radius2 = dot(desired_coord.xz, desired_coord.xz);
  float desired_radius = sqrt(max(desired_radius2, 0.f));
  float2 direction = desired_radius2 > PSYCHO29_EPSILON2
    ? desired_coord.xz * rsqrt(desired_radius2)
    : float2(1.f, 0.f);
  float2 desired_axis_radius = float2(desired_coord.y, desired_radius);

  float3 axis_rgb;
  float3 radius_rgb;
  psycho29_OrthonormalTargetAxisRadiusCoefficients(
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    axis_rgb,
    radius_rgb,
    valid);
  if (valid == 0u) return float3(0.f, 0.f, 0.f);

  float2 yf_coefficients = psycho29_OrthonormalYfCoefficients(
    direction,
    peak_lms);
  if (psycho29_OrthonormalYfCeilingFeasible(
        desired_axis_radius,
        axis_rgb,
        radius_rgb,
        yf_coefficients,
        response_yf)) {
    return desired_coord;
  }

  float2 best_axis_radius = float2(0.f, 0.f);
  float2 initial_delta = best_axis_radius - desired_axis_radius;
  float best_cost = dot(initial_delta, initial_delta);
  [loop]
  for (int i = 0; i < 8; ++i) {
    Psycho29Exact2DLine line_i = psycho29_OrthonormalYfCeilingConstraintLine(
      i,
      axis_rgb,
      radius_rgb,
      yf_coefficients,
      response_yf);
    float denominator = line_i.axis * line_i.axis
                      + line_i.radius * line_i.radius;
    if (denominator > PSYCHO29_EPSILON) {
      float error = line_i.axis * desired_axis_radius.x
                  + line_i.radius * desired_axis_radius.y
                  - line_i.boundary;
      float2 candidate = desired_axis_radius
        - (error / denominator) * float2(line_i.axis, line_i.radius);
      psycho29_OrthonormalYfCeilingConsiderCandidate(
        candidate,
        desired_axis_radius,
        axis_rgb,
        radius_rgb,
        yf_coefficients,
        response_yf,
        best_cost,
        best_axis_radius);
    }

    [loop]
    for (int j = i + 1; j < 8; ++j) {
      Psycho29Exact2DLine line_j = psycho29_OrthonormalYfCeilingConstraintLine(
        j,
        axis_rgb,
        radius_rgb,
        yf_coefficients,
        response_yf);
      float determinant = line_i.axis * line_j.radius
                        - line_j.axis * line_i.radius;
      if (abs(determinant) <= PSYCHO29_EPSILON) continue;
      float2 candidate = float2(
        (line_i.boundary * line_j.radius
          - line_j.boundary * line_i.radius) / determinant,
        (line_i.axis * line_j.boundary
          - line_j.axis * line_i.boundary) / determinant);
      psycho29_OrthonormalYfCeilingConsiderCandidate(
        candidate,
        desired_axis_radius,
        axis_rgb,
        radius_rgb,
        yf_coefficients,
        response_yf,
        best_cost,
        best_axis_radius);
    }
  }

  float3 solved_coord = float3(
    direction.x * max(best_axis_radius.y, 0.f),
    best_axis_radius.x,
    direction.y * max(best_axis_radius.y, 0.f));
  valid = !any(isnan(solved_coord)) && !any(isinf(solved_coord)) ? 1u : 0u;
  return valid != 0u ? solved_coord : float3(0.f, 0.f, 0.f);
}

void psycho29_TargetARCoefficients(
  float2 direction,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out float3 a_rgb,
  out float3 rho_rgb) {
  a_rgb = mul(
    lms_to_target,
    psycho29_LMSFromNormalizedPsychoCoord(
      float3(0.f, 1.f, 0.f),
      peak_lms)) / max(target_rgb_peak, PSYCHO29_EPSILON);
  rho_rgb = mul(
    lms_to_target,
    psycho29_LMSFromNormalizedPsychoCoord(
      float3(direction.x, 0.f, direction.y),
      peak_lms)) / max(target_rgb_peak, PSYCHO29_EPSILON);
}

float psycho29_ExactTargetSupportRadius(
  float normalized_yf,
  float2 direction,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out uint valid) {
  float3 a_rgb;
  float3 rho_rgb;
  psycho29_TargetARCoefficients(
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    a_rgb,
    rho_rgb);
  float3 origin = a_rgb * saturate(normalized_yf);
  float support = PSYCHO29_LARGE_SUPPORT;
  [unroll]
  for (int channel = 0; channel < 3; ++channel) {
    float candidate = PSYCHO29_LARGE_SUPPORT;
    if (rho_rgb[channel] > PSYCHO29_EPSILON) {
      candidate = (1.f - origin[channel]) / rho_rgb[channel];
    } else if (rho_rgb[channel] < -PSYCHO29_EPSILON) {
      candidate = -origin[channel] / rho_rgb[channel];
    }
    if (candidate >= 0.f) support = min(support, candidate);
  }
  valid = support >= 0.f
      && support < PSYCHO29_LARGE_SUPPORT
      && !isnan(support)
      && !isinf(support)
      && !any(isnan(origin))
      && !any(isinf(origin))
    ? 1u
    : 0u;
  return valid != 0u ? support : 0.f;
}

void psycho29_NeutwoSupportScales(
  float2 direction,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out float k_black,
  out float k_white,
  out uint valid) {
  float3 a_rgb;
  float3 rho_rgb;
  psycho29_TargetARCoefficients(
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    a_rgb,
    rho_rgb);
  float3 smooth_abs = sqrt(
    rho_rgb * rho_rgb
    + float3(PSYCHO29_EPSILON2, PSYCHO29_EPSILON2, PSYCHO29_EPSILON2));
  k_white = rcp(max(length(0.5f * (smooth_abs + rho_rgb)), PSYCHO29_EPSILON));
  k_black = rcp(max(length(0.5f * (smooth_abs - rho_rgb)), PSYCHO29_EPSILON));
  valid = !any(isnan(a_rgb))
      && !any(isinf(a_rgb))
      && !any(isnan(rho_rgb))
      && !any(isinf(rho_rgb))
      && k_black > 0.f
      && k_white > 0.f
      && !isnan(k_black)
      && !isinf(k_black)
      && !isnan(k_white)
      && !isinf(k_white)
    ? 1u
    : 0u;
}

float psycho29_LqNorm(float3 values, float q) {
  float scale = max(max(values.x, values.y), values.z);
  if (!(scale > 0.f)) return 0.f;
  if (q >= PSYCHO29_INFINITY_SUPPORT_Q) return scale;
  float3 normalized = values / scale;
  float3 powers = pow(normalized, float3(q, q, q));
  return scale * pow(max(powers.x + powers.y + powers.z, PSYCHO29_EPSILON), rcp(q));
}

float psycho29_FaceSupportRatio(
  float normalized_yf,
  float3 black_pressure,
  float3 white_pressure,
  float q) {
  float3 terms_black = black_pressure / max(normalized_yf, PSYCHO29_EPSILON);
  float3 terms_white = white_pressure / max(1.f - normalized_yf, PSYCHO29_EPSILON);
  float scale = max(
    max(max(terms_black.x, terms_black.y), terms_black.z),
    max(max(terms_white.x, terms_white.y), terms_white.z));
  if (!(scale > 0.f)) return 1.f;
  if (q >= PSYCHO29_INFINITY_SUPPORT_Q) return 1.f;
  float3 powers_black = pow(terms_black / scale, float3(q, q, q));
  float3 powers_white = pow(terms_white / scale, float3(q, q, q));
  return pow(
    max(
      powers_black.x + powers_black.y + powers_black.z
        + powers_white.x + powers_white.y + powers_white.z,
      PSYCHO29_EPSILON),
    -rcp(q));
}

float psycho29_PerHueSupportQ(
  float3 black_pressure,
  float3 white_pressure,
  float face_gap) {
  float target_ratio = 1.f - clamp(face_gap, 0.0001f, 0.5f);
  float required_q = PSYCHO29_MIN_SUPPORT_Q;
  [unroll]
  for (int candidate_index = 0; candidate_index < 10; ++candidate_index) {
    float normalized_yf = 0.5f;
    if (candidate_index > 0) {
      int crossing_index = candidate_index - 1;
      float black = black_pressure[crossing_index / 3];
      float white = white_pressure[crossing_index % 3];
      float denominator = black + white;
      if (!(denominator > PSYCHO29_EPSILON)) continue;
      normalized_yf = black / denominator;
    }
    if (!(normalized_yf > 0.f && normalized_yf < 1.f)
        || psycho29_FaceSupportRatio(
          normalized_yf,
          black_pressure,
          white_pressure,
          PSYCHO29_MIN_SUPPORT_Q) >= target_ratio) {
      continue;
    }

    float lo = PSYCHO29_MIN_SUPPORT_Q;
    float hi = PSYCHO29_MAX_SUPPORT_Q;
    if (psycho29_FaceSupportRatio(
        normalized_yf,
        black_pressure,
        white_pressure,
        hi) < target_ratio) {
      required_q = hi;
      continue;
    }
    [unroll]
    for (int i = 0; i < PSYCHO29_DYNAMIC_Q_REFINE_STEPS; ++i) {
      float mid = 0.5f * (lo + hi);
      if (psycho29_FaceSupportRatio(
          normalized_yf,
          black_pressure,
          white_pressure,
          mid) >= target_ratio) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    required_q = max(required_q, hi);
  }
  return required_q;
}

void psycho29_LqSupportScales(
  float2 direction,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  float fixed_q,
  float dynamic_face_gap,
  float dynamic_mix,
  float generalized_mix,
  out float q,
  out float k_black,
  out float k_white,
  out uint valid) {
  float dynamic_weight = saturate(dynamic_mix);
  float generalized_weight = saturate(generalized_mix);
  q = lerp(
    PSYCHO29_MIN_SUPPORT_Q,
    clamp(fixed_q, PSYCHO29_MIN_SUPPORT_Q, PSYCHO29_MAX_SUPPORT_Q),
    generalized_weight);
  if (generalized_weight <= 0.f) {
    psycho29_NeutwoSupportScales(
      direction,
      peak_lms,
      lms_to_target,
      target_rgb_peak,
      k_black,
      k_white,
      valid);
    return;
  }

  float3 a_rgb;
  float3 rho_rgb;
  psycho29_TargetARCoefficients(
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    a_rgb,
    rho_rgb);
  float3 smooth_abs = sqrt(
    rho_rgb * rho_rgb
      + float3(PSYCHO29_EPSILON2, PSYCHO29_EPSILON2, PSYCHO29_EPSILON2));
  float3 white_pressure = max(
    0.5f * (smooth_abs + rho_rgb),
    float3(0.f, 0.f, 0.f));
  float3 black_pressure = max(
    0.5f * (smooth_abs - rho_rgb),
    float3(0.f, 0.f, 0.f));
  if (dynamic_weight > 0.f) {
    q = lerp(
      q,
      lerp(
        PSYCHO29_MIN_SUPPORT_Q,
        psycho29_PerHueSupportQ(
          black_pressure,
          white_pressure,
          dynamic_face_gap),
        generalized_weight),
      dynamic_weight);
  }
  if (q >= PSYCHO29_INFINITY_SUPPORT_Q) {
    white_pressure = max(rho_rgb, float3(0.f, 0.f, 0.f));
    black_pressure = max(-rho_rgb, float3(0.f, 0.f, 0.f));
  }
  k_white = rcp(max(psycho29_LqNorm(white_pressure, q), PSYCHO29_EPSILON));
  k_black = rcp(max(psycho29_LqNorm(black_pressure, q), PSYCHO29_EPSILON));
  valid = !any(isnan(a_rgb))
      && !any(isinf(a_rgb))
      && !any(isnan(rho_rgb))
      && !any(isinf(rho_rgb))
      && q >= PSYCHO29_MIN_SUPPORT_Q
      && !isnan(q)
      && !isinf(q)
      && k_black > 0.f
      && k_white > 0.f
      && !isnan(k_black)
      && !isinf(k_black)
      && !isnan(k_white)
      && !isinf(k_white)
    ? 1u
    : 0u;
}

float psycho29_NeutwoSupportRadius(
  float normalized_yf,
  float k_black,
  float k_white) {
  float black_support = k_black * saturate(normalized_yf);
  float white_support = k_white * (1.f - saturate(normalized_yf));
  return black_support > 0.f && white_support > 0.f
    ? renodx::tonemap::Neutwo(black_support, white_support)
    : 0.f;
}

float psycho29_LqSupportRadius(
  float normalized_yf,
  float k_black,
  float k_white,
  float q) {
  float black_support = k_black * saturate(normalized_yf);
  float white_support = k_white * (1.f - saturate(normalized_yf));
  if (!(black_support > 0.f) || !(white_support > 0.f)) return 0.f;
  if (q >= PSYCHO29_INFINITY_SUPPORT_Q) {
    return min(black_support, white_support);
  }
  if (abs(q - 2.f) <= PSYCHO29_EPSILON) {
    return renodx::tonemap::Neutwo(black_support, white_support);
  }
  float inverse_black = rcp(black_support);
  float inverse_white = rcp(white_support);
  float scale = max(inverse_black, inverse_white);
  float sum = pow(inverse_black / scale, q) + pow(inverse_white / scale, q);
  return rcp(scale * pow(max(sum, PSYCHO29_EPSILON), rcp(q)));
}

float psycho29_EvaluateYfCandidate(
  float candidate_yf,
  float desired_c0,
  float desired_rho,
  float2 yf_coefficients,
  float k_black,
  float k_white,
  float q,
  out float candidate_c0,
  out float candidate_rho) {
  float A = saturate(candidate_yf);
  float max_rho = psycho29_LqSupportRadius(A, k_black, k_white, q);
  float safe_axis = renodx::math::CopySign(
    max(abs(yf_coefficients.x), PSYCHO29_EPSILON),
    yf_coefficients.x);
  float inverse_axis = rcp(safe_axis);
  float k = yf_coefficients.y * inverse_axis;
  float offset = A * inverse_axis - desired_c0;
  candidate_rho = clamp(
    (k * offset + desired_rho) / (k * k + 1.f),
    0.f,
    max_rho);
  candidate_c0 = (A - yf_coefficients.y * candidate_rho) * inverse_axis;
  float delta_c0 = candidate_c0 - desired_c0;
  float delta_rho = candidate_rho - desired_rho;
  return delta_c0 * delta_c0 + delta_rho * delta_rho;
}

float3 psycho29_LqYfCeilingSolve(
  float3 desired_coord,
  float response_yf,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  float fixed_q,
  float dynamic_face_gap,
  float dynamic_mix,
  float generalized_mix,
  out uint valid) {
  valid = !any(isnan(desired_coord))
      && !any(isinf(desired_coord))
      && !isnan(response_yf)
      && !isinf(response_yf)
    ? 1u
    : 0u;
  if (valid == 0u) return float3(0.f, 0.f, 0.f);

  float desired_rho2 = dot(desired_coord.xz, desired_coord.xz);
  float desired_rho = sqrt(max(desired_rho2, 0.f));
  float2 direction = desired_rho2 > PSYCHO29_EPSILON2
    ? desired_coord.xz * rsqrt(desired_rho2)
    : float2(1.f, 0.f);
  float2 yf_coefficients = psycho29_OrthonormalYfCoefficients(
    direction,
    peak_lms);
  float k_black;
  float k_white;
  float q;
  uint support_valid;
  psycho29_LqSupportScales(
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    fixed_q,
    dynamic_face_gap,
    dynamic_mix,
    generalized_mix,
    q,
    k_black,
    k_white,
    support_valid);
  if (support_valid == 0u) {
    valid = 0u;
    return float3(0.f, 0.f, 0.f);
  }

  float max_a = saturate(response_yf);
  float best_cost = 3.402823466e+38f;
  float best_c0 = 0.f;
  float best_rho = 0.f;
  int best_index = 0;
  [loop]
  for (int i = 0; i <= PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS; ++i) {
  float candidate_c0;
  float candidate_rho;
  float cost = psycho29_EvaluateYfCandidate(
    max_a * ((float)i / (float)PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS),
    desired_coord.y,
    desired_rho,
    yf_coefficients,
    k_black,
    k_white,
    q,
    candidate_c0,
    candidate_rho);
  if (cost < best_cost) {
    best_cost = cost;
    best_c0 = candidate_c0;
    best_rho = candidate_rho;
    best_index = i;
  }
  }

  static const float GOLDEN = 0.6180339887498948f;
  float lo = max_a * (
    (float)max(best_index - 1, 0)
    / (float)PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS);
  float hi = max_a * (
    (float)min(best_index + 1, PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS)
    / (float)PSYCHO29_NEUTWO_SUPPORT_SCAN_STEPS);
  float x1 = hi - GOLDEN * (hi - lo);
  float x2 = lo + GOLDEN * (hi - lo);
  float c01;
  float rho1;
  float f1 = psycho29_EvaluateYfCandidate(
    x1,
    desired_coord.y,
    desired_rho,
    yf_coefficients,
    k_black,
    k_white,
    q,
    c01,
    rho1);
  float c02;
  float rho2;
  float f2 = psycho29_EvaluateYfCandidate(
    x2,
    desired_coord.y,
    desired_rho,
    yf_coefficients,
    k_black,
    k_white,
    q,
    c02,
    rho2);

  [unroll]
  for (int iteration = 0;
     iteration < PSYCHO29_NEUTWO_SUPPORT_REFINE_STEPS;
     ++iteration) {
  if (f1 > f2) {
    lo = x1;
    x1 = x2;
    f1 = f2;
    c01 = c02;
    rho1 = rho2;
    x2 = lo + GOLDEN * (hi - lo);
    f2 = psycho29_EvaluateYfCandidate(
      x2,
      desired_coord.y,
      desired_rho,
      yf_coefficients,
      k_black,
      k_white,
      q,
      c02,
      rho2);
  } else {
    hi = x2;
    x2 = x1;
    f2 = f1;
    c02 = c01;
    rho2 = rho1;
    x1 = hi - GOLDEN * (hi - lo);
    f1 = psycho29_EvaluateYfCandidate(
      x1,
      desired_coord.y,
      desired_rho,
      yf_coefficients,
      k_black,
      k_white,
      q,
      c01,
      rho1);
  }
  }

  if (f1 < f2) {
  best_c0 = c01;
  best_rho = rho1;
  } else {
  best_c0 = c02;
  best_rho = rho2;
  }
  float3 solved_coord = float3(
    direction.x * max(best_rho, 0.f),
    best_c0,
    direction.y * max(best_rho, 0.f));
  valid = !any(isnan(solved_coord)) && !any(isinf(solved_coord)) ? 1u : 0u;
  return valid != 0u ? solved_coord : float3(0.f, 0.f, 0.f);
}

float3 psycho29_NeutwoYfCeilingSolve(
  float3 desired_coord,
  float response_yf,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  out uint valid) {
  return psycho29_LqYfCeilingSolve(
    desired_coord,
    response_yf,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    2.f,
    0.01f,
    0.f,
    0.f,
    valid);
}

float2 psycho29_LinearA2Chroma(
  float3 lms,
  float3 safe_anchor_lms) {
  float3 q = lms / safe_anchor_lms;
  return float2(
    (q.x - q.y) * rsqrt(2.f),
    (2.f * q.z - q.x - q.y) * rsqrt(6.f));
}

float3 psycho29_LMSFromLinearA2Chroma(
  float2 chroma,
  float physical_yf,
  float3 safe_anchor_lms) {
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  float difference = sqrt(2.f) * chroma.x;
  float a_l = weights.x * safe_anchor_lms.x;
  float a_m = weights.y * safe_anchor_lms.y;
  float q_m = renodx::math::DivideSafe(
    physical_yf - a_l * difference,
    a_l + a_m,
    0.f);
  float q_l = q_m + difference;
  float q_s = 0.5f * (sqrt(6.f) * chroma.y + q_l + q_m);
  return float3(q_l, q_m, q_s) * safe_anchor_lms;
}

bool psycho29_LinearA2InsideTarget(
  float2 direction,
  float magnitude,
  float physical_yf,
  float3 safe_anchor_lms,
  float3x3 lms_to_target,
  float target_rgb_peak) {
  float3 target_rgb = mul(
    lms_to_target,
    psycho29_LMSFromLinearA2Chroma(
      direction * magnitude,
      physical_yf,
      safe_anchor_lms));
  return !any(isnan(target_rgb))
      && !any(isinf(target_rgb))
      && all(target_rgb >= float3(-PSYCHO29_EPSILON, -PSYCHO29_EPSILON, -PSYCHO29_EPSILON))
      && all(target_rgb <= float3(
        target_rgb_peak + PSYCHO29_EPSILON,
        target_rgb_peak + PSYCHO29_EPSILON,
        target_rgb_peak + PSYCHO29_EPSILON));
}

float psycho29_LinearA2TargetSupport(
  float2 direction,
  float clip_magnitude,
  float physical_yf,
  float3 safe_anchor_lms,
  float3x3 lms_to_target,
  float target_rgb_peak) {
  if (!(clip_magnitude > PSYCHO29_EPSILON)) return 0.f;

  float previous = 0.f;
  float lower = 0.f;
  float upper = clip_magnitude;
  bool found_exit = false;
  [loop]
  for (int i = 1; i <= 32; ++i) {
    float candidate = clip_magnitude * ((float)i / 32.f);
    if (!psycho29_LinearA2InsideTarget(
          direction,
          candidate,
          physical_yf,
          safe_anchor_lms,
          lms_to_target,
          target_rgb_peak)) {
      lower = previous;
      upper = candidate;
      found_exit = true;
      break;
    }
    previous = candidate;
  }
  if (!found_exit) return clip_magnitude;

  [loop]
  for (int i = 0; i < 20; ++i) {
    float midpoint = 0.5f * (lower + upper);
    if (psycho29_LinearA2InsideTarget(
          direction,
          midpoint,
          physical_yf,
          safe_anchor_lms,
          lms_to_target,
          target_rgb_peak)) {
      lower = midpoint;
    } else {
      upper = midpoint;
    }
  }
  return max(lower, 0.f);
}

float psycho29_Cross2(float2 a, float2 b) {
  return a.x * b.y - a.y * b.x;
}

float psycho29_RaySegmentRadius(
  float2 origin,
  float2 direction,
  float2 a,
  float2 b) {
  float2 edge = b - a;
  float denominator = psycho29_Cross2(direction, edge);
  if (abs(denominator) <= PSYCHO29_EPSILON) return PSYCHO29_LARGE_SUPPORT;
  float2 ao = a - origin;
  float t = psycho29_Cross2(ao, edge) / denominator;
  float u = psycho29_Cross2(ao, direction) / denominator;
  return t >= 0.f && u >= 0.f && u <= 1.f ? t : PSYCHO29_LARGE_SUPPORT;
}

float3x3 psycho29_SourceGamutToLMSMatrix(int source_gamut) {
  if (source_gamut == PSYCHO29_SOURCE_GAMUT_BT2020) {
    return PSYCHO29_BT2020_TO_LMS_MAT;
  }
  if (source_gamut == PSYCHO29_SOURCE_GAMUT_AP1) {
    return PSYCHO29_AP1_TO_LMS_MAT;
  }
  if (source_gamut == PSYCHO29_SOURCE_GAMUT_AP0) {
    return PSYCHO29_AP0_TO_LMS_MAT;
  }
  return PSYCHO29_BT709_TO_LMS_MAT;
}

float psycho29_SourceGamutRadius(
  float2 direction,
  float3 safe_anchor_lms,
  int source_gamut,
  out uint valid) {
  float3x3 source_to_lms = psycho29_SourceGamutToLMSMatrix(source_gamut);
  float2 vertices[3];
  valid = 1u;
  [unroll]
  for (int channel = 0; channel < 3; ++channel) {
    uint primary_valid;
    vertices[channel] = psycho29_MBYfFromRelativeLMS(
      psycho29_AnchorSourceEnergyToYf(mul(
        PSYCHO29_LMS_TO_BT709_MAT,
        float3(
          source_to_lms[0][channel],
          source_to_lms[1][channel],
          source_to_lms[2][channel]))) / safe_anchor_lms,
      primary_valid).xy;
    valid = valid != 0u && primary_valid != 0u ? 1u : 0u;
  }
  if (valid == 0u) return 0.f;

  float2 neutral_mb = psycho29_AdaptiveNeutralMB();
  float radius = min(
    psycho29_RaySegmentRadius(
      neutral_mb,
      direction,
      vertices[0],
      vertices[1]),
    min(
      psycho29_RaySegmentRadius(
        neutral_mb,
        direction,
        vertices[1],
        vertices[2]),
      psycho29_RaySegmentRadius(
        neutral_mb,
        direction,
        vertices[2],
        vertices[0])));
  valid = radius > PSYCHO29_EPSILON
      && radius < PSYCHO29_LARGE_SUPPORT
      && !isnan(radius)
      && !isinf(radius)
    ? 1u
    : 0u;
  return valid != 0u ? radius : 0.f;
}

// Estimate the post-response source support on the current pre-response
// adaptive-MB hue ray. This passes the selected source-gamut boundary through
// the same purity, cone response, finite-G, and Mean-A2 frontend as the sample.
// It is a per-pixel approximation to the full fixed-(Yf, ACC hue) source hull.
float psycho29_TransformedSourceClipRadius(
  float3 source_lms,
  float purity_delta,
  float3 anchor_in_lms,
  float3 anchor_out_lms,
  float3 peak_lms,
  float response_power,
  float response_h,
  int source_gamut,
  out uint valid) {
  float3 safe_anchor_lms = max(
    abs(anchor_in_lms),
    float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON));
  uint source_valid;
  float3 source_mbyf = psycho29_MBYfFromRelativeLMS(
    source_lms / safe_anchor_lms,
    source_valid);
  float2 neutral_mb = psycho29_AdaptiveNeutralMB();
  float2 source_offset = source_mbyf.xy - neutral_mb;
  float source_radius2 = dot(source_offset, source_offset);
  valid = source_valid != 0u
      && source_mbyf.z > PSYCHO29_EPSILON
      && !isnan(source_radius2)
      && !isinf(source_radius2)
    ? 1u
    : 0u;
  if (valid == 0u) return 0.f;
  if (!(source_radius2 > PSYCHO29_EPSILON2)) return 0.f;

  float2 source_direction = source_offset * rsqrt(source_radius2);
  float source_boundary_radius = psycho29_SourceGamutRadius(
    source_direction,
    safe_anchor_lms,
    source_gamut,
    valid);
  if (valid == 0u) return 0.f;

  float3 boundary_lms = psycho29_LMSFromPhysicalYfMB(
    psycho29_YfFromLMS(source_lms),
    neutral_mb + source_direction * source_boundary_radius,
    safe_anchor_lms);
  boundary_lms = max(
    boundary_lms,
    safe_anchor_lms * 1e-12f);
  boundary_lms = psycho29_ApplyAdaptiveMBPurity(
    boundary_lms,
    anchor_in_lms,
    purity_delta);
  float unused_boundary_yf;
  float3 boundary_coord = psycho29_MeanA2Response(
    boundary_lms,
    anchor_in_lms,
    anchor_out_lms,
    peak_lms,
    response_power,
    response_h,
    unused_boundary_yf,
    valid);
  float source_clip_radius = length(boundary_coord.xz);
  valid = valid != 0u
      && source_clip_radius > PSYCHO29_EPSILON
      && !isnan(source_clip_radius)
      && !isinf(source_clip_radius)
    ? 1u
    : 0u;
  return valid != 0u ? source_clip_radius : 0.f;
}

float psycho29_TransformedSourceClipLinearA2Magnitude(
  float2 source_mb,
  float response_power,
  float3 response_anchor_ratio,
  float physical_yf,
  float3 safe_anchor_lms) {
  float2 neutral_mb = psycho29_AdaptiveNeutralMB();
  float2 source_offset = source_mb - neutral_mb;
  float source_radius2 = dot(source_offset, source_offset);
  if (!(source_radius2 > PSYCHO29_EPSILON2)) return 0.f;

  float2 vertices[3];
  [unroll]
  for (int channel = 0; channel < 3; ++channel) {
    float3 primary_lms = float3(
      PSYCHO29_BT709_TO_LMS_MAT[0][channel],
      PSYCHO29_BT709_TO_LMS_MAT[1][channel],
      PSYCHO29_BT709_TO_LMS_MAT[2][channel]);
    uint primary_valid;
    vertices[channel] = psycho29_MBYfFromRelativeLMS(
      primary_lms / safe_anchor_lms,
      primary_valid).xy;
  }
  float2 source_direction = source_offset * rsqrt(source_radius2);
  float source_boundary_radius = min(
    psycho29_RaySegmentRadius(neutral_mb, source_direction, vertices[0], vertices[1]),
    min(
      psycho29_RaySegmentRadius(neutral_mb, source_direction, vertices[1], vertices[2]),
      psycho29_RaySegmentRadius(neutral_mb, source_direction, vertices[2], vertices[0])));
  if (!(source_boundary_radius < PSYCHO29_LARGE_SUPPORT)) return 0.f;

  float2 boundary_mb = neutral_mb + source_direction * max(source_boundary_radius, 0.f);
  const float3 weights = renodx::color::macleod_boynton::LMS_WEIGHTS;
  float m_fraction = 1.f - boundary_mb.x;
  if (!(boundary_mb.x > PSYCHO29_EPSILON)
      || !(m_fraction > PSYCHO29_EPSILON)
      || !(boundary_mb.y > PSYCHO29_EPSILON)) return 0.f;
  float inverse_m_fraction = rcp(m_fraction);
  float2 response_ratio = exp2(
    log2(max(
      float2(
        boundary_mb.x * weights.y * inverse_m_fraction / weights.x,
        boundary_mb.y * weights.y * inverse_m_fraction / weights.z),
      float2(PSYCHO29_EPSILON, PSYCHO29_EPSILON))) * response_power);
  float safe_anchor_m = max(abs(response_anchor_ratio.y), PSYCHO29_EPSILON);
  response_ratio *= float2(
    response_anchor_ratio.x / safe_anchor_m,
    response_anchor_ratio.z / safe_anchor_m);
  float lm_ratio = (weights.x / weights.y) * response_ratio.x;
  float sm_ratio = (weights.z / weights.y) * response_ratio.y;
  float inverse_denominator = rcp(1.f + lm_ratio);
  float2 response_boundary_mb = float2(
    lm_ratio * inverse_denominator,
    sm_ratio * inverse_denominator);
  float3 boundary_lms = psycho29_LMSFromPhysicalYfMB(
    physical_yf,
    response_boundary_mb,
    safe_anchor_lms);
  return length(psycho29_LinearA2Chroma(boundary_lms, safe_anchor_lms));
}

float psycho29_NeutwoWithClip(
  float x,
  float peak,
  float clip,
  float h) {
  x = max(x, 0.f);
  peak = max(peak, 0.f);
  if (!(peak > PSYCHO29_EPSILON)) return 0.f;
  clip = max(clip, peak);
  if (clip <= peak * (1.f + PSYCHO29_EPSILON)) return min(x, peak);
  h = max(h, PSYCHO29_MIN_COMPRESSION_POWER);
  float q = saturate(x / clip);
  float k = saturate(peak / clip);
  float qh = pow(max(q, 0.f), h);
  float kh = max(pow(max(k, PSYCHO29_EPSILON), h), 1e-37f);
  float denominator = pow(
    max(qh * (1.f - kh) + kh, 1e-37f),
    rcp(h));
  return peak * q / max(denominator, PSYCHO29_EPSILON);
}

float3 psycho29_ApplySourceAwareness(
  float3 desired_coord,
  float3 source_lms,
  float purity_delta,
  float3 anchor_in_lms,
  float3 anchor_out_lms,
  float3 peak_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  float response_power,
  float response_h,
  int source_gamut,
  float source_awareness,
  out uint valid) {
  valid = !any(isnan(desired_coord)) && !any(isinf(desired_coord)) ? 1u : 0u;
  if (valid == 0u || !(source_awareness > 0.f)) return desired_coord;

  float desired_radius2 = dot(desired_coord.xz, desired_coord.xz);
  if (!(desired_radius2 > PSYCHO29_EPSILON2)) return desired_coord;
  float desired_radius = sqrt(desired_radius2);
  float2 direction = desired_coord.xz / desired_radius;
  float3 desired_lms = psycho29_LMSFromOrthonormalConeCoord(
    desired_coord,
    peak_lms);
  float normalized_yf = psycho29_NormalizedPsychoCoordFromLMS(
    desired_lms,
    peak_lms).y;

  float target_peak_radius = psycho29_ExactTargetSupportRadius(
    normalized_yf,
    direction,
    peak_lms,
    lms_to_target,
    target_rgb_peak,
    valid);
  if (valid == 0u || !(target_peak_radius > PSYCHO29_EPSILON)) {
    valid = 1u;
    return desired_coord;
  }
  float source_clip_radius = psycho29_TransformedSourceClipRadius(
    source_lms,
    purity_delta,
    anchor_in_lms,
    anchor_out_lms,
    peak_lms,
    response_power,
    response_h,
    source_gamut,
    valid);
  if (valid == 0u) {
    valid = 1u;
    return desired_coord;
  }

  float source_clip_ratio = source_clip_radius / target_peak_radius;
  if (!(source_clip_ratio > 1.f + PSYCHO29_EPSILON)) {
    return desired_coord;
  }
  float mapped_radius = target_peak_radius * psycho29_NeutwoWithClip(
    desired_radius / target_peak_radius,
    1.f,
    source_clip_ratio,
    response_h);
  float selected_radius = lerp(
    desired_radius,
    mapped_radius,
    saturate(source_awareness));
  float3 selected_lms = psycho29_LMSFromNormalizedPsychoCoord(
    float3(
      direction.x * selected_radius,
      normalized_yf,
      direction.y * selected_radius),
    peak_lms);
  float3 selected_coord = psycho29_OrthonormalConeCoordFromLMS(
    selected_lms,
    peak_lms);
  valid = !any(isnan(selected_coord)) && !any(isinf(selected_coord)) ? 1u : 0u;
  return valid != 0u ? selected_coord : desired_coord;
}

float3 psycho29_LinearA2Fallback(
  float3 input_lms,
  float3 anchor_in_lms,
  float3 anchor_out_lms,
  float3x3 lms_to_target,
  float target_rgb_peak,
  float response_power,
  float response_h,
  float target_compression_strength) {
  float3 safe_anchor_in_lms = renodx::math::CopySign(
    max(abs(anchor_in_lms), float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON)),
    anchor_in_lms);
  float3 safe_anchor_out_lms = renodx::math::CopySign(
    max(abs(anchor_out_lms), float3(PSYCHO29_EPSILON, PSYCHO29_EPSILON, PSYCHO29_EPSILON)),
    anchor_out_lms);
  float3 source_q = input_lms / safe_anchor_in_lms;
  float3 unused_source_mbyf;
  float3 unused_response_mbyf;
  uint unused_mb_valid;
  float3 response_lms = safe_anchor_out_lms * psycho29_ApplyConeResponsePrestep(
    source_q,
    max(response_power, PSYCHO29_EPSILON),
    unused_source_mbyf,
    unused_response_mbyf,
    unused_mb_valid);

  float2 source_chroma = psycho29_LinearA2Chroma(input_lms, safe_anchor_in_lms);
  float2 response_chroma = psycho29_LinearA2Chroma(response_lms, safe_anchor_in_lms);
  float source_radius2 = dot(source_chroma, source_chroma);
  float response_radius2 = dot(response_chroma, response_chroma);
  float3 authored_lms = response_lms;
  if (source_radius2 > PSYCHO29_EPSILON2 && response_radius2 > PSYCHO29_EPSILON2) {
    float2 midpoint = source_chroma * rsqrt(source_radius2)
                    + response_chroma * rsqrt(response_radius2);
    float midpoint_length2 = dot(midpoint, midpoint);
    if (midpoint_length2 > PSYCHO29_EPSILON2) {
      authored_lms = psycho29_LMSFromLinearA2Chroma(
        midpoint * rsqrt(midpoint_length2) * sqrt(response_radius2),
        max(psycho29_YfFromLMS(response_lms), 0.f),
        safe_anchor_in_lms);
    }
  }

  float neutral_yf_limit = psycho29_TargetNeutralYfLimit(
    target_rgb_peak,
    safe_anchor_in_lms,
    lms_to_target);
  if (!(neutral_yf_limit > PSYCHO29_EPSILON)) return float3(0.f, 0.f, 0.f);
  float anchor_out_yf = min(
    max(psycho29_YfFromLMS(safe_anchor_out_lms), PSYCHO29_EPSILON),
    neutral_yf_limit * (1.f - PSYCHO29_EPSILON));
  float target_yf = psycho29_FiniteEndpoint(
    max(psycho29_YfFromLMS(response_lms), 0.f),
    anchor_out_yf,
    neutral_yf_limit,
    response_h);

  uint authored_mb_valid;
  float3 authored_mbyf = psycho29_MBYfFromRelativeLMS(
    authored_lms / safe_anchor_in_lms,
    authored_mb_valid);
  if (authored_mb_valid == 0u) {
    return psycho29_LMSFromYfOpponent(
      target_yf,
      0.f,
      0.f,
      safe_anchor_in_lms);
  }

  float3 desired_lms = psycho29_LMSFromPhysicalYfMB(
    target_yf,
    authored_mbyf.xy,
    safe_anchor_in_lms);
  float2 desired_chroma = psycho29_LinearA2Chroma(
    desired_lms,
    safe_anchor_in_lms);
  float desired_magnitude2 = dot(desired_chroma, desired_chroma);
  if (!(desired_magnitude2 > PSYCHO29_EPSILON2)) {
    return psycho29_LMSFromYfOpponent(
      target_yf,
      0.f,
      0.f,
      safe_anchor_in_lms);
  }

  float desired_magnitude = sqrt(desired_magnitude2);
  float2 direction = desired_chroma * rsqrt(desired_magnitude2);
  float source_clip_magnitude = max(
    psycho29_TransformedSourceClipLinearA2Magnitude(
      psycho29_MBYfFromRelativeLMS(source_q, authored_mb_valid).xy,
      max(response_power, PSYCHO29_EPSILON),
      safe_anchor_out_lms / safe_anchor_in_lms,
      target_yf,
      safe_anchor_in_lms),
    desired_magnitude);
  float target_support = psycho29_LinearA2TargetSupport(
    direction,
    source_clip_magnitude,
    target_yf,
    safe_anchor_in_lms,
    lms_to_target,
    target_rgb_peak);
  float compressed_magnitude = min(
    psycho29_NeutwoWithClip(
      desired_magnitude,
      target_support,
      max(source_clip_magnitude, target_support),
      response_h),
    target_support);
  return psycho29_LMSFromLinearA2Chroma(
    direction * lerp(
      desired_magnitude,
      compressed_magnitude,
      saturate(target_compression_strength)),
    target_yf,
    safe_anchor_in_lms);
}

// Shared Test29 pipeline. `target_compression_strength` affects only the
// final selected-target solve (and its signed-domain fallback), after the
// finite-G/Mean-A2 response has been completed.
float3 psycho29_Apply(
  // Direct linear-light BT.709 RGB.
  float3 bt709_linear_input,
  float peak_value,
  float exposure,
  float highlights,
  float shadows,
  float contrast,
  float purity_scale,
  float bleaching_intensity,  // retained API control; unused
  float clip_point,           // retained API control; unused
  float hue_restore,          // retained API control; unused
  float adaptation_contrast,  // retained API control; unused
  int white_curve_mode,       // retained API control; unused
  float cone_response_exponent,
  float3 current_adaptive_state_bt709,
  float3 current_background_state_bt709,
  float gamut_compression,    // retained Test29 API control; unused
  int gamut_compression_mode,
  float adaptive_normalization, // retained API control; unused
  float compression,
  float highlight_saturation, // retained API control; unused
  float gamut_hue_restore,    // retained API control; unused
  int yf_mode,
  float yf_support_q,
  float yf_dynamic_face_gap,
  float yf_dynamic_mix,
  float yf_generalized_mix,
  int source_gamut,
  float source_awareness,
  float target_compression_strength) {
  float3 exposed_input = renodx::math::ZeroNaN(
    bt709_linear_input * exposure);
  exposed_input = renodx::math::Select(
    isinf(exposed_input),
    renodx::math::CopySign(
      float3(
        PSYCHO29_MAX_FINITE_INPUT,
        PSYCHO29_MAX_FINITE_INPUT,
        PSYCHO29_MAX_FINITE_INPUT),
      exposed_input),
    exposed_input);

  float3 anchor_in_lms = mul(
    PSYCHO29_BT709_TO_LMS_MAT,
    current_adaptive_state_bt709);
  float3 anchor_out_lms = mul(
    PSYCHO29_BT709_TO_LMS_MAT,
    current_background_state_bt709);
  float adapted_anchor_yf = max(
    psycho29_YfFromLMS(anchor_in_lms),
    PSYCHO29_EPSILON);

  float3 anchored_lms = psycho29_AnchorSourceEnergyToYf(exposed_input);
  float3 graded_lms = abs(anchored_lms);
  float graded_yf = max(psycho29_YfFromLMS(graded_lms), PSYCHO29_EPSILON);
  float graded_yf_out = psycho29_HighlightsScalar(
    graded_yf,
    highlights,
    adapted_anchor_yf);
  graded_yf_out = psycho29_ShadowsScalar(
    graded_yf_out,
    shadows,
    adapted_anchor_yf);
  graded_lms *= renodx::math::DivideSafe(
    graded_yf_out,
    graded_yf,
    1.f);
  graded_lms = renodx::math::CopySign(graded_lms, anchored_lms);

  float response_scale = max(cone_response_exponent, PSYCHO29_EPSILON);
  float response_power = max(contrast * response_scale, PSYCHO29_EPSILON);
  float purity_delta = renodx::math::DivideSafe(
    max(purity_scale * response_scale, PSYCHO29_EPSILON),
    response_power,
    1.f);
  float3 response_input_lms = psycho29_ApplyAdaptiveMBPurity(
    graded_lms,
    anchor_in_lms,
    purity_delta);

  float3x3 target_to_lms = gamut_compression_mode == 0
    ? PSYCHO29_BT709_TO_LMS_MAT
    : PSYCHO29_BT2020_TO_LMS_MAT;
  float3x3 lms_to_target = gamut_compression_mode == 0
    ? PSYCHO29_LMS_TO_BT709_MAT
    : PSYCHO29_LMS_TO_BT2020_MAT;
  float target_rgb_peak = max(peak_value, PSYCHO29_EPSILON);
  float3 target_peak_lms = mul(
    target_to_lms,
    float3(target_rgb_peak, target_rgb_peak, target_rgb_peak));
  float response_h = compression == PSYCHO29_AUTO_COMPRESSION_SENTINEL
    ? psycho29_AutoCompressionPower(
      max(psycho29_YfFromLMS(anchor_out_lms), PSYCHO29_EPSILON),
        max(
          psycho29_TargetNeutralYfLimit(
            target_rgb_peak,
            renodx::math::CopySign(
              max(
                abs(anchor_in_lms),
                float3(
                  PSYCHO29_EPSILON,
                  PSYCHO29_EPSILON,
                  PSYCHO29_EPSILON)),
              anchor_in_lms),
            lms_to_target),
          psycho29_YfFromLMS(anchor_out_lms) + PSYCHO29_EPSILON))
    : max(compression, PSYCHO29_MIN_COMPRESSION_POWER);

  float response_yf;
  uint response_valid;
  float3 desired_coord = psycho29_MeanA2Response(
    response_input_lms,
    anchor_in_lms,
    anchor_out_lms,
    target_peak_lms,
    response_power,
    response_h,
    response_yf,
    response_valid);
  if (response_valid == 0u) {
    float3 fallback_lms = psycho29_LinearA2Fallback(
      response_input_lms,
      anchor_in_lms,
      anchor_out_lms,
      lms_to_target,
      target_rgb_peak,
      response_power,
      response_h,
      target_compression_strength);
    float3 fallback_bt709 = mul(
      PSYCHO29_LMS_TO_BT709_MAT,
      mul(target_to_lms, mul(lms_to_target, fallback_lms)));
    return !any(isnan(fallback_bt709)) && !any(isinf(fallback_bt709))
      ? fallback_bt709
      : float3(0.f, 0.f, 0.f);
  }
  if (yf_mode == PSYCHO29_YF_MODE_NEUTWO && source_awareness > 0.f) {
    uint source_awareness_valid;
    desired_coord = psycho29_ApplySourceAwareness(
      desired_coord,
      graded_lms,
      purity_delta,
      anchor_in_lms,
      anchor_out_lms,
      target_peak_lms,
      lms_to_target,
      target_rgb_peak,
      response_power,
      response_h,
      clamp(
        source_gamut,
        PSYCHO29_SOURCE_GAMUT_BT709,
        PSYCHO29_SOURCE_GAMUT_COUNT - 1),
      source_awareness,
      source_awareness_valid);
    if (source_awareness_valid == 0u) return float3(0.f, 0.f, 0.f);
  }

  float target_compression_weight = saturate(target_compression_strength);
  float3 selected_coord = desired_coord;
  if (target_compression_weight > 0.f) {
    uint solve_valid;
    float3 solved_coord = yf_mode == PSYCHO29_YF_MODE_EXACT_ORTHONORMAL
      ? psycho29_OrthonormalYfCeilingSolve(
        desired_coord,
        response_yf,
        target_peak_lms,
        lms_to_target,
        target_rgb_peak,
        solve_valid)
      : psycho29_LqYfCeilingSolve(
        desired_coord,
        response_yf,
        target_peak_lms,
        lms_to_target,
        target_rgb_peak,
        yf_support_q,
        yf_dynamic_face_gap,
        yf_dynamic_mix,
        yf_generalized_mix,
        solve_valid);
    if (solve_valid == 0u) return float3(0.f, 0.f, 0.f);
    selected_coord = lerp(
      desired_coord,
      solved_coord,
      target_compression_weight);
  }
  float3 output_lms = psycho29_LMSFromOrthonormalConeCoord(
    selected_coord,
    target_peak_lms);
  float3 output_bt709 = mul(
    PSYCHO29_LMS_TO_BT709_MAT,
    mul(target_to_lms, mul(lms_to_target, output_lms)));
  return !any(isnan(output_bt709)) && !any(isinf(output_bt709))
    ? output_bt709
    : float3(0.f, 0.f, 0.f);
}

float3 psychotm_test29(
  // Direct linear-light BT.709 RGB.
  float3 bt709_linear_input,
  float peak_value = 1000.f / 203.f,
  float exposure = 1.f,
  float highlights = 1.f,
  float shadows = 1.f,
  float contrast = 1.f,
  float purity_scale = 1.f,
  float bleaching_intensity = 1.f,  // retained API control; unused
  float clip_point = 100.f,         // retained API control; unused
  float hue_restore = 1.f,          // retained API control; unused
  float adaptation_contrast = 1.f,  // retained API control; unused
  int white_curve_mode = 0,         // retained API control; unused
  float cone_response_exponent = 1.f,
  float3 current_adaptive_state_bt709 = 0.18f,
  float3 current_background_state_bt709 = 0.18f,
  float gamut_compression = 1.f,    // fixed Neutwo geometry; unused
  int gamut_compression_mode = 1,
  float adaptive_normalization = 1.f, // retained API control; unused
  float compression = 0.f,
  float highlight_saturation = 1.f, // retained API control; unused
  float gamut_hue_restore = 0.f,    // retained API control; unused
  int yf_mode = PSYCHO29_YF_MODE_NEUTWO,
  float yf_support_q = PSYCHO29_INFINITY_SUPPORT_Q,
  float yf_dynamic_face_gap = 0.01f,
  float yf_dynamic_mix = 0.f,
  float yf_generalized_mix = 1.f,
  int source_gamut = PSYCHO29_SOURCE_GAMUT_BT709,
  float source_awareness = 0.f) {
  return psycho29_Apply(
    bt709_linear_input,
    peak_value,
    exposure,
    highlights,
    shadows,
    contrast,
    purity_scale,
    bleaching_intensity,
    clip_point,
    hue_restore,
    adaptation_contrast,
    white_curve_mode,
    cone_response_exponent,
    current_adaptive_state_bt709,
    current_background_state_bt709,
    gamut_compression,
    gamut_compression_mode,
    adaptive_normalization,
    compression,
    highlight_saturation,
    gamut_hue_restore,
    yf_mode,
    yf_support_q,
    yf_dynamic_face_gap,
    yf_dynamic_mix,
    yf_generalized_mix,
    source_gamut,
    source_awareness,
    1.f);
}

}  // namespace psychov
}  // namespace tonemap
}  // namespace renodx

#endif  // RENODX_SHADERS_TONEMAP_PSYCHOV_TEST29_HLSL_