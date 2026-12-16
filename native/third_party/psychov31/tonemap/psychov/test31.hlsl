#ifndef RENODX_SHADERS_TONEMAP_PSYCHOV_TEST31_HLSL_
#define RENODX_SHADERS_TONEMAP_PSYCHOV_TEST31_HLSL_

#include "./test29.hlsl"
#include "./test30.hlsl"

namespace renodx {
namespace tonemap {
namespace psychov {

// PsychoV31 keeps Test30's input transport, finite-G response, and Mean-A2
// authoring. Source awareness constructs the declared source gamut's exact
// RGB lower-plane support, evaluates its Test30 response, and maps
// response-chord progress into a contained fixed-L4 target chord. This avoids
// the near-singular fixed-Yf radial trajectories produced by preblending
// toward Test30's exact target without rounding the source gamut itself.
//
// awareness 0: Test30 frontend followed by the unmodified Test29 Lq solve.
// awareness 1: exact declared-source-gamut response cage, with direct fixed-L4
// target mapping retained only as the invalid-cage fallback.
//
// The signed Test30 fallback remains unchanged because the source-coordinate
// study currently establishes the positive-cone trajectory correspondence.

float3 psycho31_LMSFromTest30Coord(
    float3 coord,
    float peak_value) {
  float normalized_a = (2.f * coord.y
                        + 3.f * PSYCHO30_D65_ALPHA_DELTA * coord.x
                        - coord.z)
                       / 6.f;
  float3 bt709 = peak_value
                 * (normalized_a
                    + coord.x * PSYCHO30_BT709_D_RGB
                    + coord.z * PSYCHO30_BT709_T_RGB);
  return mul(PSYCHO30_BT709_TO_LMS_MAT, bt709);
}

float psycho31_YfFromTest30Coord(float3 coord) {
  return (2.f * coord.y
          + 3.f * PSYCHO30_D65_ALPHA_DELTA * coord.x
          - coord.z)
         / 6.f;
}

float3 psycho31_Test30CoordFromDTA(float d, float t, float a) {
  return float3(
      d,
      3.f * a - 1.5f * PSYCHO30_D65_ALPHA_DELTA * d + 0.5f * t,
      t);
}

float3 psycho31_ResponseInputQ(
    float3 source_lms,
    float3 anchor_lms,
    float highlights,
    float shadows,
    float purity_delta) {
  float3 graded_lms;
  [branch]
  if (highlights != 1.f || shadows != 1.f) {
    graded_lms = abs(source_lms);
    float graded_yf = renodx::color::yf::from::LMS(graded_lms);
    float adapted_anchor_yf = renodx::color::yf::from::LMS(anchor_lms);
    float graded_yf_out = psycho30_HighlightsScalar(
        graded_yf,
        highlights,
        adapted_anchor_yf);
    graded_yf_out = psycho30_ShadowsScalar(
        graded_yf_out,
        shadows,
        adapted_anchor_yf);
    graded_lms *= graded_yf_out / graded_yf;
    graded_lms = renodx::math::CopySign(graded_lms, source_lms);
  } else {
    graded_lms = source_lms;
  }
  return psycho30_ApplyAdaptiveRelativePurity(
      graded_lms,
      anchor_lms,
      purity_delta);
}

float3 psycho31_FixedYfL4TargetEndpoint(
    float3 coord,
    float response_yf_ceiling,
    int target_gamut_mode,
    out float normalized_demand) {
  normalized_demand = 0.f;
  float mapped_a = clamp(
      psycho31_YfFromTest30Coord(coord),
      0.f,
      clamp(response_yf_ceiling, 0.f, 1.f));
  float radial_length = sqrt(
      0.5f * coord.x * coord.x
      + coord.z * coord.z / 6.f);
  if (mapped_a <= 0.f
      || mapped_a >= 1.f
      || radial_length <= PSYCHO30_EPSILON) {
    return psycho31_Test30CoordFromDTA(0.f, 0.f, mapped_a);
  }

  float inverse_radial_length = rcp(radial_length);
  float normalized_d = coord.x * inverse_radial_length;
  float normalized_t = coord.z * inverse_radial_length;
  float3 radial_rgb;
  [branch]
  if (target_gamut_mode == 0) {
    radial_rgb = normalized_d * PSYCHO30_BT709_D_RGB
                 + normalized_t * PSYCHO30_BT709_T_RGB;
  } else {
    radial_rgb = normalized_d * PSYCHO30_BT2020_D_RGB
                 + normalized_t * PSYCHO30_BT2020_T_RGB;
  }
  float3 upper_demand = max(radial_rgb, 0.f) / (1.f - mapped_a);
  float3 lower_demand = max(-radial_rgb, 0.f) / mapped_a;
  float demand_scale = max(
      renodx::math::Max(upper_demand),
      renodx::math::Max(lower_demand));
  if (demand_scale <= PSYCHO30_EPSILON) {
    return psycho31_Test30CoordFromDTA(0.f, 0.f, mapped_a);
  }
  float3 normalized_upper = upper_demand / demand_scale;
  float3 normalized_lower = lower_demand / demand_scale;
  float fourth_power_sum = dot(
      normalized_upper * normalized_upper,
      normalized_upper * normalized_upper)
      + dot(
          normalized_lower * normalized_lower,
          normalized_lower * normalized_lower);
  float support = rcp(demand_scale * sqrt(sqrt(fourth_power_sum)));
  normalized_demand = radial_length / support;
  float mapped_radius = min(radial_length, support);
  return psycho31_Test30CoordFromDTA(
      normalized_d * mapped_radius,
      normalized_t * mapped_radius,
      mapped_a);
}

  float3 psycho31_JointL4TargetEndpoint(
    float3 coord,
    float response_yf_ceiling,
    int target_gamut_mode,
    float target_rgb_peak,
    out uint valid) {
    float3x3 target_to_lms = target_gamut_mode == 0
      ? PSYCHO29_BT709_TO_LMS_MAT
      : PSYCHO29_BT2020_TO_LMS_MAT;
    float3x3 lms_to_target = target_gamut_mode == 0
      ? PSYCHO29_LMS_TO_BT709_MAT
      : PSYCHO29_LMS_TO_BT2020_MAT;
    float3 target_peak_lms = mul(
      target_to_lms,
      float3(target_rgb_peak, target_rgb_peak, target_rgb_peak));
    float3 desired_ortho = psycho29_OrthonormalConeCoordFromLMS(
      psycho31_LMSFromTest30Coord(coord, target_rgb_peak),
      target_peak_lms);
    float3 solved_ortho = psycho29_LqYfCeilingSolve(
      desired_ortho,
      response_yf_ceiling,
      target_peak_lms,
      lms_to_target,
      target_rgb_peak,
      4.f,
      0.01f,
      0.f,
      1.f,
      valid);
    if (valid == 0u) return 0.f;

    float3 normalized_lms = psycho29_LMSFromOrthonormalConeCoord(
      solved_ortho,
      target_peak_lms) / (PSYCHO30_D65_WHITE_LMS * target_rgb_peak);
    float3 solved_coord = float3(
      normalized_lms.x - normalized_lms.y,
      normalized_lms.x + normalized_lms.y + normalized_lms.z,
      2.f * normalized_lms.z - normalized_lms.x - normalized_lms.y);
    valid = !any(isnan(solved_coord)) && !any(isinf(solved_coord)) ? 1u : 0u;
    return valid != 0u ? solved_coord : 0.f;
  }

float3 psycho31_SourceCoordinateCage(
    float3 desired_coord,
    float3 anchored_source_rgb,
    float3x3 source_to_lms,
    float3 anchor_in_lms,
    float3 adaptation_peak_ratio,
    float highlights,
    float shadows,
    float purity_delta,
    float response_power,
    float response_h,
    int target_gamut_mode,
    float target_rgb_peak,
    out uint valid) {
  valid = 0u;
  float3 source_yf_coefficients = mul(
      renodx::color::STOCKMAN_SHARP_LMS_TO_XFYFZF_MAT[1],
      source_to_lms);
  float neutral_source_rgb = dot(
      source_yf_coefficients,
      anchored_source_rgb)
      / dot(source_yf_coefficients, float3(1.f, 1.f, 1.f));
  if (neutral_source_rgb <= PSYCHO30_EPSILON) return 0.f;

  float3 source_residual = anchored_source_rgb - neutral_source_rgb;
  float3 lower_demand = max(
      -source_residual / neutral_source_rgb,
      0.f);
  float demand_scale = renodx::math::Max(lower_demand);
  if (demand_scale <= PSYCHO30_EPSILON) return 0.f;

  float boundary_fraction = rcp(demand_scale);
  if (boundary_fraction <= PSYCHO30_EPSILON
      || boundary_fraction >= PSYCHO30_LARGE_SUPPORT
      || isnan(boundary_fraction)
      || isinf(boundary_fraction)) {
    return 0.f;
  }

  float3 neutral_q = psycho31_ResponseInputQ(
      mul(
          source_to_lms,
          float3(
              neutral_source_rgb,
              neutral_source_rgb,
              neutral_source_rgb)),
      anchor_in_lms,
      highlights,
      shadows,
      purity_delta);
  float3 boundary_q = psycho31_ResponseInputQ(
      mul(
          source_to_lms,
          neutral_source_rgb + source_residual * boundary_fraction),
      anchor_in_lms,
      highlights,
      shadows,
      purity_delta);
  if (any(neutral_q <= 0.f) || any(boundary_q <= 0.f)) return 0.f;

  float neutral_response_yf;
  psycho30_MeanA2ResponseFromPositiveQ(
      neutral_q,
      adaptation_peak_ratio,
      response_power,
      response_h,
      neutral_response_yf);
  float boundary_response_yf;
  float3 source_boundary_coord = psycho30_MeanA2ResponseFromPositiveQ(
      boundary_q,
      adaptation_peak_ratio,
      response_power,
      response_h,
      boundary_response_yf);
    uint target_endpoint_valid;
    float3 target_endpoint_coord = psycho31_JointL4TargetEndpoint(
      source_boundary_coord,
      boundary_response_yf,
      target_gamut_mode,
      target_rgb_peak,
      target_endpoint_valid);
    if (target_endpoint_valid == 0u) return 0.f;

  float desired_a = psycho31_YfFromTest30Coord(desired_coord);
  float source_boundary_a = psycho31_YfFromTest30Coord(source_boundary_coord);
  float source_chord_a = source_boundary_a - neutral_response_yf;
  float source_chord_length2 =
      0.5f * source_boundary_coord.x * source_boundary_coord.x
      + source_boundary_coord.z * source_boundary_coord.z / 6.f
      + source_chord_a * source_chord_a;
  if (source_chord_length2 <= PSYCHO30_EPSILON2) return 0.f;
  float response_progress = saturate(
      (0.5f * desired_coord.x * source_boundary_coord.x
       + desired_coord.z * source_boundary_coord.z / 6.f
       + (desired_a - neutral_response_yf) * source_chord_a)
      / source_chord_length2);
  float mapped_d = response_progress * target_endpoint_coord.x;
  float mapped_t = response_progress * target_endpoint_coord.z;
  float mapped_a = lerp(
      neutral_response_yf,
      psycho31_YfFromTest30Coord(target_endpoint_coord),
      response_progress);
  float3 mapped_coord = psycho31_Test30CoordFromDTA(
      mapped_d,
      mapped_t,
      mapped_a);
  valid = !any(isnan(mapped_coord)) && !any(isinf(mapped_coord)) ? 1u : 0u;
  return valid != 0u ? mapped_coord : 0.f;
}

float3 psychotm_test31(
    // Extended-range direct linear-light BT.709 transport RGB.
    // The pixel signal and all configuration values are trusted.
    float3 bt709_linear_input,
    float peak_value = 1000.f / 203.f,
    float exposure = 1.f,
    float highlights = 1.f,
    float shadows = 1.f,
    float contrast = 1.f,
    float purity_scale = 1.f,
    float bleaching_intensity = 1.f,                // compatibility placeholder
    float clip_point = 100.f,                       // compatibility placeholder
    float hue_restore = 1.f,                        // compatibility placeholder
    float encoded_response_power = 1.f,             // compatibility placeholder
    int white_curve_mode = 0,                       // compatibility placeholder
    float cone_response_exponent = 1.f,
    float3 current_adaptive_state_bt709 = 0.18f,
    float3 current_background_state_bt709 = 0.18f,
    float gamut_compression = 1.f,
    int gamut_compression_mode = 1,
    float adaptive_normalization = 1.f,             // compatibility placeholder
    float compression = 1.f,
    int source_boundary = PSYCHO30_SOURCE_BOUNDARY_BT709,
    float source_awareness = 1.f,
    float yf_support_q = PSYCHO29_INFINITY_SUPPORT_Q,
    float yf_dynamic_face_gap = 0.01f,
    float yf_dynamic_mix = 0.f,
    float yf_generalized_mix = 1.f) {
  // Test30 frontend: retain the source RGB coordinate while evaluating the
  // same transport, source-boundary policy, grading, purity, and response.
  float3 exposed_input = bt709_linear_input * exposure;
  float3 input_lms;
  float3 anchored_source_rgb = exposed_input;
  float3x3 source_to_lms = PSYCHO30_BT709_TO_LMS_MAT;
  [branch]
  if (source_boundary == PSYCHO30_SOURCE_BOUNDARY_NONE) {
    input_lms = mul(PSYCHO30_BT709_TO_LMS_MAT, exposed_input);
  } else if (source_boundary == PSYCHO30_SOURCE_BOUNDARY_BT2020) {
    float3 source_rgb = mul(
        renodx::color::BT709_TO_BT2020_MAT,
        exposed_input);
    if (all(source_rgb <= 0.f) && !any(isinf(source_rgb))) {
      return float3(0.f, 0.f, 0.f);
    }
    source_to_lms = PSYCHO30_BT2020_TO_LMS_MAT;
    input_lms = psycho30_AnchorSourceBoundaryToYf(
        source_rgb,
        source_to_lms,
        PSYCHO30_BT2020_SOURCE_YF_WEIGHTS,
        anchored_source_rgb);
  } else if (source_boundary == PSYCHO30_SOURCE_BOUNDARY_AP1) {
    float3 source_rgb = mul(
        renodx::color::BT709_TO_AP1_MAT,
        exposed_input);
    if (all(source_rgb <= 0.f) && !any(isinf(source_rgb))) {
      return float3(0.f, 0.f, 0.f);
    }
    source_to_lms = PSYCHO30_AP1_TO_LMS_MAT;
    input_lms = psycho30_AnchorSourceBoundaryToYf(
        source_rgb,
        source_to_lms,
        PSYCHO30_AP1_SOURCE_YF_WEIGHTS,
        anchored_source_rgb);
  } else {
    if (all(exposed_input <= 0.f) && !any(isinf(exposed_input))) {
      return float3(0.f, 0.f, 0.f);
    }
    input_lms = psycho30_AnchorSourceBoundaryToYf(
        exposed_input,
        source_to_lms,
        PSYCHO30_BT709_SOURCE_YF_WEIGHTS,
        anchored_source_rgb);
  }

  float3 anchor_in_lms = mul(
      PSYCHO30_BT709_TO_LMS_MAT,
      current_adaptive_state_bt709);
  float3 anchor_out_lms;
  [branch]
  if (all(current_background_state_bt709
          == current_adaptive_state_bt709)) {
    anchor_out_lms = anchor_in_lms;
  } else {
    anchor_out_lms = mul(
        PSYCHO30_BT709_TO_LMS_MAT,
        current_background_state_bt709);
  }

  float response_power = contrast * cone_response_exponent;
  float purity_delta = purity_scale / contrast;
  float3 response_input_q = psycho31_ResponseInputQ(
      input_lms,
      anchor_in_lms,
      highlights,
      shadows,
      purity_delta);
  float target_rgb_peak = peak_value;
  float response_h;
  [branch]
  if (compression == PSYCHO30_AUTO_COMPRESSION_SENTINEL) {
    response_h = psycho30_AutoCompressionPower(
        renodx::color::yf::from::LMS(anchor_out_lms),
        psycho30_TargetNeutralYfLimit(
            target_rgb_peak,
            anchor_in_lms,
            gamut_compression_mode));
  } else {
    response_h = compression;
  }

  [branch]
  if (any(response_input_q <= 0.f)) {
    float3 fallback_lms = psycho30_LinearA2Fallback(
        response_input_q,
        anchor_in_lms,
        anchor_out_lms,
        gamut_compression_mode,
        target_rgb_peak,
        response_power,
        response_h,
        gamut_compression);
    return mul(PSYCHO30_LMS_TO_BT709_MAT, fallback_lms);
  }

  float response_yf;
  float3 adaptation_peak_ratio = anchor_out_lms
                                 / (PSYCHO30_D65_WHITE_LMS
                                    * target_rgb_peak);
  float3 desired_test30_coord = psycho30_MeanA2ResponseFromPositiveQ(
      response_input_q,
      adaptation_peak_ratio,
      response_power,
      response_h,
      response_yf);

  float target_compression_weight = gamut_compression;
  if (target_compression_weight == 0.f) {
    return mul(
        PSYCHO30_LMS_TO_BT709_MAT,
        psycho31_LMSFromTest30Coord(desired_test30_coord, target_rgb_peak));
  }

  float3 desired_lms = psycho31_LMSFromTest30Coord(
      desired_test30_coord,
      target_rgb_peak);
  float source_weight = source_boundary != PSYCHO30_SOURCE_BOUNDARY_NONE
      ? saturate(source_awareness)
      : 0.f;
  float3 source_aware_test30_coord = 0.f;
  [branch]
  if (source_weight != 0.f) {
    uint cage_valid;
    float3 cage_test30_coord = psycho31_SourceCoordinateCage(
        desired_test30_coord,
        anchored_source_rgb,
        source_to_lms,
        anchor_in_lms,
        adaptation_peak_ratio,
        highlights,
        shadows,
        purity_delta,
        response_power,
        response_h,
        gamut_compression_mode,
        target_rgb_peak,
        cage_valid);
    [branch]
    if (cage_valid != 0u) {
      source_aware_test30_coord = cage_test30_coord;
    } else {
      uint direct_target_valid;
      source_aware_test30_coord = psycho31_JointL4TargetEndpoint(
          desired_test30_coord,
          response_yf,
          gamut_compression_mode,
          target_rgb_peak,
          direct_target_valid);
      [branch]
      if (direct_target_valid == 0u) {
        float unused_desired_target_demand;
        source_aware_test30_coord = psycho31_FixedYfL4TargetEndpoint(
            desired_test30_coord,
            response_yf,
            gamut_compression_mode,
            unused_desired_target_demand);
      }
    }
  }
  float3 mapped_lms;
  [branch]
  if (source_weight == 1.f) {
    mapped_lms = psycho31_LMSFromTest30Coord(
        source_aware_test30_coord,
        target_rgb_peak);
  } else {
    float3x3 target_to_lms = gamut_compression_mode == 0
        ? PSYCHO29_BT709_TO_LMS_MAT
        : PSYCHO29_BT2020_TO_LMS_MAT;
    float3x3 lms_to_target = gamut_compression_mode == 0
        ? PSYCHO29_LMS_TO_BT709_MAT
        : PSYCHO29_LMS_TO_BT2020_MAT;
    float3 target_peak_lms = mul(
        target_to_lms,
        float3(target_rgb_peak, target_rgb_peak, target_rgb_peak));
    float3 desired_coord = psycho29_OrthonormalConeCoordFromLMS(
        desired_lms,
        target_peak_lms);
    uint solve_valid;
    float3 solved_coord = psycho29_LqYfCeilingSolve(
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
    mapped_lms = psycho29_LMSFromOrthonormalConeCoord(
        solved_coord,
        target_peak_lms);
    [branch]
    if (source_weight != 0.f) {
      mapped_lms = lerp(
          mapped_lms,
          psycho31_LMSFromTest30Coord(
              source_aware_test30_coord,
              target_rgb_peak),
          source_weight);
    }
  }

  float3 output_lms = lerp(
      desired_lms,
      mapped_lms,
      target_compression_weight);
  float3 output_bt709 = mul(PSYCHO30_LMS_TO_BT709_MAT, output_lms);
  return !any(isnan(output_bt709)) && !any(isinf(output_bt709))
      ? output_bt709
      : float3(0.f, 0.f, 0.f);
}

}  // namespace psychov
}  // namespace tonemap
}  // namespace renodx

#endif  // RENODX_SHADERS_TONEMAP_PSYCHOV_TEST31_HLSL_