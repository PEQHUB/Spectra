// Included inside renodx::tonemap::psychov after the private transform definition.
// adaptive_state is the post-exposure input anchor. background_state is its
// desired output anchor. Both use linear BT.709 transport with 1=reference white.
// Metering, adaptation history and display encoding are owned by the integration.
float3 psychotm_test32(float3 input_bt709, PsychoV32Params p, out uint flags) {
  flags = 0u;
  if (!psycho32_Finite3(input_bt709)) {
    flags = PSYCHO32_NONFINITE_INPUT;
    return 0.f;
  }
  if (!psycho32_ValidConfig(p)) {
    flags = PSYCHO32_INVALID_CONFIG;
    return 0.f;
  }
  if (!psycho32_Finite3(input_bt709 * p.exposure)) {
    flags = PSYCHO32_NONFINITE_MATH;
    return 0.f;
  }
  float3 result = psycho32_TransformValidated(
    flags, input_bt709, p.peak_value, p.exposure, p.highlights, p.shadows,
    p.contrast, p.purity_scale, 1.f, 100.f, 1.f, 1.f, 0,
    p.cone_response_exponent, p.adaptive_state, p.background_state,
    p.gamut_compression, p.gamut_compression_mode, 1.f, p.compression,
    p.source_boundary, p.source_awareness, p.yf_support_q, p.yf_dynamic_face_gap,
    p.yf_dynamic_mix, p.yf_generalized_mix, p.shadow_range_stops,
    p.highlight_range_stops, p.hue_source_weight, p.neutral_chroma, p.cancel_radius);
  if (!psycho32_Finite3(result)) {
    flags |= PSYCHO32_NONFINITE_MATH;
    return 0.f;
  }
  // Full-strength mapping promises selected-target containment. The guard is
  // measured explicitly; corrections over 1e-5 of peak are flagged, not hidden.
  if (p.gamut_compression == 1.f) {
    float3 target = p.gamut_compression_mode == 0 ? result
      : mul(renodx::color::BT709_TO_BT2020_MAT, result);
    float3 bounded = clamp(target, 0.f, p.peak_value);
    if (renodx::math::Max(abs(target - bounded)) > 1e-5f * p.peak_value)
      flags |= PSYCHO32_TARGET_GUARD;
    result = p.gamut_compression_mode == 0 ? bounded
      : mul(renodx::color::BT2020_TO_BT709_MAT, bounded);
  }
  return result;
}

float3 psychotm_test32(float3 input_bt709, PsychoV32Params p) {
  uint ignored;
  return psychotm_test32(input_bt709, p, ignored);
}

float3 psychotm_test32(float3 input_bt709) {
  return psychotm_test32(input_bt709, psycho32_Defaults());
}
