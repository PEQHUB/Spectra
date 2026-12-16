#pragma once

#include <array>
#include <optional>

namespace renderer::material {

// IEC 61966-2-1 (sRGB): the linear value of an encoded one, both in [0, 1].
double linear_from_srgb(double encoded);

// The CIE 1931 2-degree observer's x, y and z at a wavelength (nm).
std::array<double, 3> cie_1931_xyz(double nanometres);

// Planck's law up to a constant factor: a black body's spectral radiance at a
// wavelength (nm) and temperature (K).
double planck_relative_radiance(double nanometres, double kelvin);

// Linear Rec.709 of CIE 1931 XYZ.
std::array<double, 3> rec709_from_xyz(double x, double y, double z);

// A black body's CIE 1931 XYZ at a temperature (K), up to a constant factor:
// its Planck spectrum summed per nanometre against the observer.
std::array<double, 3> planckian_xyz(double kelvin);

// The CIE 1931 xy of a black body, and of the CIE daylight locus (defined
// for 4000-25000 K), at a correlated colour temperature (K).
std::array<double, 2> planckian_xy(double kelvin);
std::array<double, 2> daylight_xy(double kelvin);

// xy moved by `duv` along the Planckian locus's normal at `kelvin` in CIE
// 1960 uv: positive above the locus, towards green (ANSI C78.377's sign).
std::array<double, 2> offset_by_duv(const std::array<double, 2>& xy, double kelvin, double duv);

// The linear Rec.709 matrix (rows) that adapts by CAT16 a scene whose white
// is `source_xy` to D65, so that white becomes rgb (1, 1, 1). None when the
// white is no colour: its XYZ or its CAT16 cone responses are not all
// positive, where the adaptation's gains pass through infinity.
std::optional<std::array<std::array<double, 3>, 3>> cat16_rec709_to_d65(const std::array<double, 2>& source_xy);

}  // namespace renderer::material
