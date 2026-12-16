#pragma once

#include <span>

namespace renderer::sky {

// One wavelength of the sun's spectrum above the atmosphere: nanometres (in
// air) and spectral irradiance at one astronomical unit (W m^-2 nm^-1).
struct SolarSpectralIrradiance {
    double nanometres;
    double irradiance;
};

// Gueymard 2004, "The sun's total and spectral irradiance for solar energy
// applications and solar radiation models", Solar Energy 76(4): 423-453: his
// synthetic extraterrestrial spectrum (NREL, newguey2003.txt, solar constant
// 1366.1 W/m^2), its rows over 360-760 nm, the Prague channels the renderer
// uses. Measured data as published, nothing derived from it.
std::span<const SolarSpectralIrradiance> extraterrestrial_solar_spectrum();

}  // namespace renderer::sky
