#include "water_optics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "cie_colour.h"

namespace renderer::material {
namespace {

// Pope, R. M. and Fry, E. S., 1997, "Absorption spectrum (380-700 nm) of pure
// water. II. Integrating cavity measurements", Applied Optics 36(33),
// 8710-8723, Table 3: absorption (1/cm) from 380 nm in steps of 2.5 nm to
// 727.5 nm, as the Oregon Medical Laser Center publishes it
// (omlc.org/spectra/water/data/pope97.txt).
constexpr double kPopeFryFirstNanometres = 380.0;
constexpr double kPopeFryStepNanometres = 2.5;
constexpr double kPopeFry[] = {
    0.0001137, 0.0001044, 9.41e-05, 9.17e-05, 8.51e-05, 8.29e-05, 8.13e-05, 7.75e-05,
    6.63e-05, 5.79e-05, 5.3e-05, 5.03e-05, 4.73e-05, 4.52e-05, 4.44e-05, 4.42e-05,
    4.54e-05, 4.74e-05, 4.78e-05, 4.82e-05, 4.95e-05, 5.04e-05, 5.3e-05, 5.8e-05,
    6.35e-05, 6.96e-05, 7.51e-05, 8.3e-05, 9.22e-05, 9.69e-05, 9.62e-05, 9.57e-05,
    9.79e-05, 0.0001005, 0.0001011, 0.000102, 0.000106, 0.000109, 0.000114, 0.000121,
    0.000127, 0.000131, 0.000136, 0.000144, 0.00015, 0.000162, 0.000173, 0.000191,
    0.000204, 0.000228, 0.000256, 0.00028, 0.000325, 0.000372, 0.000396, 0.000399,
    0.000409, 0.000416, 0.000417, 0.000428, 0.000434, 0.000447, 0.000452, 0.000466,
    0.000474, 0.000489, 0.000511, 0.000537, 0.000565, 0.000593, 0.000596, 0.000606,
    0.000619, 0.00064, 0.000642, 0.000672, 0.000695, 0.000733, 0.000772, 0.000836,
    0.000896, 0.000989, 0.0011, 0.00122, 0.001351, 0.001516, 0.001672, 0.001925,
    0.002224, 0.00247, 0.002577, 0.002629, 0.002644, 0.002665, 0.002678, 0.002707,
    0.002755, 0.00281, 0.002834, 0.002904, 0.002916, 0.002995, 0.003012, 0.003077,
    0.003108, 0.00322, 0.00325, 0.00335, 0.0034, 0.00358, 0.00371, 0.00393,
    0.0041, 0.00424, 0.00429, 0.00436, 0.00439, 0.00448, 0.00448, 0.00461,
    0.00465, 0.00478, 0.00486, 0.00502, 0.00516, 0.00538, 0.00559, 0.00592,
    0.00624, 0.00663, 0.00704, 0.00756, 0.00827, 0.00914, 0.01007, 0.01119,
    0.01231, 0.01356, 0.01489, 0.01678,
};
constexpr std::size_t kPopeFryCount = sizeof(kPopeFry) / sizeof(kPopeFry[0]);

// Pure water's absorption (1/m), linear between the table's entries and held
// at its ends: below 380 nm and above 727.5 nm the observer weighs light
// little.
double pure_water_absorption(const double nanometres) {
    const double position = (nanometres - kPopeFryFirstNanometres) / kPopeFryStepNanometres;
    if (position <= 0.0) {
        return kPopeFry[0] * 100.0;
    }
    const std::size_t index = static_cast<std::size_t>(position);
    if (index + 1 >= kPopeFryCount) {
        return kPopeFry[kPopeFryCount - 1] * 100.0;
    }
    const double fraction = position - static_cast<double>(index);
    return (kPopeFry[index] + (kPopeFry[index + 1] - kPopeFry[index]) * fraction) * 100.0;
}

// The chlorophyll-specific absorption of phytoplankton, normalized to 1 at
// 440 nm: a smooth stand-in for Prieur and Sathyendranath 1981 ("An optical
// classification of coastal and oceanic waters based on the specific
// spectral absorption curves of phytoplankton pigments, dissolved organic
// matter, and other particulate materials", Limnology and Oceanography
// 26(4)), with its blue peak at 440 nm, its red peak at 675 nm about 0.45 of
// it, and its minimum near 600 nm. Morel 1988 ("Optical modeling of the upper
// ocean in relation to its biogenous matter content (case I waters)", JGR
// 93(C9)) scales it as 0.06 C^0.65 (1/m, C in mg/m^3).
double phytoplankton_shape(const double nanometres) {
    const double blue = (nanometres - 440.0) / 48.0;
    const double red = (nanometres - 675.0) / 12.0;
    return 0.95 * std::exp(-blue * blue) + 0.42 * std::exp(-red * red) + 0.05;
}

// Loisel and Morel 1998, "Light scattering and chlorophyll concentration in
// case 1 waters: a reexamination", Limnology and Oceanography 43(5), eq. 6:
// the particles' beam attenuation at 660 nm is 0.347 C^0.766 /m (C in
// mg/m^3), taken here as their scattering, since particles absorb little at
// 660 nm next to what they scatter (the pigments' absorption is the
// phytoplankton term above); as 1 / lambda across the visible.
double particle_scattering(const double nanometres, const double chlorophyll) {
    return chlorophyll > 0.0 ? 0.347 * std::pow(chlorophyll, 0.766) * (660.0 / nanometres) : 0.0;
}

// The scattering phase function's asymmetry of natural particles: the
// Henyey-Greenstein fit to Petzold's average-particle phase function
// (Mobley, "Light and Water", 1994, section 3.8), g = 0.924. Molecular
// scattering is taken as isotropic.
constexpr double kParticleAsymmetry = 0.924;

// The biome water colours Minecraft 26.4 ships (OverworldBiomes,
// BiomeData: twelve distinct colours) and the chlorophyll (mg/m^3) and CDOM
// absorption at 440 nm (1/m) of a natural water of that look. These pairs
// are RADSER2's calibration, not measurements of Minecraft's biomes, chosen
// for how the water looks (owner, 11-24: too blue, the fog fake): the clear
// waters a teal-blue, never the deep blue of an oligotrophic Jerlov IA-IB
// water (the haze a water scatters has its colour, the share of its light a
// channel scatters rather than takes), their CDOM staining the blue toward
// green; cold seas more productive; swamps and forest pools stained, murky
// within a few metres and no further, so that the water a camera crosses
// into from a clear one is no wall of fog; the sulfur caves' green a bloom.
struct WaterAnchor {
    std::uint32_t colour;
    double chlorophyll;
    double cdom_440;
};
constexpr WaterAnchor kWaterAnchors[kWaterOpticalClassCount] = {
    {0x3F76E4u, 0.012, 0.09},  // ocean, deep ocean, river, and the default
    {0x43D5EEu, 0.008, 0.05},  // warm ocean
    {0x45ADF2u, 0.01, 0.07},   // lukewarm ocean
    {0x3D57D6u, 0.1, 0.08},    // cold ocean, snowy beach, snowy taiga
    {0x3938C9u, 0.05, 0.06},   // frozen ocean, frozen river
    {0x617B64u, 0.5, 0.25},    // swamp
    {0x3A7A6Au, 0.4, 0.2},     // mangrove swamp
    {0x0E4ECFu, 0.012, 0.08},  // meadow
    {0x5DB7EFu, 0.01, 0.06},   // cherry grove
    {0x76889Du, 0.2, 0.12},    // pale garden
    {0x375154u, 0.2, 0.25},    // dappled forest
    {0x34BF89u, 1.5, 0.06},    // sulfur caves
};

// How much of a biome's own water it keeps: a biome tints the default water
// and no more (owner, 11-24: "I want the biome water tint, but subtle"). A
// class's chlorophyll and CDOM stand this share of the way, in the logarithm
// (the quantities span decades), from the default class's, which is the first
// anchor, to the biome's own: 1 the biome's water whole, 0 every biome's the
// default's. The swamp's pool keeps its green and a haze of its own but no
// longer a wall of fog within a few metres, and the warm and cold seas differ
// from the default by a shade.
constexpr double kBiomeTint = 0.5;

// The path lengths (m) the effective coefficients fit: the shallows to the
// depth water's light dies at.
constexpr double kFitDistances[] = {0.5, 1.0, 2.0, 4.0, 8.0, 16.0};

// Daylight under water, weighted per wavelength by the observer in linear
// Rec.709: a black body at D65's correlated colour temperature stands in
// for daylight's spectrum.
constexpr double kDaylightKelvin = 6504.0;

double tinted(const double biome, const double neutral) {
    return std::exp(std::log(neutral) + kBiomeTint * (std::log(biome) - std::log(neutral)));
}

WaterOpticalClass fit_class(const WaterAnchor& biome) {
    const WaterAnchor anchor{biome.colour, tinted(biome.chlorophyll, kWaterAnchors[0].chlorophyll),
        tinted(biome.cdom_440, kWaterAnchors[0].cdom_440)};
    // Per nanometre over 380-780 nm: the illuminant times each Rec.709
    // channel's matching function (a linear combination of x, y, z).
    double weights[401][3]{};
    double nanometres[401]{};
    for (int step = 0; step <= 400; ++step) {
        const double wave = 380.0 + static_cast<double>(step);
        const double illuminant = planck_relative_radiance(wave, kDaylightKelvin);
        const std::array<double, 3> xyz = cie_1931_xyz(wave);
        const std::array<double, 3> rgb = rec709_from_xyz(xyz[0], xyz[1], xyz[2]);
        nanometres[step] = wave;
        for (int channel = 0; channel < 3; ++channel) {
            weights[step][channel] = illuminant * rgb[static_cast<std::size_t>(channel)];
        }
    }
    WaterOpticalClass result{};
    result.anchor = {
        static_cast<float>((anchor.colour >> 16) & 0xFFu) / 255.0f,
        static_cast<float>((anchor.colour >> 8) & 0xFFu) / 255.0f,
        static_cast<float>(anchor.colour & 0xFFu) / 255.0f};
    double particle_scattering_sum = 0.0;
    double scattering_sum = 0.0;
    for (int channel = 0; channel < 3; ++channel) {
        // The effective beam attenuation: the least-squares slope of
        // -ln T(d) against d through the origin, T(d) the channel's share
        // of the light left after d metres. The channel weighs wavelengths
        // by its matching function's positive lobe alone: with the negative
        // lobe a share can reach 0 or pass 1 in murky water, and the slope
        // turn negative. With it, 0 < T(d) <= 1, so the slope and the
        // coefficients below are finite and at least 0.
        double norm = 0.0;
        for (int step = 0; step <= 400; ++step) {
            norm += std::max(weights[step][channel], 0.0);
        }
        double numerator = 0.0;
        double denominator = 0.0;
        for (const double distance : kFitDistances) {
            double transmitted = 0.0;
            for (int step = 0; step <= 400; ++step) {
                const WaterSpectralCoefficients c =
                    water_spectral_coefficients(nanometres[step], anchor.chlorophyll, anchor.cdom_440);
                transmitted += std::max(weights[step][channel], 0.0)
                    * std::exp(-(c.absorption + c.scattering) * distance);
            }
            const double share = transmitted / norm;
            if (share > 0.0) {
                numerator += -std::log(share) * distance;
                denominator += distance * distance;
            }
        }
        const double extinction = denominator > 0.0 ? std::max(numerator / denominator, 0.0) : 0.0;
        // The single-scattering albedo, by the same positive lobe.
        double scattered = 0.0;
        double attenuated = 0.0;
        for (int step = 0; step <= 400; ++step) {
            const double weight = weights[step][channel] > 0.0 ? weights[step][channel] : 0.0;
            const WaterSpectralCoefficients c =
                water_spectral_coefficients(nanometres[step], anchor.chlorophyll, anchor.cdom_440);
            scattered += weight * c.scattering;
            attenuated += weight * (c.absorption + c.scattering);
            const double particles = particle_scattering(nanometres[step], anchor.chlorophyll);
            particle_scattering_sum += weight * particles;
            scattering_sum += weight * c.scattering;
        }
        const double albedo = attenuated > 0.0 ? scattered / attenuated : 0.0;
        result.scattering[static_cast<std::size_t>(channel)] = static_cast<float>(extinction * albedo);
        result.absorption[static_cast<std::size_t>(channel)] = static_cast<float>(extinction * (1.0 - albedo));
    }
    result.asymmetry = scattering_sum > 0.0
        ? static_cast<float>(kParticleAsymmetry * particle_scattering_sum / scattering_sum)
        : 0.0f;
    return result;
}

}  // namespace

WaterSpectralCoefficients water_spectral_coefficients(
    const double nanometres,
    const double chlorophyll,
    const double cdom_440) {
    WaterSpectralCoefficients c{};
    const double phytoplankton = chlorophyll > 0.0
        ? 0.06 * std::pow(chlorophyll, 0.65) * phytoplankton_shape(nanometres)
        : 0.0;
    // Bricaud, Morel and Prieur 1981, "Absorption by dissolved organic
    // matter of the sea (yellow substance) in the UV and visible domains",
    // Limnology and Oceanography 26(1): exponential in wavelength, slope
    // 0.014 /nm.
    const double cdom = cdom_440 * std::exp(-0.014 * (nanometres - 440.0));
    c.absorption = pure_water_absorption(nanometres) + phytoplankton + cdom;
    // Morel 1974, "Optical properties of pure water and pure sea water":
    // pure sea water scatters 0.00288 /m at 500 nm, as lambda^-4.32.
    const double molecular = 0.00288 * std::pow(nanometres / 500.0, -4.32);
    c.scattering = molecular + particle_scattering(nanometres, chlorophyll);
    return c;
}

const std::array<WaterOpticalClass, kWaterOpticalClassCount>& water_optical_classes() {
    static const std::array<WaterOpticalClass, kWaterOpticalClassCount> classes = [] {
        std::array<WaterOpticalClass, kWaterOpticalClassCount> result{};
        for (std::size_t index = 0; index < kWaterOpticalClassCount; ++index) {
            result[index] = fit_class(kWaterAnchors[index]);
        }
        return result;
    }();
    return classes;
}

}  // namespace renderer::material
