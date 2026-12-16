// The Prague sky and transmittance as the shaders evaluate them
// (sky/prague_sky.cpp, their CPU twin) against the model's reference
// implementation (third_party/pragueskymodel) on the same dataset. The
// dataset is the user's; without it the test skips.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "PragueSkyModel.h"

#include "../sky/prague_sky.h"
#include "test_support.h"

namespace {

using renderer::tests::require;

// CTest's SKIP_RETURN_CODE (native/CMakeLists.txt).
constexpr int kSkipped = 77;
constexpr double kPi = 3.14159265358979323846;

// The reference evaluates a channel at any wavelength within it.
double channel_centre(const int channel) {
    return renderer::sky::kPragueChannelStart
        + (renderer::sky::kPragueFirstChannel + channel + 0.5) * renderer::sky::kPragueChannelWidth;
}

// Suns from the dataset's lowest elevation to the zenith, a quarter of them in
// twilight, at visibilities on and between its nodes, and views over the whole
// sphere: every channel within 1e-4 of the reference's radiance, or 1e-6 of
// the largest where the sky is dark. Along those views above the horizon and
// as many within 6 degrees of it, the transmittance to space within 1e-6 of
// the reference's, or 1e-9 where the air lets almost nothing through.
void test_prague_sky_matches_the_reference(
    const renderer::sky::PragueSky& sky,
    const PragueSkyModel& reference) {
    namespace sky_model = renderer::sky;
    std::mt19937 random(20210401u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const double lowest = sky.elevations.front();
    std::vector<std::array<double, 2>> radiances;
    double brightest = 0.0;
    for (int sample = 0; sample < 2000; ++sample) {
        const double elevation = sample % 4 == 1
            ? lowest + unit(random) * (2.0 - lowest)
            : lowest + unit(random) * (90.0 - lowest);
        const double azimuth = 2.0 * kPi * unit(random);
        const double visibility = sample % 4 == 0
            ? sky.visibilities[static_cast<std::size_t>(sample / 4) % sky.visibilities.size()]
            : sky.visibilities.front() + unit(random) * (sky.visibilities.back() - sky.visibilities.front());
        const double phi = 2.0 * kPi * unit(random);
        const auto direction = [phi](const double y) {
            const double ring = std::sqrt(std::max(1.0 - y * y, 0.0));
            return std::array<double, 3>{ring * std::cos(phi), y, ring * std::sin(phi)};
        };
        const std::array<double, 3> view = direction(2.0 * unit(random) - 1.0);
        const std::array<double, 3> low_view = direction(std::sin(6.0 * kPi / 180.0 * unit(random)));
        // The reference's sun: (cos az cos e, sin az cos e, sin e), z up.
        const double e = elevation * kPi / 180.0;
        const std::array<double, 3> sun{std::cos(azimuth) * std::cos(e), std::sin(e), std::sin(azimuth) * std::cos(e)};
        const auto parameters = [&](const std::array<double, 3>& ray) {
            return reference.computeParameters(
                PragueSkyModel::Vector3(0.0, 0.0, 0.0),
                PragueSkyModel::Vector3(ray[0], ray[2], ray[1]),
                e,
                azimuth,
                visibility,
                sky_model::kPragueGroundAlbedo);
        };
        const double sun_elevation = 90.0 - std::acos(std::clamp(sun[1], -1.0, 1.0)) * 180.0 / kPi;
        const std::array<double, sky_model::kPragueChannels> ours = sky_model::prague_sky_radiance(
            sky,
            sky_model::prague_configurations(sky, sun_elevation, visibility),
            view,
            sun);
        for (int channel = 0; channel < sky_model::kPragueChannels; ++channel) {
            const double expected = reference.skyRadiance(parameters(view), channel_centre(channel));
            radiances.push_back({ours[static_cast<std::size_t>(channel)], expected});
            brightest = std::max(brightest, expected);
        }
        const sky_model::PragueConfigurations transmittance =
            sky_model::prague_transmittance_configurations(sky, visibility);
        for (const std::array<double, 3>& ray : {view, low_view}) {
            const std::array<double, sky_model::kPragueChannels> through =
                sky_model::prague_transmittance(sky, transmittance, ray);
            for (int channel = 0; ray[1] >= 0.0 && channel < sky_model::kPragueChannels; ++channel) {
                const double expected = reference.transmittance(
                    parameters(ray), channel_centre(channel), std::numeric_limits<double>::max());
                require(
                    std::abs(through[static_cast<std::size_t>(channel)] - expected) <= 1.0e-6 * expected + 1.0e-9,
                    "the shaders' Prague transmittance is the reference's");
            }
        }
    }
    require(brightest > 0.0, "the reference's sky has light");
    for (const std::array<double, 2>& radiance : radiances) {
        require(
            std::abs(radiance[0] - radiance[1]) <= 1.0e-4 * radiance[1] + 1.0e-6 * brightest,
            "the shaders' Prague sky is the reference's");
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path dataset = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    std::error_code error;
    if (dataset.empty() || !std::filesystem::is_regular_file(dataset, error)) {
        std::cout << "prague_sky_tests skipped: no dataset\n";
        return kSkipped;
    }
    try {
        renderer::sky::PragueSky sky;
        require(
            renderer::sky::load_prague_sky(dataset, sky, nullptr) == renderer::sky::PragueLoadStatus::loaded,
            "the dataset loads");
        PragueSkyModel reference;
        reference.initialize(dataset.string());
        test_prague_sky_matches_the_reference(sky, reference);
        std::cout << "prague_sky_tests passed\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "prague_sky_tests failed: " << failure.what() << "\n";
        return 1;
    }
}
