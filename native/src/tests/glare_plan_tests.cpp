#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "../frame/world_rt_glare.h"
#include "test_support.h"

namespace {

using renderer::tests::require;

constexpr double kPi = 3.14159265358979323846;

struct Ring {
    std::uint32_t width;
    std::uint32_t height;
    double fov_degrees;
};

// Wide and narrow fields (a spyglass is a tenth of the view's), portrait
// windows, the runtime's narrowest field, 1 degree, and wide fields on small
// rings, which bring Gaussians over 0.4 and 1.6 degrees under four pixels.
const std::vector<Ring> kRings{
    {1280, 720, 70.0}, {1920, 1080, 70.0}, {2560, 1440, 70.0}, {3840, 2160, 70.0},
    {3840, 2160, 30.0}, {1920, 1080, 110.0}, {7680, 4320, 70.0}, {1920, 1080, 7.0},
    {3840, 2160, 3.0}, {1920, 1080, 1.0}, {1080, 1920, 70.0}, {540, 1920, 1.2},
    {1280, 720, 110.0}, {1280, 720, 140.0}, {640, 360, 140.0}};

double degrees_per_pixel(const Ring& ring) {
    return 2.0 * std::tan(0.5 * ring.fov_degrees * kPi / 180.0) / ring.height * 180.0 / kPi;
}

struct Gaussian {
    double weight;
    double sigma_pixels;
};

// A level's Gaussian at its full width on the ring: its blur plus the
// pyramid's own filters, (2/3) 4^(level + 1) - 7/6 ring pixels^2.
double full_width(const int level, const float sigma_texels) {
    const double texel = std::ldexp(1.0, level + 1);
    const double pyramid = (2.0 / 3.0) * std::ldexp(1.0, 2 * level + 2) - 7.0 / 6.0;
    const double blur = sigma_texels * texel;
    return std::sqrt(blur * blur + pyramid);
}

// The plan's Gaussians at their full widths on the ring.
std::vector<Gaussian> gaussians(const renderer::frame::WorldRtGlarePlan& plan) {
    std::vector<Gaussian> out;
    if (plan.direct_weight > 0.0f) {
        out.push_back({plan.direct_weight, plan.direct_sigma});
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (plan.near_weight[slot] > 0.0f) {
            out.push_back({plan.near_weight[slot], plan.near_sigma[slot]});
        }
    }
    for (int level = 0; level < static_cast<int>(renderer::frame::kWorldRtGlareLevels); ++level) {
        if (plan.level_weight[level] > 0.0f) {
            out.push_back({plan.level_weight[level], full_width(level, plan.level_sigma[level])});
        }
    }
    for (std::uint32_t wide = 0; wide < plan.wide_count; ++wide) {
        if (plan.wide_sigma[wide] > 0.0f) {
            out.push_back({plan.wide_weight[wide], full_width(plan.top_level, plan.wide_sigma[wide])});
        }
    }
    return out;
}

// The constant term's veil per ring pixel from a pixel of excess: the width-0
// wide entry's weight over the 4^levels ring pixels a texel of the pyramid's
// top level stands for.
double constant_veil(const renderer::frame::WorldRtGlarePlan& plan, const std::uint32_t levels) {
    double veil = 0.0;
    for (std::uint32_t wide = 0; wide < plan.wide_count; ++wide) {
        if (plan.wide_sigma[wide] == 0.0f) {
            veil += plan.wide_weight[wide] / std::ldexp(1.0, 2 * static_cast<int>(levels));
        }
    }
    return veil;
}

// CIE 135/1999's general disability-glare function (Vos & van den Berg) for
// age 30 and brown eyes (p = 0.5), in 1/sr.
double cie_glare(double degrees) {
    const double age_factor = 1.0 + std::pow(30.0 / 62.5, 4.0);
    return 10.0 / std::pow(degrees, 3.0) + (5.0 / (degrees * degrees) + 0.05 / degrees) * age_factor + 2.5e-3 * 0.5;
}

void test_glare_gaussians_reproduce_the_cie_glare_function() {
    for (const Ring& ring : kRings) {
        const double d = degrees_per_pixel(ring);
        const auto plan = renderer::frame::world_rt_glare_plan(
            renderer::frame::world_rt_glare_levels(ring.width, ring.height), static_cast<float>(d), 30.0f, 0.5f,
            1.0f);
        const std::vector<Gaussian> parts = gaussians(plan);
        for (const double degrees : {0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0}) {
            // A pixel of excess light gives each pixel at r its solid angle
            // times the function: (d pi / 180)^2 f(r d) per pixel. Within a
            // pixel of it the light stays in the pixel; on rings of 0.1
            // degrees a pixel or more, the Gaussians under half a pixel the
            // plan leaves out would add up to 18% within two.
            const double r = degrees / d;
            if (r < 1.0 || (0.05 / d < 0.5 && r < 2.0)) {
                continue;
            }
            double veil = constant_veil(plan, renderer::frame::world_rt_glare_levels(ring.width, ring.height));
            for (const Gaussian& part : parts) {
                veil += part.weight * std::exp(-r * r / (2.0 * part.sigma_pixels * part.sigma_pixels))
                    / (2.0 * kPi * part.sigma_pixels * part.sigma_pixels);
            }
            const double cie = (d * kPi / 180.0) * (d * kPi / 180.0) * cie_glare(degrees);
            const std::string where = "glare Gaussians within 5% of the CIE function at " + std::to_string(degrees)
                + " degrees, " + std::to_string(ring.height) + " lines, " + std::to_string(ring.fov_degrees)
                + " degree field";
            require(std::abs(veil / cie - 1.0) < 0.05, where.c_str());
        }
    }
}

void test_each_glare_gaussian_has_two_samples_per_sigma_where_it_is_blurred() {
    for (const Ring& ring : kRings) {
        const auto plan = renderer::frame::world_rt_glare_plan(
            renderer::frame::world_rt_glare_levels(ring.width, ring.height),
            static_cast<float>(degrees_per_pixel(ring)), 30.0f, 0.5f, 1.0f);
        const double d = degrees_per_pixel(ring);
        require(plan.direct_weight == 0.0f || (plan.direct_sigma >= 0.5f && plan.direct_sigma < 1.0f),
            "the direct Gaussian is half a pixel to a pixel wide");
        // The ring's Gaussians limit the excess and take the scatter's colour
        // by their width in degrees, as the pyramid's do.
        require(plan.direct_weight == 0.0f || (plan.direct_core == (plan.direct_sigma * d <= 0.4 * 1.05)
            && plan.direct_tinted == (plan.direct_sigma * d >= 1.6 * 0.95)),
            "the direct Gaussian is classed by its width in degrees");
        for (int slot = 0; slot < 2; ++slot) {
            require(plan.near_weight[slot] == 0.0f || (plan.near_sigma[slot] >= 1.0f && plan.near_sigma[slot] < 4.0f),
                "the ring's separable Gaussians are one to four pixels wide");
            require(plan.near_weight[slot] == 0.0f || (plan.near_core[slot] == (plan.near_sigma[slot] * d <= 0.4 * 1.05)
                && plan.near_tinted[slot] == (plan.near_sigma[slot] * d >= 1.6 * 0.95)),
                "the ring's separable Gaussians are classed by their width in degrees");
        }
        for (int level = 0; level < static_cast<int>(renderer::frame::kWorldRtGlareLevels); ++level) {
            if (plan.level_weight[level] == 0.0f) {
                continue;
            }
            const double width = full_width(level, plan.level_sigma[level]);
            require(width / std::ldexp(1.0, level + 1) >= 2.0,
                "a level's Gaussian has at least two of its texels per sigma");
            require(plan.level_sigma[level] > 0.0f && plan.level_sigma[level] <= 4.0f,
                "a level's blur fits the shader's apron");
            // The core levels hold exactly the Gaussians within 0.4 degrees.
            require((level < static_cast<int>(plan.core_levels)) == (width * d <= 0.4 * 1.05),
                "the core levels hold the Gaussians within 0.4 degrees");
        }
        // The top level's wide Gaussians: at least four of its texels wide,
        // the first wide_core of them within 0.4 degrees, whose limited
        // excess the core levels then reach.
        for (std::uint32_t wide = 0; wide < plan.wide_count; ++wide) {
            if (plan.wide_sigma[wide] == 0.0f) {
                // The constant term: the last, uniform, limited by none.
                require(wide + 1 == plan.wide_count && wide >= plan.wide_core,
                    "the constant term is the last wide entry and takes all of the excess");
                continue;
            }
            const double width = full_width(plan.top_level, plan.wide_sigma[wide]);
            require(plan.top_level + 1 == static_cast<int>(renderer::frame::world_rt_glare_levels(ring.width,
                ring.height)), "wide Gaussians lie on the top level");
            require(width / std::ldexp(1.0, plan.top_level + 1) >= 4.0 * (1.0 - 1.0e-6),
                "a wide Gaussian is at least four of the top level's texels wide");
            require((wide < plan.wide_core) == (width * d <= 0.4 * 1.05),
                "the wide Gaussians within 0.4 degrees blur the limited excess");
        }
        require(plan.wide_core == 0 || static_cast<int>(plan.core_levels) == plan.top_level + 1,
            "the core levels reach a wide Gaussian within 0.4 degrees");
    }
}

}  // namespace

int main() {
    try {
        test_glare_gaussians_reproduce_the_cie_glare_function();
        test_each_glare_gaussian_has_two_samples_per_sigma_where_it_is_blurred();
        std::cout << "glare_plan_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "glare_plan_tests failed: " << error.what() << "\n";
        return 1;
    }
}
