#pragma once

#include <cmath>

namespace renderer::tests {

// Unpolarized dielectric reflectance at relative index eta = n_i / n_t
// (the Fresnel equations, pbrt-v4 section 9.3); 1 past the critical angle.
inline double fresnel_dielectric(double eta, double cos_i) {
    const double sin_t_sq = eta * eta * (1.0 - cos_i * cos_i);
    if (sin_t_sq >= 1.0) {
        return 1.0;
    }
    const double cos_t = std::sqrt(1.0 - sin_t_sq);
    const double rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    const double rp = (eta * cos_t - cos_i) / (eta * cos_t + cos_i);
    return 0.5 * (rs * rs + rp * rp);
}

}  // namespace renderer::tests
