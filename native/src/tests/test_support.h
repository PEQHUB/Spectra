#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace renderer::tests {

inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline void require_equal(int actual, int expected, const char* message) {
    if (actual != expected) {
        throw std::runtime_error(
            std::string(message) + ": actual=" + std::to_string(actual)
            + " expected=" + std::to_string(expected));
    }
}

inline void require_equal_u64(
    std::uint64_t actual,
    std::uint64_t expected,
    const char* message) {
    if (actual != expected) {
        throw std::runtime_error(
            std::string(message) + ": actual=" + std::to_string(actual)
            + " expected=" + std::to_string(expected));
    }
}

inline void require_near(float actual, float expected, const char* message) {
    if (std::abs(actual - expected) > 0.00001f) {
        throw std::runtime_error(
            std::string(message) + ": actual=" + std::to_string(actual)
            + " expected=" + std::to_string(expected));
    }
}

template <typename Handle>
Handle fake_handle(std::uintptr_t value) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<Handle>(value);
    } else {
        return static_cast<Handle>(value);
    }
}

}  // namespace renderer::tests
