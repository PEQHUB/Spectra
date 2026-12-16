#include "geometry_payload_hash.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <string_view>

namespace renderer::scene {
namespace {

// XXH64 (xxHash, 64-bit): eight bytes per step on four independent lanes.
// Each array is hashed with the previous hash as its seed, so a hash covers
// the arrays, their lengths and their order. The values only identify
// content: they are compared for equality and never stored across runs.
constexpr std::uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

std::uint64_t read64(const unsigned char* bytes) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

std::uint32_t read32(const unsigned char* bytes) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

std::uint64_t lane_round(std::uint64_t lane, const std::uint64_t input) {
    lane += input * kPrime2;
    return std::rotl(lane, 31) * kPrime1;
}

std::uint64_t merge_lane(std::uint64_t hash, const std::uint64_t lane) {
    hash ^= lane_round(0, lane);
    return hash * kPrime1 + kPrime4;
}

std::uint64_t xxh64(const void* data, const std::size_t size, const std::uint64_t seed) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    const unsigned char* const end = bytes + size;
    std::uint64_t hash = 0;
    if (size >= 32) {
        std::uint64_t lanes[4] = {
            seed + kPrime1 + kPrime2, seed + kPrime2, seed, seed - kPrime1};
        const unsigned char* const last_stripe = end - 32;
        do {
            lanes[0] = lane_round(lanes[0], read64(bytes));
            lanes[1] = lane_round(lanes[1], read64(bytes + 8));
            lanes[2] = lane_round(lanes[2], read64(bytes + 16));
            lanes[3] = lane_round(lanes[3], read64(bytes + 24));
            bytes += 32;
        } while (bytes <= last_stripe);
        hash = std::rotl(lanes[0], 1) + std::rotl(lanes[1], 7)
            + std::rotl(lanes[2], 12) + std::rotl(lanes[3], 18);
        for (const std::uint64_t lane : lanes) {
            hash = merge_lane(hash, lane);
        }
    } else {
        hash = seed + kPrime5;
    }
    hash += static_cast<std::uint64_t>(size);
    for (; end - bytes >= 8; bytes += 8) {
        hash ^= lane_round(0, read64(bytes));
        hash = std::rotl(hash, 27) * kPrime1 + kPrime4;
    }
    if (end - bytes >= 4) {
        hash ^= static_cast<std::uint64_t>(read32(bytes)) * kPrime1;
        hash = std::rotl(hash, 23) * kPrime2 + kPrime3;
        bytes += 4;
    }
    for (; bytes < end; ++bytes) {
        hash ^= static_cast<std::uint64_t>(*bytes) * kPrime5;
        hash = std::rotl(hash, 11) * kPrime1;
    }
    hash ^= hash >> 33;
    hash *= kPrime2;
    hash ^= hash >> 29;
    hash *= kPrime3;
    hash ^= hash >> 32;
    return hash;
}

template <typename T>
std::uint64_t hash_values(const std::uint64_t seed, const T* values, const std::size_t count) {
    return xxh64(values, count * sizeof(T), seed);
}

template <typename T>
std::uint64_t hash_values(const std::uint64_t seed, const std::vector<T>& values) {
    return hash_values(seed, values.data(), values.size());
}

std::uint64_t hash_text(const std::uint64_t seed, const std::string_view text) {
    return xxh64(text.data(), text.size(), seed);
}

std::string hex64(std::uint64_t value) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string text(16, '0');
    for (int i = 15; i >= 0; --i) {
        text[static_cast<std::size_t>(i)] = kDigits[value & 0xFu];
        value >>= 4;
    }
    return text;
}

}  // namespace

std::string geometry_hash(
    const std::vector<float>& vertices,
    const std::vector<float>& uvs,
    const std::vector<int32_t>& material_records,
    const std::vector<std::uint64_t>& material_ids,
    const std::uint64_t texture_store_id,
    const int quad_count) {
    const std::size_t quads = static_cast<std::size_t>(std::max(quad_count, 0));
    std::uint64_t hash = hash_text(0, "geometry-payload/v3");
    hash = hash_values(hash, &quad_count, 1);
    hash = hash_values(hash, vertices);
    hash = hash_values(hash, uvs);
    hash = hash_values(hash, material_records);
    hash = hash_values(hash, material_ids.data(), std::min(material_ids.size(), quads));
    hash = hash_values(hash, &texture_store_id, 1);
    return hex64(hash);
}

std::string geometry_blas_hash(
    const std::vector<float>& vertices,
    int quad_count) {
    std::uint64_t hash = hash_text(0, "geometry-blas/v2");
    hash = hash_values(hash, &quad_count, 1);
    hash = hash_values(hash, vertices);
    return hex64(hash);
}

}  // namespace renderer::scene
