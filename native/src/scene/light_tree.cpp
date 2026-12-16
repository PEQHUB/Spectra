// Portions of this file are translated from pbrt-v4, Copyright 1998-2020
// Matt Pharr, Wenzel Jakob and Greg Humphreys, under the Apache License 2.0
// (LICENSES/Apache-2.0.txt). Changes: fitted to RADSER2's one-sided emitter
// quads and its GPU node layout; each translated part names its pbrt-v4
// source.
#include "light_tree.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace renderer::scene {
namespace {

constexpr float kPi = std::numbers::pi_v<float>;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 vec(const float (&v)[3]) {
    return {v[0], v[1], v[2]};
}

Vec3 operator+(const Vec3 a, const Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 operator-(const Vec3 a, const Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 operator*(const Vec3 a, const float s) {
    return {a.x * s, a.y * s, a.z * s};
}

float dot(const Vec3 a, const Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

float length(const Vec3 v) {
    return std::sqrt(dot(v, v));
}

float component(const Vec3 v, const int axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

// pbrt-v4 SafeACos (src/pbrt/util/math.h).
float safe_acos(const float x) {
    return std::acos(std::clamp(x, -1.0f, 1.0f));
}

// pbrt-v4 DirectionCone (src/pbrt/util/vecmath.h): the directions within
// acos(cos_theta) of the unit axis w; an infinite cos_theta is empty.
struct DirectionCone {
    Vec3 w{0.0f, 0.0f, 1.0f};
    float cos_theta = std::numeric_limits<float>::infinity();
};

constexpr DirectionCone kEntireSphere{{0.0f, 0.0f, 1.0f}, -1.0f};

// The greatest float no greater than value, and the least no less: bounds
// stored as floats still hold what they bound.
float float_at_most(const double value) {
    const float stored = static_cast<float>(value);
    return static_cast<double>(stored) > value ? std::nextafter(stored, -std::numeric_limits<float>::infinity())
                                               : stored;
}

float float_at_least(const double value) {
    const float stored = static_cast<float>(value);
    return static_cast<double>(stored) < value ? std::nextafter(stored, std::numeric_limits<float>::infinity())
                                               : stored;
}

double sine_of(const double cosine) {
    return std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
}

double dot_exact(const Vec3 a, const Vec3 b) {
    return static_cast<double>(a.x) * b.x + static_cast<double>(a.y) * b.y + static_cast<double>(a.z) * b.z;
}

// The cosine of the angle from the unit axis w that holds every direction of
// cone c, alpha + theta_c with alpha the angle between w and c's axis, by
// cos(alpha + theta) = cos alpha cos theta - sin alpha sin theta, in double
// so that nearly parallel stored axes stay apart; -1 where that angle
// reaches pi.
double widened_cos(const Vec3 w, const DirectionCone& c) {
    const double cos_alpha = std::clamp(dot_exact(w, c.w), -1.0, 1.0);
    const double cos_theta = c.cos_theta;
    if (cos_theta < -cos_alpha) {
        return -1.0;
    }
    return cos_alpha * cos_theta - sine_of(cos_alpha) * sine_of(cos_theta);
}

// A cone that holds two cones (pbrt-v4 Union(DirectionCone, DirectionCone),
// src/pbrt/util/vecmath.cpp): either cone where it holds the other, as
// pbrt-v4 finds; else the cone about the normalized sum of their axes, each
// widened by its axis's angle to it, which needs no inverse trigonometry and
// is wider than pbrt-v4's merged cone by at most the two axes' spread. Its
// cosine is rounded down, as pbrt-v4's CompactLightBounds stores it
// (QuantizeCos), so the cone still holds both.
DirectionCone cone_union(const DirectionCone& a, const DirectionCone& b) {
    if (a.cos_theta == std::numeric_limits<float>::infinity()) {
        return b;
    }
    if (b.cos_theta == std::numeric_limits<float>::infinity()) {
        return a;
    }
    if (widened_cos(a.w, b) >= a.cos_theta) {
        return a;
    }
    if (widened_cos(b.w, a) >= b.cos_theta) {
        return b;
    }
    const Vec3 sum = a.w + b.w;
    const float sum_length = length(sum);
    if (!(sum_length > 1.0e-6f)) {
        return kEntireSphere;
    }
    // The cone about the axis as stored, so that its cosine holds both.
    const Vec3 w = sum * (1.0f / sum_length);
    const double cos_theta = std::min(widened_cos(w, a), widened_cos(w, b));
    return DirectionCone{w, std::max(-1.0f, float_at_most(cos_theta))};
}

// pbrt-v4 BVHLightSampler::EvaluateCost's M_omega: the measure of the
// directions lights within the cone (cos_theta_o, cos_theta_e) give their
// power off in.
float direction_measure(const float cos_theta_o, const float cos_theta_e) {
    const float theta_o = safe_acos(cos_theta_o);
    const float theta_e = safe_acos(cos_theta_e);
    const float theta_w = std::min(theta_o + theta_e, kPi);
    const float sin_theta_o = std::sqrt(std::max(0.0f, 1.0f - cos_theta_o * cos_theta_o));
    return 2.0f * kPi * (1.0f - cos_theta_o)
        + kPi / 2.0f
            * (2.0f * theta_w * sin_theta_o - std::cos(theta_o - 2.0f * theta_w)
                - 2.0f * theta_o * sin_theta_o + cos_theta_o);
}

// A block's lights face the six ways of its faces, so the cones a build
// weighs are few, and direction_measure's trigonometry was most of a
// section's tree: one build keeps the measures it found, by cone.
class DirectionMeasures {
public:
    float operator()(const float cos_theta_o, const float cos_theta_e) {
        const std::uint64_t key = (static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(cos_theta_o)) << 32)
            | std::bit_cast<std::uint32_t>(cos_theta_e);
        const std::size_t slot = static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> 60);
        if (!known_[slot] || keys_[slot] != key) {
            keys_[slot] = key;
            values_[slot] = direction_measure(cos_theta_o, cos_theta_e);
            known_[slot] = true;
        }
        return values_[slot];
    }

private:
    std::array<std::uint64_t, 16> keys_{};
    std::array<float, 16> values_{};
    std::array<bool, 16> known_{};
};

// pbrt-v4 BVHLightSampler::EvaluateCost: the lights' power times the measure
// of the directions they give it off in, times their bounds' surface area,
// stretched by Kr where the split runs across the node's long axis.
float evaluate_cost(
    const LightTreeBounds& b,
    const Vec3 node_diagonal,
    const int axis,
    DirectionMeasures& measures) {
    const float m_omega = measures(b.cos_theta_o, b.cos_theta_e);
    const float kr = std::max({node_diagonal.x, node_diagonal.y, node_diagonal.z})
        / component(node_diagonal, axis);
    const Vec3 extent = vec(b.max) - vec(b.min);
    const float surface_area = 2.0f * (extent.x * extent.y + extent.x * extent.z + extent.y * extent.z);
    return b.phi * m_omega * kr * surface_area;
}

Vec3 centroid(const LightTreeBounds& b) {
    return (vec(b.min) + vec(b.max)) * 0.5f;
}

// The radius reaches the bounds' farthest corner from the centre as stored,
// measured in double and rounded up, so the stored sphere holds the bounds.
GpuLightTreeNode make_node(
    const LightTreeBounds& b,
    const std::uint32_t child_or_light,
    const std::uint32_t flags) {
    GpuLightTreeNode node{};
    double squared = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        const float center = static_cast<float>(0.5 * (static_cast<double>(b.min[axis]) + b.max[axis]));
        node.center_radius[axis] = center;
        node.w_phi[axis] = b.w[axis];
        const double reach = std::max(
            std::abs(static_cast<double>(b.min[axis]) - center),
            std::abs(static_cast<double>(b.max[axis]) - center));
        squared += reach * reach;
    }
    node.center_radius[3] = float_at_least(std::sqrt(squared));
    node.w_phi[3] = b.phi;
    node.cos_theta_o = b.cos_theta_o;
    node.cos_theta_e = b.cos_theta_e;
    node.child_or_light = child_or_light;
    node.flags = flags;
    return node;
}

struct BuildLight {
    std::uint32_t index = 0;
    LightTreeBounds bounds{};
};

constexpr int kBuckets = 12;

int bucket_of(const Vec3 point, const Vec3 centroid_min, const Vec3 centroid_max, const int axis) {
    const float offset = (component(point, axis) - component(centroid_min, axis))
        / (component(centroid_max, axis) - component(centroid_min, axis));
    return std::clamp(static_cast<int>(static_cast<float>(kBuckets) * offset), 0, kBuckets - 1);
}

// pbrt-v4 BVHLightSampler::buildBVH: a light per leaf; else the split of the
// lights' centroids, among twelve buckets along each axis, that costs least
// (evaluate_cost), or the middle where none helps. Depth first from an
// explicit stack, since a lopsided split can nest as deep as there are
// lights. Each interior node bounds the lights below it directly (pbrt-v4
// takes the union of its two children's bounds), and an axis weighs all
// eleven of its splits, where pbrt-v4 skips the first.
void build(std::vector<BuildLight>& lights, std::vector<GpuLightTreeNode>& nodes) {
    struct Task {
        std::size_t start = 0;
        std::size_t end = 0;
        // Its node's place, taken when its parent was made.
        std::uint32_t node = 0;
    };
    nodes.emplace_back();
    DirectionMeasures measures;
    std::vector<Task> stack{Task{0, lights.size(), 0}};
    while (!stack.empty()) {
        const Task task = stack.back();
        stack.pop_back();
        if (task.end - task.start == 1) {
            nodes[task.node] = make_node(lights[task.start].bounds, lights[task.start].index, kLightTreeLeaf);
            continue;
        }
        LightTreeBounds bounds{};
        Vec3 centroid_min{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        Vec3 centroid_max{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
        for (std::size_t i = task.start; i < task.end; ++i) {
            bounds = light_tree_union(bounds, lights[i].bounds);
            const Vec3 c = centroid(lights[i].bounds);
            centroid_min = {std::min(centroid_min.x, c.x), std::min(centroid_min.y, c.y), std::min(centroid_min.z, c.z)};
            centroid_max = {std::max(centroid_max.x, c.x), std::max(centroid_max.y, c.y), std::max(centroid_max.z, c.z)};
        }
        const Vec3 diagonal = vec(bounds.max) - vec(bounds.min);

        float min_cost = std::numeric_limits<float>::infinity();
        int split_bucket = -1;
        int split_axis = -1;
        for (int axis = 0; axis < 3; ++axis) {
            if (component(centroid_max, axis) == component(centroid_min, axis)) {
                continue;
            }
            std::array<LightTreeBounds, kBuckets> buckets{};
            for (std::size_t i = task.start; i < task.end; ++i) {
                LightTreeBounds& bucket = buckets[static_cast<std::size_t>(
                    bucket_of(centroid(lights[i].bounds), centroid_min, centroid_max, axis))];
                bucket = light_tree_union(bucket, lights[i].bounds);
            }
            // The bounds below and above each split, as running unions from
            // either end (pbrt-v4 unions every bucket anew for each split).
            std::array<LightTreeBounds, kBuckets> below{};
            std::array<LightTreeBounds, kBuckets> above{};
            below[0] = buckets[0];
            for (int bucket = 1; bucket < kBuckets; ++bucket) {
                below[static_cast<std::size_t>(bucket)] = light_tree_union(
                    below[static_cast<std::size_t>(bucket - 1)], buckets[static_cast<std::size_t>(bucket)]);
            }
            above[kBuckets - 1] = buckets[kBuckets - 1];
            for (int bucket = kBuckets - 2; bucket >= 0; --bucket) {
                above[static_cast<std::size_t>(bucket)] = light_tree_union(
                    above[static_cast<std::size_t>(bucket + 1)], buckets[static_cast<std::size_t>(bucket)]);
            }
            for (int split = 0; split < kBuckets - 1; ++split) {
                const float cost = evaluate_cost(below[static_cast<std::size_t>(split)], diagonal, axis, measures)
                    + evaluate_cost(above[static_cast<std::size_t>(split + 1)], diagonal, axis, measures);
                if (cost > 0.0f && cost < min_cost) {
                    min_cost = cost;
                    split_bucket = split;
                    split_axis = axis;
                }
            }
        }

        std::size_t middle = (task.start + task.end) / 2;
        if (split_axis >= 0) {
            const auto split = std::partition(
                lights.begin() + static_cast<std::ptrdiff_t>(task.start),
                lights.begin() + static_cast<std::ptrdiff_t>(task.end),
                [&](const BuildLight& light) {
                    return bucket_of(centroid(light.bounds), centroid_min, centroid_max, split_axis) <= split_bucket;
                });
            const std::size_t partitioned = static_cast<std::size_t>(split - lights.begin());
            if (partitioned != task.start && partitioned != task.end) {
                middle = partitioned;
            }
        }
        // Two places side by side for the children; the first child next, so
        // that its children's places follow.
        const std::uint32_t children = static_cast<std::uint32_t>(nodes.size());
        nodes.resize(nodes.size() + 2u);
        nodes[task.node] = make_node(bounds, children, 0u);
        stack.push_back(Task{middle, task.end, children + 1u});
        stack.push_back(Task{task.start, middle, children});
    }
}

}  // namespace

LightTree build_light_tree_top(const std::span<const LightTreeBounds> lights) {
    LightTree tree{};
    struct Item {
        std::uint32_t index = 0;
        Vec3 centre{};
        Vec3 min{};
        Vec3 max{};
        float phi = 0.0f;
    };
    std::vector<Item> items;
    items.reserve(lights.size());
    for (std::size_t i = 0; i < lights.size(); ++i) {
        if (lights[i].phi > 0.0f && std::isfinite(lights[i].phi)) {
            items.push_back(Item{
                static_cast<std::uint32_t>(i), centroid(lights[i]), vec(lights[i].min), vec(lights[i].max), lights[i].phi});
        }
    }
    if (items.empty()) {
        return tree;
    }
    // A box and the power in it, which the splits weigh.
    struct Box {
        Vec3 min{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        Vec3 max{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
        float phi = 0.0f;
        void add(const Vec3 low, const Vec3 high, const float power) {
            min = {std::min(min.x, low.x), std::min(min.y, low.y), std::min(min.z, low.z)};
            max = {std::max(max.x, high.x), std::max(max.y, high.y), std::max(max.z, high.z)};
            phi = std::min(phi + power, std::numeric_limits<float>::max());
        }
        void add(const Box& other) {
            if (other.phi > 0.0f) {
                add(other.min, other.max, other.phi);
            }
        }
        float cost() const {
            if (!(phi > 0.0f)) {
                return 0.0f;
            }
            const Vec3 extent = max - min;
            return phi * 2.0f * (extent.x * extent.y + extent.x * extent.z + extent.y * extent.z);
        }
    };

    // The topology, each interior node's two children side by side; then
    // each node's bounds, direction cone included, from its children's,
    // last node first.
    struct Task {
        std::size_t start = 0;
        std::size_t end = 0;
        // Its node's place, taken when its parent was made.
        std::uint32_t node = 0;
    };
    std::vector<LightTreeBounds> bounds;
    bounds.reserve(items.size() * 2u - 1u);
    tree.nodes.reserve(items.size() * 2u - 1u);
    bounds.emplace_back();
    tree.nodes.emplace_back();
    std::vector<Task> stack{Task{0, items.size(), 0}};
    while (!stack.empty()) {
        const Task task = stack.back();
        stack.pop_back();
        if (task.end - task.start == 1) {
            tree.nodes[task.node].child_or_light = items[task.start].index;
            tree.nodes[task.node].flags = kLightTreeLeaf;
            bounds[task.node] = lights[items[task.start].index];
            continue;
        }
        Box all{};
        Vec3 centre_min = items[task.start].centre;
        Vec3 centre_max = items[task.start].centre;
        for (std::size_t i = task.start; i < task.end; ++i) {
            all.add(items[i].min, items[i].max, items[i].phi);
            const Vec3 c = items[i].centre;
            centre_min = {std::min(centre_min.x, c.x), std::min(centre_min.y, c.y), std::min(centre_min.z, c.z)};
            centre_max = {std::max(centre_max.x, c.x), std::max(centre_max.y, c.y), std::max(centre_max.z, c.z)};
        }
        const Vec3 diagonal = all.max - all.min;
        const float longest = std::max({diagonal.x, diagonal.y, diagonal.z});
        float min_cost = std::numeric_limits<float>::infinity();
        int split_bucket = -1;
        int split_axis = -1;
        for (int axis = 0; axis < 3; ++axis) {
            if (component(centre_max, axis) == component(centre_min, axis)) {
                continue;
            }
            std::array<Box, kBuckets> buckets{};
            for (std::size_t i = task.start; i < task.end; ++i) {
                buckets[static_cast<std::size_t>(bucket_of(items[i].centre, centre_min, centre_max, axis))].add(
                    items[i].min, items[i].max, items[i].phi);
            }
            std::array<Box, kBuckets> below{};
            std::array<Box, kBuckets> above{};
            below[0] = buckets[0];
            for (int bucket = 1; bucket < kBuckets; ++bucket) {
                below[static_cast<std::size_t>(bucket)] = below[static_cast<std::size_t>(bucket - 1)];
                below[static_cast<std::size_t>(bucket)].add(buckets[static_cast<std::size_t>(bucket)]);
            }
            above[kBuckets - 1] = buckets[kBuckets - 1];
            for (int bucket = kBuckets - 2; bucket >= 0; --bucket) {
                above[static_cast<std::size_t>(bucket)] = above[static_cast<std::size_t>(bucket + 1)];
                above[static_cast<std::size_t>(bucket)].add(buckets[static_cast<std::size_t>(bucket)]);
            }
            const float stretch = component(diagonal, axis) > 0.0f ? longest / component(diagonal, axis) : 1.0f;
            for (int split = 0; split < kBuckets - 1; ++split) {
                const float cost = stretch
                    * (below[static_cast<std::size_t>(split)].cost() + above[static_cast<std::size_t>(split + 1)].cost());
                if (cost > 0.0f && cost < min_cost) {
                    min_cost = cost;
                    split_bucket = split;
                    split_axis = axis;
                }
            }
        }
        std::size_t middle = (task.start + task.end) / 2;
        if (split_axis >= 0) {
            const auto split = std::partition(
                items.begin() + static_cast<std::ptrdiff_t>(task.start),
                items.begin() + static_cast<std::ptrdiff_t>(task.end),
                [&](const Item& item) {
                    return bucket_of(item.centre, centre_min, centre_max, split_axis) <= split_bucket;
                });
            const std::size_t partitioned = static_cast<std::size_t>(split - items.begin());
            if (partitioned != task.start && partitioned != task.end) {
                middle = partitioned;
            }
        }
        const std::uint32_t children = static_cast<std::uint32_t>(tree.nodes.size());
        tree.nodes.resize(tree.nodes.size() + 2u);
        bounds.resize(bounds.size() + 2u);
        tree.nodes[task.node].child_or_light = children;
        stack.push_back(Task{middle, task.end, children + 1u});
        stack.push_back(Task{task.start, middle, children});
    }
    for (std::size_t i = tree.nodes.size(); i-- > 0;) {
        GpuLightTreeNode& node = tree.nodes[i];
        if ((node.flags & kLightTreeLeaf) == 0u) {
            bounds[i] = light_tree_union(bounds[node.child_or_light], bounds[node.child_or_light + 1u]);
        }
        node = make_node(bounds[i], node.child_or_light, node.flags);
    }
    tree.root = bounds.front();
    return tree;
}

LightTreeBounds light_tree_union(const LightTreeBounds& a, const LightTreeBounds& b) {
    if (!(a.phi > 0.0f)) {
        return b;
    }
    if (!(b.phi > 0.0f)) {
        return a;
    }
    const DirectionCone cone = cone_union(
        DirectionCone{vec(a.w), a.cos_theta_o},
        DirectionCone{vec(b.w), b.cos_theta_o});
    LightTreeBounds result{};
    for (int axis = 0; axis < 3; ++axis) {
        result.min[axis] = std::min(a.min[axis], b.min[axis]);
        result.max[axis] = std::max(a.max[axis], b.max[axis]);
    }
    result.w[0] = cone.w.x;
    result.w[1] = cone.w.y;
    result.w[2] = cone.w.z;
    result.phi = std::min(a.phi + b.phi, std::numeric_limits<float>::max());
    result.cos_theta_o = cone.cos_theta;
    result.cos_theta_e = std::min(a.cos_theta_e, b.cos_theta_e);
    return result;
}

LightTree build_light_tree(const std::span<const LightTreeBounds> lights) {
    std::vector<BuildLight> build_lights;
    build_lights.reserve(lights.size());
    LightTree tree{};
    for (std::size_t i = 0; i < lights.size(); ++i) {
        if (lights[i].phi > 0.0f && std::isfinite(lights[i].phi)) {
            build_lights.push_back(BuildLight{static_cast<std::uint32_t>(i), lights[i]});
            tree.root = light_tree_union(tree.root, lights[i]);
        }
    }
    if (build_lights.empty()) {
        return tree;
    }
    tree.nodes.reserve(build_lights.size() * 2u - 1u);
    build(build_lights, tree.nodes);
    return tree;
}

}  // namespace renderer::scene
