// Portions of this file are translated from pbrt-v4, Copyright 1998-2020
// Matt Pharr, Wenzel Jakob and Greg Humphreys, under the Apache License 2.0
// (LICENSES/Apache-2.0.txt). Changes: fitted to RADSER2's one-sided emitter
// quads and its GPU node layout; each translated part names its pbrt-v4
// source.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace renderer::scene {

// pbrt-v4 LightBounds (src/pbrt/lights.h): where a light, or a group of
// lights, lies; the power it gives off (phi); and the directions it gives
// it off in: within theta_o of the axis w its surfaces' normals keep to, and
// up to theta_e past them (pi/2 for a Lambertian emitter). One-sided. No
// power marks an empty bounds.
struct LightTreeBounds {
    float min[3]{};
    float max[3]{};
    float w[3]{0.0f, 0.0f, 1.0f};
    float phi = 0.0f;
    float cos_theta_o = 1.0f;
    float cos_theta_e = 0.0f;
};

// pbrt-v4 Union(LightBounds, LightBounds).
LightTreeBounds light_tree_union(const LightTreeBounds& a, const LightTreeBounds& b);

// A node of a light tree as shaders/world_rt_emitters.glsl reads it: of its
// bounds only the sphere about their centre that holds them (pbrt-v4
// Bounds3::BoundingSphere), all pbrt-v4's importance reads of them.
struct GpuLightTreeNode {
    float center_radius[4]{};  // xyz: the bounds' centre (m); w: the sphere's radius (m)
    float w_phi[4]{};          // xyz: w; w: phi
    float cos_theta_o = 1.0f;
    float cos_theta_e = 0.0f;
    // A leaf's light, with kLightTreeLeaf in flags; else the index of the
    // node's first child, the second right after it.
    std::uint32_t child_or_light = 0;
    std::uint32_t flags = 0;
};

static_assert(sizeof(GpuLightTreeNode) == 48, "light tree node GPU stride changed");

inline constexpr std::uint32_t kLightTreeLeaf = 1u;

// A light tree from the root at 0, each interior node's two children side by
// side, which a descent reads together; and the bounds its root holds. No
// nodes without lights.
struct LightTree {
    std::vector<GpuLightTreeNode> nodes;
    LightTreeBounds root{};
};

// pbrt-v4 BVHLightSampler::buildBVH: a binary tree over `lights`, a leaf per
// light holding its index there. Lights without power are left out.
LightTree build_light_tree(std::span<const LightTreeBounds> lights);

// The frame's top level over the sections that hold lights, rebuilt as they
// stream in and out, in about a tenth of build_light_tree's time: its
// buckets, with each split weighed by the power times the surface area of
// either side's box alone, without the direction cones (over a section
// they are wide, and they cost a cone union per light per level); the
// bounds, cones included, then built from the leaves up. Splitting by
// power and area keeps neighbouring sections together, which the descent
// needs near the lights: halving the sections in Morton order split some
// from their neighbours high in the tree, and the torches by a bright
// neighbour then drew almost no samples.
LightTree build_light_tree_top(std::span<const LightTreeBounds> lights);

}  // namespace renderer::scene
