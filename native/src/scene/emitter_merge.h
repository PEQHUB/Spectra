#pragma once

// A section's emitters as the lights RTXPT's next-event estimation draws of
// it from afar (rtxpt/lights_baker.h, merged_light_distance): every run of
// whole block faces that lie in one plane and glow alike becomes one
// rectangle of the same light, its area theirs and its intensity their sum;
// any other emitter, a face that glows in parts (its cells, emitter_cells.h)
// or one off the grid, stays as it is. The light the rectangles give off is the faces' to the last texel of
// their mean: only how NEE-AT draws it changes. RTXPT draws a point of a
// triangle light by its area (PolymorphicLight.hlsli, TriangleLight), so a
// wide one near a point would draw its far side as often as its near; from
// afar the faces' distances differ too little to matter.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "section_hit_blob.h"
#include "world_rt_material_layout.h"

namespace renderer::scene {

struct MergedEmitters {
    // The merged lights, each a rectangle of whole faces or an emitter as
    // it was; none when no two faces merge.
    std::vector<GpuSectionEmitter> lights;
    // For each emitter, the index of the light that holds it.
    std::vector<std::int32_t> light_of;
};

namespace emitter_merge_detail {

// A whole face of a block: a unit square on the block grid, facing along an
// axis, and what it glows with. Faces of one key lie in one plane and glow
// alike; u and v are its lowest corner along the plane's other two axes.
struct Face {
    std::tuple<int, float, float, std::int32_t, std::int32_t, std::int32_t, float> key;
    std::int64_t u = 0;
    std::int64_t v = 0;
    std::uint32_t emitter = 0;
};

inline bool whole_face(const GpuSectionEmitter& emitter, const std::uint32_t index, Face& face) {
    if ((emitter.material[0] & kWorldRtFlagEmissionMasked) != 0 || emitter.corners[1][3] != 1.0f
        || emitter.corners[3][3] != 1.0f || !(emitter.center_area[3] > 0.0f)) {
        return false;
    }
    int axis = -1;
    for (int k = 0; k < 3; ++k) {
        const float n = emitter.normal_power[k];
        if (n == 1.0f || n == -1.0f) {
            if (axis >= 0) {
                return false;
            }
            axis = k;
        } else if (n != 0.0f) {
            return false;
        }
    }
    if (axis < 0) {
        return false;
    }
    float low[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity()};
    float high[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()};
    for (int corner = 0; corner < 4; ++corner) {
        for (int k = 0; k < 3; ++k) {
            const float at = emitter.center_area[k] + emitter.corners[corner][k];
            low[k] = std::min(low[k], at);
            high[k] = std::max(high[k], at);
        }
    }
    const int a = (axis + 1) % 3;
    const int b = (axis + 2) % 3;
    if (low[axis] != high[axis] || high[a] - low[a] != 1.0f || high[b] - low[b] != 1.0f
        || std::floor(low[a]) != low[a] || std::floor(low[b]) != low[b]) {
        return false;
    }
    face.key = {axis, emitter.normal_power[axis], low[axis], emitter.material[0], emitter.material[1],
        emitter.material[2], emitter.normal_power[3] / emitter.center_area[3]};
    face.u = static_cast<std::int64_t>(low[a]);
    face.v = static_cast<std::int64_t>(low[b]);
    face.emitter = index;
    return true;
}

inline float at_least(const double value) {
    const float stored = static_cast<float>(value);
    return static_cast<double>(stored) < value ? std::nextafter(stored, std::numeric_limits<float>::infinity())
                                                : stored;
}

// The rectangle of width by height faces whose lowest is `first`, its
// corners in the order (u, v), (u + w, v), (u + w, v + h), (u, v + h).
inline GpuSectionEmitter rectangle(const std::vector<GpuSectionEmitter>& emitters, const Face& first,
    const std::int64_t width, const std::int64_t height, const std::vector<std::uint32_t>& members) {
    GpuSectionEmitter light = emitters[first.emitter];
    const int axis = std::get<0>(first.key);
    const int a = (axis + 1) % 3;
    const int b = (axis + 2) % 3;
    double area = 0.0;
    double intensity = 0.0;
    for (const std::uint32_t member : members) {
        area += emitters[member].center_area[3];
        intensity += emitters[member].normal_power[3];
    }
    double centre[3]{};
    centre[axis] = std::get<2>(first.key);
    centre[a] = static_cast<double>(first.u) + 0.5 * static_cast<double>(width);
    centre[b] = static_cast<double>(first.v) + 0.5 * static_cast<double>(height);
    const double corner_uv[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    for (int corner = 0; corner < 4; ++corner) {
        double at[3]{};
        at[axis] = centre[axis];
        at[a] = static_cast<double>(first.u) + corner_uv[corner][0] * static_cast<double>(width);
        at[b] = static_cast<double>(first.v) + corner_uv[corner][1] * static_cast<double>(height);
        for (int k = 0; k < 3; ++k) {
            light.corners[corner][k] = static_cast<float>(at[k] - centre[k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        light.center_area[k] = static_cast<float>(centre[k]);
    }
    light.center_area[3] = static_cast<float>(area);
    light.normal_power[3] = static_cast<float>(intensity);
    light.corners[0][3] = at_least(0.5 * std::sqrt(static_cast<double>(width * width + height * height)));
    light.corners[2][3] = static_cast<float>(intensity);
    return light;
}

}  // namespace emitter_merge_detail

// Greedy over each plane's faces of one key, in order of (v, u): a face no
// rectangle took yet starts one, as wide along u as the faces in its row
// run, then as tall along v as every row of that width does.
inline MergedEmitters merge_emitters(const std::vector<GpuSectionEmitter>& emitters) {
    using namespace emitter_merge_detail;
    MergedEmitters merged;
    merged.light_of.assign(emitters.size(), -1);
    std::vector<Face> faces;
    for (std::uint32_t index = 0; index < emitters.size(); ++index) {
        Face face;
        if (whole_face(emitters[index], index, face)) {
            faces.push_back(face);
        }
    }
    std::sort(faces.begin(), faces.end(), [](const Face& left, const Face& right) {
        return std::tie(left.key, left.v, left.u, left.emitter) < std::tie(right.key, right.v, right.u, right.emitter);
    });
    std::vector<bool> taken(faces.size(), false);
    const auto find = [&](const std::size_t from, const std::size_t to, const std::int64_t u, const std::int64_t v) {
        const auto at = std::lower_bound(faces.begin() + static_cast<std::ptrdiff_t>(from),
            faces.begin() + static_cast<std::ptrdiff_t>(to), std::make_pair(v, u),
            [](const Face& face, const std::pair<std::int64_t, std::int64_t>& vu) {
                return std::tie(face.v, face.u) < std::tie(vu.first, vu.second);
            });
        const std::size_t position = static_cast<std::size_t>(at - faces.begin());
        return position < to && faces[position].u == u && faces[position].v == v && !taken[position]
            ? position
            : std::numeric_limits<std::size_t>::max();
    };
    bool any = false;
    std::vector<std::uint32_t> members;
    for (std::size_t group = 0; group < faces.size();) {
        std::size_t end = group;
        while (end < faces.size() && faces[end].key == faces[group].key) {
            ++end;
        }
        for (std::size_t start = group; start < end; ++start) {
            if (taken[start]) {
                continue;
            }
            const Face& first = faces[start];
            std::int64_t width = 1;
            while (find(group, end, first.u + width, first.v) != std::numeric_limits<std::size_t>::max()) {
                ++width;
            }
            const auto row_free = [&](const std::int64_t dv) {
                for (std::int64_t du = 0; du < width; ++du) {
                    if (find(group, end, first.u + du, first.v + dv) == std::numeric_limits<std::size_t>::max()) {
                        return false;
                    }
                }
                return true;
            };
            std::int64_t height = 1;
            while (row_free(height)) {
                ++height;
            }
            members.clear();
            for (std::int64_t dv = 0; dv < height; ++dv) {
                for (std::int64_t du = 0; du < width; ++du) {
                    const std::size_t position = find(group, end, first.u + du, first.v + dv);
                    members.push_back(faces[position].emitter);
                    taken[position] = true;
                }
            }
            const std::int32_t light = static_cast<std::int32_t>(merged.lights.size());
            merged.lights.push_back(members.size() == 1 ? emitters[first.emitter]
                                                       : rectangle(emitters, first, width, height, members));
            merged.lights.back().merge[1] = light;
            for (const std::uint32_t member : members) {
                merged.light_of[member] = light;
            }
            any = any || members.size() > 1;
        }
        group = end;
    }
    if (!any) {
        return {};
    }
    for (std::uint32_t index = 0; index < emitters.size(); ++index) {
        if (merged.light_of[index] < 0) {
            merged.light_of[index] = static_cast<std::int32_t>(merged.lights.size());
            merged.lights.push_back(emitters[index]);
            merged.lights.back().merge[1] = merged.light_of[index];
        }
    }
    return merged;
}

}  // namespace renderer::scene
