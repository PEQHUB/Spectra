/*
* Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
*
* NVIDIA CORPORATION and its licensors retain all intellectual property
* and proprietary rights in and to this software, related documentation
* and any modifications thereto.  Any use, reproduction, disclosure or
* distribution of this software and related documentation without an express
* license agreement from NVIDIA CORPORATION is strictly prohibited.
*
* This software contains source code provided by NVIDIA Corporation.
* Modified for RADSER2: Minecraft's lights, on NVRHI alone.
*/

#pragma once

#include <nvrhi/nvrhi.h>

#include <cstdint>
#include <memory>
#include <span>

namespace renderer::rtxpt {

// A section table row's emitters (scene/section_hit_blob.h
// GpuSectionEmitter), which NEE-AT draws as two triangle lights each.
struct EmitterRow {
    // The row's TLAS instance custom index.
    std::uint32_t row = 0;
    std::uint32_t emitter_count = 0;
    // The device address of its GpuSectionEmitter[emitter_count].
    std::uint64_t emitters = 0;
    // What the row's lights are known by from frame to frame: under the
    // same key and count they are the same lights, and their feedback
    // carries over.
    std::uint64_t key = 0;
    // The bounds of its lights (scene::LightTreeBounds), which give the
    // row's distance from the camera.
    float bounds_min[3]{};
    float bounds_max[3]{};
    // Its emitters merged (scene/emitter_merge.h), the same light in fewer
    // lights, which stand in for them past merged_light_distance; none
    // where no faces merge.
    std::uint32_t merged_count = 0;
    std::uint64_t merged = 0;
};

// A point light of the frame's own (RTXPT's analytic lights, LightsBaker::
// CollectAnalyticLightsCPU): its intensity per channel in the path tracer's
// units (cd, pre-exposed), and a spot's beam about its axis, which fades in
// between the cosines cos_edge and cos_full (LightShaping.hlsli). Its key
// names it from frame to frame, for NEE-AT's history.
struct AnalyticLight {
    std::uint32_t key = 0;
    float position[3]{};
    float intensity[3]{};
    bool spot = false;
    float axis[3]{0.f, 0.f, 1.f};
    float cos_edge = -1.f;
    float cos_full = -1.f;
};

// What a frame's bake knows of the view, the environment and the emitters
// (LightsBaker::BakeSettings), in world space.
struct LightsBakeSettings {
    // 0 uniform, 1 by power, 2 NEE-AT: power steered by the paths'
    // feedback, sampled per screen tile as well as globally.
    std::uint32_t importance_sampling = 2;
    // NEE-AT's global temporal feedback weight, at most 0.95: each light's
    // global weight is its power's, blended toward the light the last
    // frames' paths found it gave by this much (LightsBaker.hlsl). Every
    // light keeps a positive weight, so the converged image is the same.
    float global_feedback_weight = 0.75f;
    // The camera, whose frustum boosts the lights in view.
    float camera_position[3]{};
    float camera_direction[3]{0.f, 0.f, 1.f};
    float camera_up[3]{0.f, 1.f, 0.f};
    float vertical_fov_radians = 1.f;
    float aspect = 1.f;
    float near_z = 0.1f;
    // The extent the path tracer leaves its feedback at, this frame and the
    // last.
    std::uint32_t viewport[2]{};
    std::uint32_t previous_viewport[2]{};
    // The feedback starts over: what the last frames saw no longer applies.
    bool reset_feedback = false;
    // Reproject last frame's feedback through depth and motion vectors in
    // update_end; false when callers pass none (still_depth/still_motion).
    bool reproject = false;
    // The environment map's lights, whose radiance the cube holds times
    // environment_colour (EnvMapSceneParams::ColorMultiplier).
    bool environment = false;
    float environment_colour[3]{1.f, 1.f, 1.f};
    // How far from the camera (m) a row's merged lights stand in for its
    // emitters, give or take kMergeMargin, so a row near it keeps one.
    float merged_light_distance = 64.f;
    // The rows whose emitters NEE-AT draws, and the frame's point lights,
    // read during upload alone.
    std::span<const EmitterRow> emitter_rows;
    std::span<const AnalyticLight> analytic_lights;
    // Consecutive from frame to frame; a gap resets the feedback.
    std::int64_t frame_index = -1;
};

// RTXPT's LightsBaker (Rtxpt/Lighting/LightsBaker.cpp): every light the path
// tracer's next-event estimation draws, and how it draws them, remade each
// frame by RTXPT's own passes (Shaders/Libraries/LightsBaker). The
// environment map is cut into a quad tree of lights, every emitter of the
// rows given into two triangle lights (shaders/rtxpt/minecraft_emitters.hlsl),
// and between them go the frame's point lights. NEE-AT's feedback is
// reprojected by the depth and motion vectors given, or held still where
// none are.
class LightsBaker {
public:
    LightsBaker();
    ~LightsBaker();
    LightsBaker(const LightsBaker&) = delete;
    LightsBaker& operator=(const LightsBaker&) = delete;

    // The passes, and the buffers for feedback over width x height, an
    // environment map importance map of env_map_resolution square and a
    // section table of row_count rows; false when NVRHI cannot make one.
    bool create(nvrhi::IDevice& device, std::uint32_t width, std::uint32_t height, std::uint32_t env_map_resolution,
        std::uint32_t row_count);

    // This frame's lights and their weights (UpdateBegin), in two parts:
    // upload, what the CPU makes of them (the control data, the point lights,
    // the emitters' tasks) and the buffers' clears, all copies and fills,
    // which may go ahead of the pass that makes env_radiance_and_importance,
    // as they touch none of its resources; then update_begin, their passes,
    // before any tracing that samples them. env_radiance_and_importance is
    // the EnvMapImportance map of the environment's cube; minecraft_constants
    // the frame's MinecraftConstants (shaders/rtxpt/minecraft_constants.h),
    // whose emitter groups and pre-exposure the emitters' radiance takes as
    // the hits' does.
    void upload(nvrhi::ICommandList& commands, const LightsBakeSettings& settings,
        nvrhi::ITexture* env_radiance_and_importance, nvrhi::IBuffer* minecraft_constants);
    void update_begin(nvrhi::ICommandList& commands);
    // NEE-AT's local sampling from the last frame's feedback (UpdateEnd):
    // after update_begin, before the path tracer. Null textures hold the
    // view still.
    void update_end(nvrhi::ICommandList& commands, nvrhi::ITexture* depth, nvrhi::ITexture* motion_vectors);

    // The path tracer's light bindings (Bindings/LightingBindings.hlsli).
    nvrhi::IBuffer* control() const;                // t12 t_LightsCB
    nvrhi::IBuffer* lights() const;                 // t13 t_Lights
    nvrhi::IBuffer* lights_ex() const;              // t14 t_LightsEx
    nvrhi::IBuffer* proxy_counters() const;         // t15 t_LightProxyCounters
    nvrhi::IBuffer* proxy_indices() const;          // t16 t_LightProxyIndices
    nvrhi::IBuffer* local_sampling() const;         // t17 t_LightLocalSamplingBuffer
    nvrhi::ITexture* env_lookup_map() const;        // t18 t_EnvLookupMap
    nvrhi::IBuffer* weights_boost() const;          // t19 t_LightWeightsBoost
    nvrhi::ITexture* feedback_total_weight() const; // u20 u_LightFeedbackTotalWeight
    nvrhi::ITexture* feedback_candidates() const;   // u21 u_LightFeedbackCandidates
    // The bridge's: per section table row, its first emitter's light.
    nvrhi::IBuffer* emitter_light_bases() const;    // t2 t_EmitterLightBases

    // What the last bake's list held and left out (collect_emitters): its
    // lights, the environment's quads, the triangles and their clusters
    // together, and what every row's would have made it; and the rows that
    // got no lights because the list (NEEAT_MAX_LIGHTS), the emitter tasks
    // (LLB_MAX_PROC_TASKS) or the baker's rows ran out, each row counted
    // once, by the first of those it met, and the nearest of them (m, -1
    // for none): the rows go in nearest first. Of the rows, those whose
    // merged lights stood in, and what the list would have wanted with
    // every row's own emitters.
    struct Stats {
        std::uint32_t lights = 0;
        std::uint64_t lights_wanted = 0;
        std::uint32_t rows = 0;
        std::uint32_t rows_over_lights = 0;
        std::uint32_t rows_over_tasks = 0;
        std::uint32_t rows_over_index = 0;
        float nearest_left_out = -1.0f;
        std::uint32_t rows_merged = 0;
        std::uint64_t lights_unmerged = 0;
        bool overflowed() const {
            return lights_wanted > lights || rows_over_lights + rows_over_tasks + rows_over_index > 0;
        }
    };
    const Stats& stats() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace renderer::rtxpt
