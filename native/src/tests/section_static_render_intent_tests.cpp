#include "mesh/palette_section_admission.h"
#include "test_support.h"
#include <iostream>

namespace {
using namespace renderer;
using tests::require;
seam::DecodedSection section() {
    seam::DecodedSection s; s.section_generation = 3; s.block_palette = {0,1};
    s.block_indices.resize(R2_SECTION_BLOCK_COUNT); s.block_indices[0] = 1; return s;
}
seam::DecodedBlockStateRegistry registry() {
    seam::DecodedBlockStateRegistry states; states.registry_generation = 4;
    states.entries = {{"minecraft:air","",R2_BLOCKSTATE_FLAG_AIR|R2_BLOCKSTATE_FLAG_INVISIBLE},
        {"minecraft:chest","",R2_BLOCKSTATE_FLAG_BLOCK_ENTITY}};
    return states;
}
auto admission(const seam::DecodedBlockStateRegistry& states, const asset::ModelSource& models,
    bool definition_present = true) {
    return mesh::build_palette_section_admission(section(),{},models,nullptr, {},&states,
        nullptr,nullptr,[definition_present](const std::string&) -> std::optional<std::string> {
            return definition_present ? std::optional<std::string>(R"({"variants":{"":{"model":"block/test"}}})")
                : std::nullopt;
        });
}
void test_static_models_do_not_replace_block_entity_bodies() {
    auto states = registry();
    auto empty = admission(states,[](const std::string&) -> std::optional<std::string> {
        return R"({"elements":[]})";
    });
    require(!empty.available && empty.surface_resolution == scene::SectionSurfaceResolution::BakedEmpty
        && empty.geometry.vertices.empty(),"successful empty static model has an explicit static-only certificate");
    auto body = admission(states,[](const std::string&) -> std::optional<std::string> {
        return R"({"textures":{"all":"block/stone"},"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"down":{"texture":"#all"},"up":{"texture":"#all"},"north":{"texture":"#all"},"south":{"texture":"#all"},"west":{"texture":"#all"},"east":{"texture":"#all"}}}]})";
    });
    require(body.available && body.geometry.quad_count == 6
        && body.surface_resolution == scene::SectionSurfaceResolution::Geometry,
        "block-entity flag cannot suppress actual blockstate-selected static geometry");
    states.entries[1].flags |= R2_BLOCKSTATE_FLAG_INVISIBLE;
    bool consulted = false;
    const auto invisible = admission(states,[&](const std::string&) -> std::optional<std::string> {
        consulted = true; throw std::runtime_error("invisible static body has no model lookup");
    });
    require(!consulted && !invisible.available
        && invisible.surface_resolution == scene::SectionSurfaceResolution::Invisible,
        "engine invisible intent removes only static model contribution, independently of actual BER coverage");
}
void test_failed_sources_never_certify_empty_static_geometry() {
    auto states = registry();
    for (bool definition_present : {true,false}) {
        auto result = admission(states,[](const std::string&) -> std::optional<std::string> {
            return std::nullopt;
        },definition_present);
        require(!result.available && result.surface_resolution == scene::SectionSurfaceResolution::Omitted,
            "missing model is an explicit omission, not a successfully empty model");
    }
    states.entries[1].flags |= R2_BLOCKSTATE_FLAG_FLUID|R2_BLOCKSTATE_FLAG_INVISIBLE;
    bool rejected = false;
    try { (void)admission(states,{}); }
    catch (const std::runtime_error& error) { rejected = std::string(error.what()) == "block-state-fluid-intent-unimplemented"; }
    require(rejected,"unimplemented fluid fact cannot disappear through static invisible intent");
}
}
int main() {
    try { test_static_models_do_not_replace_block_entity_bodies(); test_failed_sources_never_certify_empty_static_geometry();
        std::cout << "Static section render intent tests passed\n"; return 0; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
