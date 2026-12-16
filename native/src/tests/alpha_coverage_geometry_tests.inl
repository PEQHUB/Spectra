void test_actual_alpha_coverage() {
    const auto fixture = read_source_file(std::filesystem::path("src")/"tests"/"fixtures"/"alpha-coverage-256.png");
    check(!fixture.empty(),"256 alpha fixture is present");
    if (fixture.empty()) return;
    const renderer::tests::TexturePackFixture pack;
    pack.file("assets/minecraft/textures/test/all-alpha.png",
        std::vector<std::uint8_t>(fixture.begin(), fixture.end()));
    const auto store = pack.store();
    const auto geometry = build_section_geometry_from_baked_quads("all-alpha",0,0,0,
        {south_quad("minecraft:test/all-alpha")},store);
    check(geometry.quad_count == 1 && geometry.materials[3] == 3 && geometry.materials[7] == 1,
        "fractional alpha plus binary holes selects translucent layer with only zero-alpha rejection");
    check((geometry.materials[1]&2) != 0 && (geometry.materials[1]&4) != 0,
        "translucency and alpha-zero any-hit coexist");
    const auto texels = store->texels(static_cast<std::uint32_t>(geometry.materials[4]));
    check(texels != nullptr && texels->albedo.texels.size() == 256u * 4u,"native decoder preserves all alpha values");
    if (texels == nullptr || texels->albedo.texels.size() != 256u * 4u) return;
    for (std::size_t i = 0; i < 256; ++i) {
        const unsigned alpha = texels->albedo.texels[i * 4 + 3];
        check(alpha == i,"decoded alpha byte matches source");
        check((alpha < static_cast<unsigned>(geometry.materials[7])) == (i == 0),
            "nearest any-hit threshold retains every authored nonzero alpha texel");
    }
    const renderer::tests::TexturePackFixture fractional;
    for (const auto& id : {"minecraft:block/plant", "minecraft:block/water_still", "minecraft:block/lava_still"}) {
        fractional.texture(id, 1, 1, {0x7F336699u});
    }
    const auto fractional_store = fractional.store();
    for (const auto& id : {"minecraft:block/plant", "minecraft:block/water_still", "minecraft:block/lava_still"}) {
        const auto partial = build_section_geometry_from_baked_quads("fractional",0,0,0,
            {south_quad(id)},fractional_store);
        check((partial.materials[1]&2) != 0 && (partial.materials[1]&4) == 0
            && partial.materials[3] == 3 && partial.materials[7] == 0,
            "uniform nonzero fractional alpha preserves geometry without a name-based exception");
    }
}
