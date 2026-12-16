void test_authored_cutout_geometry_preservation() {
    const renderer::tests::TexturePackFixture pack;
    pack.texture("minecraft:block/tall_grass", 1, 1, {0x00336699u});
    const auto store = pack.store();
    for (int scenario = 0; scenario < 4; ++scenario) {
        auto first = south_quad("minecraft:block/tall_grass");
        auto second = scenario == 0 ? south_quad_reversed(renderer::asset::texture_id(first.texture)) : first;
        if (scenario == 0) second.vertices[0].uv = {.25f,0};
        if (scenario == 1) for (auto& vertex : second.vertices) vertex.position[2] += 1.0f/16384.0f;
        if (scenario == 2) for (auto& vertex : second.vertices) vertex.position[0] += 2.0f;
        const int section_x = scenario == 2 ? 32769 : 0;
        const auto geometry = build_section_geometry_from_baked_quads("authored-card-test",
            section_x,0,0,{first,second},store);
        check(geometry.quad_count == 2 && geometry.vertices.size() == 24 && geometry.uvs.size() == 16,
            "Every authored face survives: opposite UV, nearby plane, large-coordinate or identical faces");
    }
}

void test_cutout_material_rows() {
    const renderer::tests::TexturePackFixture pack;
    pack.texture("minecraft:block/tall_grass", 1, 1, {0x00336699u});
    const auto store = pack.store();
    // Native-palette thin cutout cards retain authored front/back quads before BLAS build.
    {
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads(
                "dim:0,0,0",
                0,
                0,
                0,
                {south_quad("minecraft:block/tall_grass"),
                 south_quad_reversed("minecraft:block/tall_grass")},
                store);

        check(g.quad_count == 2, "thin cutout: authored front/back cards preserved");
        check(g.vertices.size() == 24, "thin cutout: two authored cards vertices remain");
        check(g.uvs.size() == 16, "thin cutout: two authored cards uvs remain");
        check(g.materials.size() == 32, "thin cutout: both material rows remain");
        check(g.material_ids.size() == 2, "thin cutout: both material ids remain");
        check((g.materials[1] & 4) != 0, "thin cutout: cutout material flag remains");
        check(g.materials[7] == 128, "thin cutout: alpha cutoff remains");
        check(g.texture_slots.size() == 1 && g.materials[4] == static_cast<std::int32_t>(g.texture_slots[0])
                  && g.materials[20] == g.materials[4],
              "thin cutout: both cards name the one texture slot");
    }

    // Same plane + texture is not enough to collapse: authored UV-distinct cards must survive.
    {
        BakedQuad alternate_uv = south_quad("minecraft:block/tall_grass");
        alternate_uv.vertices[0].uv = {0.25f, 0.0f};
        const WorldRtSectionPayload g =
            build_section_geometry_from_baked_quads(
                "dim:0,0,0",
                0,
                0,
                0,
                {south_quad("minecraft:block/tall_grass"), alternate_uv},
                store);

        check(g.quad_count == 2, "thin cutout: UV-distinct coplanar cards are preserved");
        check(g.uvs.size() == 16, "thin cutout: UV-distinct cards keep both uv payloads");
    }
}
