void test_structured_material_geometry() {
    auto translucent = south_quad("minecraft:block/glass");
    translucent.force_translucent = true;
    auto cutout = translucent;
    cutout.force_translucent = false;
    const renderer::tests::TexturePackFixture pack;
    pack.texture("minecraft:block/glass", 1, 1, {0x00336699u});
    // The same texture may occur with distinct authored material intent. Do not
    // cache the force flag by texture or lose fractional alpha to cutout 128.
    const auto geometry = build_section_geometry_from_baked_quads("structured",0,0,0,
        {translucent,cutout},pack.store());
    check(geometry.quad_count == 2 && geometry.texture_slots.size() == 1,
        "authored material intent retains both faces with a shared texture");
    check((geometry.materials[1] & 2) != 0 && (geometry.materials[1] & 4) != 0
        && geometry.materials[3] == 3 && geometry.materials[7] == 1,
        "forced translucent retains authored intent and zero-alpha any-hit");
    check((geometry.materials[17] & 2) == 0 && geometry.materials[19] == 2
        && geometry.materials[23] == 128,
        "ordinary cutout retains its own threshold despite sharing a texture");
    const renderer::tests::TexturePackFixture opaque;
    opaque.texture("minecraft:block/glass", 1, 1, {0xFF336699u});
    const auto full = build_section_geometry_from_baked_quads("structured-opaque",0,0,0,
        {translucent},opaque.store());
    check((full.materials[1] & 2) != 0 && full.materials[3] == 3
        && full.materials[7] == 0,
        "opaque PNG does not erase explicit forced-translucent intent");
}
