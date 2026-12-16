void test_invalid_fluid_facts() {
    const auto water = R2_FLUID_KIND_WATER | (8u << R2_FLUID_AMOUNT_SHIFT) | R2_FLUID_SOURCE;
    for (auto pair : std::vector<std::pair<std::uint32_t,std::uint32_t>>{
        {R2_BLOCKSTATE_FLAG_FLUID,0}, {0,water}, {R2_BLOCKSTATE_FLAG_FLUID|R2_BLOCKSTATE_FLAG_AIR,water},
        {R2_BLOCKSTATE_FLAG_FLUID,water|(1u<<31)}, {R2_BLOCKSTATE_FLAG_FLUID,3|(8u<<R2_FLUID_AMOUNT_SHIFT)},
        {R2_BLOCKSTATE_FLAG_FLUID,R2_FLUID_KIND_WATER|(9u<<R2_FLUID_AMOUNT_SHIFT)},
        {R2_BLOCKSTATE_FLAG_FLUID,R2_FLUID_KIND_WATER|(7u<<R2_FLUID_AMOUNT_SHIFT)|R2_FLUID_SOURCE}}) {
        BuildConfig cfg; cfg.entries = {{"minecraft:water","",pair.first,pair.second}};
        const auto bytes = build(cfg); const auto decoded = decode_block_state_registry(bytes.data(),bytes.size());
        check(!decoded.ok && decoded.reason == R2_REJECT_SCHEMA_MISMATCH && decoded.registry.entries.empty(),
            "inconsistent/unknown fluid facts reject without a partial registry");
    }
}
