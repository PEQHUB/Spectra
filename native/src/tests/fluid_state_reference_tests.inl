// Independent offline engine fixture: actual registry identities and FluidState height.
void test_engine_fluid_reference() {
    std::ifstream input(RADSER2_FLUID_REFERENCE_PATH,std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),{});
    std::size_t at = 0;
    const auto integer = [&]() {
        if (at + 4 > bytes.size()) throw std::runtime_error("truncated fluid oracle");
        std::uint32_t result = 0; std::memcpy(&result,bytes.data()+at,4); at += 4; return result;
    };
    const auto string = [&]() {
        const auto length = integer();
        if (length > bytes.size()-at) throw std::runtime_error("truncated fluid identity");
        std::string result(reinterpret_cast<const char*>(bytes.data()+at),length); at += length; return result;
    };
    check(integer() == 0x5232464cu && integer() == 1,"pinned engine fluid reference header");
    const auto count = integer(); check(count > 100,"fluid oracle covers full actual registry");
    unsigned intrinsic = 0, falling = 0;
    for (unsigned i = 0; i < count; ++i) {
        renderer::seam::DecodedBlockStateRegistry registry;
        registry.base_state_id = integer(); const auto flags = integer(), facts = integer(), height_bits = integer();
        float engine_height = 0; std::memcpy(&engine_height,&height_bits,4);
        const auto name = string(), variant = string();
        registry.entries = {{name,variant,flags,facts}};
        const auto fluid = renderer::mesh::make_fluid_resolver(registry)(registry.base_state_id);
        check(fluid.has_value(),"every actual fluid-bearing engine state resolves");
        if (fluid) {
            check(std::abs(renderer::mesh::fluid_own_height(fluid->level)-engine_height)<1e-7f,
                "exact engine FluidState own-height, including falling block levels 8..15");
            check(fluid->replace_model == ((facts & R2_FLUID_REPLACE_MODEL)!=0),
                "intrinsic fluids preserve actual static plant model independently");
            check(fluid->kind == ((facts & R2_FLUID_KIND_MASK)==R2_FLUID_KIND_WATER
                ? renderer::mesh::FluidKind::Water : renderer::mesh::FluidKind::Lava),"actual engine fluid kind");
        }
        if (facts & R2_FLUID_FALLING) ++falling;
        if (name == "minecraft:kelp" || name == "minecraft:seagrass" || name == "minecraft:bubble_column") ++intrinsic;
    }
    check(at == bytes.size() && falling >= 16 && intrinsic >= 3,"complete oracle includes intrinsic plants and all falling levels");
    // Names/properties alone cannot invent a fluid contribution.
    renderer::seam::DecodedBlockStateRegistry dry;
    dry.entries = {{"minecraft:water","level=0,waterlogged=true",0,0}};
    check(!renderer::mesh::make_fluid_resolver(dry)(0),"dry engine facts override name/property inference");
}

void test_waterlogged_static_model(const DecodedBlockStateRegistry& registry) {
    {
        const renderer::mesh::FluidResolver fluid_resolver =
            renderer::mesh::make_fluid_resolver(registry);
        const auto dry_pane = fluid_resolver(104);
        const auto waterlogged_pane = fluid_resolver(106);
        check(!dry_pane.has_value(), "fluid resolver: dry pane has no fluid contribution");
        check(waterlogged_pane.has_value(), "fluid resolver: waterlogged pane contributes water");
        check(waterlogged_pane.has_value()
                  && waterlogged_pane->kind == renderer::mesh::FluidKind::Water
                  && waterlogged_pane->level == 0
                  && !waterlogged_pane->replace_model,
              "fluid resolver: waterlogged pane keeps model geometry");
    }

}
