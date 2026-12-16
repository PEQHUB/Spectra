// Connected-texture rules (asset/ctm_rules.h) against Continuity's own
// arithmetic, its values computed in Java from MathUtil and Mth.getSeed.

void test_ctm_random_seed() {
    struct Case {
        std::int32_t x, y, z;
        int face, loops;
        std::int32_t seed;
    };
    const Case cases[] = {
        {0, 0, 0, 0, 0, 984951887},
        {1, 64, -3, 1, 0, -995876237},
        {-30000000, -64, 29999999, 5, 9, 318365650},
        {123456, 319, -654321, 2, 2, -653229734},
        {-1, -1, -1, 4, 1, 823181028},
    };
    bool all = true;
    for (const Case& c : cases) {
        all &= renderer::asset::ctm_random_seed(c.x, c.y, c.z, c.face, c.loops) == c.seed;
    }
    check(all, "ctm: random seeds equal Continuity's MathUtil.mix");
}

// An up face of a full block at the given place.
renderer::asset::BakedQuad ctm_up_quad(renderer::asset::TextureHandle texture) {
    renderer::asset::BakedQuad quad{};
    quad.vertices = {{
        {{0.0f, 16.0f, 0.0f}, {0.0f, 0.0f}},
        {{0.0f, 16.0f, 16.0f}, {0.0f, 1.0f}},
        {{16.0f, 16.0f, 16.0f}, {1.0f, 1.0f}},
        {{16.0f, 16.0f, 0.0f}, {1.0f, 0.0f}},
    }};
    quad.normal = {0.0f, 1.0f, 0.0f};
    quad.face = renderer::asset::CubeFace::Up;
    quad.texture = texture;
    return quad;
}

// A north face of a full block, its texture unturned.
renderer::asset::BakedQuad ctm_north_quad(renderer::asset::TextureHandle texture) {
    renderer::asset::BakedQuad quad{};
    quad.vertices = {{
        {{16.0f, 16.0f, 0.0f}, {0.0f, 0.0f}},
        {{16.0f, 0.0f, 0.0f}, {0.0f, 1.0f}},
        {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f}},
        {{0.0f, 16.0f, 0.0f}, {1.0f, 0.0f}},
    }};
    quad.normal = {0.0f, 0.0f, -1.0f};
    quad.face = renderer::asset::CubeFace::North;
    quad.texture = texture;
    return quad;
}

// The blocks around a quad's, for the connecting methods and the overlays
// (asset::CtmQuadPlace), by offset from it: each with its state, its block,
// the textures its quads show on every face, whether it is a full, solid
// cube, and the overlay rules whose block filters take it. Anywhere else is
// air.
struct CtmTestBlock {
    std::uint32_t state = 0;
    std::string block;
    std::vector<renderer::asset::TextureHandle> sprites;
    bool full = true;
    std::shared_ptr<const renderer::asset::CtmNeighbourMatches> matches;
};
using CtmTestWorld = std::map<std::array<std::int32_t, 3>, CtmTestBlock>;

void ctm_test_neighbour(const void* context, const std::int32_t offset[3], renderer::asset::CtmNeighbour& out) {
    static const std::string air = "minecraft:air";
    const CtmTestWorld& world = *static_cast<const CtmTestWorld*>(context);
    out = {};
    out.seen = true;
    out.block = &air;
    if (const auto found = world.find({offset[0], offset[1], offset[2]}); found != world.end()) {
        const CtmTestBlock& block = found->second;
        out.state = block.state;
        out.block = &block.block;
        out.solid_render = block.full;
        out.full_collision = block.full;
        out.matches = block.matches.get();
        out.model = &block;
    }
}

bool ctm_test_shows(const void*, const renderer::asset::CtmNeighbour& neighbour, int,
    const renderer::asset::TextureHandle* sprites, std::size_t count) {
    const auto* block = static_cast<const CtmTestBlock*>(neighbour.model);
    return block != nullptr
        && std::any_of(block->sprites.begin(), block->sprites.end(), [&](renderer::asset::TextureHandle sprite) {
               return std::binary_search(sprites, sprites + count, sprite);
           });
}

// The quad's block, `state` of `block` at y 64, with `world` around it.
renderer::asset::CtmQuadPlace ctm_test_place(const CtmTestWorld& world, std::uint32_t state, const std::string& block) {
    renderer::asset::CtmQuadPlace place{0, 64, 0};
    place.state = state;
    place.block = &block;
    place.context = &world;
    place.neighbour = ctm_test_neighbour;
    place.shows = ctm_test_shows;
    return place;
}

// A rule file in the pack's optifine/ctm/<folder>/, with tiles 0 to
// count - 1 beside it.
void ctm_test_rule(const renderer::tests::TexturePackFixture& pack, const std::string& folder,
    const std::string& properties, int count) {
    const std::string base = "assets/minecraft/optifine/ctm/" + folder + "/";
    pack.file(base + folder + ".properties", std::vector<std::uint8_t>(properties.begin(), properties.end()));
    const std::vector<std::uint32_t> grey(4, 0xFF808080u);
    for (int i = 0; i < count; ++i) {
        pack.png(base + std::to_string(i) + ".png", 2, 2, grey);
    }
}

// Tile i of the rule in <folder>, as a texture.
renderer::asset::TextureHandle ctm_test_tile(const std::string& folder, int i) {
    return renderer::asset::intern_texture("minecraft:continuity_reserved/ctm/" + folder + "/" + std::to_string(i));
}

// The eight blocks around the quad's in the plane of an up face.
CtmTestWorld ctm_test_ring(const CtmTestBlock& block) {
    CtmTestWorld world;
    for (std::int32_t dx = -1; dx <= 1; ++dx) {
        for (std::int32_t dz = -1; dz <= 1; ++dz) {
            if (dx != 0 || dz != 0) {
                world[{dx, 0, dz}] = block;
            }
        }
    }
    return world;
}

void test_ctm_rules() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    const auto text = [&pack](const std::string& relative, const std::string& content) {
        pack.file(relative, std::vector<std::uint8_t>(content.begin(), content.end()));
    };
    const std::vector<std::uint32_t> grey(4, 0xFF808080u);
    const auto tile = [&pack, &grey](const std::string& relative) { pack.png(relative, 2, 2, grey); };
    // A 2x2 repeat over stone, tiles 0-3.
    text("assets/minecraft/optifine/ctm/stone/stone.properties",
        "method=repeat\nmatchTiles=stone\nwidth=2\nheight=2\ntiles=0-3\n");
    for (int i = 0; i < 4; ++i) {
        tile("assets/minecraft/optifine/ctm/stone/" + std::to_string(i) + ".png");
    }
    // Random over dirt's blocks, one tile per position whatever the face.
    text("assets/minecraft/optifine/ctm/dirt/dirt.properties",
        "method=random\nmatchBlocks=dirt\nsymmetry=all\ntiles=0-2\n");
    for (int i = 0; i < 3; ++i) {
        tile("assets/minecraft/optifine/ctm/dirt/" + std::to_string(i) + ".png");
    }
    // Ignored under Continuity, and a filter RADSER2 cannot apply: biomes
    // do not reach the native side.
    text("assets/minecraft/optifine/ctm/only/only.properties",
        "method=fixed\nmatchTiles=stone\ntiles=0\noptifineOnly=true\n");
    text("assets/minecraft/optifine/ctm/glass/glass.properties",
        "method=ctm\nmatchTiles=glass\ntiles=0-46\nbiomes=plains\n");
    // Java's Properties.load rejects a short \u escape, and Continuity the
    // file; an integer property value in Integer.parseInt's spelling.
    text("assets/minecraft/optifine/ctm/bad/bad.properties",
        "method=fixed\nmatchTiles=dirt\ntiles=0\nnote=\\u00Z\n");
    text("assets/minecraft/optifine/ctm/wheat/wheat.properties",
        "method=fixed\nmatchBlocks=wheat:age=07\ntiles=0\n");
    tile("assets/minecraft/optifine/ctm/wheat/0.png");
    // Bookshelves joined left to right, tiles 0-3.
    text("assets/minecraft/optifine/ctm/bookshelf/bookshelf.properties",
        "method=horizontal\nmatchTiles=bookshelf\ntiles=0-3\n");
    for (int i = 0; i < 4; ++i) {
        tile("assets/minecraft/optifine/ctm/bookshelf/" + std::to_string(i) + ".png");
    }

    const auto store = pack.store();
    const std::shared_ptr<const renderer::asset::CtmRules> rules = store->ctm_rules();
    const renderer::asset::CtmCounters counters = rules->counters();
    check(counters.files == 7 && counters.rules == 4 && counters.unsupported_rules == 1
              && counters.ignored_files == 2,
          "ctm: rules read, unsupported and ignored as Continuity loads them");

    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:stone", {});
    domains.add_state("minecraft:dirt", {});
    for (int age = 0; age <= 7; ++age) {
        domains.add_state("minecraft:wheat", {{"age", std::to_string(age)}});
    }
    const auto stone = intern_texture("minecraft:block/stone");
    const auto dirt = intern_texture("minecraft:block/dirt");
    const auto stone_state = rules->for_state("minecraft:stone", {}, {stone}, domains);
    const auto dirt_state = rules->for_state("minecraft:dirt", {}, {dirt}, domains);
    const auto shown = [&](const auto& state, renderer::asset::TextureHandle texture, int x, int y, int z) {
        return state ? rules->apply(*state, ctm_up_quad(texture), {x, y, z}).texture : texture;
    };
    const auto stone_tile = [](int i) {
        return intern_texture("minecraft:continuity_reserved/ctm/stone/" + std::to_string(i));
    };
    const auto dirt_tile = [](int i) {
        return intern_texture("minecraft:continuity_reserved/ctm/dirt/" + std::to_string(i));
    };
    // RepeatSpriteProvider, up: (x, z) mod (width, height), row by row.
    check(shown(stone_state, stone, 3, 10, 5) == stone_tile(3) && shown(stone_state, stone, -1, 10, -2) == stone_tile(1),
          "ctm: repeat tiles an up face by x and z, negative positions wrapped");
    // RandomIndexProvider.Unweighted: (seed & 0x7FFFFFFF) % 3, seeds from
    // Java.
    check(shown(dirt_state, dirt, 1, 64, -3) == dirt_tile(0) && shown(dirt_state, dirt, -7, 12, 40) == dirt_tile(2),
          "ctm: random picks Continuity's tile for the position");
    const auto wheat = intern_texture("minecraft:block/wheat_stage7");
    check(rules->for_state("minecraft:wheat", {{"age", "7"}}, {wheat}, domains) != nullptr
              && rules->for_state("minecraft:wheat", {{"age", "6"}}, {wheat}, domains) == nullptr,
          "ctm: matchBlocks reads an integer value as Integer.parseInt does");
    // A tile loads from optifine/ as Continuity's redirect reads it: its own
    // 2x2 texels, not the 16x16 missing texture.
    const renderer::texture::TextureFacts& loaded = store->facts(store->acquire(stone_tile(3)));
    check(loaded.width == 2 && loaded.height == 2, "ctm: a tile loads from its optifine path");

    // Bookshelves showed their plain texture: horizontal never applied.
    // Seen from the north, east is on the left: the row's west end (x 0)
    // is its right end, tile 2; the middle tile 1; the east end tile 0; a
    // bookshelf alone tile 3.
    domains.add_state("minecraft:bookshelf", {});
    const auto bookshelf = intern_texture("minecraft:block/bookshelf");
    const auto shelf_state = rules->for_state("minecraft:bookshelf", {}, {bookshelf}, domains);
    const std::string shelf_block = "minecraft:bookshelf";
    // A row of bookshelves along x at z 0, from x 0 to 2.
    const auto shelf = [&](std::int32_t x) {
        CtmTestWorld row;
        for (std::int32_t dx = -1; dx <= 1; ++dx) {
            if (dx != 0 && x + dx >= 0 && x + dx <= 2) {
                row[{dx, 0, 0}] = CtmTestBlock{1, shelf_block, {bookshelf}};
            }
        }
        return shelf_state ? rules->apply(*shelf_state, ctm_north_quad(bookshelf), ctm_test_place(row, 1, shelf_block)).texture
                           : bookshelf;
    };
    const auto shelf_tile = [](int i) {
        return intern_texture("minecraft:continuity_reserved/ctm/bookshelf/" + std::to_string(i));
    };
    check(shelf(0) == shelf_tile(2) && shelf(1) == shelf_tile(1) && shelf(2) == shelf_tile(0)
              && shelf(7) == shelf_tile(3),
          "ctm: horizontal joins a row of bookshelves end to end");
}

// The full method (CtmSpriteProvider) on an up face, whose texture's left,
// down, right and up are west, south, east and north. OptiFine's layout: 0
// alone, 1 joined right, 2 left and right, 24 up and down, 26 all round.
void test_ctm_full() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "glass", "method=ctm\nmatchTiles=glass\ntiles=0-46\n", 47);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:glass", {});
    const auto glass = intern_texture("minecraft:block/glass");
    const auto state = rules->for_state("minecraft:glass", {}, {glass}, domains);
    const std::string block = "minecraft:glass";
    const auto shown = [&](const CtmTestWorld& world) {
        return state ? rules->apply(*state, ctm_up_quad(glass), ctm_test_place(world, 1, block)).texture : glass;
    };
    const auto tile = [](int i) { return ctm_test_tile("glass", i); };
    const CtmTestBlock pane{1, block, {glass}};
    // Joined by tile: another block showing glass joins, stone does not.
    const CtmTestBlock tinted{2, "minecraft:tinted_glass", {glass}};
    const CtmTestBlock stone{3, "minecraft:stone", {intern_texture("minecraft:block/stone")}};
    check(shown({}) == tile(0) && shown({{{-1, 0, 0}, pane}, {{1, 0, 0}, pane}}) == tile(2)
              && shown(ctm_test_ring(pane)) == tile(26),
          "ctm: the full method picks Continuity's tile for the neighbours that join");
    check(shown({{{0, 0, -1}, pane}, {{0, 0, 1}, pane}, {{1, 0, 0}, stone}}) == tile(24)
              && shown({{{1, 0, 0}, tinted}}) == tile(1),
          "ctm: a neighbour joins by tile where it shows the quad's texture");
}

// ctm_compact (CompactCtmQuadProcessor) on an up face: each quarter takes
// its tile from the two sides it touches (0 unjoined, 3 joined left and
// right), the quad cut where they differ; ctm.26 turns the full method's
// tile 26 into tile 5.
void test_ctm_compact() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "bricks", "method=ctm_compact\nmatchTiles=stone_bricks\ntiles=0-5\nctm.26=5\n", 6);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:stone_bricks", {});
    const auto bricks = intern_texture("minecraft:block/stone_bricks");
    const auto state = rules->for_state("minecraft:stone_bricks", {}, {bricks}, domains);
    const std::string block = "minecraft:stone_bricks";
    const CtmTestBlock brick{1, block, {bricks}};
    const auto applied = [&](const CtmTestWorld& world) {
        return state ? rules->apply(*state, ctm_up_quad(bricks), ctm_test_place(world, 1, block))
                     : renderer::asset::CtmApplied{};
    };
    const auto tile = [](int i) { return ctm_test_tile("bricks", i); };
    const auto whole = [&](const CtmTestWorld& world, int i) {
        const renderer::asset::CtmApplied result = applied(world);
        return result.pieces.empty() && result.texture == tile(i);
    };
    check(whole({}, 0) && whole({{{-1, 0, 0}, brick}, {{1, 0, 0}, brick}}, 3) && whole(ctm_test_ring(brick), 5),
          "ctm_compact: a quad whose quarters agree takes their tile, or the ctm.26 replacement");
    // Joined east only: the west half unjoined, the east half joined left
    // and right, each piece's texture where the quad's was.
    const auto half = [](const renderer::asset::BakedQuad& piece, float x0, float x1) {
        float low = 16.0f;
        float high = 0.0f;
        bool uv = true;
        for (const renderer::asset::BakedVertex& vertex : piece.vertices) {
            low = std::min(low, vertex.position[0]);
            high = std::max(high, vertex.position[0]);
            uv = uv && std::abs(vertex.uv[0] - vertex.position[0] / 16.0f) < 1.0e-6f
                && std::abs(vertex.uv[1] - vertex.position[2] / 16.0f) < 1.0e-6f;
        }
        return low == x0 && high == x1 && uv;
    };
    const renderer::asset::CtmApplied east = applied({{{1, 0, 0}, brick}});
    check(east.pieces.size() == 2 && east.pieces[0].texture == tile(0) && half(east.pieces[0], 0.0f, 8.0f)
              && east.pieces[1].texture == tile(3) && half(east.pieces[1], 8.0f, 16.0f),
          "ctm_compact: a quad whose quarters differ is cut into halves with their tiles");
}

// horizontal+vertical and vertical+horizontal on a north face, whose
// texture's left, down, right and up are east, down, west and up: joined
// one way, the line's tile (0-3, as horizontal and vertical give them);
// else the other way's (4 joined after, 5 both, 6 before), less a
// neighbour that is itself joined the first way.
void test_ctm_horizontal_vertical() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "oak", "method=horizontal+vertical\nmatchBlocks=oak_planks\ntiles=0-6\n", 7);
    ctm_test_rule(pack, "spruce", "method=v+h\nmatchBlocks=spruce_planks\ntiles=0-6\n", 7);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:oak_planks", {});
    domains.add_state("minecraft:spruce_planks", {});
    const std::string oak = "minecraft:oak_planks";
    const std::string spruce = "minecraft:spruce_planks";
    // The quad's tile among its rule's, with the block's own beside it at
    // `offsets`.
    const auto shown = [&](const std::string& block, const std::string& folder,
                           std::initializer_list<std::array<std::int32_t, 3>> offsets) {
        const auto texture = intern_texture("minecraft:block/" + block.substr(10));
        const auto state = rules->for_state(block, {}, {texture}, domains);
        CtmTestWorld world;
        for (const auto& offset : offsets) {
            world[offset] = CtmTestBlock{1, block, {}};
        }
        const auto tiled = state ? rules->apply(*state, ctm_north_quad(texture), ctm_test_place(world, 1, block)).texture
                                 : texture;
        for (int i = 0; i < 7; ++i) {
            if (tiled == ctm_test_tile(folder, i)) {
                return i;
            }
        }
        return -1;
    };
    check(shown(oak, "oak", {{1, 0, 0}, {-1, 0, 0}}) == 1 && shown(oak, "oak", {{0, 1, 0}, {0, -1, 0}}) == 5
              && shown(oak, "oak", {{0, 1, 0}, {0, -1, 0}, {1, 1, 0}}) == 6 && shown(oak, "oak", {}) == 3,
          "h+v: a row, else a column, as Continuity tiles them");
    check(shown(spruce, "spruce", {{0, 1, 0}, {0, -1, 0}}) == 1 && shown(spruce, "spruce", {{1, 0, 0}, {-1, 0, 0}}) == 5
              && shown(spruce, "spruce", {}) == 3,
          "v+h: a column, else a row, as Continuity tiles them");
}

// top (TopQuadProcessor): a side face takes the tile where the next block
// up the block's axis is its block; the faces across the axis never do.
void test_ctm_top() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "log", "method=top\nmatchBlocks=oak_log\ntiles=0\n", 1);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    for (const char* axis : {"x", "y", "z"}) {
        domains.add_state("minecraft:oak_log", {{"axis", axis}});
    }
    const auto bark = intern_texture("minecraft:block/oak_log");
    const std::string block = "minecraft:oak_log";
    const CtmTestBlock log{1, block, {bark}};
    const auto shown = [&](const char* axis, const renderer::asset::BakedQuad& quad, const CtmTestWorld& world) {
        const auto state = rules->for_state(block, {{"axis", axis}}, {bark}, domains);
        return state ? rules->apply(*state, quad, ctm_test_place(world, 1, block)).texture : bark;
    };
    const auto tile = ctm_test_tile("log", 0);
    const renderer::asset::BakedQuad north = ctm_north_quad(bark);
    const renderer::asset::BakedQuad up = ctm_up_quad(bark);
    check(shown("y", north, {{{0, 1, 0}, log}}) == tile && shown("y", north, {{{0, -1, 0}, log}}) == bark
              && shown("y", up, {{{0, 1, 0}, log}}) == bark,
          "top: an upright log's side under another log takes the tile, its top does not");
    check(shown("x", north, {{{1, 0, 0}, log}}) == tile && shown("x", north, {{{0, 1, 0}, log}}) == bark,
          "top: a log lying along x looks east, not up");
}

// overlay (StandardOverlayQuadProcessor) on stone's up face: grass beside it
// (connectTiles) lays the tile for that side where nothing solid covers it,
// tinted (tintIndex, tintBlock): 9 from the left (west), 7 from the right,
// 16 the corner between left and up where the blocks there have the
// overlay themselves.
void test_ctm_overlay() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "grass",
        "method=overlay\nmatchBlocks=stone\nconnectTiles=grass_block_top\ntiles=0-16\n"
        "tintIndex=0\ntintBlock=grass_block\n",
        17);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:stone", {});
    domains.add_state("minecraft:dirt", {});
    domains.add_state("minecraft:grass_block", {});
    const auto stone = intern_texture("minecraft:block/stone");
    const auto dirt_texture = intern_texture("minecraft:block/dirt");
    const std::string block = "minecraft:stone";
    const auto state = rules->for_state(block, {}, {stone}, domains);
    const auto matches = [&](const std::string& name) { return rules->for_neighbour(name, {}, domains); };
    const CtmTestBlock rock{1, block, {stone}, true, matches(block)};
    const CtmTestBlock grass{2, "minecraft:grass_block", {intern_texture("minecraft:block/grass_block_top"), dirt_texture},
        true, matches("minecraft:grass_block")};
    const CtmTestBlock dirt{3, "minecraft:dirt", {dirt_texture}, true, matches("minecraft:dirt")};
    // The tiles laid, in order; -1 for one untinted, or over a quad whose
    // texture changed.
    const auto laid = [&](const CtmTestWorld& world) {
        std::vector<int> tiles;
        if (!state) {
            return tiles;
        }
        const renderer::asset::CtmApplied applied =
            rules->apply(*state, ctm_up_quad(stone), ctm_test_place(world, 1, block));
        for (const renderer::asset::CtmOverlay& overlay : applied.overlays) {
            int index = -1;
            for (int i = 0; i < 17; ++i) {
                if (overlay.texture == ctm_test_tile("grass", i)) {
                    index = i;
                }
            }
            tiles.push_back(overlay.tint_block != nullptr && applied.texture == stone ? index : -1);
        }
        return tiles;
    };
    check(laid({{{-1, 0, 0}, grass}}) == std::vector<int>{9}
              && laid({{{-1, 0, 0}, grass}, {{1, 0, 0}, grass}}) == std::vector<int>{9, 7},
          "overlay: grass beside stone lays its sides' tiles over it, tinted");
    check(laid({{{-1, 0, 0}, grass}, {{-1, 1, 0}, rock}}).empty() && laid({{{-1, 0, 0}, dirt}}).empty(),
          "overlay: nothing from grass under a solid block, nor from a block without the connect tile");
    check(laid({{{-1, 0, -1}, grass}, {{-1, 0, 0}, rock}, {{0, 0, -1}, rock}}) == std::vector<int>{16},
          "overlay: grass at a corner lays the corner tile between stones that have the overlay");
}

// The connecting overlays (SimpleOverlayQuadProcessor over a connecting
// method's tile): overlay_ctm lays the full method's tile over the face and
// keeps the quad's texture, unoriented unless told, so a quad whose texture
// is turned a quarter picks as an unturned one; Continuity's own
// overlay_h+v likewise.
void test_ctm_overlay_connected() {
    using renderer::asset::intern_texture;
    const renderer::tests::TexturePackFixture pack;
    ctm_test_rule(pack, "edge", "method=overlay_ctm\nmatchBlocks=stone\ntiles=0-46\ntintIndex=0\ntintBlock=spruce_leaves\n",
        47);
    ctm_test_rule(pack, "seam", "method=overlay_h+v\nmatchBlocks=andesite\ntiles=0-6\n", 7);
    const auto rules = renderer::asset::CtmRules::load(*pack.packs());
    renderer::asset::CtmBlockDomains domains;
    domains.add_state("minecraft:stone", {});
    domains.add_state("minecraft:andesite", {});
    domains.add_state("minecraft:spruce_leaves", {});
    // The tiles laid over `quad`, with the block's own at `offsets`; none
    // where the quad's texture changed or the tint is not as `tinted`.
    const auto laid = [&](const std::string& block, const renderer::asset::BakedQuad& quad, bool tinted,
                          std::initializer_list<std::array<std::int32_t, 3>> offsets) {
        std::vector<renderer::asset::TextureHandle> tiles;
        const auto state = rules->for_state(block, {}, {quad.texture}, domains);
        CtmTestWorld world;
        for (const auto& offset : offsets) {
            world[offset] = CtmTestBlock{1, block, {}};
        }
        if (state) {
            const renderer::asset::CtmApplied applied = rules->apply(*state, quad, ctm_test_place(world, 1, block));
            for (const renderer::asset::CtmOverlay& overlay : applied.overlays) {
                const bool kept = applied.texture == quad.texture && (overlay.tint_block != nullptr) == tinted;
                tiles.push_back(kept ? overlay.texture : renderer::asset::kNoTexture);
            }
        }
        return tiles;
    };
    const std::string stone = "minecraft:stone";
    const renderer::asset::BakedQuad up = ctm_up_quad(intern_texture("minecraft:block/stone"));
    renderer::asset::BakedQuad turned = up;
    for (std::size_t k = 0; k < 4; ++k) {
        turned.vertices[k].uv = up.vertices[(k + 1) % 4].uv;
    }
    const auto edge = [](int i) { return std::vector<renderer::asset::TextureHandle>{ctm_test_tile("edge", i)}; };
    check(laid(stone, up, true, {}) == edge(0) && laid(stone, up, true, {{-1, 0, 0}, {1, 0, 0}}) == edge(2)
              && laid(stone, turned, true, {{-1, 0, 0}, {1, 0, 0}}) == edge(2),
          "overlay_ctm: the full method's tile laid over the face, tinted, unoriented");
    const std::string andesite = "minecraft:andesite";
    check(laid(andesite, ctm_north_quad(intern_texture("minecraft:block/andesite")), false, {{0, 1, 0}, {0, -1, 0}})
              == std::vector<renderer::asset::TextureHandle>{ctm_test_tile("seam", 5)},
          "overlay_h+v: a column's tile laid over the face");
}
