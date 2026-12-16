#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "asset/block_model.h"
#include "asset/model_geometry.h"
#include "asset/resource_id.h"

// OptiFine-format connected textures: the rules in every pack's
// assets/<namespace>/optifine/ctm/**.properties, read and applied as
// Continuity reads and applies them (PepperCode1/Continuity, branch
// 26.3/dev, fe34da42). Continuity is the connected-texture mod for Fabric.
// Its random hash, its rule order and several defaults differ from
// OptiFine's.
//
// Every method Continuity registers applies: ctm (glass), ctm_compact,
// horizontal (bookshelf), vertical, horizontal+vertical (h+v),
// vertical+horizontal (v+h), top, random, repeat and fixed; and the
// overlays, which lay their tiles over a full face in quads of their own,
// tinted by tintIndex and tintBlock: overlay, overlay_ctm, overlay_random,
// overlay_repeat, overlay_fixed and Continuity's own overlay_horizontal,
// overlay_vertical, overlay_horizontal+vertical and
// overlay_vertical+horizontal. Neighbours are read within the section's
// one-cell halo; one outside what the mesher sees reads as air.
//
// Read and counted but never applied: a rule filtered by biome (the mesher
// gets each 4x4x4 cell's tint colours, not the block's biome, and biome
// names reach native only for the singleplayer region reader), one
// filtered by a block entity's name (names never reach native), one
// filtered by resourceCondition, and an overlay in the translucent layer
// (the tracer has no blended layer over a face).
//
// Where the native side lacks a fact Continuity reads, it stands in: a
// neighbour's collision shape is a full block where its model is a full
// cube, and a model with no quads lit from a face shows no texture there
// (Continuity takes its particle texture). An overlay's tint block tints as
// the mesher tints that block's own quads.

namespace renderer::asset {

class ResourcePackStack;

struct CtmTile {
    enum class Kind : std::uint8_t {
        // The quad shows `texture`.
        Texture,
        // <skip>, or a texture no pack has: the next rule is tried.
        Skip,
        // <default>: the quad keeps its texture and no further rule runs.
        Default,
    };
    Kind kind = Kind::Skip;
    TextureHandle texture = kNoTexture;
};

// The quad processor a rule runs: a sprite provider (random to ctm) under
// SimpleQuadProcessor, or SimpleOverlayQuadProcessor where the rule is an
// overlay; CompactCtmQuadProcessor; TopQuadProcessor; or
// StandardOverlayQuadProcessor (Overlay).
enum class CtmMethod : std::uint8_t {
    Random,
    Repeat,
    Fixed,
    Horizontal,
    Vertical,
    HorizontalVertical,
    VerticalHorizontal,
    Ctm,
    Compact,
    Top,
    Overlay,
    Unsupported,
};
// What a neighbour shares to connect (BasicConnectingCtmProperties.
// ConnectionType): its block, its texture on the same face, or its state.
enum class CtmConnect : std::uint8_t { Block, Tile, State };
enum class CtmSymmetry : std::uint8_t { None, Opposite, All };
enum class CtmOrient : std::uint8_t { None, StateAxis, Texture };

// One matchBlocks token: a block, with property values its states must
// take (none: every state).
struct CtmBlockToken {
    std::string block;
    std::vector<std::pair<std::string, std::vector<std::string>>> properties;
};

struct CtmRule {
    CtmMethod method = CtmMethod::Unsupported;
    // The properties file, namespace:path.
    std::string id;
    bool has_match_tiles = false;
    std::vector<TextureHandle> match_tiles;  // sorted
    bool has_match_blocks = false;
    std::vector<CtmBlockToken> match_blocks;
    // A block_<id> file's block, when it has no matchBlocks: it applies if
    // the block exists.
    std::string inferred_block;
    std::vector<CtmTile> tiles;
    std::uint8_t faces = 0x3F;  // bit per CubeFace
    // Inclusive ranges of the block's y, any of which matches; none: any y.
    std::vector<std::pair<std::int32_t, std::int32_t>> heights;
    // random: weights padded to the tile count (none: uniform), their sum.
    std::vector<std::uint32_t> weights;
    std::uint64_t weight_sum = 0;
    std::int32_t random_loops = 0;
    CtmSymmetry symmetry = CtmSymmetry::None;
    bool linked = false;
    // repeat
    std::int32_t width = 0;
    std::int32_t height = 0;
    CtmOrient orient = CtmOrient::None;
    // Synthetic handle for a stitched W x H repeat sheet (kNoTexture if not
    // stitchable), loaded by TextureStore as one contiguous wrapping image so
    // relief and filtering cross block boundaries without seams.
    TextureHandle repeat_sheet = kNoTexture;
    // The connecting methods (BasicConnectingCtmProperties and its
    // subclasses): what a neighbour shares to connect, and whether one
    // covered in front of the face connects instead as a seam.
    CtmConnect connect = CtmConnect::Tile;
    bool inner_seams = false;
    // ctm_compact: ctm.<n>=<tile> (CompactConnectingCtmProperties), the
    // tile the full method's tile n (0-46) gives instead, by n; a tile no
    // pack has (or <skip>, <default>) changes nothing.
    std::vector<std::pair<std::uint8_t, CtmTile>> replacements;
    // The overlays: the tiles are laid over the face rather than replacing
    // its texture, cut out (OverlayPropertiesSection).
    bool overlay = false;
    // tintIndex (-1: none) and tintBlock's block (empty: none); the overlay
    // is tinted only with both, and only where the registry has the block.
    std::int32_t tint_index = -1;
    std::string tint_block;
    // overlay (StandardOverlayCtmProperties): which neighbours lay it.
    bool has_connect_tiles = false;
    std::vector<TextureHandle> connect_tiles;  // sorted
    bool has_connect_blocks = false;
    std::vector<CtmBlockToken> connect_blocks;
};

// Which property values each block's states take, from the block state
// registry: a matchBlocks token naming a property or value its block lacks
// is dropped, as Continuity drops it.
class CtmBlockDomains {
public:
    void add_state(const std::string& block, const std::map<std::string, std::string>& properties);
    bool has_block(std::string_view block) const;
    bool has_property(std::string_view block, std::string_view property) const;
    bool has_value(std::string_view block, std::string_view property, std::string_view value) const;
    // Every value the block's states give the property is an integer.
    bool integer_property(std::string_view block, std::string_view property) const;

private:
    std::unordered_map<std::string, std::unordered_map<std::string, std::unordered_set<std::string>>> blocks_;
};

// One block state's view of the rules: for each texture its quads can show
// (its model's, and every tile a rule can give them), the rules that may
// change it, in Continuity's order.
struct CtmStateRules {
    struct Sprite {
        TextureHandle sprite = kNoTexture;
        // Into `rules`: the first pass's candidates, then the later passes'
        // (rules that name the texture in matchTiles).
        std::uint32_t first = 0;
        std::uint32_t count = 0;
        std::uint32_t later_first = 0;
        std::uint32_t later_count = 0;
    };
    std::vector<Sprite> sprites;  // sorted by sprite
    std::vector<std::uint32_t> rules;  // indices into CtmRules::rules()
    // Every texture a rule can give the state's quads, beyond its model's.
    std::vector<TextureHandle> tiles;
    // Overlay rules among `rules` whose overlays are tinted: a tintIndex,
    // and a tintBlock the registry has (sorted).
    std::vector<std::uint32_t> tinted;
    // The state's axis property: 0 x, 1 y or none, 2 z.
    std::uint8_t axis = 1;
    bool has_axis = false;

    const Sprite* find(TextureHandle sprite) const;
};

struct CtmCounters {
    // Properties files read.
    std::uint64_t files = 0;
    // Rules RADSER2 applies.
    std::uint64_t rules = 0;
    // Valid rules RADSER2 cannot apply (their method or filter).
    std::uint64_t unsupported_rules = 0;
    // Files Continuity ignores: optifineOnly, malformed, wrong tile count.
    std::uint64_t ignored_files = 0;
    // Files that could not be read, and pack listings that failed.
    std::uint64_t unreadable_files = 0;
    // Tiles naming a texture no pack has: they read as <skip>.
    std::uint64_t missing_tiles = 0;
    // Block states whose candidate rules could not be worked out: their
    // quads keep their textures.
    std::uint64_t failed_states = 0;
    // Quads meshed with a rule's tile.
    std::uint64_t tiled_quads = 0;
    // Quads whose texture a rule RADSER2 cannot apply names.
    std::uint64_t unsupported_quads = 0;
    // Quads whose linked rule could not see two blocks down.
    std::uint64_t linked_cut_quads = 0;
};

// How many of the two blocks directly below a block are the same block,
// counting down until one is not (0, 1 or 2); cut where the count stopped
// at a block the mesher cannot see, which it takes as another block.
struct CtmBelow {
    int same = 0;
    bool cut = false;
};

// Which overlay rules' block filters take a block state, asked of it as a
// neighbour (StandardOverlayQuadProcessor): matchBlocks, or a block_<id>
// file's block, and connectBlocks. Indices into CtmRules::rules(), sorted.
struct CtmNeighbourMatches {
    std::vector<std::uint32_t> match_blocks;
    std::vector<std::uint32_t> connect_blocks;
};

// A block near the quad's, as the mesher sees it.
struct CtmNeighbour {
    // In the section or its halo; anything else reads as air.
    bool seen = false;
    std::uint32_t state = 0;
    const std::string* block = nullptr;
    // BlockState.isSolidRender: the mesher's occluding full cube.
    bool solid_render = false;
    // BlockState.isCollisionShapeFullBlock: a full-cube model.
    bool full_collision = false;
    // Null where no overlay rule's block filter takes it.
    const CtmNeighbourMatches* matches = nullptr;
    // The mesher's, for CtmQuadPlace::shows.
    const void* model = nullptr;
};

// Where a quad is and what is around it, for CtmRules::apply.
struct CtmQuadPlace {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;
    // The quad's block state and block.
    std::uint32_t state = 0;
    const std::string* block = nullptr;
    // Asked only by linked rules.
    CtmBelow (*below)(const void* context) = nullptr;
    const void* context = nullptr;
    // Asked by the connecting methods and the overlays: the block at
    // `offset` from the quad's, each coordinate -1, 0 or 1.
    void (*neighbour)(const void* context, const std::int32_t offset[3], CtmNeighbour& out) = nullptr;
    // Whether the neighbour's model shows any of `sprites` (sorted) on its
    // quads lit from `face`, a CubeFace ordinal (SpriteCalculator.getSprites:
    // of a weighted model, the parts drawn from a random seeded with 42).
    bool (*shows)(const void* context, const CtmNeighbour& neighbour, int face, const TextureHandle* sprites,
        std::size_t count) = nullptr;
};

// A tile laid over the quad's face in a quad of its own
// (QuadUtil.emitOverlayQuad): a unit square on the face, cut out.
struct CtmOverlay {
    TextureHandle texture = kNoTexture;
    // The block whose colour tints it (RenderUtil.getTintColor); null for
    // none.
    const std::string* tint_block = nullptr;
};

struct CtmApplied {
    TextureHandle texture = kNoTexture;
    // When the final tile came from a stitchable Repeat rule on an unrotated
    // unit face, the mesher can bind `repeat_sheet` and remap the quad's UVs
    // into [repeat_x/repeat_width .. (repeat_x+1)/repeat_width] x [repeat_y/repeat_height ..].
    TextureHandle repeat_sheet = kNoTexture;
    std::int32_t repeat_width = 0;
    std::int32_t repeat_height = 0;
    std::int32_t repeat_x = 0;
    std::int32_t repeat_y = 0;
    // Tiles overlay rules lay over the quad's face, in the order Continuity
    // emits them; the quad is a full face of its cell where there are any.
    std::vector<CtmOverlay> overlays;
    // ctm_compact cut the quad: these pieces of it, each with its tile,
    // stand in its place (in model units, as the quad).
    std::vector<BakedQuad> pieces;
    // A rule RADSER2 cannot apply named the quad's texture: Continuity
    // might have changed it.
    bool met_unsupported = false;
    // A linked rule's walk down reached a block the mesher cannot see.
    bool linked_cut = false;
};

class CtmRules {
public:
    // Reads every pack's rules. A pack that cannot be listed or a file that
    // cannot be read is left out and counted; anything else (out of memory)
    // throws.
    static std::shared_ptr<const CtmRules> load(const ResourcePackStack& packs);

    bool empty() const { return rules_.empty(); }
    const std::vector<CtmRule>& rules() const { return rules_; }
    // The Repeat rule whose stitched sheet handle is `handle`, or null.
    const CtmRule* find_repeat_sheet(TextureHandle handle) const;
    CtmCounters counters() const;
    // A meshed section's quads, added once per section.
    void add_quad_counts(std::uint64_t tiled, std::uint64_t unsupported, std::uint64_t linked_cut) const noexcept;
    void add_failed_state() const noexcept { failed_states_.fetch_add(1, std::memory_order_relaxed); }

    // The rules for a block state whose quads show `model_sprites`; null
    // when none can apply.
    std::shared_ptr<const CtmStateRules> for_state(
        const std::string& block,
        const std::map<std::string, std::string>& properties,
        const std::vector<TextureHandle>& model_sprites,
        const CtmBlockDomains& domains) const;

    // What the overlay rules' block filters make of a block state as a
    // neighbour; null when none takes it.
    std::shared_ptr<const CtmNeighbourMatches> for_neighbour(
        const std::string& block,
        const std::map<std::string, std::string>& properties,
        const CtmBlockDomains& domains) const;

    // What the quad becomes (CtmBlockStateModel's passes): at most four
    // passes, each running the rules for the quad's texture until one
    // changes it, stops or drops it.
    CtmApplied apply(const CtmStateRules& state, const BakedQuad& quad, const CtmQuadPlace& place) const;

private:
    std::vector<CtmRule> rules_;  // in Continuity's order
    // Rules naming a texture in matchTiles, by texture, in order.
    std::unordered_map<TextureHandle, std::vector<std::uint32_t>> by_tile_;
    // Rules without matchTiles, by the blocks they name, in order.
    std::unordered_map<std::string, std::vector<std::uint32_t>> by_block_;
    // The standard overlay rules with a block filter for neighbours.
    std::vector<std::uint32_t> neighbour_rules_;
    // Stitched repeat-sheet handle -> index into rules_.
    std::unordered_map<TextureHandle, std::uint32_t> repeat_sheets_;
    CtmCounters counters_;
    mutable std::atomic<std::uint64_t> tiled_quads_{0};
    mutable std::atomic<std::uint64_t> unsupported_quads_{0};
    mutable std::atomic<std::uint64_t> linked_cut_quads_{0};
    mutable std::atomic<std::uint64_t> failed_states_{0};
};

// The axis-aligned face a quad lights from (Fabric's lightFace): its own
// face where it lies in that face's plane, else the axis its normal leans
// most along, ties going to y, then x.
CubeFace ctm_light_face(const BakedQuad& quad);

// Continuity's MathUtil.mix: the seed a random rule picks a tile with.
std::int32_t ctm_random_seed(std::int32_t x, std::int32_t y, std::int32_t z, int face, int loops);

}  // namespace renderer::asset
