package renderer.seam;

/**
 * Java mirror of {@code contracts/include/r2/r2_packet.h} (the binary wire format
 * source of truth). Hand-written; must stay byte-compatible. Native verifies the
 * C side with {@code static_assert}; the host encoders in {@code renderer.host}
 * write little-endian into a direct buffer using the sizes/enums below.
 */
public final class R2Abi {
    private R2Abi() {}

    /** Keep in sync with R2_ABI_MAJOR / R2_ABI_MINOR in r2_abi.h. */
    public static final int ABI_MAJOR = 1;
    public static final int ABI_MINOR = 4;

    /** "R2PK" as a little-endian u32 â€” matches R2_PACKET_MAGIC. */
    public static final int PACKET_MAGIC = 0x4B503252;

    // --- Schema hashes (see r2_packet.h) -------------------------------------
    public static final long SCHEMA_HASH_FRAME_SNAPSHOT = 0x7B1D3E96A4C2508FL;
    public static final long SCHEMA_HASH_RENDERER_CONTROL = 0xC7E3889D674B473AL;
    public static final long SCHEMA_HASH_MINECRAFT_FRAME_FACTS = 0x3392B4616AB8EE94L;
    public static final long SCHEMA_HASH_BLOCK_STATE_REGISTRY = 0x60EAF9E527664C9AL;
    public static final long SCHEMA_HASH_SOURCE_MANIFEST = 0x37E9B52C4A10F6D3L;
    public static final long SCHEMA_HASH_CHUNK_COLUMN = 0x8F2A61D4C3B7E519L;
    public static final long SCHEMA_HASH_CHUNK_COLUMN_REMOVE = 0xA3E8174C2D5B9F06L;
    public static final long SCHEMA_HASH_BIOME_COLORS = 0x6D4E0B93A1F2C578L;
    public static final long SCHEMA_HASH_ENTITY_FRAME = 0xF4F176F565027DC8L;
    public static final long SCHEMA_HASH_PARTICLE_FRAME = 0x7C3B5A1E92D4F086L;
    public static final long SCHEMA_HASH_WEATHER_FRAME = 0x4E91B6D2073AF8C5L;

    // --- Packet types (R2PacketType) ------------------------------------------
    public static final int PKT_FRAME_SNAPSHOT         = 3;
    public static final int PKT_RENDERER_CONTROL       = 5;
    public static final int PKT_MINECRAFT_FRAME_FACTS  = 6;
    public static final int PKT_BLOCK_STATE_REGISTRY    = 8;
    public static final int PKT_SOURCE_MANIFEST         = 9;
    public static final int PKT_CHUNK_COLUMN            = 15;
    public static final int PKT_CHUNK_COLUMN_REMOVE     = 16;
    public static final int PKT_BIOME_COLORS            = 17;
    public static final int PKT_ENTITY_FRAME            = 18;
    public static final int PKT_PARTICLE_FRAME          = 19;
    public static final int PKT_WEATHER_FRAME           = 20;

    // --- Reject reasons (R2RejectReason) -------------------------------------
    public static final int REJECT_NONE = 0;
    public static final int REJECT_SCHEMA_MISMATCH = 1;
    public static final int REJECT_UNKNOWN_RESOURCE_GENERATION = 2;
    public static final int REJECT_BAD_VERTEX_FORMAT = 3;
    public static final int REJECT_MATERIAL_OUT_OF_RANGE = 4;
    public static final int REJECT_PACKET_TOO_LARGE = 5;
    public static final int REJECT_DEVICE_LOST = 6;
    public static final int REJECT_BAD_PACKET_SIZE = 7;
    public static final int REJECT_BAD_BLOB_BOUNDS = 8;
    public static final int REJECT_BAD_INDEX_BOUNDS = 9;
    public static final int REJECT_STALE_WORLD_GENERATION = 10;
    public static final int REJECT_STALE_SECTION_GENERATION = 11;

    // --- Minecraft frame facts ----------------------------------------------
    public static final int MC_CONTENT_UNKNOWN = 0;
    public static final int MC_CONTENT_WORLD = 1;
    public static final int MC_CONTENT_SCREEN = 2;
    public static final int MC_CONTENT_LOADING_OVERLAY = 3;
    public static final int MC_CONTENT_DIAGNOSTIC = 4;

    public static final int MC_WEATHER_UNKNOWN = 0;
    public static final int MC_WEATHER_CLEAR = 1;
    public static final int MC_WEATHER_RAIN = 2;
    public static final int MC_WEATHER_THUNDER = 3;

    public static final int MC_FRAME_FACT_DIMENSION = 1 << 0;
    public static final int MC_FRAME_FACT_GAME_TIME = 1 << 1;
    public static final int MC_FRAME_FACT_DAY_TIME = 1 << 2;
    public static final int MC_FRAME_FACT_WEATHER_MODE = 1 << 3;
    public static final int MC_FRAME_FACT_CONTENT_MODE = 1 << 4;
    public static final int MC_FRAME_FACT_SCREEN_STATE = 1 << 5;
    public static final int MC_FRAME_FACT_WEATHER_INTENSITY = 1 << 6;
    public static final int MC_FRAME_FACT_DIMENSION_VISUALS = 1 << 7;
    public static final int MC_FRAME_FACT_SKY_RENDER_STATE = 1 << 8;
    public static final int MC_FRAME_FACT_FOG_RENDER_STATE = 1 << 9;
    public static final int MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS = 1 << 10;
    public static final int MC_FRAME_FACT_UI_COMPOSITION_STATE = 1 << 11;

    public static final int MC_FRAME_MISSING_SKY_MODEL = 1 << 0;
    public static final int MC_FRAME_MISSING_FOG = 1 << 1;
    public static final int MC_FRAME_MISSING_PLAYER_VISUAL_EFFECTS = 1 << 2;
    public static final int MC_FRAME_MISSING_UI_COMPOSITION = 1 << 3;
    public static final int MC_FRAME_MISSING_WEATHER_INTENSITY = 1 << 4;

    public static final int MC_DIMENSION_FIXED_TIME = 1 << 0;
    public static final int MC_DIMENSION_SKY_LIGHT = 1 << 1;
    public static final int MC_DIMENSION_CEILING = 1 << 2;
    public static final int MC_DIMENSION_ENDER_DRAGON_FIGHT = 1 << 3;
    public static final int MC_DIMENSION_CAN_HAVE_WEATHER = 1 << 4;

    public static final int MC_SKYBOX_UNKNOWN = 0;
    public static final int MC_SKYBOX_NONE = 1;
    public static final int MC_SKYBOX_OVERWORLD = 2;
    public static final int MC_SKYBOX_END = 3;

    public static final int MC_SKY_HAS_RENDER_STATE = 1 << 0;
    public static final int MC_SKY_SHOULD_RENDER_DARK_DISC = 1 << 1;
    public static final int MC_SKY_HAS_SUNRISE_SUNSET_COLOR = 1 << 2;
    public static final int MC_SKY_CLOUDS = 1 << 3;

    public static final int MC_PLAYER_VISUAL_BLINDNESS = 1 << 0;
    public static final int MC_PLAYER_VISUAL_DARKNESS = 1 << 1;
    public static final int MC_PLAYER_VISUAL_NIGHT_VISION = 1 << 2;
    public static final int MC_PLAYER_VISUAL_NAUSEA = 1 << 3;
    public static final int MC_PLAYER_VISUAL_FIRE_OVERLAY = 1 << 4;
    public static final int MC_PLAYER_VISUAL_WATER_OVERLAY = 1 << 5;
    public static final int MC_PLAYER_VISUAL_LAVA_OVERLAY = 1 << 6;
    public static final int MC_PLAYER_VISUAL_POWDER_SNOW = 1 << 7;
    public static final int MC_PLAYER_VISUAL_PORTAL_OVERLAY = 1 << 8;
    public static final int MC_PLAYER_VISUAL_HURT_TILT = 1 << 9;
    public static final int MC_PLAYER_VISUAL_INVISIBILITY = 1 << 10;

    public static final int MC_UI_COMPOSITION_GUI_PRESENT = 1 << 0;
    public static final int MC_UI_COMPOSITION_HUD_VISIBLE = 1 << 1;
    public static final int MC_UI_COMPOSITION_SCREEN = 1 << 2;
    public static final int MC_UI_COMPOSITION_OVERLAY = 1 << 3;
    public static final int MC_UI_COMPOSITION_IN_GAME_SCREEN = 1 << 4;
    public static final int MC_UI_COMPOSITION_PAUSED = 1 << 5;
    public static final int MC_UI_COMPOSITION_HUD_HIDDEN = 1 << 6;

    public static final int MC_FOG_UNKNOWN = 0;
    public static final int MC_FOG_LAVA = 1;
    public static final int MC_FOG_WATER = 2;
    public static final int MC_FOG_POWDER_SNOW = 3;
    public static final int MC_FOG_ATMOSPHERIC = 4;
    public static final int MC_FOG_NONE = 5;

    // --- Frozen struct sizes in bytes (native asserts these) ------------------
    public static final int PACKET_HEADER_BYTES         = 64;
    public static final int BLOB_REF_BYTES              = 16;
    public static final int FRAME_SNAPSHOT_BYTES        = 216;
    public static final int MINECRAFT_FRAME_FACTS_BYTES = 232;
    public static final int MC_FRAME_FACT_CAMERA_WATER_COLOR = 1 << 13;
    public static final int MC_FRAME_FACT_TEXTURE_TICKS = 1 << 14;
    public static final int MC_FRAME_FACT_CAMERA_SKY_LIGHT = 1 << 15;
    public static final int MC_FRAME_FACT_AMBIENT_LIGHT = 1 << 16;
    public static final int MC_FRAME_CAMERA_IN_ICE = 1;
    public static final int BLOCK_STATE_ENTRY_BYTES      = 24;
    public static final int STRING_SLICE_BYTES           = 8;
    public static final int BLOCK_STATE_REGISTRY_BYTES   = 56;
    public static final int SOURCE_MANIFEST_SOURCE_BYTES = 40;
    public static final int SOURCE_MANIFEST_LAYER_BYTES  = 24;
    public static final int SOURCE_MANIFEST_FILTER_BYTES = 24;
    public static final int SOURCE_MANIFEST_BYTES        = 96;
    public static final int CHUNK_COLUMN_BYTES            = 560;
    public static final int CHUNK_SECTION_BYTES           = 8;
    public static final int CHUNK_COLUMN_REMOVE_BYTES     = 16;
    public static final int BIOME_COLORS_BYTES            = 8;
    public static final int BIOME_COLOR_BYTES             = 32;
    public static final int ENTITY_FRAME_BYTES            = 100;
    public static final int ENTITY_TEXTURE_BYTES          = 16;
    public static final int ENTITY_MATERIAL_BYTES         = 16;
    // R2EntityMaterial.flags (r2_packet.h).
    public static final int ENTITY_MATERIAL_EMISSION_MASK = 0xF;
    public static final int ENTITY_MATERIAL_WHITE_SHIFT = 4;
    public static final int ENTITY_MATERIAL_RED = 1 << 8;
    public static final int ENTITY_MATERIAL_TRANSLUCENT = 1 << 9;
    public static final int ENTITY_RECORD_BYTES           = 24;
    public static final int ENTITY_QUAD_BYTES             = 68;
    public static final int ENTITY_WATER_MASK_BYTES       = 48;
    public static final int PARTICLE_FRAME_BYTES          = 64;
    public static final int PARTICLE_TEXTURE_BYTES        = 16;
    public static final int PARTICLE_MATERIAL_BYTES       = 12;
    public static final int PARTICLE_QUAD_BYTES           = 92;
    public static final int WEATHER_FRAME_BYTES           = 8 + 4 * 32;
    public static final int WEATHER_BOLT_BYTES            = 32;
    public static final int WEATHER_MAX_BOLTS             = 4;

    // --- Source manifest seam constants (see r2_packet.h) ---------------------
    public static final int SOURCE_KIND_DIRECTORY = 1;
    public static final int SOURCE_KIND_ZIP = 2;
    public static final int SOURCE_KIND_FORWARDED = 3;
    public static final int SOURCE_LAYER_ROOT_IS_ASSETS_ROOT = 1 << 0;
    public static final int SOURCE_RADSER2_MATERIALS = 1 << 0;

    // --- Entity frame seam constants (see r2_packet.h) ------------------------
    public static final int ENTITY_FRAME_MAX_QUADS = 65536;
    public static final int ENTITY_FRAME_MAX_MATERIALS = 4096;
    public static final int ENTITY_FRAME_MAX_NEW_TEXTURES = 256;
    public static final int ENTITY_TEXTURE_CAPACITY = 4096;
    public static final int ENTITY_TEXTURE_ID_MAX_BYTES = 128;
    public static final int ENTITY_TEXTURE_KIND_FILE = 0;
    public static final int ENTITY_FRAME_MAX_WATER_MASKS = 32;
    public static final int ENTITY_RECORD_ID = 1;
    public static final int ENTITY_RECORD_VIEW_MODEL = 2;
    public static final int ENTITY_RECORD_OFF_HAND = 4;
    public static final int ENTITY_RECORD_LEVEL_SHIFT = 8;
    public static final int ENTITY_RECORD_GROUP_SHIFT = 12;
    public static final int ENTITY_RECORD_LIGHT_IN_WATER = 1 << 24;
    public static final int ENTITY_OMIT_DISTANCE = 0;
    public static final int ENTITY_OMIT_DECLINED = 1;
    public static final int ENTITY_OMIT_CAMERA = 2;
    public static final int ENTITY_OMIT_BUDGET = 3;
    public static final int ENTITY_OMIT_EXCEPTION = 4;
    public static final int ENTITY_OMIT_DISSOLVE = 6;
    public static final int ENTITY_OMIT_TEXTURE_MATRIX = 7;
    public static final int ENTITY_OMIT_REPEATED_QUAD = 8;
    public static final int ENTITY_OMIT_GLINT = 9;
    public static final int ENTITY_OMIT_VERTEX_ALPHA = 11;
    public static final int ENTITY_OMIT_SUBMIT = 12;
    public static final int ENTITY_OMIT_TEXTURE = 13;
    public static final int ENTITY_OMIT_WATER_MASK = 14;
    public static final int ENTITY_OMIT_COUNT = 16;

    // --- Particle frame seam constants (see r2_packet.h) ----------------------
    public static final int PARTICLE_FRAME_MAX_QUADS = 32768;
    public static final int PARTICLE_FRAME_MAX_MATERIALS = 2048;
    public static final int PARTICLE_FRAME_MAX_NEW_TEXTURES = 256;
    public static final int PARTICLE_TEXTURE_CAPACITY = 2048;
    public static final int PARTICLE_TEXTURE_ID_MAX_BYTES = 128;
    public static final int PARTICLE_OMIT_BUDGET = 0;
    public static final int PARTICLE_OMIT_EXCEPTION = 1;
    public static final int PARTICLE_OMIT_TEXTURE = 2;
    public static final int PARTICLE_OMIT_MODEL = 3;
    public static final int PARTICLE_OMIT_COUNT = 8;
    public static final int PARTICLE_MATERIAL_TRANSLUCENT = 1 << 0;
    public static final int PARTICLE_MATERIAL_BLOCK = 1 << 1;
    public static final int PARTICLE_MATERIAL_BLACK_BODY_SHIFT = 8;
    public static final int PARTICLE_MATERIAL_BLACK_BODY_MASK = 15 << PARTICLE_MATERIAL_BLACK_BODY_SHIFT;

    // --- Terrain seam constants (see r2_packet.h) ------------------------------
    public static final int CHUNK_COLUMN_FLAG_FULL = 1 << 0;
    public static final int GRASS_MODIFIER_NONE = 0;
    public static final int GRASS_MODIFIER_DARK_FOREST = 1;
    public static final int GRASS_MODIFIER_SWAMP = 2;
    public static final int BIOME_PRECIPITATION = 1 << 0;
    public static final int BIOME_FROZEN = 1 << 1;

    // --- Block-state registry flags (R2BlockStateEntry.flags) ------------------
    /** Renders nothing; native skips resolve and treats it as a non-occluding neighbor. */
    public static final int BLOCKSTATE_FLAG_AIR = 1 << 0;
    public static final int BLOCKSTATE_FLAG_INVISIBLE = 1 << 1;
    public static final int BLOCKSTATE_FLAG_BLOCK_ENTITY = 1 << 2;
    public static final int BLOCKSTATE_FLAG_FLUID = 1 << 3;
    /** BlockState.getLightEmission(), 0..15, in bits 4..7. */
    public static final int BLOCKSTATE_LIGHT_EMISSION_SHIFT = 4;
    public static final int BLOCKSTATE_LIGHT_EMISSION_MASK = 15 << BLOCKSTATE_LIGHT_EMISSION_SHIFT;
    /** Some getFaceOcclusionShape(d) is not Shapes.block(): hides no neighbour face (glass, leaves). */
    public static final int BLOCKSTATE_FLAG_NOT_OCCLUDING = 1 << 8;
    /** skipRendering(state, state, d) per Direction ordinal, in bits 9..14. */
    public static final int BLOCKSTATE_SKIP_OWN_SHIFT = 9;
    public static final int BLOCKSTATE_SKIP_OWN_MASK = 63 << BLOCKSTATE_SKIP_OWN_SHIFT;
    /** BlockState.isSolid(): left out of a fluid corner's average height. */
    public static final int BLOCKSTATE_FLAG_SOLID = 1 << 15;
    /** BlockState.canOcclude(): its faces are opaque (slabs and stairs; not glass, leaves or doors). */
    public static final int BLOCKSTATE_FLAG_CAN_OCCLUDE = 1 << 16;
    public static final int BLOCKSTATE_FLAG_DEFAULT_STATE = 1 << 17;
    public static final int BLOCKSTATE_FLAG_KNOWN_MASK = 15 | BLOCKSTATE_LIGHT_EMISSION_MASK
        | BLOCKSTATE_FLAG_NOT_OCCLUDING | BLOCKSTATE_SKIP_OWN_MASK | BLOCKSTATE_FLAG_SOLID
        | BLOCKSTATE_FLAG_CAN_OCCLUDE | BLOCKSTATE_FLAG_DEFAULT_STATE;
    public static final int FLUID_KIND_MASK = 3;
    public static final int FLUID_KIND_WATER = 1;
    public static final int FLUID_KIND_LAVA = 2;
    public static final int FLUID_AMOUNT_SHIFT = 4;
    public static final int FLUID_AMOUNT_MASK = 15 << FLUID_AMOUNT_SHIFT;
    public static final int FLUID_SOURCE = 1 << 8;
    public static final int FLUID_FALLING = 1 << 9;
    public static final int FLUID_REPLACE_MODEL = 1 << 10;
    public static final int FLUID_KNOWN_MASK = FLUID_KIND_MASK | FLUID_AMOUNT_MASK
        | FLUID_SOURCE | FLUID_FALLING | FLUID_REPLACE_MODEL;
}
