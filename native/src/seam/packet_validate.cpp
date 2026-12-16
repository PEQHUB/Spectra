#include "packet_validation.h"
#include "entity_frame_packet.h"
#include "particle_frame_packet.h"

#include <cmath>
#include <cstddef>
#include <limits>

#include "packet_bytes.h"

namespace renderer::seam {
namespace {

PacketValidationResult fail(R2RejectReason reason, const char* detail, uint16_t packet_type = R2_PKT_INVALID, uint64_t sequence_id = 0) {
    return PacketValidationResult{false, reason, reject_reason_name(reason), detail, packet_type, sequence_id};
}

PacketValidationResult ok(uint16_t packet_type, uint64_t sequence_id) {
    return PacketValidationResult{true, R2_REJECT_NONE, reject_reason_name(R2_REJECT_NONE), "", packet_type, sequence_id};
}

bool all_finite(const float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

// Terrain content and removals do not depend on resource packs.
bool packet_type_allows_stale_resource_generation(uint16_t packet_type) {
    return packet_type == R2_PKT_CHUNK_COLUMN
        || packet_type == R2_PKT_CHUNK_COLUMN_REMOVE
        || packet_type == R2_PKT_BIOME_COLORS;
}

uint64_t expected_schema_hash(uint16_t packet_type) {
    switch (packet_type) {
        case R2_PKT_FRAME_SNAPSHOT:
            return R2_SCHEMA_HASH_FRAME_SNAPSHOT;
        case R2_PKT_RENDERER_CONTROL:
            return R2_SCHEMA_HASH_RENDERER_CONTROL;
        case R2_PKT_MINECRAFT_FRAME_FACTS:
            return R2_SCHEMA_HASH_MINECRAFT_FRAME_FACTS;
        case R2_PKT_BLOCK_STATE_REGISTRY:
            return R2_SCHEMA_HASH_BLOCK_STATE_REGISTRY;
        case R2_PKT_SOURCE_MANIFEST:
            return R2_SCHEMA_HASH_SOURCE_MANIFEST;
        case R2_PKT_CHUNK_COLUMN:
            return R2_SCHEMA_HASH_CHUNK_COLUMN;
        case R2_PKT_CHUNK_COLUMN_REMOVE:
            return R2_SCHEMA_HASH_CHUNK_COLUMN_REMOVE;
        case R2_PKT_BIOME_COLORS:
            return R2_SCHEMA_HASH_BIOME_COLORS;
        case R2_PKT_ENTITY_FRAME:
            return R2_SCHEMA_HASH_ENTITY_FRAME;
        case R2_PKT_PARTICLE_FRAME:
            return R2_SCHEMA_HASH_PARTICLE_FRAME;
        case R2_PKT_WEATHER_FRAME:
            return R2_SCHEMA_HASH_WEATHER_FRAME;
        default:
            return 0;
    }
}

PacketValidationResult validate_frame_snapshot(const R2PacketHeader& header, const std::uint8_t* payload) {
    if (header.payloadBytes != sizeof(R2FrameSnapshot)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "FRAME_SNAPSHOT size mismatch", header.packetType, header.sequenceId);
    }
    const R2FrameSnapshot snapshot = packet_copy_from<R2FrameSnapshot>(payload);
    if (snapshot.viewportWidth == 0 || snapshot.viewportHeight == 0) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "FRAME_SNAPSHOT viewport is zero", header.packetType, header.sequenceId);
    }
    if (!all_finite(snapshot.viewMatrix, 16) || !all_finite(snapshot.projMatrix, 16)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "FRAME_SNAPSHOT matrices contain non-finite values", header.packetType, header.sequenceId);
    }
    if (!std::isfinite(snapshot.fovDegrees)
        || !std::isfinite(snapshot.aspectRatio)
        || snapshot.fovDegrees <= 0.0f
        || snapshot.aspectRatio <= 0.0f) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "FRAME_SNAPSHOT camera projection fields are invalid", header.packetType, header.sequenceId);
    }
    if ((snapshot.flags & ~1u) != 0) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "FRAME_SNAPSHOT flags include unknown bits", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

bool minecraft_content_mode_valid(std::uint32_t mode) {
    return mode == R2_MC_CONTENT_UNKNOWN
        || mode == R2_MC_CONTENT_WORLD
        || mode == R2_MC_CONTENT_SCREEN
        || mode == R2_MC_CONTENT_LOADING_OVERLAY
        || mode == R2_MC_CONTENT_DIAGNOSTIC;
}

bool minecraft_weather_mode_valid(std::uint32_t mode) {
    return mode == R2_MC_WEATHER_UNKNOWN
        || mode == R2_MC_WEATHER_CLEAR
        || mode == R2_MC_WEATHER_RAIN
        || mode == R2_MC_WEATHER_THUNDER;
}

bool minecraft_skybox_valid(std::uint32_t skybox) {
    return skybox == R2_MC_SKYBOX_UNKNOWN
        || skybox == R2_MC_SKYBOX_NONE
        || skybox == R2_MC_SKYBOX_OVERWORLD
        || skybox == R2_MC_SKYBOX_END;
}

bool minecraft_fog_type_valid(std::uint32_t fog_type) {
    return fog_type == R2_MC_FOG_UNKNOWN
        || fog_type == R2_MC_FOG_LAVA
        || fog_type == R2_MC_FOG_WATER
        || fog_type == R2_MC_FOG_POWDER_SNOW
        || fog_type == R2_MC_FOG_ATMOSPHERIC
        || fog_type == R2_MC_FOG_NONE;
}

bool normalized_float(float value) {
    return std::isfinite(value) && value >= 0.0f && value <= 1.0f;
}

bool finite_float(float value) {
    return std::isfinite(value);
}

PacketValidationResult validate_minecraft_frame_facts(const R2PacketHeader& header, const std::uint8_t* payload) {
    if (header.payloadBytes != sizeof(R2MinecraftFrameFacts)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS size mismatch", header.packetType, header.sequenceId);
    }
    const R2MinecraftFrameFacts facts = packet_copy_from<R2MinecraftFrameFacts>(payload);
    if (facts.frameId != header.frameId ||
        facts.worldGeneration != header.worldGeneration ||
        facts.resourceGeneration != header.resourceGeneration) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS payload generations do not match header", header.packetType, header.sequenceId);
    }
    if (!minecraft_content_mode_valid(facts.contentMode)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS content mode is unknown", header.packetType, header.sequenceId);
    }
    if (!minecraft_weather_mode_valid(facts.weatherMode)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS weather mode is unknown", header.packetType, header.sequenceId);
    }
    if (!normalized_float(facts.rainLevel) ||
        !normalized_float(facts.thunderLevel) ||
        !normalized_float(facts.partialTick) ||
        !normalized_float(facts.dimensionAmbientLight) ||
        !normalized_float(facts.skyRainBrightness) ||
        !normalized_float(facts.skyStarBrightness)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS weather levels must be normalized", header.packetType, header.sequenceId);
    }
    if (!finite_float(facts.skySunAngle) ||
        !finite_float(facts.skyMoonAngle) ||
        !finite_float(facts.skyStarAngle) ||
        !finite_float(facts.skyEndFlashIntensity) ||
        !finite_float(facts.skyEndFlashXAngle) ||
        !finite_float(facts.skyEndFlashYAngle) ||
        !finite_float(facts.fogColor[0]) ||
        !finite_float(facts.fogColor[1]) ||
        !finite_float(facts.fogColor[2]) ||
        !finite_float(facts.fogColor[3]) ||
        !finite_float(facts.fogEnvironmentalStart) ||
        !finite_float(facts.fogEnvironmentalEnd) ||
        !finite_float(facts.fogRenderDistanceStart) ||
        !finite_float(facts.fogRenderDistanceEnd) ||
        !finite_float(facts.fogSkyEnd) ||
        !finite_float(facts.fogCloudEnd)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS sky/fog floats must be finite", header.packetType, header.sequenceId);
    }
    if (!minecraft_skybox_valid(facts.skybox) || !minecraft_fog_type_valid(facts.fogType) || facts.moonPhase > 7) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS sky enum values are invalid", header.packetType, header.sequenceId);
    }
    constexpr std::uint32_t kKnownProvidedFacts =
        R2_MC_FRAME_FACT_DIMENSION
        | R2_MC_FRAME_FACT_GAME_TIME
        | R2_MC_FRAME_FACT_DAY_TIME
        | R2_MC_FRAME_FACT_WEATHER_MODE
        | R2_MC_FRAME_FACT_CONTENT_MODE
        | R2_MC_FRAME_FACT_SCREEN_STATE
        | R2_MC_FRAME_FACT_WEATHER_INTENSITY
        | R2_MC_FRAME_FACT_DIMENSION_VISUALS
        | R2_MC_FRAME_FACT_SKY_RENDER_STATE
        | R2_MC_FRAME_FACT_FOG_RENDER_STATE
        | R2_MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS
        | R2_MC_FRAME_FACT_UI_COMPOSITION_STATE
        | R2_MC_FRAME_FACT_TEXTURE_TICKS
        | R2_MC_FRAME_FACT_CAMERA_WATER_COLOR
        | R2_MC_FRAME_FACT_CAMERA_SKY_LIGHT
        | R2_MC_FRAME_FACT_AMBIENT_LIGHT;
    constexpr std::uint32_t kKnownMissingFacts =
        R2_MC_FRAME_MISSING_SKY_MODEL
        | R2_MC_FRAME_MISSING_FOG
        | R2_MC_FRAME_MISSING_PLAYER_VISUAL_EFFECTS
        | R2_MC_FRAME_MISSING_UI_COMPOSITION
        | R2_MC_FRAME_MISSING_WEATHER_INTENSITY;
    constexpr std::uint32_t kKnownDimensionFlags =
        R2_MC_DIMENSION_FIXED_TIME
        | R2_MC_DIMENSION_SKY_LIGHT
        | R2_MC_DIMENSION_CEILING
        | R2_MC_DIMENSION_ENDER_DRAGON_FIGHT
        | R2_MC_DIMENSION_CAN_HAVE_WEATHER;
    constexpr std::uint32_t kKnownSkyFlags =
        R2_MC_SKY_HAS_RENDER_STATE
        | R2_MC_SKY_SHOULD_RENDER_DARK_DISC
        | R2_MC_SKY_HAS_SUNRISE_SUNSET_COLOR
        | R2_MC_SKY_CLOUDS;
    constexpr std::uint32_t kKnownPlayerVisualEffects =
        R2_MC_PLAYER_VISUAL_BLINDNESS
        | R2_MC_PLAYER_VISUAL_DARKNESS
        | R2_MC_PLAYER_VISUAL_NIGHT_VISION
        | R2_MC_PLAYER_VISUAL_NAUSEA
        | R2_MC_PLAYER_VISUAL_FIRE_OVERLAY
        | R2_MC_PLAYER_VISUAL_WATER_OVERLAY
        | R2_MC_PLAYER_VISUAL_LAVA_OVERLAY
        | R2_MC_PLAYER_VISUAL_POWDER_SNOW
        | R2_MC_PLAYER_VISUAL_PORTAL_OVERLAY
        | R2_MC_PLAYER_VISUAL_HURT_TILT
        | R2_MC_PLAYER_VISUAL_INVISIBILITY;
    constexpr std::uint32_t kKnownUiCompositionFlags =
        R2_MC_UI_COMPOSITION_GUI_PRESENT
        | R2_MC_UI_COMPOSITION_HUD_VISIBLE
        | R2_MC_UI_COMPOSITION_SCREEN
        | R2_MC_UI_COMPOSITION_OVERLAY
        | R2_MC_UI_COMPOSITION_IN_GAME_SCREEN
        | R2_MC_UI_COMPOSITION_PAUSED
        | R2_MC_UI_COMPOSITION_HUD_HIDDEN;
    if ((facts.providedFactsMask & ~kKnownProvidedFacts) != 0 ||
        (facts.missingRequiredFactsMask & ~kKnownMissingFacts) != 0 ||
        (facts.dimensionFlags & ~kKnownDimensionFlags) != 0 ||
        (facts.skyFlags & ~kKnownSkyFlags) != 0 ||
        (facts.playerVisualEffectsMask & ~kKnownPlayerVisualEffects) != 0 ||
        (facts.uiCompositionFlags & ~kKnownUiCompositionFlags) != 0 ||
        (facts.flags & ~R2_MC_FRAME_CAMERA_IN_ICE) != 0
        || (facts.cameraWaterColor & ~0xFFFFFFu) != 0
        || (facts.cameraWaterColor != 0 && (facts.providedFactsMask & R2_MC_FRAME_FACT_CAMERA_WATER_COLOR) == 0)
        || facts.cameraSkyLight > 15u
        || (facts.cameraSkyLight != 0 && (facts.providedFactsMask & R2_MC_FRAME_FACT_CAMERA_SKY_LIGHT) == 0)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS masks or flags include unknown bits", header.packetType, header.sequenceId);
    }
    if ((facts.providedFactsMask & R2_MC_FRAME_FACT_UI_COMPOSITION_STATE) != 0 &&
        (facts.uiCompositionFlags & R2_MC_UI_COMPOSITION_GUI_PRESENT) == 0) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS claims UI state without a GUI", header.packetType, header.sequenceId);
    }
    if ((facts.skyFlags & R2_MC_SKY_HAS_RENDER_STATE) == 0 &&
        (facts.providedFactsMask & R2_MC_FRAME_FACT_SKY_RENDER_STATE) != 0) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS claims sky facts without sky render state", header.packetType, header.sequenceId);
    }
    if (facts.fogType == R2_MC_FOG_UNKNOWN &&
        (facts.providedFactsMask & R2_MC_FRAME_FACT_FOG_RENDER_STATE) != 0) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "MINECRAFT_FRAME_FACTS claims fog facts without fog type", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

// Envelope gate only: the terrain store decodes each section and omits and
// counts the ones that do not decode.
PacketValidationResult validate_chunk_column(const R2PacketHeader& header, const std::uint8_t* payload) {
    if (header.payloadBytes < sizeof(R2ChunkColumn)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "CHUNK_COLUMN payload too small", header.packetType, header.sequenceId);
    }
    const R2ChunkColumn column = packet_copy_from<R2ChunkColumn>(payload);
    if ((column.flags & ~R2_CHUNK_COLUMN_FULL) != 0) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "CHUNK_COLUMN flags include unknown bits", header.packetType, header.sequenceId);
    }
    // Minecraft keeps a level's heights within y -2032..2031.
    if (column.seaLevel < -2048 || column.seaLevel > 2047) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "CHUNK_COLUMN sea level out of range", header.packetType, header.sequenceId);
    }
    const std::uint64_t records =
        (static_cast<std::uint64_t>(header.payloadBytes) - sizeof(R2ChunkColumn)) / sizeof(R2ChunkSection);
    if (column.sectionCount > records || column.viewRadius < -1) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "CHUNK_COLUMN section records exceed the payload", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

// A frame's entities belong to exactly the world and resource generation
// native traces: an older or a newer one is refused whole.
PacketValidationResult validate_entity_frame(
    const R2PacketHeader& header,
    const std::uint8_t* payload,
    uint64_t current_world_generation,
    uint64_t current_resource_generation) {
    if (current_world_generation == 0 || header.worldGeneration != current_world_generation) {
        return fail(R2_REJECT_STALE_WORLD_GENERATION, "ENTITY_FRAME world generation is not the active one", header.packetType, header.sequenceId);
    }
    if (current_resource_generation == 0 || header.resourceGeneration != current_resource_generation) {
        return fail(R2_REJECT_UNKNOWN_RESOURCE_GENERATION, "ENTITY_FRAME resource generation is not the active one", header.packetType, header.sequenceId);
    }
    const EntityFramePacketView view = entity_frame_packet_view(payload, header.payloadBytes);
    if (!view.ok()) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, view.error, header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

// A frame's particles, like its entities, belong to exactly the world and
// resource generation native traces.
PacketValidationResult validate_particle_frame(
    const R2PacketHeader& header,
    const std::uint8_t* payload,
    uint64_t current_world_generation,
    uint64_t current_resource_generation) {
    if (current_world_generation == 0 || header.worldGeneration != current_world_generation) {
        return fail(R2_REJECT_STALE_WORLD_GENERATION, "PARTICLE_FRAME world generation is not the active one", header.packetType, header.sequenceId);
    }
    if (current_resource_generation == 0 || header.resourceGeneration != current_resource_generation) {
        return fail(R2_REJECT_UNKNOWN_RESOURCE_GENERATION, "PARTICLE_FRAME resource generation is not the active one", header.packetType, header.sequenceId);
    }
    const ParticleFramePacketView view = particle_frame_packet_view(payload, header.payloadBytes);
    if (!view.ok()) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, view.error, header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

// A frame's weather belongs to exactly the world native traces; its
// climate and bolts are whole and finite.
PacketValidationResult validate_weather_frame(
    const R2PacketHeader& header,
    const std::uint8_t* payload,
    uint64_t current_world_generation) {
    if (current_world_generation == 0 || header.worldGeneration != current_world_generation) {
        return fail(R2_REJECT_STALE_WORLD_GENERATION, "WEATHER_FRAME world generation is not the active one", header.packetType, header.sequenceId);
    }
    if (header.payloadBytes != sizeof(R2WeatherFrame)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "WEATHER_FRAME size mismatch", header.packetType, header.sequenceId);
    }
    const auto field = [payload](std::size_t offset) { return packet_copy_from<std::uint32_t>(payload + offset); };
    const std::uint32_t bolt_count = field(offsetof(R2WeatherFrame, boltCount));
    if (field(offsetof(R2WeatherFrame, flags)) != 0 || bolt_count > R2_WEATHER_MAX_BOLTS) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "WEATHER_FRAME flags or bolt count out of range", header.packetType, header.sequenceId);
    }
    for (std::uint32_t index = 0; index < bolt_count; ++index) {
        const R2WeatherBolt bolt = packet_copy_from<R2WeatherBolt>(
            payload + offsetof(R2WeatherFrame, bolts) + index * sizeof(R2WeatherBolt));
        if (!all_finite(bolt.position, 3) || !normalized_float(bolt.brightness)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "WEATHER_FRAME bolt out of range", header.packetType, header.sequenceId);
        }
    }
    return ok(header.packetType, header.sequenceId);
}

PacketValidationResult validate_chunk_column_remove(const R2PacketHeader& header, const std::uint8_t*) {
    if (header.payloadBytes != sizeof(R2ChunkColumnRemove)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "CHUNK_COLUMN_REMOVE size mismatch", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

PacketValidationResult validate_biome_colors(const R2PacketHeader& header, const std::uint8_t* payload) {
    if (header.payloadBytes < sizeof(R2BiomeColors)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "BIOME_COLORS payload too small", header.packetType, header.sequenceId);
    }
    const R2BiomeColors colors = packet_copy_from<R2BiomeColors>(payload);
    if (static_cast<std::uint64_t>(header.payloadBytes)
            != sizeof(R2BiomeColors) + static_cast<std::uint64_t>(colors.biomeCount) * sizeof(R2BiomeColor)
        || colors.blendRadius > 7) {
        return fail(R2_REJECT_BAD_BLOB_BOUNDS, "BIOME_COLORS table does not match its payload", header.packetType, header.sequenceId);
    }
    for (std::uint32_t index = 0; index < colors.biomeCount; ++index) {
        const R2BiomeColor color = packet_copy_from<R2BiomeColor>(
            payload + sizeof(R2BiomeColors) + static_cast<std::size_t>(index) * sizeof(R2BiomeColor));
        if ((color.climate & ~(R2_BIOME_PRECIPITATION | R2_BIOME_FROZEN)) != 0
            || !finite_float(color.temperature) || !finite_float(color.downfall)) {
            return fail(R2_REJECT_BAD_BLOB_BOUNDS, "BIOME_COLORS climate out of range", header.packetType, header.sequenceId);
        }
    }
    return ok(header.packetType, header.sequenceId);
}

PacketValidationResult validate_block_state_registry(const R2PacketHeader& header, const std::uint8_t*) {
    if (header.payloadBytes < sizeof(R2BlockStateRegistry)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "BLOCK_STATE_REGISTRY payload too small", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

PacketValidationResult validate_source_manifest(const R2PacketHeader& header, const std::uint8_t* payload) {
    if (header.payloadBytes < sizeof(R2SourceManifest)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "SOURCE_MANIFEST payload too small", header.packetType, header.sequenceId);
    }
    const R2SourceManifest manifest = packet_copy_from<R2SourceManifest>(payload);
    if (manifest.resourceGeneration != header.resourceGeneration) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "SOURCE_MANIFEST payload resource generation does not match header", header.packetType, header.sequenceId);
    }
    return ok(header.packetType, header.sequenceId);
}

} // namespace

const char* reject_reason_name(R2RejectReason reason) {
    switch (reason) {
        case R2_REJECT_NONE:
            return "NONE";
        case R2_REJECT_SCHEMA_MISMATCH:
            return "SCHEMA_MISMATCH";
        case R2_REJECT_UNKNOWN_RESOURCE_GENERATION:
            return "UNKNOWN_RESOURCE_GENERATION";
        case R2_REJECT_BAD_VERTEX_FORMAT:
            return "BAD_VERTEX_FORMAT";
        case R2_REJECT_MATERIAL_OUT_OF_RANGE:
            return "MATERIAL_OUT_OF_RANGE";
        case R2_REJECT_PACKET_TOO_LARGE:
            return "PACKET_TOO_LARGE";
        case R2_REJECT_DEVICE_LOST:
            return "DEVICE_LOST";
        case R2_REJECT_BAD_PACKET_SIZE:
            return "BAD_PACKET_SIZE";
        case R2_REJECT_BAD_BLOB_BOUNDS:
            return "BAD_BLOB_BOUNDS";
        case R2_REJECT_BAD_INDEX_BOUNDS:
            return "BAD_INDEX_BOUNDS";
        case R2_REJECT_STALE_WORLD_GENERATION:
            return "STALE_WORLD_GENERATION";
        case R2_REJECT_STALE_SECTION_GENERATION:
            return "STALE_SECTION_GENERATION";
        default:
            return "UNKNOWN_REJECT_REASON";
    }
}

PacketValidationResult validate_packet(
    const void* data,
    std::size_t bytes,
    uint64_t current_world_generation,
    uint64_t current_resource_generation) {

    if (data == nullptr) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "packet pointer is null");
    }
    if (bytes < sizeof(R2PacketHeader)) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "packet is smaller than header");
    }

    const auto* raw = static_cast<const std::uint8_t*>(data);
    const R2PacketHeader header = packet_copy_from<R2PacketHeader>(raw);
    if (header.magic != R2_PACKET_MAGIC ||
        header.abiMajor != R2_ABI_MAJOR ||
        header.abiMinor != R2_ABI_MINOR ||
        header.headerBytes != sizeof(R2PacketHeader)) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "packet header schema mismatch", header.packetType, header.sequenceId);
    }
    if (header.packetType == R2_PKT_SECTION_MESH_UPSERT) {
        return fail(
            R2_REJECT_SCHEMA_MISMATCH,
            "SECTION_MESH_UPSERT packet 1 is retired; use CHUNK_COLUMN packet 15",
            header.packetType,
            header.sequenceId);
    }
    if (header.packetType == R2_PKT_TEXTURE_ATLAS_MANIFEST) {
        return fail(
            R2_REJECT_SCHEMA_MISMATCH,
            "TEXTURE_ATLAS_MANIFEST packet 4 is retired; use CHUNK_COLUMN packet 15 and native asset manifests",
            header.packetType,
            header.sequenceId);
    }

    const uint64_t schema_hash = expected_schema_hash(header.packetType);
    if (schema_hash == 0 || header.schemaHash64 != schema_hash) {
        return fail(R2_REJECT_SCHEMA_MISMATCH, "packet schema hash mismatch", header.packetType, header.sequenceId);
    }

    const uint64_t total_size = static_cast<uint64_t>(header.headerBytes) + static_cast<uint64_t>(header.payloadBytes);
    if (total_size != bytes || total_size > std::numeric_limits<uint32_t>::max()) {
        return fail(R2_REJECT_BAD_PACKET_SIZE, "packet byte size does not match header", header.packetType, header.sequenceId);
    }

    if (current_world_generation != 0
        && header.worldGeneration != 0
        && header.worldGeneration != current_world_generation) {
        return fail(R2_REJECT_STALE_WORLD_GENERATION, "packet world generation does not match active world", header.packetType, header.sequenceId);
    }
    if (current_resource_generation != 0
        && header.resourceGeneration < current_resource_generation
        && !packet_type_allows_stale_resource_generation(header.packetType)) {
        return fail(R2_REJECT_UNKNOWN_RESOURCE_GENERATION, "packet resource generation is stale", header.packetType, header.sequenceId);
    }

    const std::uint8_t* payload = raw + header.headerBytes;
    switch (header.packetType) {
        case R2_PKT_FRAME_SNAPSHOT:
            return validate_frame_snapshot(header, payload);
        case R2_PKT_MINECRAFT_FRAME_FACTS:
            return validate_minecraft_frame_facts(header, payload);
        case R2_PKT_BLOCK_STATE_REGISTRY:
            return validate_block_state_registry(header, payload);
        case R2_PKT_SOURCE_MANIFEST:
            return validate_source_manifest(header, payload);
        case R2_PKT_CHUNK_COLUMN:
            return validate_chunk_column(header, payload);
        case R2_PKT_CHUNK_COLUMN_REMOVE:
            return validate_chunk_column_remove(header, payload);
        case R2_PKT_BIOME_COLORS:
            return validate_biome_colors(header, payload);
        case R2_PKT_ENTITY_FRAME:
            return validate_entity_frame(
                header, payload, current_world_generation, current_resource_generation);
        case R2_PKT_PARTICLE_FRAME:
            return validate_particle_frame(
                header, payload, current_world_generation, current_resource_generation);
        case R2_PKT_WEATHER_FRAME:
            return validate_weather_frame(header, payload, current_world_generation);
        default:
            return fail(R2_REJECT_SCHEMA_MISMATCH, "packet type is not accepted by product seam validator", header.packetType, header.sequenceId);
    }
}

} // namespace renderer::seam
