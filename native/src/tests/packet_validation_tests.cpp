#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

#include "../seam/packet_validation.h"
#include "test_support.h"

namespace {

using renderer::tests::require;
using renderer::tests::require_equal;

template <typename T>
void write_object(std::vector<std::uint8_t>& values, const std::size_t offset, const T& object) {
    if (offset + sizeof(T) > values.size()) {
        throw std::runtime_error("write_object escaped vector");
    }
    std::memcpy(values.data() + offset, &object, sizeof(T));
}

std::vector<std::uint8_t> minecraft_frame_facts_packet(R2MinecraftFrameFacts& facts) {
    facts = R2MinecraftFrameFacts{};
    facts.frameId = 17;
    facts.worldGeneration = 2;
    facts.resourceGeneration = 3;
    facts.dimensionIdHash = 0x1234567890abcdefull;
    facts.gameTime = 400;
    facts.dayTime = 500;
    facts.contentReasonHash = 0xfeedfaceull;
    facts.rainLevel = 0.75f;
    facts.thunderLevel = 0.25f;
    facts.partialTick = 0.5f;
    facts.dimensionAmbientLight = 0.1f;
    facts.skySunAngle = 0.2f;
    facts.skyMoonAngle = 0.7f;
    facts.skyStarAngle = 0.9f;
    facts.skyRainBrightness = 0.65f;
    facts.skyStarBrightness = 0.35f;
    facts.skyEndFlashIntensity = 0.0f;
    facts.skyEndFlashXAngle = 0.0f;
    facts.skyEndFlashYAngle = 0.0f;
    facts.fogColor[0] = 0.5f;
    facts.fogColor[1] = 0.6f;
    facts.fogColor[2] = 0.7f;
    facts.fogColor[3] = 1.0f;
    facts.fogEnvironmentalStart = 16.0f;
    facts.fogEnvironmentalEnd = 96.0f;
    facts.fogRenderDistanceStart = 224.0f;
    facts.fogRenderDistanceEnd = 256.0f;
    facts.fogSkyEnd = 256.0f;
    facts.fogCloudEnd = 192.0f;
    facts.contentMode = R2_MC_CONTENT_WORLD;
    facts.weatherMode = R2_MC_WEATHER_RAIN;
    facts.providedFactsMask =
        R2_MC_FRAME_FACT_DIMENSION
        | R2_MC_FRAME_FACT_GAME_TIME
        | R2_MC_FRAME_FACT_DAY_TIME
        | R2_MC_FRAME_FACT_WEATHER_MODE
        | R2_MC_FRAME_FACT_CONTENT_MODE
        | R2_MC_FRAME_FACT_WEATHER_INTENSITY
        | R2_MC_FRAME_FACT_DIMENSION_VISUALS
        | R2_MC_FRAME_FACT_SKY_RENDER_STATE
        | R2_MC_FRAME_FACT_FOG_RENDER_STATE
        | R2_MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS
        | R2_MC_FRAME_FACT_UI_COMPOSITION_STATE
        | R2_MC_FRAME_FACT_TEXTURE_TICKS;
    facts.flags = R2_MC_FRAME_CAMERA_IN_ICE;
    facts.textureTicks = 0x1'0000'0003ull;
    facts.missingRequiredFactsMask = R2_MC_FRAME_MISSING_SKY_MODEL;
    facts.dimensionFlags =
        R2_MC_DIMENSION_SKY_LIGHT
        | R2_MC_DIMENSION_CAN_HAVE_WEATHER;
    facts.skybox = R2_MC_SKYBOX_OVERWORLD;
    facts.fogType = R2_MC_FOG_ATMOSPHERIC;
    facts.moonPhase = 3;
    facts.skyColor = 0x80a8ff;
    facts.sunriseAndSunsetColor = 0xff8855;
    facts.skyFlags =
        R2_MC_SKY_HAS_RENDER_STATE
        | R2_MC_SKY_HAS_SUNRISE_SUNSET_COLOR;
    facts.playerVisualEffectsMask = R2_MC_PLAYER_VISUAL_NIGHT_VISION;
    facts.uiCompositionFlags =
        R2_MC_UI_COMPOSITION_GUI_PRESENT
        | R2_MC_UI_COMPOSITION_HUD_VISIBLE;

    R2PacketHeader header{};
    header.schemaHash64 = R2_SCHEMA_HASH_MINECRAFT_FRAME_FACTS;
    header.sequenceId = 7;
    header.frameId = facts.frameId;
    header.worldGeneration = facts.worldGeneration;
    header.resourceGeneration = facts.resourceGeneration;
    header.magic = R2_PACKET_MAGIC;
    header.payloadBytes = sizeof(R2MinecraftFrameFacts);
    header.abiMajor = R2_ABI_MAJOR;
    header.abiMinor = R2_ABI_MINOR;
    header.packetType = R2_PKT_MINECRAFT_FRAME_FACTS;
    header.headerBytes = sizeof(R2PacketHeader);

    std::vector<std::uint8_t> packet(sizeof(R2PacketHeader) + sizeof(R2MinecraftFrameFacts));
    write_object(packet, 0, header);
    write_object(packet, sizeof(R2PacketHeader), facts);
    return packet;
}

std::vector<std::uint8_t> frame_snapshot_packet(R2FrameSnapshot& snapshot) {
    snapshot = R2FrameSnapshot{};
    snapshot.frameId = 23;
    snapshot.worldGeneration = 2;
    snapshot.resourceGeneration = 3;
    snapshot.dimensionIdHash = 0x1111222233334444ull;
    snapshot.cameraOrigin[0] = 10.0;
    snapshot.cameraOrigin[1] = 64.0;
    snapshot.cameraOrigin[2] = -8.0;
    for (int i = 0; i < 16; ++i) {
        snapshot.viewMatrix[i] = (i % 5) == 0 ? 1.0f : 0.0f;
        snapshot.projMatrix[i] = (i % 5) == 0 ? 1.0f : 0.0f;
    }
    snapshot.fovDegrees = 70.0f;
    snapshot.aspectRatio = 16.0f / 9.0f;
    snapshot.viewportWidth = 1280;
    snapshot.viewportHeight = 720;

    R2PacketHeader header{};
    header.schemaHash64 = R2_SCHEMA_HASH_FRAME_SNAPSHOT;
    header.sequenceId = 6;
    header.frameId = snapshot.frameId;
    header.worldGeneration = snapshot.worldGeneration;
    header.resourceGeneration = snapshot.resourceGeneration;
    header.magic = R2_PACKET_MAGIC;
    header.payloadBytes = sizeof(R2FrameSnapshot);
    header.abiMajor = R2_ABI_MAJOR;
    header.abiMinor = R2_ABI_MINOR;
    header.packetType = R2_PKT_FRAME_SNAPSHOT;
    header.headerBytes = sizeof(R2PacketHeader);

    std::vector<std::uint8_t> packet(sizeof(R2PacketHeader) + sizeof(R2FrameSnapshot));
    write_object(packet, 0, header);
    write_object(packet, sizeof(R2PacketHeader), snapshot);
    return packet;
}

void test_frame_snapshot_packet_validates() {
    R2FrameSnapshot snapshot{};
    const std::vector<std::uint8_t> packet = frame_snapshot_packet(snapshot);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(result.ok, "frame snapshot packet validates");
    require_equal(result.packet_type, R2_PKT_FRAME_SNAPSHOT, "validated frame snapshot packet type");
    require_equal(static_cast<int>(sizeof(R2FrameSnapshot)), 216, "frame snapshot struct size");
}

void test_frame_snapshot_packet_rejects_invalid_camera_projection() {
    R2FrameSnapshot snapshot{};
    std::vector<std::uint8_t> packet = frame_snapshot_packet(snapshot);
    snapshot.fovDegrees = 0.0f;
    write_object(packet, sizeof(R2PacketHeader), snapshot);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "frame snapshot rejects invalid fov");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "invalid frame snapshot fov reject reason");
}

void test_packet_rejects_world_generation_mismatch() {
    R2FrameSnapshot snapshot{};
    const std::vector<std::uint8_t> packet = frame_snapshot_packet(snapshot);

    const renderer::seam::PacketValidationResult older =
        renderer::seam::validate_packet(packet.data(), packet.size(), snapshot.worldGeneration + 1, 0);
    require(!older.ok, "packet rejects older world generation");
    require_equal(older.reason, R2_REJECT_STALE_WORLD_GENERATION, "older world generation reject reason");

    const renderer::seam::PacketValidationResult future =
        renderer::seam::validate_packet(packet.data(), packet.size(), snapshot.worldGeneration - 1, 0);
    require(!future.ok, "packet rejects future world generation");
    require_equal(future.reason, R2_REJECT_STALE_WORLD_GENERATION, "future world generation reject reason");
}

void test_packet_rejects_stale_resource_generation() {
    R2FrameSnapshot snapshot{};
    const std::vector<std::uint8_t> packet = frame_snapshot_packet(snapshot);

    const renderer::seam::PacketValidationResult older =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, snapshot.resourceGeneration + 1);
    require(!older.ok, "packet rejects older resource generation");
    require_equal(older.reason, R2_REJECT_UNKNOWN_RESOURCE_GENERATION, "older resource generation reject reason");

    const renderer::seam::PacketValidationResult matching =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, snapshot.resourceGeneration);
    require(matching.ok, "packet accepts matching resource generation");

    const renderer::seam::PacketValidationResult future =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, snapshot.resourceGeneration - 1);
    require(future.ok, "packet accepts future resource generation while native waits for matching assets");
}

void test_remove_packets_allow_stale_resource_generation() {
    R2PacketHeader column_header{};
    column_header.schemaHash64 = R2_SCHEMA_HASH_CHUNK_COLUMN_REMOVE;
    column_header.sequenceId = 12;
    column_header.resourceGeneration = 3;
    column_header.magic = R2_PACKET_MAGIC;
    column_header.payloadBytes = sizeof(R2ChunkColumnRemove);
    column_header.abiMajor = R2_ABI_MAJOR;
    column_header.abiMinor = R2_ABI_MINOR;
    column_header.packetType = R2_PKT_CHUNK_COLUMN_REMOVE;
    column_header.headerBytes = sizeof(R2PacketHeader);
    std::vector<std::uint8_t> column_remove_packet(
        sizeof(R2PacketHeader) + sizeof(R2ChunkColumnRemove));
    write_object(column_remove_packet, 0, column_header);
    write_object(column_remove_packet, sizeof(R2PacketHeader), R2ChunkColumnRemove{});

    const renderer::seam::PacketValidationResult column_remove_result =
        renderer::seam::validate_packet(column_remove_packet.data(), column_remove_packet.size(), 0, 4);
    require(column_remove_result.ok, "column remove is admitted across stale resource generation");
    require_equal(
        column_remove_result.packet_type,
        R2_PKT_CHUNK_COLUMN_REMOVE,
        "stale-resource column remove keeps packet type");
}

void test_minecraft_frame_facts_packet_validates() {
    R2MinecraftFrameFacts facts{};
    const std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(result.ok, "minecraft frame facts packet validates");
    require_equal(result.packet_type, R2_PKT_MINECRAFT_FRAME_FACTS, "validated packet type");
    require_equal(static_cast<int>(sizeof(R2MinecraftFrameFacts)), 232, "minecraft frame facts struct size");
}

void test_minecraft_frame_facts_packet_rejects_unknown_content_mode() {
    R2MinecraftFrameFacts facts{};
    std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);
    facts.contentMode = 99;
    write_object(packet, sizeof(R2PacketHeader), facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "minecraft frame facts rejects unknown content mode");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "unknown content mode reject reason");
}

void test_minecraft_frame_facts_packet_rejects_unknown_skybox() {
    R2MinecraftFrameFacts facts{};
    std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);
    facts.skybox = 99;
    write_object(packet, sizeof(R2PacketHeader), facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "minecraft frame facts rejects unknown skybox");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "unknown skybox reject reason");
}

void test_minecraft_frame_facts_packet_rejects_unknown_fog_type() {
    R2MinecraftFrameFacts facts{};
    std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);
    facts.fogType = 99;
    write_object(packet, sizeof(R2PacketHeader), facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "minecraft frame facts rejects unknown fog type");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "unknown fog type reject reason");
}

void test_minecraft_frame_facts_packet_rejects_unknown_player_visual_effects() {
    R2MinecraftFrameFacts facts{};
    std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);
    facts.playerVisualEffectsMask = 1u << 31;
    write_object(packet, sizeof(R2PacketHeader), facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "minecraft frame facts rejects unknown player visual effect flags");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "unknown player visual effect reject reason");
}

void test_minecraft_frame_facts_packet_rejects_ui_state_without_gui() {
    R2MinecraftFrameFacts facts{};
    std::vector<std::uint8_t> packet = minecraft_frame_facts_packet(facts);
    facts.uiCompositionFlags = R2_MC_UI_COMPOSITION_HUD_VISIBLE;
    write_object(packet, sizeof(R2PacketHeader), facts);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "minecraft frame facts rejects UI state without GUI presence");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "UI state without GUI reject reason");
}

std::vector<std::uint8_t> minimal_packet(
    std::uint16_t packet_type,
    std::uint64_t schema_hash,
    std::size_t payload_bytes,
    std::uint64_t resource_generation = 0) {
    R2PacketHeader header{};
    header.schemaHash64 = schema_hash;
    header.sequenceId = 9;
    header.resourceGeneration = resource_generation;
    header.magic = R2_PACKET_MAGIC;
    header.payloadBytes = static_cast<std::uint32_t>(payload_bytes);
    header.abiMajor = R2_ABI_MAJOR;
    header.abiMinor = R2_ABI_MINOR;
    header.packetType = packet_type;
    header.headerBytes = sizeof(R2PacketHeader);
    std::vector<std::uint8_t> packet(sizeof(R2PacketHeader) + payload_bytes, 0);
    write_object(packet, 0, header);
    return packet;
}

// CHUNK_COLUMN carries its R2ChunkSection records inside the payload; the
// validator bounds them, the store decodes each section.
void test_terrain_packets_validate_their_envelopes() {
    std::vector<std::uint8_t> column = minimal_packet(
        R2_PKT_CHUNK_COLUMN, R2_SCHEMA_HASH_CHUNK_COLUMN,
        sizeof(R2ChunkColumn) + 2 * sizeof(R2ChunkSection), 3);
    R2ChunkColumn header{};
    header.sectionCount = 2;
    header.flags = R2_CHUNK_COLUMN_FULL;
    write_object(column, sizeof(R2PacketHeader), header);
    require(renderer::seam::validate_packet(column.data(), column.size(), 0, 4).ok,
        "chunk column validates across stale resource generation");
    header.sectionCount = 3;
    write_object(column, sizeof(R2PacketHeader), header);
    require_equal(renderer::seam::validate_packet(column.data(), column.size(), 0, 0).reason,
        R2_REJECT_BAD_BLOB_BOUNDS, "section records beyond the payload");
    header.sectionCount = 2;
    header.flags = 1u << 5;
    write_object(column, sizeof(R2PacketHeader), header);
    require_equal(renderer::seam::validate_packet(column.data(), column.size(), 0, 0).reason,
        R2_REJECT_SCHEMA_MISMATCH, "unknown column flags");
    header.flags = R2_CHUNK_COLUMN_FULL;
    header.viewRadius = -1;
    write_object(column, sizeof(R2PacketHeader), header);
    require(renderer::seam::validate_packet(column.data(), column.size(), 0, 0).ok,
        "a column that leaves its view to what native has");
    header.viewRadius = 0;
    header.seaLevel = 1 << 20;
    write_object(column, sizeof(R2PacketHeader), header);
    require_equal(renderer::seam::validate_packet(column.data(), column.size(), 0, 0).reason,
        R2_REJECT_BAD_BLOB_BOUNDS, "a sea level no level has");

    std::vector<std::uint8_t> colors = minimal_packet(
        R2_PKT_BIOME_COLORS, R2_SCHEMA_HASH_BIOME_COLORS,
        sizeof(R2BiomeColors) + 2 * sizeof(R2BiomeColor));
    R2BiomeColors table{};
    table.biomeCount = 2;
    table.blendRadius = 7;
    write_object(colors, sizeof(R2PacketHeader), table);
    require(renderer::seam::validate_packet(colors.data(), colors.size(), 0, 0).ok,
        "biome colour table validates");
    table.biomeCount = 3;
    write_object(colors, sizeof(R2PacketHeader), table);
    require_equal(renderer::seam::validate_packet(colors.data(), colors.size(), 0, 0).reason,
        R2_REJECT_BAD_BLOB_BOUNDS, "biome count beyond the payload");
    table.biomeCount = 2;
    write_object(colors, sizeof(R2PacketHeader), table);
    R2BiomeColor raining{};
    raining.climate = R2_BIOME_PRECIPITATION;
    raining.temperature = std::numeric_limits<float>::quiet_NaN();
    write_object(colors, sizeof(R2PacketHeader) + sizeof(R2BiomeColors) + sizeof(R2BiomeColor), raining);
    require_equal(renderer::seam::validate_packet(colors.data(), colors.size(), 0, 0).reason,
        R2_REJECT_BAD_BLOB_BOUNDS, "a biome without a temperature");

    const std::vector<std::uint8_t> remove = minimal_packet(
        R2_PKT_CHUNK_COLUMN_REMOVE, R2_SCHEMA_HASH_CHUNK_COLUMN_REMOVE, sizeof(R2ChunkColumnRemove) + 4);
    require_equal(renderer::seam::validate_packet(remove.data(), remove.size(), 0, 0).reason,
        R2_REJECT_BAD_PACKET_SIZE, "column remove has a fixed size");
}

void test_block_state_registry_packet_validates() {
    const std::vector<std::uint8_t> packet = minimal_packet(
        R2_PKT_BLOCK_STATE_REGISTRY, R2_SCHEMA_HASH_BLOCK_STATE_REGISTRY, sizeof(R2BlockStateRegistry));
    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);
    require(result.ok, "block state registry packet validates");
    require_equal(result.packet_type, R2_PKT_BLOCK_STATE_REGISTRY, "validated registry packet type");
}

void test_source_manifest_packet_validates() {
    const std::vector<std::uint8_t> packet = minimal_packet(
        R2_PKT_SOURCE_MANIFEST, R2_SCHEMA_HASH_SOURCE_MANIFEST, sizeof(R2SourceManifest));
    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);
    require(result.ok, "source manifest packet validates");
    require_equal(result.packet_type, R2_PKT_SOURCE_MANIFEST, "validated source manifest packet type");
}

void test_source_manifest_rejects_payload_header_resource_generation_mismatch() {
    std::vector<std::uint8_t> packet = minimal_packet(
        R2_PKT_SOURCE_MANIFEST,
        R2_SCHEMA_HASH_SOURCE_MANIFEST,
        sizeof(R2SourceManifest),
        8);
    R2SourceManifest manifest{};
    manifest.resourceGeneration = 7;
    write_object(packet, sizeof(R2PacketHeader), manifest);

    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);

    require(!result.ok, "source manifest rejects payload/header resource generation mismatch");
    require_equal(result.reason, R2_REJECT_BAD_PACKET_SIZE, "source manifest mismatch reject reason");
}

void test_section_mesh_upsert_packet_is_rejected_at_validation() {
    const std::vector<std::uint8_t> packet = minimal_packet(
        R2_PKT_SECTION_MESH_UPSERT,
        R2_SCHEMA_HASH_SECTION_MESH_UPSERT,
        sizeof(R2SectionMeshUpsert));
    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);
    require(!result.ok, "packet 1 compiled mesh upsert is no longer validator-accepted");
    require_equal(result.reason, R2_REJECT_SCHEMA_MISMATCH, "packet 1 reject reason");
}

void test_texture_atlas_manifest_packet_is_rejected_at_validation() {
    const std::vector<std::uint8_t> packet = minimal_packet(
        R2_PKT_TEXTURE_ATLAS_MANIFEST,
        R2_SCHEMA_HASH_TEXTURE_ATLAS_MANIFEST,
        sizeof(R2TextureAtlasManifest));
    const renderer::seam::PacketValidationResult result =
        renderer::seam::validate_packet(packet.data(), packet.size(), 0, 0);
    require(!result.ok, "packet 4 texture atlas manifest is no longer validator-accepted");
    require_equal(result.reason, R2_REJECT_SCHEMA_MISMATCH, "packet 4 reject reason");
}

// ENTITY_FRAME is refused unless it is of exactly the active world and
// resource generation and its texture ids and quads are what its counts say.
void test_entity_frame_packet_validates() {
    constexpr std::size_t ids = sizeof(R2PacketHeader) + sizeof(R2EntityFrame) + sizeof(R2EntityTexture);
    std::vector<std::uint8_t> packet = minimal_packet(R2_PKT_ENTITY_FRAME, R2_SCHEMA_HASH_ENTITY_FRAME,
        sizeof(R2EntityFrame) + sizeof(R2EntityTexture) + 4 + sizeof(R2EntityMaterial) + sizeof(R2EntityRecord)
            + sizeof(R2EntityQuad), 3);
    R2PacketHeader header{};
    std::memcpy(&header, packet.data(), sizeof(header));
    header.worldGeneration = 2;
    write_object(packet, 0, header);
    R2EntityFrame frame{};
    frame.entityCount = frame.quadCount = frame.materialCount = frame.textureCount = 1;
    frame.textureIdBytes = 3;
    write_object(packet, sizeof(R2PacketHeader), frame);
    R2EntityTexture texture{};
    texture.id.length = 3;
    write_object(packet, sizeof(R2PacketHeader) + sizeof(R2EntityFrame), texture);
    std::memcpy(packet.data() + ids, "a:b", 3);
    R2EntityRecord entity{};
    entity.quadCount = 1;
    write_object(packet, ids + 4 + sizeof(R2EntityMaterial), entity);
    const auto reason = [&packet](std::uint64_t world, std::uint64_t resource) {
        return renderer::seam::validate_packet(packet.data(), packet.size(), world, resource).reason;
    };
    require_equal(reason(2, 3), R2_REJECT_NONE, "entity frame of the active generations");
    require_equal(reason(1, 3), R2_REJECT_STALE_WORLD_GENERATION, "entity frame of another world");
    require_equal(reason(2, 2), R2_REJECT_UNKNOWN_RESOURCE_GENERATION, "entity frame of a newer resource generation");
    entity.flags = R2_ENTITY_RECORD_ID | R2_ENTITY_RECORD_VIEW_MODEL | R2_ENTITY_RECORD_OFF_HAND
        | (14u << R2_ENTITY_RECORD_LEVEL_SHIFT) | (1u << R2_ENTITY_RECORD_GROUP_SHIFT);
    write_object(packet, ids + 4 + sizeof(R2EntityMaterial), entity);
    require_equal(reason(2, 3), R2_REJECT_NONE, "the camera's off hand holding a torch");
    entity.flags = R2_ENTITY_RECORD_ID | R2_ENTITY_RECORD_VIEW_MODEL | R2_ENTITY_RECORD_OFF_HAND
        | (14u << R2_ENTITY_RECORD_LEVEL_SHIFT) | R2_ENTITY_RECORD_LIGHT_IN_WATER;
    write_object(packet, ids + 4 + sizeof(R2EntityMaterial), entity);
    require_equal(reason(2, 3), R2_REJECT_NONE, "the camera's off hand holding a torch under water");
    entity.flags = R2_ENTITY_RECORD_ID | R2_ENTITY_RECORD_OFF_HAND;
    write_object(packet, ids + 4 + sizeof(R2EntityMaterial), entity);
    require(reason(2, 3) != R2_REJECT_NONE, "a hand's bits on a record that is no hand");
    entity.flags = 0;
    write_object(packet, ids + 4 + sizeof(R2EntityMaterial), entity);
    R2EntityMaterial glowing{};
    glowing.flags = R2_ENTITY_MATERIAL_EMISSION_MASK;
    write_object(packet, ids + 4, glowing);
    require_equal(reason(2, 3), R2_REJECT_NONE, "entity material glowing at its light level");
    glowing.flags = R2_ENTITY_MATERIAL_RED | R2_ENTITY_MATERIAL_TRANSLUCENT;
    write_object(packet, ids + 4, glowing);
    require_equal(reason(2, 3), R2_REJECT_NONE, "entity material hurt and blended");
    glowing.flags = R2_ENTITY_MATERIAL_KNOWN_MASK + 1u;
    write_object(packet, ids + 4, glowing);
    require(reason(2, 3) != R2_REJECT_NONE, "entity material flag the frame does not name");
    write_object(packet, ids + 4, R2EntityMaterial{});
    packet[ids] = 'B';
    require_equal(reason(2, 3), R2_REJECT_BAD_BLOB_BOUNDS, "entity texture id that is no resource location");
    packet[ids] = 'a';
    packet[packet.size() - 4] = 1;
    require_equal(reason(2, 3), R2_REJECT_BAD_BLOB_BOUNDS, "entity quad of a material the frame lacks");

    // A boat's water mask follows the quads: a box whose edges have length.
    std::vector<std::uint8_t> masked = minimal_packet(R2_PKT_ENTITY_FRAME, R2_SCHEMA_HASH_ENTITY_FRAME,
        sizeof(R2EntityFrame) + sizeof(R2EntityWaterMask), 3);
    R2PacketHeader masked_header{};
    std::memcpy(&masked_header, masked.data(), sizeof(masked_header));
    masked_header.worldGeneration = 2;
    write_object(masked, 0, masked_header);
    R2EntityFrame mask_frame{};
    mask_frame.waterMaskCount = 1;
    write_object(masked, sizeof(R2PacketHeader), mask_frame);
    R2EntityWaterMask mask{{0.5f, 64.375f, -3.0f}, {1.75f, 0.0f, 0.0f, 0.0f, 0.5625f, 0.0f, 0.0f, 0.0f, 1.0f}};
    write_object(masked, sizeof(R2PacketHeader) + sizeof(R2EntityFrame), mask);
    const auto masked_reason = [&masked]() {
        return renderer::seam::validate_packet(masked.data(), masked.size(), 2, 3).reason;
    };
    require_equal(masked_reason(), R2_REJECT_NONE, "entity frame with a boat's water mask");
    mask.edges[4] = 0.0f;
    write_object(masked, sizeof(R2PacketHeader) + sizeof(R2EntityFrame), mask);
    require_equal(masked_reason(), R2_REJECT_BAD_BLOB_BOUNDS, "water mask with an edge of no length");
    mask_frame.waterMaskCount = R2_ENTITY_FRAME_MAX_WATER_MASKS + 1u;
    write_object(masked, sizeof(R2PacketHeader), mask_frame);
    require_equal(masked_reason(), R2_REJECT_BAD_BLOB_BOUNDS, "more water masks than a frame holds");
}

// PARTICLE_FRAME holds to the same generations, and its frames, floats and
// texture grids to their ranges.
void test_particle_frame_packet_validates() {
    constexpr std::size_t ids = sizeof(R2PacketHeader) + sizeof(R2ParticleFrame) + sizeof(R2ParticleTexture);
    constexpr std::size_t quad = ids + 4 + sizeof(R2ParticleMaterial);
    std::vector<std::uint8_t> packet = minimal_packet(R2_PKT_PARTICLE_FRAME, R2_SCHEMA_HASH_PARTICLE_FRAME,
        sizeof(R2ParticleFrame) + sizeof(R2ParticleTexture) + 4 + sizeof(R2ParticleMaterial) + sizeof(R2ParticleQuad), 3);
    R2PacketHeader header{};
    std::memcpy(&header, packet.data(), sizeof(header));
    header.worldGeneration = 2;
    write_object(packet, 0, header);
    R2ParticleFrame frame{};
    frame.particleCount = frame.quadCount = frame.materialCount = frame.textureCount = 1;
    frame.textureIdBytes = 3;
    write_object(packet, sizeof(R2PacketHeader), frame);
    R2ParticleTexture texture{};
    texture.id.length = 3;
    texture.frameColumns = texture.frameRows = 1;
    write_object(packet, sizeof(R2PacketHeader) + sizeof(R2ParticleFrame), texture);
    std::memcpy(packet.data() + ids, "a:b", 3);
    R2ParticleQuad particle{};
    particle.emissionScale = 1.0f;
    write_object(packet, quad, particle);
    const auto reason = [&packet](std::uint64_t world, std::uint64_t resource) {
        return renderer::seam::validate_packet(packet.data(), packet.size(), world, resource).reason;
    };
    require_equal(reason(2, 3), R2_REJECT_NONE, "particle frame of the active generations");
    require_equal(reason(1, 3), R2_REJECT_STALE_WORLD_GENERATION, "particle frame of another world");
    particle.emissionScale = 1.5f;
    write_object(packet, quad, particle);
    require_equal(reason(2, 3), R2_REJECT_BAD_BLOB_BOUNDS, "particle quad glowing past its material");
    particle.emissionScale = 1.0f;
    particle.motion[1] = std::numeric_limits<float>::infinity();
    write_object(packet, quad, particle);
    require_equal(reason(2, 3), R2_REJECT_BAD_BLOB_BOUNDS, "particle quad moving without bound");
    particle.motion[1] = 0.0f;
    write_object(packet, quad, particle);
    texture.frameRows = 0;
    write_object(packet, sizeof(R2PacketHeader) + sizeof(R2ParticleFrame), texture);
    require_equal(reason(2, 3), R2_REJECT_BAD_BLOB_BOUNDS, "particle texture without frames");
}

// WEATHER_FRAME holds to its world, and its bolts to their ranges.
void test_weather_frame_packet_validates() {
    std::vector<std::uint8_t> packet = minimal_packet(R2_PKT_WEATHER_FRAME, R2_SCHEMA_HASH_WEATHER_FRAME, sizeof(R2WeatherFrame));
    R2PacketHeader header{};
    std::memcpy(&header, packet.data(), sizeof(header));
    header.worldGeneration = 2;
    write_object(packet, 0, header);
    R2WeatherFrame frame{};
    frame.boltCount = 1;
    frame.bolts[0].brightness = 1.0f;
    const auto reason = [&packet, &frame]() {
        write_object(packet, sizeof(R2PacketHeader), frame);
        return renderer::seam::validate_packet(packet.data(), packet.size(), 2, 0).reason;
    };
    require_equal(reason(), R2_REJECT_NONE, "weather frame of the active world");
    require_equal(renderer::seam::validate_packet(packet.data(), packet.size(), 1, 0).reason,
        R2_REJECT_STALE_WORLD_GENERATION, "weather frame of another world");
    frame.bolts[0].position[1] = std::numeric_limits<float>::quiet_NaN();
    require_equal(reason(), R2_REJECT_BAD_BLOB_BOUNDS, "weather bolt nowhere");
    frame.bolts[0].position[1] = 0.0f;
    frame.boltCount = R2_WEATHER_MAX_BOLTS + 1;
    require_equal(reason(), R2_REJECT_SCHEMA_MISMATCH, "more weather bolts than the frame holds");
}

}  // namespace

int main() {
    try {
        test_frame_snapshot_packet_validates();
        test_frame_snapshot_packet_rejects_invalid_camera_projection();
        test_packet_rejects_world_generation_mismatch();
        test_packet_rejects_stale_resource_generation();
        test_remove_packets_allow_stale_resource_generation();
        test_minecraft_frame_facts_packet_validates();
        test_minecraft_frame_facts_packet_rejects_unknown_content_mode();
        test_minecraft_frame_facts_packet_rejects_unknown_skybox();
        test_minecraft_frame_facts_packet_rejects_unknown_fog_type();
        test_minecraft_frame_facts_packet_rejects_unknown_player_visual_effects();
        test_minecraft_frame_facts_packet_rejects_ui_state_without_gui();
        test_particle_frame_packet_validates();
        test_weather_frame_packet_validates();
        test_terrain_packets_validate_their_envelopes();
        test_entity_frame_packet_validates();
        test_block_state_registry_packet_validates();
        test_source_manifest_packet_validates();
        test_source_manifest_rejects_payload_header_resource_generation_mismatch();
        test_section_mesh_upsert_packet_is_rejected_at_validation();
        test_texture_atlas_manifest_packet_is_rejected_at_validation();
        std::cout << "packet_validation_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "packet_validation_tests failed: " << error.what() << "\n";
        return 1;
    }
}
