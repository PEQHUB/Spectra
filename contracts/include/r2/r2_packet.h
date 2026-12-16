#ifndef R2_PACKET_H
#define R2_PACKET_H
/*
 * Native Renderer data-contract wire format. SOURCE OF TRUTH.
 * Fixed layout, little-endian. Fields ordered largest-first => zero padding.
 * The Java mirror (mod/src/main/java/renderer/seam/R2Abi.java) must match the
 * sizes/enums here. Native verifies every struct size with static_assert (see
 * native/src/seam/contract_layout_check.cpp) so layout drift fails the build
 * instead of corrupting memory. Native validates magic + abiMajor/Minor +
 * schemaHash64 + vertexFormat and rejects with a reason; it never misreads.
 */
#include <stdint.h>
#include <stddef.h>
#include "r2/r2_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* "R2PK" as a little-endian u32 (bytes 0x52 0x32 0x50 0x4B). */
#define R2_PACKET_MAGIC 0x4B503252u

/*
 * Known section vertex format: the proven 28-byte compiled-section vertex from
 * Minecraft 26.2's MeshData (DefaultVertexFormat.BLOCK, no per-vertex normal).
 * Little-endian, stride 28:
 *   [ 0.. 11] position  3 x float32   (region/section-local)
 *   [12.. 15] color     4 x uint8     (RGBA vertex tint / AO)
 *   [16.. 23] uv0       2 x float32   (atlas texture UV)
 *   [24.. 27] uv2       2 x uint16    (lightmap: block light, sky light)
 * Native fails closed on any other vertexFormat and keeps the section
 * vanilla-visible (it names the unsupported format rather than guessing stride).
 */
#define R2_VERTEX_FORMAT_BLOCK28 0x424C4F434B323800uLL /* identifier "BLOCK28\0" */
#define R2_VERTEX_STRIDE_BLOCK28 28u

/* Retired product-input seams. Hashes are kept for ABI history only;
 * the native product validator rejects packet 1 and packet 4. */
#define R2_SCHEMA_HASH_SECTION_MESH_UPSERT    UINT64_C(0x8C1E738B7F6A4D21)
#define R2_SCHEMA_HASH_SECTION_MESH_REMOVE    UINT64_C(0x02143C551B4FEE47)
#define R2_SCHEMA_HASH_FRAME_SNAPSHOT         UINT64_C(0x7B1D3E96A4C2508F)
#define R2_SCHEMA_HASH_TEXTURE_ATLAS_MANIFEST UINT64_C(0xACC2885494A4917E)
#define R2_SCHEMA_HASH_RENDERER_CONTROL       UINT64_C(0xC7E3889D674B473A)
#define R2_SCHEMA_HASH_MINECRAFT_FRAME_FACTS  UINT64_C(0x3392B4616AB8EE94)
#define R2_SCHEMA_HASH_SECTION_PALETTE_UPSERT UINT64_C(0x2E7A4D9C61B3F805)
#define R2_SCHEMA_HASH_BLOCK_STATE_REGISTRY   UINT64_C(0x60EAF9E527664C9A)
#define R2_SCHEMA_HASH_SOURCE_MANIFEST        UINT64_C(0x37E9B52C4A10F6D3)
#define R2_SCHEMA_HASH_SECTION_EXPECTED_SET   UINT64_C(0x6F1C9E82B4A7D305)
#define R2_SCHEMA_HASH_CHUNK_COLUMN           UINT64_C(0x8F2A61D4C3B7E519)
#define R2_SCHEMA_HASH_CHUNK_COLUMN_REMOVE    UINT64_C(0xA3E8174C2D5B9F06)
#define R2_SCHEMA_HASH_BIOME_COLORS           UINT64_C(0x6D4E0B93A1F2C578)
#define R2_SCHEMA_HASH_ENTITY_FRAME           UINT64_C(0xF4F176F565027DC8)
#define R2_SCHEMA_HASH_PARTICLE_FRAME         UINT64_C(0x7C3B5A1E92D4F086)
#define R2_SCHEMA_HASH_WEATHER_FRAME          UINT64_C(0x4E91B6D2073AF8C5)

typedef enum R2PacketType {
    R2_PKT_INVALID                = 0,
    /* Java -> native (hot path) */
    R2_PKT_SECTION_MESH_UPSERT    = 1,   /* retired; use R2_PKT_SECTION_PALETTE_UPSERT */
    R2_PKT_SECTION_MESH_REMOVE    = 2,
    R2_PKT_FRAME_SNAPSHOT         = 3,
    R2_PKT_TEXTURE_ATLAS_MANIFEST = 4,   /* retired; use packet 7 plus native asset reading */
    R2_PKT_RENDERER_CONTROL       = 5,
    R2_PKT_MINECRAFT_FRAME_FACTS  = 6,
    R2_PKT_SECTION_PALETTE_UPSERT = 7,   /* asset-pipeline seam: block-state palette + neighbors */
    R2_PKT_BLOCK_STATE_REGISTRY   = 8,   /* cold path: block-state id -> block name + variant key */
    R2_PKT_SOURCE_MANIFEST        = 9,   /* cold path: selected resource-pack source stack */
    R2_PKT_SECTION_EXPECTED_SET    = 14,  /* cold path: complete loaded-section authority */
    R2_PKT_CHUNK_COLUMN            = 15,  /* seam: Minecraft's own section encoding, one column */
    R2_PKT_CHUNK_COLUMN_REMOVE     = 16,  /* a column left the client chunk cache */
    R2_PKT_BIOME_COLORS            = 17,  /* cold path: biome registry id -> tint colours */
    R2_PKT_ENTITY_FRAME            = 18,  /* per frame: the posed entity quads of one camera */
    R2_PKT_PARTICLE_FRAME          = 19,  /* per frame: the particle quads of one camera */
    R2_PKT_WEATHER_FRAME           = 20,  /* per frame: the weather around one camera */
    /* native -> Java */
    R2_PKT_STATUS_SNAPSHOT        = 100,
    R2_PKT_FRAME_ADMISSION        = 101,
    R2_PKT_REJECT_REPORT          = 102,
    R2_PKT_DEVICE_FAILURE         = 103,
    R2_PKT_PRESENTATION_STATUS    = 104
} R2PacketType;

typedef enum R2RejectReason {
    R2_REJECT_NONE                        = 0,
    R2_REJECT_SCHEMA_MISMATCH             = 1,
    R2_REJECT_UNKNOWN_RESOURCE_GENERATION = 2,
    R2_REJECT_BAD_VERTEX_FORMAT           = 3,
    R2_REJECT_MATERIAL_OUT_OF_RANGE       = 4,
    R2_REJECT_PACKET_TOO_LARGE            = 5,
    R2_REJECT_DEVICE_LOST                 = 6,
    R2_REJECT_BAD_PACKET_SIZE             = 7,
    R2_REJECT_BAD_BLOB_BOUNDS             = 8,
    R2_REJECT_BAD_INDEX_BOUNDS            = 9,
    R2_REJECT_STALE_WORLD_GENERATION      = 10,
    R2_REJECT_STALE_SECTION_GENERATION    = 11
} R2RejectReason;

typedef enum R2SectionRemoveReason {
    R2_REMOVE_UNLOADED             = 0,
    R2_REMOVE_REBUILT_EMPTY        = 1,
    R2_REMOVE_DIMENSION_LEFT       = 2,
    R2_REMOVE_RESOURCE_INVALIDATED = 3
} R2SectionRemoveReason;

typedef enum R2PrimitiveTopology {
    R2_TOPOLOGY_TRIANGLES = 0,
    R2_TOPOLOGY_QUADS     = 1   /* Minecraft QUADS draw stream: six indices per quad, usually 0,1,2,2,3,0 */
} R2PrimitiveTopology;

typedef enum R2IndexType {
    R2_INDEX_U16 = 0,
    R2_INDEX_U32 = 1
} R2IndexType;

typedef enum R2MaterialTextureState {
    R2_TEX_ABSENT   = 0,
    R2_TEX_FALLBACK = 1,
    R2_TEX_RESIDENT = 2
} R2MaterialTextureState;

typedef enum R2SourceManifestKind {
    R2_SOURCE_KIND_DIRECTORY = 1,  /* rootPath/prefix resolves to a directory tree */
    R2_SOURCE_KIND_ZIP       = 2,  /* rootPath is a zip/jar; prefix is the entry prefix */
    R2_SOURCE_KIND_FORWARDED = 3   /* native reads and lists files through Java (ForwardedPacks);
                                      rootPath is "epoch:index" */
} R2SourceManifestKind;

#define R2_SOURCE_LAYER_ROOT_IS_PACK_ROOT   0u
#define R2_SOURCE_LAYER_ROOT_IS_ASSETS_ROOT (1u << 0)
/* A source's flag: RADSER2's own material maps (the mod's pbr pack), whose
   emission only marks which texels of a light-emitting block glow. */
#define R2_SOURCE_RADSER2_MATERIALS         (1u << 0)

typedef enum R2MinecraftFrameContentMode {
    R2_MC_CONTENT_UNKNOWN         = 0,
    R2_MC_CONTENT_WORLD           = 1,
    R2_MC_CONTENT_SCREEN          = 2,
    R2_MC_CONTENT_LOADING_OVERLAY = 3,
    R2_MC_CONTENT_DIAGNOSTIC      = 4
} R2MinecraftFrameContentMode;

typedef enum R2MinecraftWeatherMode {
    R2_MC_WEATHER_UNKNOWN = 0,
    R2_MC_WEATHER_CLEAR   = 1,
    R2_MC_WEATHER_RAIN    = 2,
    R2_MC_WEATHER_THUNDER = 3
} R2MinecraftWeatherMode;

#define R2_MC_FRAME_FACT_DIMENSION       (1u << 0)
#define R2_MC_FRAME_FACT_GAME_TIME       (1u << 1)
#define R2_MC_FRAME_FACT_DAY_TIME        (1u << 2)
#define R2_MC_FRAME_FACT_WEATHER_MODE    (1u << 3)
#define R2_MC_FRAME_FACT_CONTENT_MODE    (1u << 4)
#define R2_MC_FRAME_FACT_SCREEN_STATE    (1u << 5)
#define R2_MC_FRAME_FACT_WEATHER_INTENSITY (1u << 6)
#define R2_MC_FRAME_FACT_DIMENSION_VISUALS (1u << 7)
#define R2_MC_FRAME_FACT_SKY_RENDER_STATE  (1u << 8)
#define R2_MC_FRAME_FACT_FOG_RENDER_STATE  (1u << 9)
#define R2_MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS (1u << 10)
#define R2_MC_FRAME_FACT_UI_COMPOSITION_STATE  (1u << 11)
#define R2_MC_FRAME_FACT_CAMERA_WATER_COLOR    (1u << 13)
/* textureTicks: the steps Minecraft's animated block textures have taken
 * since the block atlas last loaded (TextureAtlas.cycleAnimationFrames). */
#define R2_MC_FRAME_FACT_TEXTURE_TICKS         (1u << 14)
/* cameraSkyLight: Minecraft's sky light level (0-15) at the camera's block. */
#define R2_MC_FRAME_FACT_CAMERA_SKY_LIGHT      (1u << 15)
/* ambientLight: what Minecraft's lightmap never goes below in this frame. */
#define R2_MC_FRAME_FACT_AMBIENT_LIGHT         (1u << 16)

/* R2MinecraftFrameFacts.flags, camera inside a transmissive ice block. */
#define R2_MC_FRAME_CAMERA_IN_ICE              (1u << 0)

#define R2_MC_FRAME_MISSING_SKY_MODEL             (1u << 0)
#define R2_MC_FRAME_MISSING_FOG                   (1u << 1)
#define R2_MC_FRAME_MISSING_PLAYER_VISUAL_EFFECTS (1u << 2)
#define R2_MC_FRAME_MISSING_UI_COMPOSITION        (1u << 3)
#define R2_MC_FRAME_MISSING_WEATHER_INTENSITY     (1u << 4)

#define R2_MC_DIMENSION_FIXED_TIME        (1u << 0)
#define R2_MC_DIMENSION_SKY_LIGHT         (1u << 1)
#define R2_MC_DIMENSION_CEILING           (1u << 2)
#define R2_MC_DIMENSION_ENDER_DRAGON_FIGHT (1u << 3)
#define R2_MC_DIMENSION_CAN_HAVE_WEATHER  (1u << 4)

#define R2_MC_SKYBOX_UNKNOWN   0u
#define R2_MC_SKYBOX_NONE      1u
#define R2_MC_SKYBOX_OVERWORLD 2u
#define R2_MC_SKYBOX_END       3u

#define R2_MC_SKY_HAS_RENDER_STATE      (1u << 0)
#define R2_MC_SKY_SHOULD_RENDER_DARK_DISC (1u << 1)
#define R2_MC_SKY_HAS_SUNRISE_SUNSET_COLOR (1u << 2)
/* Vanilla would draw clouds this frame (LevelRenderer.shouldRenderClouds): the
 * Clouds option is not Off and the camera's cloud colour has alpha. */
#define R2_MC_SKY_CLOUDS (1u << 3)

#define R2_MC_PLAYER_VISUAL_BLINDNESS       (1u << 0)
#define R2_MC_PLAYER_VISUAL_DARKNESS        (1u << 1)
#define R2_MC_PLAYER_VISUAL_NIGHT_VISION    (1u << 2)
#define R2_MC_PLAYER_VISUAL_NAUSEA          (1u << 3)
#define R2_MC_PLAYER_VISUAL_FIRE_OVERLAY    (1u << 4)
#define R2_MC_PLAYER_VISUAL_WATER_OVERLAY   (1u << 5)
#define R2_MC_PLAYER_VISUAL_LAVA_OVERLAY    (1u << 6)
#define R2_MC_PLAYER_VISUAL_POWDER_SNOW     (1u << 7)
#define R2_MC_PLAYER_VISUAL_PORTAL_OVERLAY  (1u << 8)
#define R2_MC_PLAYER_VISUAL_HURT_TILT       (1u << 9)
#define R2_MC_PLAYER_VISUAL_INVISIBILITY    (1u << 10)

#define R2_MC_UI_COMPOSITION_GUI_PRESENT   (1u << 0)
#define R2_MC_UI_COMPOSITION_HUD_VISIBLE   (1u << 1)
#define R2_MC_UI_COMPOSITION_SCREEN        (1u << 2)
#define R2_MC_UI_COMPOSITION_OVERLAY       (1u << 3)
#define R2_MC_UI_COMPOSITION_IN_GAME_SCREEN (1u << 4)
#define R2_MC_UI_COMPOSITION_PAUSED        (1u << 5)
#define R2_MC_UI_COMPOSITION_HUD_HIDDEN    (1u << 6)

#define R2_MC_FOG_UNKNOWN      0u
#define R2_MC_FOG_LAVA         1u
#define R2_MC_FOG_WATER        2u
#define R2_MC_FOG_POWDER_SNOW  3u
#define R2_MC_FOG_ATMOSPHERIC  4u
#define R2_MC_FOG_NONE         5u

/* 64-byte fixed header that prefixes every data packet. */
typedef struct R2PacketHeader {
    uint64_t schemaHash64;        /* layout hash of this packet type            */
    uint64_t sequenceId;
    uint64_t frameId;
    uint64_t worldGeneration;
    uint64_t resourceGeneration;
    uint32_t magic;               /* = R2_PACKET_MAGIC                          */
    uint32_t flags;
    uint32_t payloadBytes;
    uint32_t payloadCrc32c;       /* dev/replay builds only; 0 otherwise        */
    uint16_t abiMajor;
    uint16_t abiMinor;
    uint16_t packetType;          /* R2PacketType                               */
    uint16_t headerBytes;         /* = sizeof(R2PacketHeader)                   */
} R2PacketHeader;

/* Identifies one 16^3 section in a dimension. */
typedef struct R2SectionKey {
    uint64_t dimensionIdHash;
    int32_t  sectionX;
    int32_t  sectionY;
    int32_t  sectionZ;
    int32_t  _pad;
} R2SectionKey;

/* SECTION_MESH_REMOVE payload. */
typedef struct R2SectionMeshRemove {
    R2SectionKey key;
    uint64_t     sectionGeneration;
    uint32_t     reason;          /* R2SectionRemoveReason */
    uint32_t     _pad;
} R2SectionMeshRemove;

/*
 * Variable-array descriptor. `offset` is bytes from the START OF THE PAYLOAD
 * (immediately after the 64-byte header) to the first element. Blobs are appended
 * after the fixed metadata struct of the packet that owns this ref.
 */
typedef struct R2BlobRef {
    uint32_t offset;
    uint32_t count;
    uint32_t stride;
    uint32_t formatHash32;        /* low 32 of a layout hash; 0 if N/A */
} R2BlobRef;

/* A UTF-8 slice into a packet string blob (byte offset + length from blob start). */
typedef struct R2StringSlice {
    uint32_t offset;
    uint32_t length;
} R2StringSlice;

/* One contiguous index range drawn with a single material/layer. */
typedef struct R2MaterialRange {
    uint64_t materialId;          /* matches R2MaterialEntry.materialId */
    uint32_t firstIndex;          /* first index into the index blob    */
    uint32_t indexCount;
    uint32_t layer;               /* ChunkSectionLayer                  */
    uint32_t flags;               /* shade/tint/emissive/animated bits  */
} R2MaterialRange;

/*
 * SECTION_MESH_UPSERT payload: fixed metadata; vertex/index/range blobs are
 * appended after this struct and located by the R2BlobRef fields.
 */
typedef struct R2SectionMeshUpsert {
    R2SectionKey key;
    uint64_t  sectionGeneration;
    uint64_t  vertexFormat;       /* R2_VERTEX_FORMAT_*; native rejects unknown */
    R2BlobRef vertexBlob;         /* count=vertexCount, stride=vertexStride     */
    R2BlobRef indexBlob;          /* count=indexCount,  stride=2 (u16) or 4     */
    R2BlobRef materialRangeTable; /* R2MaterialRange[materialRangeCount]        */
    float     boundsMin[3];       /* section-local AABB (block units)           */
    float     boundsMax[3];
    uint32_t  layerMask;          /* ChunkSectionLayer bitmask                  */
    uint32_t  vertexStride;       /* bytes per vertex (28 for BLOCK28)          */
    uint32_t  primitiveTopology;  /* R2PrimitiveTopology                        */
    uint32_t  indexType;          /* R2IndexType                                */
    uint32_t  triangleCount;
    uint32_t  materialRangeCount;
    uint64_t  materialAtlasIdHash;/* stable atlas identity for material ranges  */
} R2SectionMeshUpsert;

/*
 * One material in the atlas manifest. All five PBR channels are present in shape
 * from day one (hash + state) so the renderer is never painted into an
 * albedo-only corner. Slice 1 carries resident albedo pixels only; non-albedo
 * channels must stay absent/fallback until their blob ABI is added.
 */
typedef struct R2MaterialEntry {
    uint64_t  materialId;
    uint64_t  albedoImageHash;
    uint64_t  normalImageHash;
    uint64_t  roughnessImageHash;
    uint64_t  specularImageHash;
    uint64_t  emissiveImageHash;
    R2BlobRef albedoPixels;       /* ARGB8888, count=w*h, stride=4; 0/0 if absent */
    uint32_t  albedoWidth;
    uint32_t  albedoHeight;
    float     uvMin[2];           /* atlas UV rect */
    float     uvMax[2];
    uint16_t  albedoState;        /* R2MaterialTextureState */
    uint16_t  normalState;
    uint16_t  roughnessState;
    uint16_t  specularState;
    uint16_t  emissiveState;
    uint16_t  fallbackPresetId;
    uint32_t  flags;              /* shade/tint/animated/emissive bits */
} R2MaterialEntry;

/*
 * TEXTURE_ATLAS_MANIFEST payload: fixed metadata; the R2MaterialEntry table and
 * the pixel payloads it references are appended after this struct.
 */
typedef struct R2TextureAtlasManifest {
    uint64_t  resourceGeneration;
    uint64_t  atlasIdHash;
    uint32_t  atlasWidth;
    uint32_t  atlasHeight;
    uint32_t  materialCount;
    uint32_t  _pad;
    R2BlobRef materialTable;      /* R2MaterialEntry[materialCount] */
} R2TextureAtlasManifest;

/*
 * FRAME_SNAPSHOT payload: one camera, as vanilla draws the level with it: its
 * view bob and damage tilt are in the origin and the view matrix. Camera-relative
 * matrices (origin carried separately at double precision) and subpixel jitter
 * keep the path RR-ready.
 */
typedef struct R2FrameSnapshot {
    uint64_t frameId;
    uint64_t worldGeneration;
    uint64_t resourceGeneration;
    uint64_t dimensionIdHash;
    double   cameraOrigin[3];     /* world-space, double precision    */
    float    viewMatrix[16];      /* camera-relative (origin removed), columns first */
    float    projMatrix[16];
    float    fovDegrees;
    float    aspectRatio;
    float    jitter[2];           /* subpixel jitter (TAA / DLSS RR)   */
    uint32_t viewportWidth;
    uint32_t viewportHeight;
    uint32_t flags;               /* bit0 = reversedDepth              */
    uint32_t _pad;
} R2FrameSnapshot;

/*
 * MINECRAFT_FRAME_FACTS payload: non-camera Minecraft-authored facts needed for
 * 1:1 semantics. Native may replace light transport, but it must not invent
 * time, weather, sky, screen/UI, fog, player-effect, or dimension facts.
 */
typedef struct R2MinecraftFrameFacts {
    uint64_t frameId;
    uint64_t worldGeneration;
    uint64_t resourceGeneration;
    uint64_t dimensionIdHash;
    uint64_t gameTime;
    uint64_t dayTime;
    uint64_t contentReasonHash;
    float    rainLevel;
    float    thunderLevel;
    float    partialTick;
    float    dimensionAmbientLight;
    float    skySunAngle;
    float    skyMoonAngle;
    float    skyStarAngle;
    float    skyRainBrightness;
    float    skyStarBrightness;
    float    skyEndFlashIntensity;
    float    skyEndFlashXAngle;
    float    skyEndFlashYAngle;
    float    fogColor[4];             /* FogData.color rgba */
    float    fogEnvironmentalStart;
    float    fogEnvironmentalEnd;
    float    fogRenderDistanceStart;
    float    fogRenderDistanceEnd;
    float    fogSkyEnd;
    float    fogCloudEnd;
    uint32_t contentMode;              /* R2MinecraftFrameContentMode */
    uint32_t weatherMode;              /* R2MinecraftWeatherMode */
    uint32_t providedFactsMask;        /* R2_MC_FRAME_FACT_* */
    uint32_t missingRequiredFactsMask; /* R2_MC_FRAME_MISSING_* */
    uint32_t dimensionFlags;           /* R2_MC_DIMENSION_* */
    uint32_t skybox;                   /* R2_MC_SKYBOX_* */
    uint32_t fogType;                  /* R2_MC_FOG_* */
    uint32_t moonPhase;                /* Minecraft MoonPhase.index(), 0-7 */
    uint32_t skyColor;                 /* ARGB/RGB integer from SkyRenderState */
    uint32_t sunriseAndSunsetColor;    /* ARGB/RGB integer from SkyRenderState */
    uint32_t skyFlags;                 /* R2_MC_SKY_* */
    uint32_t playerVisualEffectsMask;  /* R2_MC_PLAYER_VISUAL_* */
    uint32_t uiCompositionFlags;       /* R2_MC_UI_COMPOSITION_*; state only */
    uint32_t flags;                    /* R2_MC_FRAME_CAMERA_* */
    uint64_t textureTicks;             /* R2_MC_FRAME_FACT_TEXTURE_TICKS */
    /* R2_MC_FRAME_FACT_CAMERA_WATER_COLOR: 0xRRGGBB, the water colour vanilla
     * blends at the camera's block (BiomeColors.getAverageWaterColor), which
     * picks the water a camera ray starts in (GOAL.md G6); 0 without it. */
    uint32_t cameraWaterColor;
    /* R2_MC_FRAME_FACT_CAMERA_SKY_LIGHT: 0-15, how open to the sky Minecraft
     * finds the camera's block (LightLayer.SKY), which says how much of the
     * sun's and sky's light the air around it scatters; 0 without it. */
    uint32_t cameraSkyLight;
    /* R2_MC_FRAME_FACT_AMBIENT_LIGHT: the larger of a dimension's ambient light
     * and of night vision, as core/lightmap.fsh takes them, sRGB-encoded 0-1; 0
     * in the overworld without night vision, whose caves are dark. */
    float    ambientLight[3];
    uint32_t reserved0;
} R2MinecraftFrameFacts;

/*
 * Asset-pipeline-ownership seam (north_star Â§4.1). 16^3 = 4096 block positions per
 * section; block index order i = (y<<8)|(z<<4)|x. 4^3 = 64 biome cells; biome index
 * order i = (by<<4)|(bz<<2)|bx. Indices are a contiguous LSB-first bitstream of
 * `*BitsPerEntry` bits each (bits = smallest b with (1<<b) >= paletteCount, min 1).
 */
#define R2_SECTION_BLOCK_COUNT  4096u
#define R2_SECTION_BIOME_COUNT  64u
#define R2_SECTION_FACE_AREA    256u   /* 16x16 neighbor-face slice */
#define R2_BIOME_TINT_KIND_COUNT 3u    /* grass, foliage, water */
#define R2_SECTION_BIOME_TINT_COLOR_COUNT (R2_SECTION_BIOME_COUNT * R2_BIOME_TINT_KIND_COUNT)

#define R2_BIOME_TINT_GRASS   0u
#define R2_BIOME_TINT_FOLIAGE 1u
#define R2_BIOME_TINT_WATER   2u

/* neighborFlags bits: which face slices in neighborBoundary are meaningful. */
#define R2_NBR_FACE_DOWN  (1u << 0)
#define R2_NBR_FACE_UP    (1u << 1)
#define R2_NBR_FACE_NORTH (1u << 2)
#define R2_NBR_FACE_SOUTH (1u << 3)
#define R2_NBR_FACE_WEST  (1u << 4)
#define R2_NBR_FACE_EAST  (1u << 5)

/*
 * SECTION_PALETTE_UPSERT payload: native runs its OWN mesher + texturing from
 * block-state + neighbor context instead of consuming Minecraft's compiled mesh +
 * atlas. Blobs are appended after this struct, located by the R2BlobRef offsets
 * (offset = bytes from the start of the payload, i.e. just after the 64-byte header):
 *   blockStatePalette : uint32[blockPaletteCount]  global block-state ids (Block.getId)
 *   blockIndices      : bitstream, R2_SECTION_BLOCK_COUNT entries @ blockIndexBitsPerEntry
 *   biomePalette      : uint32[biomePaletteCount]  biome registry ids
 *   biomeIndices      : bitstream, R2_SECTION_BIOME_COUNT entries @ biomeIndexBitsPerEntry
 *   biomeTintColors   : OPTIONAL uint32[R2_SECTION_BIOME_TINT_COLOR_COUNT]
 *                       RGB colors, one grass/foliage/water triple per 4x4x4
 *                       biome cell in the same order as biomeIndices.
 *   neighborBoundary  : OPTIONAL (count 0 if absent). When present: 6 slices x
 *                       R2_SECTION_FACE_AREA uint32 block-state ids, ordered
 *                       down,up,north,south,west,east; slice valid iff its
 *                       neighborFlags bit is set (others zero-filled).
 */
typedef struct R2SectionPaletteUpsert {
    R2SectionKey key;
    uint64_t  sectionGeneration;
    R2BlobRef blockStatePalette;
    R2BlobRef blockIndices;
    R2BlobRef biomePalette;
    R2BlobRef biomeIndices;
    R2BlobRef biomeTintColors;
    R2BlobRef neighborBoundary;
    float     boundsMin[3];            /* section-local AABB (block units) */
    float     boundsMax[3];
    uint32_t  blockPaletteCount;
    uint32_t  blockIndexCount;         /* must equal R2_SECTION_BLOCK_COUNT */
    uint32_t  blockIndexBitsPerEntry;
    uint32_t  biomePaletteCount;
    uint32_t  biomeIndexCount;         /* must equal R2_SECTION_BIOME_COUNT */
    uint32_t  biomeIndexBitsPerEntry;
    uint32_t  neighborFlags;           /* R2_NBR_FACE_* */
    uint32_t  flags;                   /* R2_SECTION_PALETTE_FLAG_* */
    uint64_t  terrainPriorityOriginEpoch;
    uint32_t  terrainRingRank;         /* INT32_MAX when unknown */
    uint32_t  terrainFlags;            /* R2_TERRAIN_WORK_FLAG_* */
    float     terrainDistanceSquared;
    uint32_t  _terrainPad;
} R2SectionPaletteUpsert;

/* R2SectionPaletteUpsert.flags bits. */
#define R2_SECTION_PALETTE_FLAG_URGENT (1u << 0)  /* direct edit/TNT dirty work outranks backlog */

/* R2SectionPaletteUpsert terrain work priority metadata. */
#define R2_TERRAIN_WORK_RING_RANK_UNKNOWN 2147483647u
#define R2_TERRAIN_WORK_FLAG_REQUIRED_LOCAL_RING (1u << 0)

/*
 * SECTION_EXPECTED_SET is a cold, complete snapshot of Minecraft's loaded
 * section authority. It is separate from the hot upsert/remove stream so a
 * delayed or dropped work item cannot silently redefine which world sections
 * exist. Records are sorted by (dimension hash, x, y, z) and appended after
 * the fixed metadata struct.
 */
typedef struct R2SectionExpectedRecord {
    R2SectionKey key;
    uint64_t  sectionGeneration;
    uint32_t  flags;                   /* R2_SECTION_EXPECTED_RECORD_FLAG_* */
    uint32_t  _pad;
} R2SectionExpectedRecord;

typedef struct R2SectionExpectedSet {
    uint64_t  snapshotGeneration;
    R2BlobRef recordTable;             /* R2SectionExpectedRecord[recordCount] */
    uint32_t  recordCount;
    uint32_t  nonAirCount;
    uint64_t  recordHash;              /* FNV-1a over the exact record bytes */
    uint32_t  flags;                   /* R2_SECTION_EXPECTED_SET_FLAG_* */
    uint32_t  unclassifiedCount;       /* records without CONTENT_KNOWN */
} R2SectionExpectedSet;

#define R2_SECTION_EXPECTED_RECORD_FLAG_CONTENT_KNOWN (1u << 0)
#define R2_SECTION_EXPECTED_RECORD_FLAG_NON_AIR       (1u << 1)
#define R2_SECTION_EXPECTED_SET_FLAG_COMPLETE         (1u << 0)

/* R2BlockStateEntry.flags bits. */
#define R2_BLOCKSTATE_FLAG_AIR (1u << 0)  /* Minecraft isAir fact */
#define R2_BLOCKSTATE_FLAG_INVISIBLE (1u << 1) /* Minecraft RenderShape.INVISIBLE */
#define R2_BLOCKSTATE_FLAG_BLOCK_ENTITY (1u << 2) /* Minecraft hasBlockEntity fact */
#define R2_BLOCKSTATE_FLAG_FLUID (1u << 3) /* water or lava FluidState; other fluids are omitted, sent dry */
/* Minecraft getLightEmission(), 0..15, in bits 4..7. */
#define R2_BLOCKSTATE_LIGHT_EMISSION_SHIFT (4u)
#define R2_BLOCKSTATE_LIGHT_EMISSION_MASK (15u << R2_BLOCKSTATE_LIGHT_EMISSION_SHIFT)
/* Block.shouldRenderFace facts. NOT_OCCLUDING: getFaceOcclusionShape(d) is
 * not Shapes.block() on some side (glass, leaves, ice), so it hides no
 * neighbour face. Bits 9..14, by Direction ordinal (down, up, north, south,
 * west, east): skipRendering(state, state, d), the faces it skips against
 * its own block (glass, ice; never leaves, which the trace cuts out). */
#define R2_BLOCKSTATE_FLAG_NOT_OCCLUDING (1u << 8)
#define R2_BLOCKSTATE_SKIP_OWN_SHIFT (9u)
#define R2_BLOCKSTATE_SKIP_OWN_MASK (63u << R2_BLOCKSTATE_SKIP_OWN_SHIFT)
/* BlockState.isSolid(): FluidRenderer.getHeight leaves the cell out of a
 * fluid corner's average height (glass and leaves are solid there). */
#define R2_BLOCKSTATE_FLAG_SOLID (1u << 15)
/* BlockState.canOcclude(): its faces are opaque (slabs and stairs; not glass,
 * leaves, doors or trapdoors), so nothing shows through where its model lies
 * against a neighbouring cell. */
#define R2_BLOCKSTATE_FLAG_CAN_OCCLUDE (1u << 16)
/* Minecraft's Block.defaultBlockState: the state a saved palette names by its block alone. */
#define R2_BLOCKSTATE_FLAG_DEFAULT_STATE (1u << 17)
#define R2_BLOCKSTATE_FLAG_KNOWN_MASK (15u | R2_BLOCKSTATE_LIGHT_EMISSION_MASK \
    | R2_BLOCKSTATE_FLAG_NOT_OCCLUDING | R2_BLOCKSTATE_SKIP_OWN_MASK | R2_BLOCKSTATE_FLAG_SOLID \
    | R2_BLOCKSTATE_FLAG_CAN_OCCLUDE | R2_BLOCKSTATE_FLAG_DEFAULT_STATE)

/* Exact engine FluidState facts; zero is empty. Kind 1 water, 2 lava.
 * Amount 1..8 is independent of block-state level (falling liquid blocks 8..15
 * all have amount 8). Source implies amount 8; replacement is LiquidBlock truth. */
#define R2_FLUID_KIND_MASK (3u)
#define R2_FLUID_KIND_WATER (1u)
#define R2_FLUID_KIND_LAVA (2u)
#define R2_FLUID_AMOUNT_SHIFT (4u)
#define R2_FLUID_AMOUNT_MASK (15u << R2_FLUID_AMOUNT_SHIFT)
#define R2_FLUID_SOURCE (1u << 8)
#define R2_FLUID_FALLING (1u << 9)
#define R2_FLUID_REPLACE_MODEL (1u << 10)
#define R2_FLUID_KNOWN_MASK (R2_FLUID_KIND_MASK | R2_FLUID_AMOUNT_MASK | R2_FLUID_SOURCE | R2_FLUID_FALLING | R2_FLUID_REPLACE_MODEL)


/*
 * One block-state -> render-identity mapping, indexed by (blockStateId - baseStateId).
 * The *Offset/*Length fields slice into the registry's string blob and are measured
 * in bytes FROM THE START OF THE STRING BLOB (not the payload). blockName is the
 * block's resource id (e.g. "minecraft:oak_log"). variantKey is the canonical,
 * property-name-sorted, comma-joined "name=value" string of ALL the state's
 * properties (e.g. "axis=y"; "" when the block has no properties). Native subset-
 * matches it against blockstates/<block>.json variant keys / multipart conditions.
 */
typedef struct R2BlockStateEntry {
    uint32_t blockNameOffset;
    uint32_t blockNameLength;
    uint32_t variantKeyOffset;
    uint32_t variantKeyLength;
    uint32_t flags;                    /* R2_BLOCKSTATE_* */
    uint32_t fluidFacts;               /* R2_FLUID_*; exact engine observation */
} R2BlockStateEntry;

/*
 * BLOCK_STATE_REGISTRY payload (cold path, one upsert per registryGeneration): the
 * runtime block-state id space. Native cannot derive this from resource packs alone
 * because the global id assignment is registry/mod-dependent. Blobs are appended
 * after this struct, located by the R2BlobRef offsets (offset = bytes from the start
 * of the payload, i.e. just after the 64-byte header):
 *   entryTable : R2BlockStateEntry[stateCount]   (stride = sizeof(R2BlockStateEntry))
 *   stringBlob : uint8[stringBlob.count]         UTF-8 block names + variant keys
 * Entry i maps block-state id (baseStateId + i). Ids are assumed contiguous in
 * [baseStateId, baseStateId + stateCount). Pack sources live in R2_PKT_SOURCE_MANIFEST.
 */
typedef struct R2BlockStateRegistry {
    uint64_t  registryGeneration;
    R2BlobRef entryTable;              /* R2BlockStateEntry[stateCount] */
    R2BlobRef stringBlob;             /* UTF-8 bytes, stride 1 */
    uint32_t  baseStateId;
    uint32_t  stateCount;
    uint32_t  flags;
    uint32_t  _pad;
} R2BlockStateRegistry;

/*
 * SOURCE_MANIFEST payload (cold path, one upsert per resourceGeneration): the
 * selected CLIENT_RESOURCES packs as Minecraft will merge them. Sources are ordered
 * by push priority (0 = first pushed/base; larger = later/higher priority). Native
 * resolves one resource by walking highest priority to lowest; if a source has no
 * resource but one of its filters matches, descent stops and the resource is absent.
 *
 * Blobs:
 *   sourceTable : R2SourceManifestSource[sourceCount]
 *   layerTable  : R2SourceManifestLayer[layerCount]
 *   filterTable : R2SourceManifestFilter[filterCount]
 *   stringBlob  : UTF-8 pack ids, paths, prefixes, and Java regex patterns
 *
 * Layers are ordered low-to-high priority inside a source: base first, then overlays
 * applicable to the current pack format. Native checks them in reverse order.
 */
typedef struct R2SourceManifestSource {
    R2StringSlice packId;
    uint32_t kind;          /* R2SourceManifestKind for the dominant source type */
    uint32_t priorityIndex; /* selected-pack push order */
    uint32_t firstLayer;
    uint32_t layerCount;
    uint32_t firstFilter;
    uint32_t filterCount;
    uint32_t flags;
    uint32_t _pad;
} R2SourceManifestSource;

typedef struct R2SourceManifestLayer {
    R2StringSlice rootPath;
    R2StringSlice prefix;
    uint32_t kind;          /* R2SourceManifestKind */
    uint32_t flags;         /* R2_SOURCE_LAYER_* */
} R2SourceManifestLayer;

typedef struct R2SourceManifestFilter {
    R2StringSlice namespacePattern; /* Java regex; empty means match any namespace */
    R2StringSlice pathPattern;      /* Java regex; empty means match any path */
    uint32_t flags;                 /* R2_SOURCE_FILTER_* */
    uint32_t _pad;
} R2SourceManifestFilter;

typedef struct R2SourceManifest {
    uint64_t  resourceGeneration;
    R2BlobRef sourceTable;  /* R2SourceManifestSource[sourceCount] */
    R2BlobRef layerTable;   /* R2SourceManifestLayer[layerCount] */
    R2BlobRef filterTable;  /* R2SourceManifestFilter[filterCount] */
    R2BlobRef stringBlob;   /* UTF-8 bytes, stride 1 */
    uint32_t  sourceCount;
    uint32_t  layerCount;
    uint32_t  filterCount;
    uint32_t  flags;
    uint32_t  _pad;
    uint32_t  _pad2;
} R2SourceManifest;

/*
 * Terrain seam (GOAL.md G1 item 10). One CHUNK_COLUMN per column load (flag
 * FULL: every section of the column) or per tick of block changes in a column
 * (only the changed sections). Payload: R2ChunkColumn, with the column's
 * MOTION_BLOCKING heights as they stand after the load or the changes, then
 * sectionCount records, each an R2ChunkSection followed by byteLength bytes, padded with
 * zeros to a multiple of 4.
 *
 * The section bytes are exactly Minecraft 26.4's LevelChunkSection.write
 * (big-endian):
 *   short nonEmptyBlockCount, short fluidCount,
 *   block-state container, then biome container (4096 entries each; since
 *   26.4 biomes are per block).
 * A container is: byte bits; palette; long array.
 *   - Palette by bits. Block states: 0 single value (one varint), 1-8 list
 *     (varint count, then varint values), above 8 none (values are global
 *     ids). Biomes use the same layout.
 *   - Long array: no length prefix. ceil(4096 / (64 / bits)) longs (none when
 *     bits is 0); 64 / bits entries per long, least significant bits first,
 *     never spanning two longs; entry index is (y << 8) | (z << 4) | x.
 * Block ids are Block.BLOCK_STATE_REGISTRY ids (R2_PKT_BLOCK_STATE_REGISTRY);
 * biome ids are the client's biome registry ids (R2_PKT_BIOME_COLORS).
 */
#define R2_CHUNK_COLUMN_FULL (1u << 0)

typedef struct R2ChunkColumn {
    uint64_t dimensionIdHash;  /* FNV-1a 64 of level.dimension().toString() */
    int32_t  chunkX;
    int32_t  chunkZ;
    int32_t  minSectionY;      /* level.getMinSectionY() */
    int32_t  viewCenterX;      /* client chunk cache view centre, in chunks */
    int32_t  viewCenterZ;
    int32_t  viewRadius;       /* server view distance (cache radius - 3), or -1 when
                                  unknown. The server sends column (x, z) only while
                                  max(0,|x-cx|-2)^2 + max(0,|z-cz|-2)^2 < viewRadius^2
                                  (ChunkTrackingView.isWithinDistance, outer = true). */
    uint32_t sectionCount;
    uint32_t flags;            /* R2_CHUNK_COLUMN_* */
    int32_t  seaLevel;         /* level.getSeaLevel(), which sets where rain turns to snow */
    uint32_t _pad;
    /* Level.getHeight(MOTION_BLOCKING, x, z) of each block column, the first y
       rain does not fall below; index (z & 15) << 4 | (x & 15). */
    int16_t  motionBlocking[256];
} R2ChunkColumn;

typedef struct R2ChunkSection {
    int32_t  sectionY;         /* absolute section Y */
    uint32_t byteLength;       /* LevelChunkSection.write bytes that follow */
} R2ChunkSection;

/* The column left the client chunk cache: drop all of its sections. */
typedef struct R2ChunkColumnRemove {
    uint64_t dimensionIdHash;
    int32_t  chunkX;
    int32_t  chunkZ;
} R2ChunkColumnRemove;

/*
 * BIOME_COLORS payload: R2BiomeColors, then biomeCount R2BiomeColor indexed
 * by biome registry id: each biome's tint colours and climate. Sent on world
 * entry and when the registry changes. Colours are 0xRRGGBB.
 */
#define R2_GRASS_MODIFIER_NONE        0u
#define R2_GRASS_MODIFIER_DARK_FOREST 1u
#define R2_GRASS_MODIFIER_SWAMP       2u

/* R2BiomeColor.climate. */
#define R2_BIOME_PRECIPITATION        (1u << 0)  /* Biome.hasPrecipitation() */
#define R2_BIOME_FROZEN               (1u << 1)  /* its TemperatureModifier is FROZEN */

typedef struct R2BiomeColors {
    uint32_t biomeCount;
    uint32_t blendRadius;      /* option biomeBlendRadius, 0..7 */
} R2BiomeColors;

typedef struct R2BiomeColor {
    uint32_t grass;            /* Biome.getGrassColor(0, 0): exact unless SWAMP */
    uint32_t foliage;          /* Biome.getFoliageColor() */
    uint32_t dryFoliage;       /* Biome.getDryFoliageColor() */
    uint32_t water;            /* Biome.getWaterColor() */
    uint32_t grassModifier;    /* R2_GRASS_MODIFIER_*; SWAMP picks by Biome.BIOME_INFO_NOISE */
    uint32_t climate;          /* R2_BIOME_* */
    float    temperature;      /* Biome.getBaseTemperature() */
    float    downfall;         /* its ClimateSettings.downfall */
} R2BiomeColor;

/*
 * ENTITY_FRAME payload (GOAL.md G2): the entities one camera frame renders, as
 * the quads Minecraft's own submit path tessellates for them (ModelPart cubes
 * and item quads), posed for that frame. Payload: R2EntityFrame, then
 * textureCount R2EntityTexture, the textures' UTF-8 ids (textureIdBytes,
 * padded with zeros to a multiple of 4), materialCount R2EntityMaterial,
 * entityCount R2EntityRecord, quadCount R2EntityQuad and waterMaskCount
 * R2EntityWaterMask.
 *
 * Each record names the next quadCount quads as one entity's. Ray
 * Reconstruction's motion vectors follow them from the last frame native
 * traced: an entity of the same id that drew as many quads there moves quad
 * by quad, corner by corner (Minecraft draws a model posed alike in the same
 * order every frame); one that drew another number moves as its position
 * did; any other does not move.
 *
 * header.frameId is the FRAME_SNAPSHOT camera's frame id. Native traces the
 * quads only in the frame of that camera, and only when the header's world
 * and resource generations are its own; a packet of another generation is
 * refused whole. A frame without a packet, or with quadCount 0, traces no
 * entities: native never reuses an earlier frame's quads.
 *
 * A texture is registered once per resource generation: its entry names the
 * index the materials of later packets use. A refused packet registers
 * nothing, so its sender registers those textures again.
 */
#define R2_ENTITY_FRAME_MAX_QUADS        65536u
#define R2_ENTITY_FRAME_MAX_MATERIALS    4096u
#define R2_ENTITY_FRAME_MAX_NEW_TEXTURES 256u
#define R2_ENTITY_TEXTURE_CAPACITY       4096u  /* texture indices per generation */
#define R2_ENTITY_TEXTURE_ID_MAX_BYTES   128u
#define R2_ENTITY_TEXTURE_KIND_FILE      0u     /* id: "namespace:textures/<path>.png" */
#define R2_ENTITY_FRAME_MAX_WATER_MASKS  32u

/* R2EntityFrame.omitted: what the sender left out of the frame, by reason. */
#define R2_ENTITY_OMIT_DISTANCE       0u   /* entities beyond their render distance */
#define R2_ENTITY_OMIT_DECLINED       1u   /* entities their renderer declined */
#define R2_ENTITY_OMIT_CAMERA         2u   /* the camera's own body */
#define R2_ENTITY_OMIT_BUDGET         3u   /* entities past the frame's quad capacity */
#define R2_ENTITY_OMIT_EXCEPTION      4u   /* entities whose submit threw */
#define R2_ENTITY_OMIT_DISSOLVE       6u   /* DISSOLVE layers */
#define R2_ENTITY_OMIT_TEXTURE_MATRIX 7u   /* APPLY_TEXTURE_MATRIX layers */
#define R2_ENTITY_OMIT_REPEATED_QUAD  8u   /* quads at exactly the corners of an earlier quad of their entity (overlay layers) */
#define R2_ENTITY_OMIT_GLINT          9u   /* the glint of an item's own mesh (a mod's); its base is kept */
#define R2_ENTITY_OMIT_VERTEX_ALPHA   11u  /* quads with vertex alpha below 255 */
#define R2_ENTITY_OMIT_SUBMIT         12u  /* submits of a kind not captured */
#define R2_ENTITY_OMIT_TEXTURE        13u  /* quads whose texture has no file id */
#define R2_ENTITY_OMIT_WATER_MASK     14u  /* water mask boxes past R2_ENTITY_FRAME_MAX_WATER_MASKS, or not boxes */
#define R2_ENTITY_OMIT_COUNT          16u

#define R2_ENTITY_FRAME_MAX_BYTES (64u + 100u \
    + R2_ENTITY_FRAME_MAX_NEW_TEXTURES * (16u + R2_ENTITY_TEXTURE_ID_MAX_BYTES) \
    + R2_ENTITY_FRAME_MAX_MATERIALS * 16u \
    + R2_ENTITY_FRAME_MAX_QUADS * (24u + 68u) \
    + R2_ENTITY_FRAME_MAX_WATER_MASKS * 48u)

typedef struct R2EntityFrame {
    int32_t  origin[3];       /* floor(camera / 16) * 16 in blocks; quad positions are relative to it */
    uint32_t entityCount;     /* entities with quads in the frame */
    uint32_t quadCount;
    uint32_t materialCount;
    uint32_t textureCount;    /* textures the packet registers */
    uint32_t textureIdBytes;  /* their UTF-8 ids, before padding */
    uint32_t waterMaskCount;  /* <= R2_ENTITY_FRAME_MAX_WATER_MASKS */
    uint32_t omitted[R2_ENTITY_OMIT_COUNT];
} R2EntityFrame;

/*
 * A box of an entity's water mask: a cube of a model vanilla draws into its
 * water mask (RenderTypes.waterMask(); a boat's water patch, BoatRenderer),
 * whose depth keeps the water's surface from showing inside the boat. Its
 * corner less the frame's origin and its three edges from that corner
 * (blocks), as the model's pose places them. The sender stretches the box
 * along its most upright edge to the entity's position, the bottom of its
 * hull: vanilla's patch is the top 3/16 of a boat's inside, where the
 * water's surface lies just under it. The trace leaves out the surface of
 * water inside any box (shaders/rtxpt/path_tracer_bridge_minecraft.hlsli).
 */
typedef struct R2EntityWaterMask {
    float    corner[3];
    float    edges[9];        /* edge k at edges[3k .. 3k + 2], each longer than 1e-6 */
} R2EntityWaterMask;

typedef struct R2EntityTexture {
    R2StringSlice id;         /* into the packet's texture id bytes */
    uint32_t index;           /* < R2_ENTITY_TEXTURE_CAPACITY */
    uint32_t kind;            /* R2_ENTITY_TEXTURE_KIND_* */
} R2EntityTexture;

typedef struct R2EntityMaterial {
    uint32_t texture;         /* a registered texture index */
    uint32_t color;           /* ARGB vertex colour that multiplies the texture; alpha 255 */
    uint32_t alphaCutoff;     /* the pipeline's ALPHA_CUTOUT * 255, rounded; 0 for none */
    uint32_t flags;           /* R2_ENTITY_MATERIAL_* */
} R2EntityMaterial;

/* R2EntityMaterial.flags. Bits 0-3: the light level the material glows at, 15
 * for an EMISSIVE layer (a spider's eyes), 0 for any other: a mob Minecraft
 * lights itself (a blaze, a glow squid) is a surface lit like any other. Bits
 * 4-8: vanilla's overlay (OverlayTexture), which mixes into the texel: the
 * white one's progress across its row, 0-15 (a creeper swelling, primed TNT),
 * or the red one of a mob hurt, which takes the place of the white. */
#define R2_ENTITY_MATERIAL_EMISSION_MASK 0xFu
#define R2_ENTITY_MATERIAL_WHITE_SHIFT   4u
#define R2_ENTITY_MATERIAL_WHITE_MASK    (0xFu << R2_ENTITY_MATERIAL_WHITE_SHIFT)
#define R2_ENTITY_MATERIAL_RED           (1u << 8)
#define R2_ENTITY_MATERIAL_TRANSLUCENT   (1u << 9)  /* its layer blends: a see-through texel lets light through */
#define R2_ENTITY_MATERIAL_KNOWN_MASK \
    (R2_ENTITY_MATERIAL_EMISSION_MASK | R2_ENTITY_MATERIAL_WHITE_MASK | R2_ENTITY_MATERIAL_RED \
     | R2_ENTITY_MATERIAL_TRANSLUCENT)

#define R2_ENTITY_RECORD_ID 1u    /* drawn with its entity, whose id names it from frame to frame */
/* One of the camera's first-person hands with what it holds, as vanilla draws
 * them over the level (FirstPersonHandsAndItemsRenderer), a record each:
 * posed for the trace's camera at a tenth of their size about its eye, so
 * that they show where vanilla draws them and never reach into a wall. Only
 * the camera's own rays meet them. Its position is where the hand's light
 * stands: the centre of its quads at their full size, short of the first
 * block between it and the eye. Bits 8-11: the light level of the block the
 * item places (a torch's 14), at which its glowing texels and its light
 * shine; bits 12-15: that block's black-body group
 * (material/black_body_emitters.h), 0 for its texture's colour.
 * LIGHT_IN_WATER: the hand's light stands under a water surface. */
#define R2_ENTITY_RECORD_VIEW_MODEL     2u
#define R2_ENTITY_RECORD_OFF_HAND       4u   /* with VIEW_MODEL: the off hand's, else the main hand's */
#define R2_ENTITY_RECORD_LEVEL_SHIFT    8u
#define R2_ENTITY_RECORD_LEVEL_MASK     (0xFu << R2_ENTITY_RECORD_LEVEL_SHIFT)
#define R2_ENTITY_RECORD_GROUP_SHIFT    12u
#define R2_ENTITY_RECORD_GROUP_MASK     (0xFu << R2_ENTITY_RECORD_GROUP_SHIFT)
#define R2_ENTITY_RECORD_LIGHT_IN_WATER (1u << 24)
#define R2_ENTITY_RECORD_KNOWN_MASK \
    (R2_ENTITY_RECORD_ID | R2_ENTITY_RECORD_VIEW_MODEL | R2_ENTITY_RECORD_OFF_HAND \
     | R2_ENTITY_RECORD_LEVEL_MASK | R2_ENTITY_RECORD_GROUP_MASK | R2_ENTITY_RECORD_LIGHT_IN_WATER)

typedef struct R2EntityRecord {
    int32_t  id;              /* Entity.getId(), with R2_ENTITY_RECORD_ID */
    uint32_t flags;           /* R2_ENTITY_RECORD_* */
    uint32_t quadCount;       /* >= 1 */
    float    position[3];     /* its render position less the origin */
} R2EntityRecord;

typedef struct R2EntityQuad {
    float    position[12];    /* corners 0-3 in Minecraft's QUADS order: x, y, z less the origin */
    uint32_t uv[4];           /* the corners' texture coordinates, unorm16 u | v << 16 */
    uint32_t material;        /* < materialCount */
} R2EntityQuad;

/*
 * PARTICLE_FRAME payload (GOAL.md G6): the particles one camera frame draws,
 * as the quads Minecraft's own extraction makes for them
 * (QuadParticleRenderState.add inside each SingleQuadParticle.extract),
 * posed for that frame. Payload: R2ParticleFrame, then textureCount
 * R2ParticleTexture, the textures' UTF-8 ids (textureIdBytes, padded with
 * zeros to a multiple of 4), materialCount R2ParticleMaterial and quadCount
 * R2ParticleQuad.
 *
 * Stamped like ENTITY_FRAME: header.frameId is the FRAME_SNAPSHOT camera's
 * frame id, and native traces the quads in that frame only, in its own world
 * and resource generation; a frame without a packet traces no particles.
 * Textures are registered once per resource generation, in an index space of
 * their own (not ENTITY_FRAME's): an entry names the index the materials of
 * later packets use, and a refused packet registers nothing. A texture id
 * names a file, "namespace:textures/<path>.png": a particle sprite, or the
 * particle sprite of the block or item whose debris it draws. Native pairs
 * each with its LabPBR specular map, "<path>_s.png", where a pack has one:
 * its alpha marks the texels that glow.
 *
 * A material whose emission level is above 0 glows where it is seen and in
 * mirror paths, but lights nothing: a particle an emitting block spawns adds
 * no light to the block's own, and no other particle was shown to light the
 * scene by more than G6's 3%.
 */
#define R2_PARTICLE_FRAME_MAX_QUADS        32768u
#define R2_PARTICLE_FRAME_MAX_MATERIALS    2048u
#define R2_PARTICLE_FRAME_MAX_NEW_TEXTURES 256u
#define R2_PARTICLE_TEXTURE_CAPACITY       2048u  /* texture indices per generation */
#define R2_PARTICLE_TEXTURE_ID_MAX_BYTES   128u

/* R2ParticleFrame.omitted: what the sender left out of the frame, by reason. */
#define R2_PARTICLE_OMIT_BUDGET     0u  /* quads past the frame's capacity */
#define R2_PARTICLE_OMIT_EXCEPTION  1u  /* particles whose extraction threw */
#define R2_PARTICLE_OMIT_TEXTURE    2u  /* quads whose sprite has no file id */
#define R2_PARTICLE_OMIT_MODEL      3u  /* particles drawn as models, not quads (item pickup, elder guardian) */
#define R2_PARTICLE_OMIT_COUNT      8u

/* R2ParticleMaterial.flags. Bits 8..11: the black-body group its light is
 * given off in (native material/black_body_emitters.h: 1 flame, 2 embers,
 * 3 smelting hearth, 4 molten basalt, 5 lava cracks); 0 keeps the texel's
 * own colour. */
#define R2_PARTICLE_MATERIAL_TRANSLUCENT      (1u << 0)  /* its layer blends (SingleQuadParticle.Layer) */
#define R2_PARTICLE_MATERIAL_BLOCK            (1u << 1)  /* a block's own sprite (debris, dust): matter, however it glows */
#define R2_PARTICLE_MATERIAL_BLACK_BODY_SHIFT 8u
#define R2_PARTICLE_MATERIAL_BLACK_BODY_MASK  (15u << R2_PARTICLE_MATERIAL_BLACK_BODY_SHIFT)
#define R2_PARTICLE_MATERIAL_KNOWN_MASK \
    (R2_PARTICLE_MATERIAL_TRANSLUCENT | R2_PARTICLE_MATERIAL_BLOCK | R2_PARTICLE_MATERIAL_BLACK_BODY_MASK)

#define R2_PARTICLE_FRAME_MAX_BYTES (64u + 64u \
    + R2_PARTICLE_FRAME_MAX_NEW_TEXTURES * (16u + R2_PARTICLE_TEXTURE_ID_MAX_BYTES) \
    + R2_PARTICLE_FRAME_MAX_MATERIALS * 12u \
    + R2_PARTICLE_FRAME_MAX_QUADS * 92u)

typedef struct R2ParticleFrame {
    int32_t  origin[3];       /* floor(camera / 16) * 16 in blocks; quad positions are relative to it */
    uint32_t particleCount;   /* particles with quads in the frame */
    uint32_t quadCount;
    uint32_t materialCount;
    uint32_t textureCount;    /* textures the packet registers */
    uint32_t textureIdBytes;  /* their UTF-8 ids, before padding */
    uint32_t omitted[R2_PARTICLE_OMIT_COUNT];
} R2ParticleFrame;

typedef struct R2ParticleTexture {
    R2StringSlice id;         /* into the packet's texture id bytes */
    uint32_t index;           /* < R2_PARTICLE_TEXTURE_CAPACITY */
    uint16_t frameColumns;    /* the file holds the sprite's frames in a grid this many */
    uint16_t frameRows;       /* frames wide and high (1 x 1 when still); native takes the top left one */
} R2ParticleTexture;

typedef struct R2ParticleMaterial {
    uint32_t texture;         /* a registered texture index */
    uint32_t flags;           /* R2_PARTICLE_MATERIAL_* */
    float    emissionLevel;   /* 0-15: the light level its texels glow at (a broken block's own); 0 for none */
} R2ParticleMaterial;

typedef struct R2ParticleQuad {
    float    position[12];    /* corners 0-3 in the order vanilla emits the quad's vertices: x, y, z less the origin */
    float    motion[3];       /* the particle's centre in the previous frame sent, less its centre now (blocks); 0 when new */
    float    emissionScale;   /* 0-1: how brightly the particle glows now, of its material's level; 1 when it does not fade */
    uint32_t uv[4];           /* the corners' coordinates in the sprite's frame (0-1 across it), unorm16 u | v << 16 */
    uint32_t color;           /* ARGB vertex colour that multiplies the texel: tint and alpha */
    uint32_t light;           /* the packed light vanilla draws the quad with: block light << 4 | sky light << 20 */
    uint32_t material;        /* < materialCount */
} R2ParticleQuad;

/*
 * WEATHER_FRAME payload (GOAL.md G6): the weather around one camera frame, as
 * the game decides it. Stamped like ENTITY_FRAME: header.frameId is the
 * FRAME_SNAPSHOT camera's frame id, and native draws the frame's lightning
 * from it only in that frame's world. Where rain and snow fall comes with
 * the terrain (R2ChunkColumn.motionBlocking, the biomes' climate in
 * BIOME_COLORS); the game's rain and thunder levels in MINECRAFT_FRAME_FACTS.
 */
#define R2_WEATHER_MAX_BOLTS   4u

/* A lightning bolt striking now (LightningBolt): where it strikes, the seed
 * vanilla's renderer draws its shape from, and whether it flashes this frame
 * (life >= 0, the ticks vanilla flashes the sky on). Vanilla draws a bolt for
 * as long as it lives, and flashes nothing while Hide Lightning Flashes is
 * on. */
typedef struct R2WeatherBolt {
    float    position[3];     /* where it strikes, world space */
    uint32_t seedLow;         /* LightningBolt.seed, low and high 32 bits */
    float    brightness;      /* 1 while it flashes (life >= 0), else 0 */
    uint32_t seedHigh;
    float    hiddenFlashes;   /* 1 while Hide Lightning Flashes is on, else 0 */
    float    _pad;
} R2WeatherBolt;

typedef struct R2WeatherFrame {
    uint32_t boltCount;       /* <= R2_WEATHER_MAX_BOLTS */
    uint32_t flags;           /* 0 */
    R2WeatherBolt bolts[R2_WEATHER_MAX_BOLTS];
} R2WeatherFrame;

#ifdef __cplusplus
} /* extern "C" */
static_assert(sizeof(R2PacketHeader)         == 64,  "R2PacketHeader must be 64 bytes");
static_assert(sizeof(R2SectionKey)           == 24,  "R2SectionKey must be 24 bytes");
static_assert(sizeof(R2SectionMeshRemove)    == 40,  "R2SectionMeshRemove must be 40 bytes");
static_assert(sizeof(R2BlobRef)              == 16,  "R2BlobRef must be 16 bytes");
static_assert(sizeof(R2MaterialRange)        == 24,  "R2MaterialRange must be 24 bytes");
static_assert(sizeof(R2SectionMeshUpsert)    == 144, "R2SectionMeshUpsert must be 144 bytes");
static_assert(sizeof(R2MaterialEntry)        == 104, "R2MaterialEntry must be 104 bytes");
static_assert(sizeof(R2TextureAtlasManifest) == 48,  "R2TextureAtlasManifest must be 48 bytes");
static_assert(sizeof(R2FrameSnapshot)        == 216, "R2FrameSnapshot must be 216 bytes");
static_assert(sizeof(R2MinecraftFrameFacts)  == 232, "R2MinecraftFrameFacts must be 232 bytes");
static_assert(sizeof(R2SectionPaletteUpsert) == 208, "R2SectionPaletteUpsert must be 208 bytes");
static_assert(sizeof(R2SectionExpectedRecord) == 40, "R2SectionExpectedRecord must be 40 bytes");
static_assert(sizeof(R2SectionExpectedSet)    == 48, "R2SectionExpectedSet must be 48 bytes");
static_assert(sizeof(R2BlockStateEntry)      == 24,  "R2BlockStateEntry must be 24 bytes");
static_assert(sizeof(R2StringSlice)          == 8,   "R2StringSlice must be 8 bytes");
static_assert(sizeof(R2BlockStateRegistry)   == 56,  "R2BlockStateRegistry must be 56 bytes");
static_assert(sizeof(R2SourceManifestSource) == 40,  "R2SourceManifestSource must be 40 bytes");
static_assert(sizeof(R2SourceManifestLayer)  == 24,  "R2SourceManifestLayer must be 24 bytes");
static_assert(sizeof(R2SourceManifestFilter) == 24,  "R2SourceManifestFilter must be 24 bytes");
static_assert(sizeof(R2SourceManifest)       == 96,  "R2SourceManifest must be 96 bytes");
static_assert(sizeof(R2ChunkColumn)          == 560, "R2ChunkColumn must be 560 bytes");
static_assert(sizeof(R2ChunkSection)         == 8,   "R2ChunkSection must be 8 bytes");
static_assert(sizeof(R2ChunkColumnRemove)    == 16,  "R2ChunkColumnRemove must be 16 bytes");
static_assert(sizeof(R2BiomeColors)          == 8,   "R2BiomeColors must be 8 bytes");
static_assert(sizeof(R2BiomeColor)           == 32,  "R2BiomeColor must be 32 bytes");
static_assert(sizeof(R2EntityFrame)          == 100, "R2EntityFrame must be 100 bytes");
static_assert(sizeof(R2EntityWaterMask)      == 48,  "R2EntityWaterMask must be 48 bytes");
static_assert(sizeof(R2EntityTexture)        == 16,  "R2EntityTexture must be 16 bytes");
static_assert(sizeof(R2EntityMaterial)       == 16,  "R2EntityMaterial must be 16 bytes");
static_assert(sizeof(R2EntityRecord)         == 24,  "R2EntityRecord must be 24 bytes");
static_assert(sizeof(R2EntityQuad)           == 68,  "R2EntityQuad must be 68 bytes");
static_assert(sizeof(R2ParticleFrame)        == 64,  "R2ParticleFrame must be 64 bytes");
static_assert(sizeof(R2ParticleTexture)      == 16,  "R2ParticleTexture must be 16 bytes");
static_assert(sizeof(R2ParticleMaterial)     == 12,  "R2ParticleMaterial must be 12 bytes");
static_assert(sizeof(R2ParticleQuad)         == 92,  "R2ParticleQuad must be 92 bytes");
static_assert(sizeof(R2WeatherBolt)          == 32,  "R2WeatherBolt must be 32 bytes");
static_assert(sizeof(R2WeatherFrame)         == 8 + 4 * 32, "R2WeatherFrame layout changed");
#endif

#endif /* R2_PACKET_H */
