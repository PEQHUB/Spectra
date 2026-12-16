// The Minecraft bridge's own constants, beside RTXPT's SampleConstants:
// shared by HLSL and the host (native/src/rtxpt), which includes RTXPT's
// SampleConstantBuffer.h before it for donut::math's types.

#ifndef MINECRAFT_CONSTANTS_H
#define MINECRAFT_CONSTANTS_H

// Material features the frame shows (Spectra's menu): LabPBR normal and
// specular maps.
#define MINECRAFT_FEATURE_NORMAL_MAPS   1u
#define MINECRAFT_FEATURE_SPECULAR_MAPS 2u

// The media a path can be inside (RTXPT's interior list and Bridge::loadIoR):
// one material ID per kind, whatever a face's tint or texel, so that the face
// a path leaves through always matches the one it entered by.
#define MINECRAFT_MATERIAL_OPAQUE 0u
#define MINECRAFT_MATERIAL_WATER  1u
#define MINECRAFT_MATERIAL_GLASS  2u
#define MINECRAFT_MATERIAL_ICE    3u
// Warren and Brandt (2008), doi:10.1029/2007JD009744, table at 550 nm.
#define MINECRAFT_ICE_IOR 1.3110f

// Byte offsets of the counters in u_MinecraftCounters: samples whose
// radiance was not finite, left out of the mean.
#define MINECRAFT_COUNTER_NON_FINITE_SAMPLES 0u
// The any-hit census (MinecraftConstants::diagnostics.x): a word for each
// pass and kind of test (path_tracer_bridge_minecraft.hlsli,
// MinecraftAlphaTest), [pass * MINECRAFT_ANY_HIT_KINDS + kind] from here. The
// passes: the build, the fill, SHaRC's training, reference mode and the
// water's compute passes; the kinds: translucent section quads, emitter
// cards, cut-outs, and entities' and particles' layers.
#define MINECRAFT_COUNTER_ANY_HITS           4u
#define MINECRAFT_ANY_HIT_PASSES             5u
#define MINECRAFT_ANY_HIT_KINDS              4u
#define MINECRAFT_COUNTER_BYTES              (MINECRAFT_COUNTER_ANY_HITS + 4u * MINECRAFT_ANY_HIT_PASSES * MINECRAFT_ANY_HIT_KINDS)

// The light the water scatters toward the camera under it at Ultra water
// (minecraft_water.hlsl, ScatterWaterLight): its froxels' columns, rows
// and slices over the view, the distances (m) the slices span, and the
// buffer's bytes: the sun's or moon's light and the sky's, each frame, then
// a half4 a froxel.
#define MINECRAFT_WATER_LIGHT_COLUMNS 160u
#define MINECRAFT_WATER_LIGHT_ROWS    90u
#define MINECRAFT_WATER_LIGHT_SLICES  48u
#define MINECRAFT_WATER_LIGHT_NEAR    0.25
#define MINECRAFT_WATER_LIGHT_FAR     64.0
#define MINECRAFT_WATER_LIGHT_BYTES \
    (32u + MINECRAFT_WATER_LIGHT_COLUMNS * MINECRAFT_WATER_LIGHT_ROWS * MINECRAFT_WATER_LIGHT_SLICES * 8u)

// The water's media where it lies (minecraft_water.hlsl, BuildWaterMediaAlongX;
// minecraft_water.hlsli, WaterMediumAt): the optical classes a biome water
// colour picks among (native/src/material/water_optics.h), and the grid of
// the media over the water map's window, its cells 2^SHIFT columns square
// and SIDE of them along a side.
#define MINECRAFT_WATER_CLASSES      12u
#define MINECRAFT_WATER_MEDIUM_SHIFT 2u
#define MINECRAFT_WATER_MEDIUM_SIDE  128u

// The medium of the water past the map's window (minecraft_water.hlsl,
// MeasureWaterPastWindow; minecraft_water.hlsli, WaterPastMedium): the bytes
// of what it keeps, the medium of the water across the whole edge.
#define MINECRAFT_WATER_PAST_BYTES 16u

// The boxes of the boats' water masks a frame holds at most
// (R2_ENTITY_FRAME_MAX_WATER_MASKS; MinecraftConstants.waterMasks).
#define MINECRAFT_WATER_MASKS 32u

// The lightning's lights and its channels' points a frame holds at most
// (frame::kBoltMaxLights, kBoltMaxChannelPoints).
#define MINECRAFT_BOLT_LIGHTS 48u
#define MINECRAFT_BOLT_POINTS 260u

struct MinecraftConstants
{
    // Per black-body emitter group (WorldRtEmitterGroupsGpuData): rgb its
    // colour at unit luminance, w its brightness, negated while the group
    // keeps its texture's colour; group 0's w is every emitter's brightness
    // (Spectra's Emitters > Brightness).
    float4 emitterGroups[8];
    // Water's absorption (1/m) in rgb, and its scattering (1/m) in rgb with
    // the asymmetry of its Henyey-Greenstein phase function in w: the camera's
    // biome water's (native/src/renderer_runtime.cpp, camera_water), which
    // water takes where the water map holds no water about it, under ice, in
    // a cave (minecraft_water.hlsli, WaterMediumAt).
    float4 waterAbsorption;
    float4 waterScattering;
    // The optical classes a biome water colour picks among, three float4s a
    // class: the colour that picks it (sRGB-encoded, rgb; w 1, 0 for a slot
    // with no class), its absorption (1/m, rgb) with its phase function's
    // asymmetry (w), and its scattering (1/m, rgb).
    float4 waterClasses[MINECRAFT_WATER_CLASSES * 3u];
    // The camera's lights (rtxpt/rtxpt_frame.h), which RTXPT's analytic
    // lights carry too, for the light they send from the air into the water
    // and where a path reads SHaRC's cache (minecraft_water_light.hlsli): the
    // lights the main hand and the off hand hold, their intensity (cd, rgb)
    // and where each stands (xyz); the flashlight's intensity (cd, rgb) with
    // the cosine its beam fades in from at its edge (w), its position (xyz)
    // with the cosine its beam is full from (w), and its direction (xyz).
    float4 handLightIntensity[2];
    float4 handLightPosition[2];
    float4 flashlightIntensity;
    float4 flashlightPosition;
    float4 flashlightDirection;
    // The steps Minecraft's animated textures have taken since the block
    // atlas loaded: the index into every tick table.
    uint textureTicks;
    uint materialFeatures;
    // Reference mode: the samples already in u_Accumulation, 0 to restart.
    uint accumulatedSamples;
    // The medium every camera ray starts in, water, ice or air.
    uint cameraMedium;
    // What every radiance the bridge hands the path tracer is multiplied by,
    // emission and sky alike: RTXPT's path state holds radiance and
    // throughput in fp16 (PathState::SetL, SetThp clamp at 65504), and a
    // level-15 block's 31746 cd/m^2 or the sun's disc must fit.
    float preExposure;
    // The ray cone's width scale for texture footprints, exp2 of the
    // textures' level of detail bias (DLSS Programming Guide 3.5).
    float textureLodScale;
    // The real-time fill's share of pixels (RTXPT's RealtimeSubSamplingMode,
    // Misc/SubSampling.h): fillRateNum of every fillScaleX by fillScaleY,
    // or every pixel at 1 by 1.
    uint fillScaleX;
    uint fillScaleY;
    uint fillRateNum;
    // The diffuse bounce from which a path's BSDF samples stop taking
    // RTXPT's low-discrepancy sequence: 1, its own, or 0 for none.
    uint lowDiscrepancyBounces;
    // Whether the fog below covers the sky too.
    uint fogSky;
    // How many overlapping particle sheets a pixel shows, nearest first
    // (Spectra's Overlap; minecraft_particle_sheets.hlsl).
    uint sheetLayers;
    // What Minecraft's lightmap never goes below, as a white surface shows it,
    // pre-exposed: light on every surface whatever its surroundings, which in
    // the Nether and the End is most of what there is.
    float4 ambientLight;
    // Minecraft's fog (frame::WorldRtTraceFog, minecraft_denoising_guides.hlsl):
    // its colour (cd/m^2) and how far it covers, 0 for none; its start and end, and
    // those of the fade at the edge of the chunks in view, 0 for none (blocks).
    float4 fogColour;
    float4 fogDistances;
    // Where vanilla's sky disc is all fog (x, blocks; frame::WorldRtTraceFog
    // sky_end), 0 for none: the camera's rays to the sky fade into the fog's
    // colour by the disc's distance (minecraft_denoising_guides.hlsl,
    // SkyDiscFog); yzw 0.
    float4 fogSkyFade;
    // The water's waves (frame/water_waves.h, rtxpt/water_wave_field.h):
    // the field's origin (xy, m), 1 while the frame's field is made (z, 0 for
    // no waves) and the weather's clock (w, s within its hour); this frame's
    // first layer of the field's image and the frame before's (xy; zw 0);
    // per cascade (minecraft_water_waves.h) the inverse of its tile (1/m),
    // the turn from the world's axes into its tile's (cos, sin) and the
    // gusts' channel that scales it (0 none, 1 or 2), then where the origin
    // lies in its tile (xy, m) and where a falling face's frame's origin lies
    // (zw); where the origin lies in the gusts' tile (xy, m) and its inverse
    // (z; w 0).
    float4 waterField;
    uint4 waveLayers;
    float4 waveCascades[4];
    float4 waveShifts[4];
    float4 waveGusts;
    // The wind at 10 m: toward where it blows (unit, east and south), its
    // speed (m/s) and how hard the rain falls on the water (0-1; its rings,
    // minecraft_water.hlsli, WaterRainRings).
    float4 waveWind;
    // Precipitation map device address, wet fraction and rain rate in mm/h (float bits).
    uint4 rainMap;
    int4 rainBounds;
    // Clock, near reach, shutter and cloud base. Fall slope (east, south) per metre.
    float4 rainInfo;
    float4 rainTilt;
    // The ray cone's width scale for the waves' footprint (x): 1, the
    // frame's own pixel, whatever the upscale or the textures' bias; twice
    // that in SHaRC's training, as its textures; yzw 0.
    float4 waveFootprint;
    // The light the water scatters toward a path in it (minecraft_water.hlsl,
    // MeasureWaterSun; minecraft_water_light.hlsli, WaterSegmentInScatter)
    // and, at Ultra water while the camera is in water, toward the camera
    // from froxels of its view (ScatterWaterLight): the buffer's device
    // address (low and high words), 0 for none, the frame's index for the
    // froxels' jitter, and 1 while the froxels are made; toward the sun or
    // moon (unit) and the cosine of the cap the sky cube holds its drawn
    // disc's light in, 2 while neither is up.
    uint4 waterLight;
    float4 waterLightBody;
    // The map of the water around the camera (minecraft_water.hlsl): its
    // device address (low and high words) and its columns along a side
    // (w 0), an address of 0 for none; the world column its window starts at
    // (x, z) and the frame's index.
    uint4 waterMap;
    int4 waterWindow;
    // The water's surface about the camera (rtxpt/water_surface.h), which
    // rays meet in place of the open water's top faces it covers: its
    // mesh's vertices this frame (xy) and where each point was the frame
    // before (zw); the mesh's first vertex in steps (xy) and its quads along
    // a side (z), 0 for no surface; its step (m) (x).
    uint4 waterSurfaceMesh;
    int4 waterSurfaceWindow;
    float4 waterSurfaceParams;
    // The clouds the GLSL trace's passes made this frame
    // (minecraft_clouds.hlsli, frame/world_rt_clouds.h): the shadow volume's
    // corner (xz, world) and extent (y, m), w 1 while the frame has clouds
    // and their images are bound; the far map's corner and extent, w the
    // half of the sky's map the frame remade (0 the columns u < 0.5, 1 the
    // rest); the lowest base and highest top of any cloud (m above sea
    // level), the cirrus' altitude and its coverage; the body whose light the shadows were made
    // toward (xyz) and the cosine of its drawn disc's reach (w, 2 for none);
    // the camera's origin, w 1 where the half the frame did not remake was
    // made from where the camera was the frame before, which the last holds.
    // cloudGroundShadow: the ground's shadow map's corner (xz) and extent
    // (y), the right half of the far map's image.
    float4 cloudShadow;
    float4 cloudFarShadow;
    float4 cloudGroundShadow;
    float4 cloudLayer;
    float4 cloudBody;
    float4 cloudCamera;
    float4 cloudPreviousCamera;
    // The camera's own clouds the last frame left (minecraft_clouds.hlsli,
    // CloudViewed): the share of the images' sides its render filled (xy),
    // and 1 while they are bound (z).
    float4 cloudView;
    // The relief a pack's height maps give its blocks (minecraft_material.hlsli,
    // ReliefMarch): x the depth (m) that the height's whole range, 0 to 255,
    // stands for, 0 for no relief; y 1 where heights worked out from a pack's
    // normal maps show too (kTextureFlagDerivedRelief); z how heights are read
    // (R2_SETTING_RELIEF_FILTER, a RELIEF_MODE_* or RELIEF_FILTER_AUTO); w the
    // world-space distance (m) where the relief has faded to flat.
    float4 relief;
    // Ultra's relief, the block faces carved into geometry
    // (minecraft_relief_trace.hlsli, ReliefView): x the depth (m) a height's
    // whole range stands for, 0 for none; y the share of the camera's pixel
    // the finest texel the carving shows may be (R2_SETTING_RELIEF_DETAIL:
    // 1 a pixel, 0.5 half of one); z preserves heights at walls; w unused.
    float4 reliefSurface;
    // Where the camera is (xyz, m), less where it was in the frame the
    // motion runs to (SampleConstants::previousView), 0 without one: the
    // only place the two cameras' positions meet (minecraft_camera.hlsli).
    float4 cameraMoved;
    // Diagnostics: x nonzero while the paths count their any-hit tests
    // (MINECRAFT_COUNTER_ANY_HITS; RADSER2_COUNT_ANY_HITS=1); yzw 0.
    uint4 diagnostics;
    // The boats' water masks of the frame's entities (frame::WorldRtWaterMasks;
    // path_tracer_bridge_minecraft.hlsli, MinecraftWaterMasked), inside whose
    // boxes no water's surface shows: their count (x; yzw 0), the bounds
    // about them all (low, high: xyz), and three float4s a box, each an edge
    // over its squared length (xyz) with the box's corner along that axis (w).
    uint4 waterMaskCount;
    float4 waterMaskBounds[2];
    float4 waterMasks[MINECRAFT_WATER_MASKS * 3u];
    // The lightning flashing this frame (frame::WorldRtBoltEmission;
    // minecraft_lightning.hlsli): its lights (x) and its channels' points (y),
    // 0 while none flashes (zw 0); its colour at unit luminance, pre-exposed
    // (rgb); the lights, xyz with their intensity (cd) in w, which RTXPT's
    // analytic lights carry too; and each channel's line, xyz with the
    // intensity of each metre to the next point (cd) in w, 0 at its end.
    uint4 boltCounts;
    float4 boltColour;
    float4 boltLights[MINECRAFT_BOLT_LIGHTS];
    float4 boltPoints[MINECRAFT_BOLT_POINTS];
};

#endif // MINECRAFT_CONSTANTS_H
