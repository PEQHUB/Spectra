// G6's media for the path tracer: WorldRtVisualsGpuData
// (native/src/frame/world_rt_frame_constants.h), the tail of the camera
// history.
const int kWaterClassSlots = 12;

// A water's optical class (native/src/material/water_optics.h).
struct WorldRtWaterClass {
    // rgb: the biome water colour that selects it, sRGB-encoded.
    vec4 anchor;
    // rgb: absorption (1/m); w: the scattering phase function's asymmetry.
    vec4 absorption;
    // rgb: scattering (1/m).
    vec4 scattering;
};

// The frame's clouds (WorldRtCloudGpuData, frame/world_rt_clouds.h).
struct WorldRtCloudGpuData {
    // xy: the drift with the wind (m), wrapped; z: evolution; w: cirrus
    // coverage.
    vec4 wind;
    // x: extinction at full density (1/m); yzw: g_HG, g_D, alpha.
    vec4 optics;
    // x: Draine's weight; y: haze (1/m); z: cirrus altitude (m); w: 1 with
    // clouds.
    vec4 optics2;
    // x, z: the shadow volume's corner; y: its extent (m).
    vec4 shadow;
    // x, z: the far shadow map's corner; y: its extent (m); w: the part of
    // it and of the shadow volume a frame that remakes a part remakes.
    vec4 farShadow;
    // x, z: the ground's shadow map's corner; y: its extent (m).
    vec4 groundShadow;
    // xy: the air's travel (m), from which air coordinates count; z, w: the
    // lowest base and highest top of any cloud (m above sea level).
    vec4 air;
    // xy: the cloud map's corner in the air (m); z: its extent (m); w: the
    // clouds' clock (s).
    vec4 map;
    // Yesterday's and today's cumulus: base, depth (m), cover, anvil (0-1).
    vec4 cumulus[2];
    // The sheets: base, thickness (m), cover, cells (m).
    vec4 sheets[3];
    // Spectra's shaping of the cumulus: size across, bubbles' reach, wisps'
    // reach (each times the weather's); w the share of the sky's light that
    // reaches under the rain's deck.
    vec4 form;
    // Where yesterday's field (x) and today's (y) lie in the noise; zw how
    // far the towers lean downwind per metre of height (east, south).
    vec4 days;
    // High-altitude ice clouds: x cirrus, y cirrostratus, z cirrocumulus,
    // w lower-cloud cover for upward inter-layer bounce.
    vec4 high;
    // Sheet morphology: xy sheets[0..1] style (0 altocumulus, 0.5 altostratus,
    // 1 stratocumulus); z sheets[2] thunder/cumulonimbus; w spatial front.
    vec4 sheetStyle;
    // Upper-troposphere jet stream: xy unit (cos, sin) heading; zw wrapped
    // jet-aligned drift (u, v) in metres.
    vec4 jet;
};

// The frame's weather (WorldRtWeatherGpuData, frame/world_rt_weather.h).
struct WorldRtWeatherGpuData {
    // x: rain where the map rains, y: snow where it snows (mm/h); z:
    // surfaces' wetness (0-1); w: clock (s).
    vec4 precipitation;
    // x: the rain's extinction, y: the snow's, z: the rain's still in the air,
    // which makes the rainbow (1/m).
    vec4 extinction;
    // xyz: wind at 10 m (m/s). w: southward rain drift per metre fallen.
    vec4 wind;
    // xy: storm drift, zw: snow drift (east and south in m).
    vec4 fall;
    // x: the precipitation map's width in block columns; y: bit 0 where
    // rain may fall within the drops' reach of the camera, bit 1 snow; z: 1
    // when the map holds the camera's dimension; w: bolts.
    ivec4 map;
    // xy: the map's device address; zw 0.
    uvec4 mapAddress;
    // xyz: where the brightest bolt lights from; w: its flash (0-1).
    vec4 lightning;
    // rgb: a bolt's luminous intensity at full flash (cd), with bolts.
    vec4 lightningIntensity;
    // x: the camera's shutter (s); y: how far rain and snow are drawn drop
    // by drop (m). z: seconds since submission. w: eastward rain drift per metre fallen.
    vec4 detail;
    // x: the haze's extinction at sea level (1/m); y: the fog's at its base,
    // z: that base (world y), w: its scale height (m).
    vec4 air;
    // The sky's mean radiance under the clouds, as weights: x of the clear
    // zenith's radiance, y of the body's illuminance (sr^-1); z: how much of
    // the sun's and sky's light reaches the air around the camera (0-1),
    // which Minecraft's sky light at its block says.
    vec4 dome;
    // East and south motion in metres at cloud height (xy) and at the surface (zw).
    vec4 displacement;
    // The chunks the precipitation map holds: the lowest chunk x and z (xy)
    // and the highest (zw); nothing is known outside them.
    ivec4 mapBounds;
    // x: the world y rain and snow fall from, the base of the rain's deck;
    // y: the world y over a biome that lets none land at which its rain has
    // evaporated. w: distance snow has fallen (m, wrapped).
    vec4 layer;
};

struct WorldRtVisualsGpuData {
    // x: 1 while the camera is in water; y: the water classes held; z: 1
    // when the trace draws the particle sheets into Ray Reconstruction's
    // transparency layer, 0 over its own radiance.
    ivec4 info;
    // rgb: the biome water colour around the camera, sRGB-encoded.
    vec4 cameraWaterColour;
    WorldRtWaterClass waterClasses[kWaterClassSlots];
    WorldRtCloudGpuData clouds;
    WorldRtWeatherGpuData weather;
    // x: the steps a camera ray marches the clouds in; y: the glass and
    // water surfaces a path crosses; z: the see-through particles a pixel
    // shows (Spectra).
    ivec4 quality;
};
