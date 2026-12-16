// The frame's sun, moon and sky: WorldRtSkyGpuData (native/src/frame/
// world_rt_sky.h), the tail of the camera history. Light is photometric in
// linear Rec.709: the BT.709 luminance of an illuminance is in lux, that of a
// radiance in cd/m^2.
const int kPragueChannels = 10;

// One body's Prague sky: the dataset configurations its elevation and the
// visibility fall between.
struct WorldRtSkyBody {
    // Offsets (floats) of their coefficient blocks in the dataset buffer.
    uvec4 blocks;
    // Their weights times the body's light relative to the sun's; all 0 while
    // the body lights no sky.
    vec4 weights;
    // xyz: the shadow direction; w: 1 while the body is below the horizon,
    // when the zenith functions measure their angle from it.
    vec4 shadow;
    // xyz: the direction the angle to the body is measured from: its disc
    // where it appears, or the body lifted to the dataset's lowest elevation
    // in twilight past it.
    vec4 direction;
};

// The atmosphere's transmittance from the observer to space: the dataset's
// transmittance configurations the visibility and the observer's altitude
// fall between.
struct WorldRtSkyTransmittance {
    // x: the distance nodes.
    uvec4 nodes;
    // Offsets (floats) of the configurations' blocks of sums (each distance
    // node's rank-12 sum per channel, sky::PragueSky); the second and the
    // fourth are the upper observer altitude node's.
    uvec4 blocks;
    // Their weights.
    vec4 weights;
};

struct WorldRtSkyGpuData {
    // xyz: unit direction to the sun where it appears, lifted by refraction
    // (+x east, +y up, +z south); w: 1 - the cosine of its angular radius.
    vec4 sunDirection;
    // x: the body's light above the atmosphere as a multiple of the sun's
    // (channelSun), 1 for the sun, times what Minecraft's rain leaves of it;
    // 0 while all of its disc is below the horizon or no dataset gives the
    // transmittance. y: the share of the disc the sun lights, 1 for the sun,
    // from the geometric directions.
    vec4 sunIlluminance;
    vec4 moonDirection;
    vec4 moonIlluminance;
    // xyz: the direction the sun lights the moon's disc from: the geometric
    // direction to the sun, turned with the moon as refraction lifts it.
    vec4 moonSunward;
    // rgb: the sky's luminance besides the light it scatters; w: 1 when the
    // shaders evaluate the Prague sky.
    vec4 background;
    // The Prague dataset: xy its buffer's device address; z, w its sun and
    // zenith breaks.
    uvec4 prague;
    // x: its emphasis breaks; y, z: where a block's zenith and emphasis rows
    // start.
    uvec4 pragueLayout;
    // x: the altitude correction of the view direction.
    vec4 pragueView;
    // xy: the device address of the frame's tables of the sky's sums
    // (shaders/world_rt_sky_tables.comp); z: where the frame's sky constants
    // start in them, in floats (world_rt_sky.glsl), 0 for none.
    uvec4 pragueTables;
    WorldRtSkyBody sunSky;
    WorldRtSkyBody moonSky;
    WorldRtSkyTransmittance transmittance;
    // Per dataset channel (360-760 nm by 40 nm): the linear Rec.709 radiance
    // of 1 W m^-2 sr^-1 nm^-1 across the channel.
    vec4 channelRec709[kPragueChannels];
    // Per dataset channel: the linear Rec.709 illuminance (lux) of the sun's
    // light in the channel above the atmosphere, on a plane facing it.
    vec4 channelSun[kPragueChannels];
    // The bright stars' table (native/src/sky/bright_stars.h): xy the device
    // address of its words, zw of its vectors; all 0 without it.
    uvec4 stars;
    // The turn from the world's directions into the stars' equatorial frame,
    // as rows.
    vec4 starFrame[3];
    // How the eye sees the stars against their own sky (frame/world_rt_sky.h,
    // WorldRtStarSight): x the key over the applied exposure (cd/m^2; 0 for
    // the stars' light as it is), y the night/day law's slope, z the log2 of
    // its reference luminance, w its floor (EV).
    vec4 starSight;
    // The sun's disc as drawn: x 1 - cos of its drawn angular radius (0 for
    // none).
    vec4 sunDisc;
    // The moon's disc as drawn: x as the sun's, y its light over the light
    // it casts, z its dark side's earthshine (a multiple of the sun's light),
    // w one over its lit part's mean Lommel-Seeliger shading.
    vec4 moonDisc;
    // rgb: the moon's colour over the sun's; w Spectra's Moon brightness, on
    // the disc as seen.
    vec4 moonTint;
    // xyz: the moon's north; w: its albedo map's near-side mean.
    vec4 moonNorth;
    // The moon's albedo map: xy its device address, z its width, w its
    // height; all 0 without it.
    uvec4 moonMap;
    // rgb: the radiance a bolt's flash adds to the whole sky (cd/m^2), after
    // the rain's grey; 0 without a flash.
    vec4 flash;
    // The End's sky (native/src/sky/end_sky.h): xy its cells' device address,
    // z the cells along a side; 0 without it.
    uvec4 endSky;
};
