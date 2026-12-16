#ifndef R2_SETTINGS_H
#define R2_SETTINGS_H
/*
 * Renderer settings wire format: the Spectra settings that change what the
 * renderer computes, as id/value pairs. Little-endian:
 *   R2SettingsHeader, then header.count R2SettingEntry records.
 * Native applies a packet whole or not at all. It refuses another version, a
 * length that is not the header plus count entries, an unknown id, a value
 * that is not finite or lies outside the setting's domain, a fractional
 * choice, and settings that contradict each other. An accepted packet
 * replaces the values it names and keeps the others.
 * Java mirror: mod/src/main/java/renderer/seam/R2Settings.java.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define R2_SETTINGS_VERSION 1u

/* Each id's unit and domain are native/src/seam/renderer_settings.cpp's. */
typedef enum R2SettingId {
    /* 0 automatic, 1 manual. */
    R2_SETTING_EXPOSURE_MODE = 1,
    /* EV, added to the automatic exposure after its range. */
    R2_SETTING_EXPOSURE_COMPENSATION_EV = 2,
    /* The manual exposure, as the camera's EV100. */
    R2_SETTING_EXPOSURE_MANUAL_EV100 = 3,
    /* The mid grey the metered average maps to. */
    R2_SETTING_EXPOSURE_KEY = 4,
    /* Seconds: the time constants of the exposure rising and falling. */
    R2_SETTING_EXPOSURE_DARKEN_SECONDS = 5,
    R2_SETTING_EXPOSURE_BRIGHTEN_SECONDS = 6,
    /* The adaptation law: EV per EV below its reference, the reference
     * EV100, and the most EV it takes away. */
    R2_SETTING_EXPOSURE_LAW_SLOPE = 13,
    R2_SETTING_EXPOSURE_LAW_REFERENCE_EV100 = 14,
    R2_SETTING_EXPOSURE_LAW_FLOOR_EV = 15,
    /* The lowest camera EV100 the automatic exposure goes down to. */
    R2_SETTING_EXPOSURE_MIN_EV100 = 16,
    /* 0 none, 1 a black body's white, 2 a CIE daylight's white: the scene
     * white that the present adapts to D65. */
    R2_SETTING_WHITE_BALANCE_MODE = 18,
    /* That white's correlated colour temperature (K), and a tint: a
     * distance in CIE 1960 uv along the Planckian locus's normal, positive
     * towards green, from the black body's or the daylight's white. For a
     * black body it is the white's Duv; a daylight white starts at the
     * daylight locus's own Duv (about +0.003 near 6500 K). */
    R2_SETTING_WHITE_BALANCE_KELVIN = 19,
    R2_SETTING_WHITE_BALANCE_DUV = 20,
    /* The visibility (meteorological range, km) of the sky and the
     * atmosphere's transmittance. */
    R2_SETTING_SKY_VISIBILITY_KM = 21,
    /* Degrees north where the overworld lies. */
    R2_SETTING_SKY_LATITUDE_DEGREES = 22,
    /* 0 the year turns with Minecraft's days, 1 every day is
     * R2_SETTING_SKY_DAY_OF_YEAR's. */
    R2_SETTING_SKY_DATE_MODE = 23,
    /* The day of the year (1 is 1 January). */
    R2_SETTING_SKY_DAY_OF_YEAR = 24,
    /* 0 the incandescent emitters glow as black bodies, 1 every emitter
     * keeps its texture's colour. */
    R2_SETTING_EMITTER_COLOUR_MODE = 25,
    /* Each black-body group's colour temperature (K) at constant luminance:
     * flames, embers, a smelting hearth, molten basalt, lava cracks. */
    R2_SETTING_EMITTER_FLAME_KELVIN = 26,
    R2_SETTING_EMITTER_EMBERS_KELVIN = 27,
    R2_SETTING_EMITTER_SMELTING_HEARTH_KELVIN = 28,
    R2_SETTING_EMITTER_MOLTEN_BASALT_KELVIN = 29,
    R2_SETTING_EMITTER_LAVA_CRACKS_KELVIN = 30,
    /* Camera-attached light sources: toggles, total luminous flux (lm),
     * and the flashlight's full outer cone angle (degrees). */
    R2_SETTING_HELD_TORCHES = 31,
    R2_SETTING_HELD_TORCH_LUMENS = 32,
    R2_SETTING_FLASHLIGHT = 33,
    R2_SETTING_FLASHLIGHT_LUMENS = 34,
    R2_SETTING_FLASHLIGHT_FULL_ANGLE = 35,
    /* Every emitting block's brightness, groups or not: EV on its light. */
    R2_SETTING_EMITTER_BRIGHTNESS_EV = 57,
    /* Where the flashlight's beam leaves: 0 its mount beside the camera; 1 a
     * miner's lamp, just above the eyes. */
    R2_SETTING_FLASHLIGHT_MOUNT = 83,
    /* 210-219 water, 220-229 the sky. */
    /* How far the wind blows over open water before it (km): 0.1-500. */
    /* The steps a camera ray marches the clouds in: 8-128. */
    R2_SETTING_SKY_CLOUD_STEPS = 220,
    /* Added to the cloud cover the weather gives: -1 to 1. */
    R2_SETTING_SKY_CLOUD_COVER = 221,
    /* 0 clear days follow one another; 1-9 hold one regime: cloudless,
     * fair-weather cumulus, cirrus, altocumulus, overcast, morning fog,
     * altostratus, thunderheads, layered sky. */
    R2_SETTING_SKY_CLEAR_WEATHER = 222,
    /* 250-269: PsychoVisual's eye (Spectra's PsychoVisual section). The
     * night/day law: display EV per scene EV, the reference white (cd/m^2)
     * and the floor (EV). */
    R2_SETTING_PSYCHOVISUAL_BRIGHTNESS_SLOPE = 250,
    R2_SETTING_PSYCHOVISUAL_REFERENCE_WHITE = 251,
    R2_SETTING_PSYCHOVISUAL_FLOOR_EV = 252,
    /* Seconds: neural light adaptation's time constant. */
    R2_SETTING_PSYCHOVISUAL_NEURAL_SECONDS = 253,
    /* The bleaching after-effect's strength (1 the data, 0 off), and the
     * cone pigment's regeneration time (s). */
    R2_SETTING_PSYCHOVISUAL_AFTER_EFFECT = 254,
    R2_SETTING_PSYCHOVISUAL_PIGMENT_SECONDS = 255,
    /* The observer's age (years). */
    R2_SETTING_PSYCHOVISUAL_AGE = 256,
    /* Glare: 0 off, 1 on; its strength; the eye's colour, 0 very dark,
     * 1 brown, 2 blue-green, 3 light blue. */
    R2_SETTING_PSYCHOVISUAL_GLARE = 257,
    R2_SETTING_PSYCHOVISUAL_GLARE_STRENGTH = 258,
    R2_SETTING_PSYCHOVISUAL_EYE_COLOUR = 259,
    /* Night vision: 0 off, 1 on; its colour loss and rod tint strengths;
     * the luminance below which colour stops fading (cd/m^2); the local
     * adaptation's width (degrees). */
    R2_SETTING_PSYCHOVISUAL_NIGHT_VISION = 260,
    R2_SETTING_PSYCHOVISUAL_COLOUR_LOSS = 261,
    R2_SETTING_PSYCHOVISUAL_ROD_TINT = 262,
    R2_SETTING_PSYCHOVISUAL_COLOUR_FLOOR = 263,
    R2_SETTING_PSYCHOVISUAL_LOCAL_DEGREES = 264,
    /* Glare: the most light the glare within 0.4 degrees of a light may
     * scatter, in multiples of the display's peak (1 to 100000). */
    R2_SETTING_PSYCHOVISUAL_GLARE_CORE = 265,
    /* Dark adaptation: the rods' loss scale (0 to 2), the display EV per EV
     * of the eye's deficit (0 to 1) and the realism (0 to 1, 1 real time). */
    R2_SETTING_PSYCHOVISUAL_ROD_SCALE = 267,
    R2_SETTING_PSYCHOVISUAL_DARK_SLOPE = 268,
    R2_SETTING_PSYCHOVISUAL_REALISM = 269,
    /* 270-289: the clouds over each day's weather, whatever its preset
     * (Spectra's World -> Clouds). Added to the clouds' base (m): -1500 to 3000. */
    R2_SETTING_CLOUD_HEIGHT_METRES = 270,
    /* Times the cumulus' depth and the sheets' thickness: 0.4 to 2.5. */
    R2_SETTING_CLOUD_THICKNESS = 271,
    /* Times the clouds' scale across: swells, bubbles, sheet cells and high
     * clouds, 0.5 to 2.0. */
    R2_SETTING_CLOUD_SIZE = 272,
    /* Times how far bubbles and billows sculpt cumulus and sheets: 0.25 to 1.8. */
    R2_SETTING_CLOUD_PUFFINESS = 273,
    /* Times how far edges fray into wisps and storm scud: 0 to 2. */
    R2_SETTING_CLOUD_WISPS = 274,
    /* Times the droplets' extinction at full density: 0.25 to 2.5. */
    R2_SETTING_CLOUD_DENSITY = 275,
    /* Times the wind that carries the clouds: 0 to 5. */
    R2_SETTING_CLOUD_WIND = 276,
    /* Times how fast the clouds form, merge and dissolve: 0 to 4. */
    R2_SETTING_CLOUD_EVOLUTION = 277,
    /* Added to the high ice-cloud cover: -1 to 1. */
    R2_SETTING_CIRRUS_COVER = 278,
    /* Added to the high ice-cloud altitude (m): -4000 to 4000. */
    R2_SETTING_CIRRUS_HEIGHT_METRES = 279,
    /* Added to the mid/low layered sheet cover independently of cumulus: -1 to 1. */
    R2_SETTING_CLOUD_SHEET_COVER = 280,
    /* Mid/low layered sheet type override: 0 from sky type, 1 altocumulus,
     * 2 altostratus, 3 stratocumulus. */
    R2_SETTING_CLOUD_SHEET_STYLE = 281,
    /* High ice-cloud type override: 0 from sky type, 1 cirrus wisps,
     * 2 cirrostratus & halo, 3 cirrocumulus ripples, 4 mixed ice sky. */
    R2_SETTING_CIRRUS_STYLE = 282,
    /* Towering cumulonimbus anvil override: 0 from sky type, 1 off, 2 on. */
    R2_SETTING_CLOUD_ANVIL = 283,
    /* 290-299: PsychoVisual's eye, continued. Colour adaptation: 0 off, 1 on
     * (in place of the camera's white balance). */
    R2_SETTING_PSYCHOVISUAL_COLOUR_ADAPTATION = 290,
    /* Night detail: 0 off, 1 on; the angle the screen's width spans at the
     * viewer's eyes (degrees, 5 to 150). */
    R2_SETTING_PSYCHOVISUAL_NIGHT_DETAIL = 291,
    R2_SETTING_PSYCHOVISUAL_SCREEN_DEGREES = 292,
    /* The viewing room: the screen's own black (cd/m^2, 0 to 10), the light
     * falling on the screen (lux, 0 to 10000) and the share of it the screen
     * sends back as a white surface would (0 to 0.25). */
    R2_SETTING_PSYCHOVISUAL_SCREEN_BLACK = 294,
    R2_SETTING_PSYCHOVISUAL_SCREEN_LUX = 295,
    R2_SETTING_PSYCHOVISUAL_SCREEN_REFLECTANCE = 296,
    /* Colour adaptation's viewer: 0 adapts as bright as the scene's white
     * (D65 shows as it is), 1 as bright as the screen's paper white (audit
     * E §4's switch). */
    R2_SETTING_PSYCHOVISUAL_VIEWER_WHITE = 297,
    /* The eye's slow adaptation stage's weight (0 to 0.5): the display EV per
     * EV the 4-second stage has still to follow (audit I §3), 0 off. */
    R2_SETTING_PSYCHOVISUAL_SLOW_ADAPTATION = 298,
    /* The eye's field weighting: 0 the camera's default centre Gaussian, 1
     * every sample alike, 2 Watson 2014's retinal density (experimental). */
    R2_SETTING_PSYCHOVISUAL_FIELD_WEIGHTING = 299,
    /* 300-309: the sun and the moon as drawn (Spectra's Sky, Sun and
     * moon). The moon's apparent diameter (degrees, 0.25 to 20; 0.52 its
     * real size); EV added to its disc as seen (-4 to 8) and to its light
     * on the world (-4 to 14); earthshine on its dark side (0 off, 1 on); where it
     * stands (0 opposite the sun as Minecraft draws it, 1 at its phase's
     * real elongation); the sun's apparent diameter (degrees, 0.25 to 20;
     * 0.53 its real size). */
    R2_SETTING_MOON_DIAMETER_DEGREES = 300,
    R2_SETTING_MOON_BRIGHTNESS_EV = 301,
    R2_SETTING_MOONLIGHT_EV = 302,
    R2_SETTING_MOON_EARTHSHINE = 303,
    R2_SETTING_MOON_PATH = 304,
    R2_SETTING_SUN_DIAMETER_DEGREES = 305,
    /* 310-319: PsychoVisual's eye, continued. Bright adaptation: the display
     * EV taken off per stop a region's light stands above half the
     * display's peak (0 to 1, 0 off). */
    R2_SETTING_PSYCHOVISUAL_BRIGHT_ADAPTATION = 310,
    /* 320-352: RTXPT's path tracer in real time (Spectra's RTXPT page), in
     * the terms of RTXPT's sample (SampleUI.h, SampleUIData). Its bounces
     * (1 to 96) and diffuse bounces (0 to 96), whole numbers. */
    R2_SETTING_RTXPT_BOUNCES = 320,
    R2_SETTING_RTXPT_DIFFUSE_BOUNCES = 321,
    /* The share of pixels its fill traces each frame
     * (RealtimeSubSamplingMode): 0 every pixel, 1 three quarters, 2 half,
     * 3 a quarter. */
    R2_SETTING_RTXPT_FILL_RATE = 322,
    /* Its low-discrepancy sampler for the BSDF before the first diffuse
     * bounce (EnableLDSamplerForBSDF): 0 off, 1 on. */
    R2_SETTING_RTXPT_LOW_DISCREPANCY = 323,
    /* Its firefly filter's threshold (RealtimeFireflyFilterThreshold), as
     * its sample scales it by the mid grey (Sample::FireflyFilterThreshold):
     * 0 off, else 0.00001 to 1000. */
    R2_SETTING_RTXPT_FIREFLY_THRESHOLD = 324,
    /* Its denoising layers: the first one replaced through a mirror
     * (AllowPrimarySurfaceReplacement), 0 or 1; and the vertex they are
     * built to at most (DenoisingLayersMaxVertexDepth), 2 to 15. */
    R2_SETTING_RTXPT_PRIMARY_SURFACE_REPLACEMENT = 326,
    R2_SETTING_RTXPT_LAYER_DEPTH = 327,
    /* SHaRC, its radiance cache (Sharc/SharcIntegration.h, SharcSettings):
     * 0 off, 1 on; the frames a voxel averages (1 to 60) and those it
     * lasts without a sample (8 to 128); its voxels per metre (1 to 100);
     * the training's roughness floor (0 to 1); the width in voxels a path's
     * cone must pass for the fill to end it on the cache (0.01 to 10); and
     * the training's bounces (1 to 96) and diffuse bounces (0 to 96). */
    R2_SETTING_RTXPT_SHARC = 328,
    R2_SETTING_RTXPT_SHARC_ACCUMULATION_FRAMES = 329,
    R2_SETTING_RTXPT_SHARC_STALE_FRAMES = 330,
    R2_SETTING_RTXPT_SHARC_SCENE_SCALE = 331,
    R2_SETTING_RTXPT_SHARC_ROUGHNESS_MIN = 332,
    R2_SETTING_RTXPT_SHARC_TERMINATE_THRESHOLD = 333,
    R2_SETTING_RTXPT_SHARC_BOUNCES = 334,
    R2_SETTING_RTXPT_SHARC_DIFFUSE_BOUNCES = 335,
    /* How RTXPT draws the world: 1 in real time, 2 its reference mode. */
    R2_SETTING_PATH_TRACER = 336,
    /* The screen's white (cd/m^2, 50 to 1000): what an SDR picture's white
     * shows at, the light PsychoVisual's eye takes the viewer to see it by
     * (HDR10's reference white is 203 cd/m^2, BT.2408). */
    R2_SETTING_PSYCHOVISUAL_SCREEN_WHITE = 337,
    /* The water under RTXPT: 1 High (the flat faces with the waves'
     * normals, and the light under water bent through the surface), 2 Ultra
     * (and the sun's shafts about a camera in water, and the surface itself,
     * which the waves move about the camera); any other value is High. */
    R2_SETTING_WATER_QUALITY = 338,
    /* Ray Reconstruction's model: 0 NVIDIA's default, 1 preset D, 2 preset
     * E, 3 preset F (nvsdk_ngx_defs_dlssd.h's transformer models). */
    R2_SETTING_RR_MODEL = 339,
    /* How the clouds in view are marched: 0 Ultra, every render pixel each
     * frame; 1 High, a quarter of them, one of each 2 x 2 block in turn,
     * accumulated into an image of their own. */
    R2_SETTING_CLOUD_QUALITY = 340,
    /* How many sub-pixel positions Ray Reconstruction's jitter cycles
     * through, as a multiple of NVIDIA's minimum (8 for each output pixel,
     * at least 32): 1, 4 or 16. */
    R2_SETTING_RR_JITTER_POSITIONS = 341,
    /* NEE-AT's global temporal feedback weight, 0 to 0.95: how much the
     * lights' sampling follows what the last frames' paths found, against
     * their power (RTXPT's GlobalTemporalFeedbackWeight, 0.75). */
    R2_SETTING_RTXPT_NEEAT_FEEDBACK = 342,
    /* The relief of blocks' textures, stepped displacement a texel at a time:
     * 0 none, 1 pack height maps only (LabPBR normal alpha), 2 High (pack
     * heights plus heights integrated from normal slopes, with self-shadowing),
     * 3 Ultra (High, with the full blocks near the camera carved into true
     * geometry, a column per texel). */
    R2_SETTING_RELIEF = 343,
    /* The depth, in centimetres (2 to 100), that a height map's whole range,
     * 0 to 255, stands for. */
    R2_SETTING_RELIEF_DEPTH_CM = 344,
    /* How tall the Ultra water's moving surface stands against its default,
     * in percent, 0 to 1000: 0 leaves the surface as flat faces. */
    R2_SETTING_WATER_WAVE_HEIGHT_PERCENT = 345,
    /* World-space distance, in metres (16 to 256), where block displacement
     * finishes fading to flat; full strength runs to 65% of this distance. */
    R2_SETTING_RELIEF_DISTANCE_M = 346,
    /* How the relief reads a height map's texels: 0 per pixel, each texel a
     * column of its own height, lit by the pack's normals; 1 smooth, the
     * heights blended between texel centres; 2 columns, each texel a column
     * whose sides are lit as walls; 3 automatic, per pixel for textures
     * under 128 texels across a block's face and smooth from 128. */
    R2_SETTING_RELIEF_FILTER = 347,
    /* The finest detail Ultra's carved blocks show where the camera sees
     * them: 0 low, a texel to the pixel; 1 high, a texel to half a pixel. */
    R2_SETTING_RELIEF_DETAIL = 348,
    /* Whether Ultra also carves the heights a pack's normal maps imply where
     * the pack ships none, as High displaces by them: 0 off, the pack's own
     * heights alone; 1 on. */
    R2_SETTING_RELIEF_FROM_NORMALS = 349,
    /* 1 uses the DLSS texture bias with zero epsilon. 0 adds the manual
     * correction in mip levels. Retire the old additive bias ID 325. */
    R2_SETTING_RTXPT_AUTO_TEXTURE_BIAS = 350,
    R2_SETTING_RTXPT_TEXTURE_EPSILON = 351, /* -3 to 5, 0 by default */
    R2_SETTING_RELIEF_SHARP_CORNERS = 352 /* 1 preserves heights up to perpendicular walls */
} R2SettingId;

typedef struct R2SettingsHeader {
    uint32_t version; /* R2_SETTINGS_VERSION */
    uint32_t count;   /* entries after the header */
} R2SettingsHeader;

typedef struct R2SettingEntry {
    uint32_t id;      /* R2SettingId */
    uint32_t _pad;    /* 0 */
    double value;
} R2SettingEntry;

#ifdef __cplusplus
} /* extern "C" */
static_assert(sizeof(R2SettingsHeader) == 8, "R2SettingsHeader layout drift");
static_assert(sizeof(R2SettingEntry) == 16, "R2SettingEntry layout drift");
#endif

#endif /* R2_SETTINGS_H */
