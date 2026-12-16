package renderer.seam;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Java mirror of {@code contracts/include/r2/r2_settings.h}: the renderer
 * settings packet, a header (version, count) and (id, pad, value) entries,
 * little-endian. One encoder owns one direct buffer, allocated once.
 */
public final class R2Settings {
    public static final int VERSION = 1;
    public static final int HEADER_BYTES = 8;
    public static final int ENTRY_BYTES = 16;

    public static final int EXPOSURE_MODE = 1;
    public static final int EXPOSURE_COMPENSATION_EV = 2;
    public static final int EXPOSURE_MANUAL_EV100 = 3;
    public static final int EXPOSURE_KEY = 4;
    public static final int EXPOSURE_DARKEN_SECONDS = 5;
    public static final int EXPOSURE_BRIGHTEN_SECONDS = 6;
    public static final int EXPOSURE_LAW_SLOPE = 13;
    public static final int EXPOSURE_LAW_REFERENCE_EV100 = 14;
    public static final int EXPOSURE_LAW_FLOOR_EV = 15;
    public static final int EXPOSURE_MIN_EV100 = 16;
    public static final int WHITE_BALANCE_MODE = 18;
    public static final int WHITE_BALANCE_KELVIN = 19;
    public static final int WHITE_BALANCE_DUV = 20;
    public static final int SKY_VISIBILITY_KM = 21;
    public static final int SKY_LATITUDE_DEGREES = 22;
    public static final int SKY_DATE_MODE = 23;
    public static final int SKY_DAY_OF_YEAR = 24;
    public static final int EMITTER_COLOUR_MODE = 25;
    public static final int EMITTER_FLAME_KELVIN = 26;
    public static final int EMITTER_EMBERS_KELVIN = 27;
    public static final int EMITTER_SMELTING_HEARTH_KELVIN = 28;
    public static final int EMITTER_MOLTEN_BASALT_KELVIN = 29;
    public static final int EMITTER_LAVA_CRACKS_KELVIN = 30;
    public static final int HELD_TORCHES = 31;
    public static final int HELD_TORCH_LUMENS = 32;
    public static final int FLASHLIGHT = 33;
    public static final int FLASHLIGHT_LUMENS = 34;
    public static final int FLASHLIGHT_FULL_ANGLE = 35;
    public static final int EMITTER_BRIGHTNESS_EV = 57;
    public static final int FLASHLIGHT_MOUNT = 83;
    // 210-219 water, 220-229 the sky.
    public static final int SKY_CLOUD_STEPS = 220;
    public static final int SKY_CLOUD_COVER = 221;
    public static final int SKY_CLEAR_WEATHER = 222;
    // 250-269: PsychoVisual.
    public static final int PSYCHOVISUAL_BRIGHTNESS_SLOPE = 250;
    public static final int PSYCHOVISUAL_REFERENCE_WHITE = 251;
    public static final int PSYCHOVISUAL_FLOOR_EV = 252;
    public static final int PSYCHOVISUAL_NEURAL_SECONDS = 253;
    public static final int PSYCHOVISUAL_AFTER_EFFECT = 254;
    public static final int PSYCHOVISUAL_PIGMENT_SECONDS = 255;
    public static final int PSYCHOVISUAL_AGE = 256;
    public static final int PSYCHOVISUAL_GLARE = 257;
    public static final int PSYCHOVISUAL_GLARE_STRENGTH = 258;
    public static final int PSYCHOVISUAL_EYE_COLOUR = 259;
    public static final int PSYCHOVISUAL_NIGHT_VISION = 260;
    public static final int PSYCHOVISUAL_COLOUR_LOSS = 261;
    public static final int PSYCHOVISUAL_ROD_TINT = 262;
    public static final int PSYCHOVISUAL_COLOUR_FLOOR = 263;
    public static final int PSYCHOVISUAL_LOCAL_DEGREES = 264;
    public static final int PSYCHOVISUAL_GLARE_CORE = 265;
    public static final int PSYCHOVISUAL_ROD_SCALE = 267;
    public static final int PSYCHOVISUAL_DARK_SLOPE = 268;
    public static final int PSYCHOVISUAL_REALISM = 269;
    // 270-289: the clouds over each day's weather.
    public static final int CLOUD_HEIGHT_METRES = 270;
    public static final int CLOUD_THICKNESS = 271;
    public static final int CLOUD_SIZE = 272;
    public static final int CLOUD_PUFFINESS = 273;
    public static final int CLOUD_WISPS = 274;
    public static final int CLOUD_DENSITY = 275;
    public static final int CLOUD_WIND = 276;
    public static final int CLOUD_EVOLUTION = 277;
    public static final int CIRRUS_COVER = 278;
    public static final int CIRRUS_HEIGHT_METRES = 279;
    public static final int CLOUD_SHEET_COVER = 280;
    public static final int CLOUD_SHEET_STYLE = 281;
    public static final int CIRRUS_STYLE = 282;
    public static final int CLOUD_ANVIL = 283;
    public static final int PSYCHOVISUAL_COLOUR_ADAPTATION = 290;
    public static final int PSYCHOVISUAL_NIGHT_DETAIL = 291;
    public static final int PSYCHOVISUAL_SCREEN_DEGREES = 292;
    public static final int PSYCHOVISUAL_SCREEN_BLACK = 294;
    public static final int PSYCHOVISUAL_SCREEN_LUX = 295;
    public static final int PSYCHOVISUAL_SCREEN_REFLECTANCE = 296;
    public static final int PSYCHOVISUAL_VIEWER_WHITE = 297;
    public static final int PSYCHOVISUAL_SLOW_ADAPTATION = 298;
    public static final int PSYCHOVISUAL_FIELD_WEIGHTING = 299;
    public static final int MOON_DIAMETER_DEGREES = 300;
    public static final int MOON_BRIGHTNESS_EV = 301;
    public static final int MOONLIGHT_EV = 302;
    public static final int MOON_EARTHSHINE = 303;
    public static final int MOON_PATH = 304;
    public static final int SUN_DIAMETER_DEGREES = 305;
    // 310-319: PsychoVisual, continued.
    public static final int PSYCHOVISUAL_BRIGHT_ADAPTATION = 310;
    // 320-352: RTXPT's path tracer in real time.
    public static final int RTXPT_BOUNCES = 320;
    public static final int RTXPT_DIFFUSE_BOUNCES = 321;
    public static final int RTXPT_FILL_RATE = 322;
    public static final int RTXPT_LOW_DISCREPANCY = 323;
    public static final int RTXPT_FIREFLY_THRESHOLD = 324;
    public static final int RTXPT_PRIMARY_SURFACE_REPLACEMENT = 326;
    public static final int RTXPT_LAYER_DEPTH = 327;
    public static final int RTXPT_SHARC = 328;
    public static final int RTXPT_SHARC_ACCUMULATION_FRAMES = 329;
    public static final int RTXPT_SHARC_STALE_FRAMES = 330;
    public static final int RTXPT_SHARC_SCENE_SCALE = 331;
    public static final int RTXPT_SHARC_ROUGHNESS_MIN = 332;
    public static final int RTXPT_SHARC_TERMINATE_THRESHOLD = 333;
    public static final int RTXPT_SHARC_BOUNCES = 334;
    public static final int RTXPT_SHARC_DIFFUSE_BOUNCES = 335;
    public static final int PATH_TRACER = 336;
    public static final int PSYCHOVISUAL_SCREEN_WHITE = 337;
    public static final int WATER_QUALITY = 338;
    public static final int RR_MODEL = 339;
    public static final int CLOUD_QUALITY = 340;
    public static final int RR_JITTER_POSITIONS = 341;
    public static final int RTXPT_NEEAT_FEEDBACK = 342;
    public static final int RELIEF = 343;
    public static final int RELIEF_DEPTH_CM = 344;
    public static final int WATER_WAVE_HEIGHT_PERCENT = 345;
    public static final int RELIEF_DISTANCE_M = 346;
    public static final int RELIEF_FILTER = 347;
    public static final int RELIEF_DETAIL = 348;
    public static final int RELIEF_FROM_NORMALS = 349;
    public static final int RTXPT_AUTO_TEXTURE_BIAS = 350;
    public static final int RTXPT_TEXTURE_EPSILON = 351;
    public static final int RELIEF_SHARP_CORNERS = 352;

    private final ByteBuffer buffer;
    private final int capacity;
    private int count;

    public R2Settings(int capacity) {
        this.capacity = capacity;
        this.buffer = ByteBuffer.allocateDirect(HEADER_BYTES + capacity * ENTRY_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN);
    }

    /** Starts a new packet. */
    public void clear() {
        count = 0;
    }

    /** Adds one entry; false when the packet is full. */
    public boolean put(int id, double value) {
        if (count >= capacity) {
            return false;
        }
        int offset = HEADER_BYTES + count * ENTRY_BYTES;
        buffer.putInt(offset, id);
        buffer.putInt(offset + 4, 0);
        buffer.putDouble(offset + 8, value);
        count++;
        return true;
    }

    /** The packet's buffer, with its header written, and its length. */
    public ByteBuffer packet() {
        buffer.putInt(0, VERSION);
        buffer.putInt(4, count);
        return buffer;
    }

    public int bytes() {
        return HEADER_BYTES + count * ENTRY_BYTES;
    }
}
