package renderer.client.frame;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.OptionalLong;
import java.util.concurrent.atomic.AtomicLong;
import net.minecraft.client.Camera;
import net.minecraft.client.CloudStatus;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.state.LightmapRenderState;
import net.minecraft.client.renderer.state.level.SkyRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.util.ARGB;
import net.minecraft.world.attribute.EnvironmentAttributes;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.MoonPhase;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.dimension.DimensionType;
import org.joml.Vector3fc;
import renderer.host.MinecraftFrameFactsExport;
import renderer.seam.R2Abi;

/**
 * Captures non-camera Minecraft-authored frame facts for the binary seam.
 */
public final class MinecraftFrameFactsCapture {
    private static final long FNV64_OFFSET = 0xcbf29ce484222325L;
    private static final long FNV64_PRIME = 0x100000001b3L;
    private static final AtomicLong PACKET_SEQUENCE = new AtomicLong();
    private static final ThreadLocal<ByteBuffer> PACKET_BUFFER =
        ThreadLocal.withInitial(MinecraftFrameFactsExport::allocateMinecraftFrameFactsBuffer);

    private MinecraftFrameFactsCapture() {}

    public static ByteBuffer encode(
        Minecraft client,
        Camera camera,
        GameRenderer gameRenderer,
        long frameId,
        long worldGeneration,
        long resourceGeneration,
        String contentModeName,
        String contentReason) {

        float partialTick = partialTick(client);
        int weatherMode = weatherMode(client);
        int contentMode = contentMode(contentModeName);
        float rainLevel = rainLevel(client, partialTick);
        float thunderLevel = thunderLevel(client, partialTick);
        boolean weatherIntensityAvailable = Float.isFinite(rainLevel) && Float.isFinite(thunderLevel);
        if (!weatherIntensityAvailable) {
            rainLevel = 0.0f;
            thunderLevel = 0.0f;
        }
        SkyFacts sky = skyFacts(client, camera, partialTick);
        OptionalLong dayTime = dayTime(client);
        MinecraftFogFactsCapture.Facts fog = MinecraftFogFactsCapture.capture(gameRenderer);
        MinecraftFrameVisualFacts visual = MinecraftFrameVisualFacts.capture(client);

        int providedFacts =
            R2Abi.MC_FRAME_FACT_DIMENSION
            | R2Abi.MC_FRAME_FACT_GAME_TIME
            | R2Abi.MC_FRAME_FACT_WEATHER_MODE
            | R2Abi.MC_FRAME_FACT_CONTENT_MODE
            | R2Abi.MC_FRAME_FACT_DIMENSION_VISUALS;
        // Without the overworld clock the native sky leaves the sun and the
        // moon out and counts the frame.
        if (dayTime.isPresent()) {
            providedFacts |= R2Abi.MC_FRAME_FACT_DAY_TIME;
        }
        if (weatherIntensityAvailable) {
            providedFacts |= R2Abi.MC_FRAME_FACT_WEATHER_INTENSITY;
        }
        if (contentMode == R2Abi.MC_CONTENT_SCREEN || contentMode == R2Abi.MC_CONTENT_LOADING_OVERLAY) {
            providedFacts |= R2Abi.MC_FRAME_FACT_SCREEN_STATE;
        }
        if ((sky.flags & R2Abi.MC_SKY_HAS_RENDER_STATE) != 0) {
            providedFacts |= R2Abi.MC_FRAME_FACT_SKY_RENDER_STATE;
        }
        if (fog.available) {
            providedFacts |= R2Abi.MC_FRAME_FACT_FOG_RENDER_STATE;
        }
        if (visual.playerFactsAvailable()) {
            providedFacts |= R2Abi.MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS;
        }
        if (visual.uiStateAvailable()) {
            providedFacts |= R2Abi.MC_FRAME_FACT_UI_COMPOSITION_STATE;
        }

        int missingFacts =
            R2Abi.MC_FRAME_MISSING_SKY_MODEL
            | R2Abi.MC_FRAME_MISSING_FOG
            | R2Abi.MC_FRAME_MISSING_PLAYER_VISUAL_EFFECTS
            | R2Abi.MC_FRAME_MISSING_UI_COMPOSITION;
        if ((sky.flags & R2Abi.MC_SKY_HAS_RENDER_STATE) != 0) {
            missingFacts &= ~R2Abi.MC_FRAME_MISSING_SKY_MODEL;
        }
        if (fog.available) {
            missingFacts &= ~R2Abi.MC_FRAME_MISSING_FOG;
        }
        if (visual.playerFactsAvailable()) {
            missingFacts &= ~R2Abi.MC_FRAME_MISSING_PLAYER_VISUAL_EFFECTS;
        }
        if (visual.uiStateAvailable()) {
            missingFacts &= ~R2Abi.MC_FRAME_MISSING_UI_COMPOSITION;
        }
        if (!weatherIntensityAvailable) {
            missingFacts |= R2Abi.MC_FRAME_MISSING_WEATHER_INTENSITY;
        }

        // The water a camera ray starts in when the camera is under water
        // (GOAL.md G6): the colour vanilla blends at the camera's block.
        int cameraWaterColor = 0;
        if (client.level != null && camera != null) {
            try {
                cameraWaterColor = BiomeColors.getAverageWaterColor(
                    client.level, BlockPos.containing(camera.position())) & 0xFFFFFF;
                providedFacts |= R2Abi.MC_FRAME_FACT_CAMERA_WATER_COLOR;
            } catch (Throwable ignored) {
                cameraWaterColor = 0;
            }
        }

        // Night vision's light (core/lightmap.fsh with no block or sky light:
        // NightVisionColor * NightVisionFactor, less the darkness, through its brightness
        // curve). A dimension's own floor (AmbientColor) is left out: the trace's light is
        // what reaches each surface.
        float ambientR = 0.0f;
        float ambientG = 0.0f;
        float ambientB = 0.0f;
        if (gameRenderer != null && client.level != null) try {
            LightmapRenderState lightmap = gameRenderer.gameRenderState().lightmapRenderState;
            float vision = lightmap.nightVisionEffectIntensity;
            float darkness = lightmap.darknessEffectScale;
            ambientR = Math.clamp(lightmap.nightVisionColor.x() * vision - darkness, 0.0f, 1.0f);
            ambientG = Math.clamp(lightmap.nightVisionColor.y() * vision - darkness, 0.0f, 1.0f);
            ambientB = Math.clamp(lightmap.nightVisionColor.z() * vision - darkness, 0.0f, 1.0f);
            float largest = Math.max(ambientR, Math.max(ambientG, ambientB));
            if (largest > 0.0f) {
                float inverted = 1.0f - largest;
                float scaled = (1.0f - inverted * inverted * inverted * inverted) / largest;
                float curve = 1.0f + (scaled - 1.0f) * lightmap.brightness;
                ambientR *= curve;
                ambientG *= curve;
                ambientB *= curve;
            }
            providedFacts |= R2Abi.MC_FRAME_FACT_AMBIENT_LIGHT;
        } catch (Throwable ignored) {
            ambientR = 0.0f;
            ambientG = 0.0f;
            ambientB = 0.0f;
        }

        // How open to the sky the camera stands (Minecraft's sky light at
        // its block), which says how much light the air around it scatters.
        int cameraSkyLight = 0;
        int frameFlags = 0;
        if (client.level != null && camera != null) {
            try {
                cameraSkyLight = Math.clamp(
                    client.level.getBrightness(LightLayer.SKY, BlockPos.containing(camera.position())), 0, 15);
                providedFacts |= R2Abi.MC_FRAME_FACT_CAMERA_SKY_LIGHT;
                var cell = client.level.getBlockState(BlockPos.containing(camera.position()));
                if (cell.is(Blocks.ICE) || cell.is(Blocks.FROSTED_ICE)) frameFlags |= R2Abi.MC_FRAME_CAMERA_IN_ICE;
            } catch (Throwable ignored) {
                cameraSkyLight = 0;
            }
        }

        if (TextureTicks.known()) {
            providedFacts |= R2Abi.MC_FRAME_FACT_TEXTURE_TICKS;
        }

        return MinecraftFrameFactsExport.encodeMinecraftFrameFacts(
            PACKET_BUFFER.get(),
            PACKET_SEQUENCE.incrementAndGet(),
            frameId,
            worldGeneration,
            resourceGeneration,
            hash(currentDimensionName(client)),
            gameTime(client),
            dayTime.orElse(0L),
            hash(contentReason == null ? "" : contentReason),
            rainLevel,
            thunderLevel,
            partialTick,
            dimensionAmbientLight(client),
            sky.sunAngle,
            sky.moonAngle,
            sky.starAngle,
            sky.rainBrightness,
            sky.starBrightness,
            sky.endFlashIntensity,
            sky.endFlashXAngle,
            sky.endFlashYAngle,
            fog.colorR,
            fog.colorG,
            fog.colorB,
            fog.colorA,
            fog.environmentalStart,
            fog.environmentalEnd,
            fog.renderDistanceStart,
            fog.renderDistanceEnd,
            fog.skyEnd,
            fog.cloudEnd,
            contentMode,
            weatherMode,
            providedFacts,
            missingFacts,
            dimensionFlags(client),
            sky.skybox,
            fog.type,
            sky.moonPhase,
            sky.skyColor,
            sky.sunriseAndSunsetColor,
            sky.flags,
            visual.playerVisualEffectsMask(),
            visual.uiCompositionFlags(),
            frameFlags,
            TextureTicks.ticks(),
            cameraWaterColor,
            cameraSkyLight,
            ambientR,
            ambientG,
            ambientB);
    }

    private record SkyFacts(
        float sunAngle,
        float moonAngle,
        float starAngle,
        float rainBrightness,
        float starBrightness,
        float endFlashIntensity,
        float endFlashXAngle,
        float endFlashYAngle,
        int skybox,
        int moonPhase,
        int skyColor,
        int sunriseAndSunsetColor,
        int flags) {}

    private static int contentMode(String mode) {
        return switch (mode == null ? "" : mode) {
            case "WORLD" -> R2Abi.MC_CONTENT_WORLD;
            case "SCREEN" -> R2Abi.MC_CONTENT_SCREEN;
            case "LOADING_OVERLAY" -> R2Abi.MC_CONTENT_LOADING_OVERLAY;
            case "DIAGNOSTIC" -> R2Abi.MC_CONTENT_DIAGNOSTIC;
            default -> R2Abi.MC_CONTENT_UNKNOWN;
        };
    }

    private static int weatherMode(Minecraft client) {
        if (client.level == null) {
            return R2Abi.MC_WEATHER_UNKNOWN;
        }
        try {
            if (client.level.isThundering()) {
                return R2Abi.MC_WEATHER_THUNDER;
            }
            if (client.level.isRaining()) {
                return R2Abi.MC_WEATHER_RAIN;
            }
            return R2Abi.MC_WEATHER_CLEAR;
        } catch (Throwable ignored) {
            return R2Abi.MC_WEATHER_UNKNOWN;
        }
    }

    private static float partialTick(Minecraft client) {
        try {
            return clamp01(client.getDeltaTracker().getGameTimeDeltaPartialTick(false));
        } catch (Throwable ignored) {
            return 0.0f;
        }
    }

    private static float rainLevel(Minecraft client, float partialTick) {
        if (client.level == null) {
            return Float.NaN;
        }
        try {
            return clamp01(client.level.getRainLevel(partialTick));
        } catch (Throwable ignored) {
            return Float.NaN;
        }
    }

    private static float thunderLevel(Minecraft client, float partialTick) {
        if (client.level == null) {
            return Float.NaN;
        }
        try {
            return clamp01(client.level.getThunderLevel(partialTick));
        } catch (Throwable ignored) {
            return Float.NaN;
        }
    }

    private static int dimensionFlags(Minecraft client) {
        if (client.level == null) {
            return 0;
        }
        try {
            DimensionType type = client.level.dimensionType();
            int flags = 0;
            if (type.hasFixedTime()) {
                flags |= R2Abi.MC_DIMENSION_FIXED_TIME;
            }
            if (type.hasSkyLight()) {
                flags |= R2Abi.MC_DIMENSION_SKY_LIGHT;
            }
            if (type.hasCeiling()) {
                flags |= R2Abi.MC_DIMENSION_CEILING;
            }
            if (type.hasEnderDragonFight()) {
                flags |= R2Abi.MC_DIMENSION_ENDER_DRAGON_FIGHT;
            }
            if (client.level.canHaveWeather()) {
                flags |= R2Abi.MC_DIMENSION_CAN_HAVE_WEATHER;
            }
            return flags;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    private static float dimensionAmbientLight(Minecraft client) {
        if (client.level == null) {
            return 0.0f;
        }
        try {
            return clamp01(client.level.dimensionType().ambientLight());
        } catch (Throwable ignored) {
            return 0.0f;
        }
    }

    private static SkyFacts skyFacts(Minecraft client, Camera camera, float partialTick) {
        // Between worlds, and before the camera has its entity, vanilla's sky
        // has nothing to read: unknown, without throwing every frame (1,530
        // swallowed throws at a world's join and leave, owner's 11-06 run).
        if (client.level == null || camera == null || !camera.isInitialized() || camera.entity() == null) {
            return UNKNOWN_SKY;
        }
        try {
            SkyRenderState state = new SkyRenderState();
            client.levelRenderer.skyRenderer().extractRenderState(client.level, partialTick, camera, state);
            int flags = R2Abi.MC_SKY_HAS_RENDER_STATE;
            // 26.3+ replaced the below-horizon dark disc with the sky occluder.
            if (state.hasSkyOccluder) {
                flags |= R2Abi.MC_SKY_SHOULD_RENDER_DARK_DISC;
            }
            int sunriseAndSunsetColor = state.sunriseAndSunsetColor == null
                ? 0
                : ARGB.colorFromVector4f(state.sunriseAndSunsetColor);
            if (sunriseAndSunsetColor != 0) {
                flags |= R2Abi.MC_SKY_HAS_SUNRISE_SUNSET_COLOR;
            }
            // LevelRenderer.shouldRenderClouds, with the colour LevelExtractor reads.
            if (client.options.getCloudStatus() != CloudStatus.OFF
                && ARGB.alpha(ARGB.colorFromVector4f(
                    camera.attributeProbe().getValue(EnvironmentAttributes.CLOUD_COLOR, partialTick))) > 0) {
                flags |= R2Abi.MC_SKY_CLOUDS;
            }
            Vector3fc skyColorVector = state.skyColor;
            if (skyColorVector == null && state.skybox == DimensionType.Skybox.OVERWORLD) {
                // Vanilla sky color is a positional biome environment
                // attribute. The render-state probe can still expose its unset
                // default during the native-owned frame boundary, so resolve
                // the same host-authored fact directly at the camera position.
                skyColorVector = client.level.environmentAttributes().getValue(
                    EnvironmentAttributes.SKY_COLOR,
                    camera.position(),
                    null);
            }
            int skyColor = skyColorVector == null ? 0 : ARGB.colorFromVector3f(skyColorVector);
            return new SkyFacts(
                state.sunAngle,
                state.moonAngle,
                state.starAngle,
                clamp01(state.rainBrightness),
                clamp01(state.starBrightness),
                state.endFlashIntensity,
                state.endFlashXAngle,
                state.endFlashYAngle,
                skybox(state.skybox),
                moonPhase(state.moonPhase),
                skyColor,
                sunriseAndSunsetColor,
                flags);
        } catch (Throwable ignored) {
            return UNKNOWN_SKY;
        }
    }

    private static final SkyFacts UNKNOWN_SKY =
        new SkyFacts(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, R2Abi.MC_SKYBOX_UNKNOWN, 0, 0, 0, 0);

    private static int skybox(DimensionType.Skybox skybox) {
        if (skybox == DimensionType.Skybox.NONE) {
            return R2Abi.MC_SKYBOX_NONE;
        }
        if (skybox == DimensionType.Skybox.OVERWORLD) {
            return R2Abi.MC_SKYBOX_OVERWORLD;
        }
        if (skybox == DimensionType.Skybox.END) {
            return R2Abi.MC_SKYBOX_END;
        }
        return R2Abi.MC_SKYBOX_UNKNOWN;
    }

    private static int moonPhase(MoonPhase moonPhase) {
        return moonPhase == null ? 0 : moonPhase.index();
    }

    private static long gameTime(Minecraft client) {
        if (client.level == null) {
            return 0L;
        }
        try {
            return client.level.getLevelData().getGameTime();
        } catch (Throwable ignored) {
            return 0L;
        }
    }

    private static OptionalLong dayTime(Minecraft client) {
        if (client.level == null) {
            return OptionalLong.empty();
        }
        try {
            return OptionalLong.of(client.level.getOverworldClockTime());
        } catch (Throwable ignored) {
            return OptionalLong.empty();
        }
    }

    private static String currentDimensionName(Minecraft client) {
        if (client.level == null) {
            return "unknown";
        }
        try {
            return client.level.dimension().toString();
        } catch (Throwable ignored) {
            return "unknown";
        }
    }

    private static long hash(String value) {
        long hash = FNV64_OFFSET;
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        for (byte b : bytes) {
            hash ^= b & 0xFF;
            hash *= FNV64_PRIME;
        }
        return hash;
    }

    private static float clamp01(float value) {
        if (!Float.isFinite(value)) {
            return Float.NaN;
        }
        return Math.max(0.0f, Math.min(1.0f, value));
    }
}
