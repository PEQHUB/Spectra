package renderer.client.frame;

import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.fog.FogData;
import net.minecraft.world.level.material.FogType;
import renderer.seam.R2Abi;

/**
 * Captures vanilla-computed render-frame fog state for the binary frame-facts seam.
 */
final class MinecraftFogFactsCapture {
    private static final Facts UNAVAILABLE = new Facts(
        false,
        R2Abi.MC_FOG_UNKNOWN,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f);

    private MinecraftFogFactsCapture() {}

    static Facts capture(GameRenderer gameRenderer) {
        // A frame between worlds has no renderer state to read.
        if (gameRenderer == null || gameRenderer.gameRenderState() == null
            || gameRenderer.gameRenderState().levelRenderState == null
            || gameRenderer.gameRenderState().levelRenderState.cameraRenderState == null) {
            return UNAVAILABLE;
        }
        try {
            FogData data = gameRenderer.gameRenderState().levelRenderState.cameraRenderState.fogData;
            if (data == null) {
                return UNAVAILABLE;
            }
            FogType fogType = gameRenderer.gameRenderState().levelRenderState.cameraRenderState.fogType;
            Facts facts = new Facts(
                true,
                fogType(fogType),
                finiteOrZero(data.color.x),
                finiteOrZero(data.color.y),
                finiteOrZero(data.color.z),
                finiteOrOne(data.color.w),
                finiteOrZero(data.environmentalStart),
                finiteOrZero(data.environmentalEnd),
                finiteOrZero(data.renderDistanceStart),
                finiteOrZero(data.renderDistanceEnd),
                finiteOrZero(data.skyEnd),
                finiteOrZero(data.cloudEnd));
            return facts.finite() && facts.type != R2Abi.MC_FOG_UNKNOWN ? facts : UNAVAILABLE;
        } catch (Throwable ignored) {
            return UNAVAILABLE;
        }
    }

    static final class Facts {
        final boolean available;
        final int type;
        final float colorR;
        final float colorG;
        final float colorB;
        final float colorA;
        final float environmentalStart;
        final float environmentalEnd;
        final float renderDistanceStart;
        final float renderDistanceEnd;
        final float skyEnd;
        final float cloudEnd;

        Facts(
            boolean available,
            int type,
            float colorR,
            float colorG,
            float colorB,
            float colorA,
            float environmentalStart,
            float environmentalEnd,
            float renderDistanceStart,
            float renderDistanceEnd,
            float skyEnd,
            float cloudEnd) {
            this.available = available;
            this.type = type;
            this.colorR = colorR;
            this.colorG = colorG;
            this.colorB = colorB;
            this.colorA = colorA;
            this.environmentalStart = environmentalStart;
            this.environmentalEnd = environmentalEnd;
            this.renderDistanceStart = renderDistanceStart;
            this.renderDistanceEnd = renderDistanceEnd;
            this.skyEnd = skyEnd;
            this.cloudEnd = cloudEnd;
        }

        boolean finite() {
            return Float.isFinite(colorR)
                && Float.isFinite(colorG)
                && Float.isFinite(colorB)
                && Float.isFinite(colorA)
                && Float.isFinite(environmentalStart)
                && Float.isFinite(environmentalEnd)
                && Float.isFinite(renderDistanceStart)
                && Float.isFinite(renderDistanceEnd)
                && Float.isFinite(skyEnd)
                && Float.isFinite(cloudEnd);
        }
    }

    private static int fogType(FogType fogType) {
        if (fogType == FogType.LAVA) {
            return R2Abi.MC_FOG_LAVA;
        }
        if (fogType == FogType.WATER) {
            return R2Abi.MC_FOG_WATER;
        }
        if (fogType == FogType.POWDER_SNOW) {
            return R2Abi.MC_FOG_POWDER_SNOW;
        }
        if (fogType == FogType.NONE || fogType == FogType.ATMOSPHERIC) {
            return R2Abi.MC_FOG_ATMOSPHERIC;
        }
        return R2Abi.MC_FOG_UNKNOWN;
    }

    private static float finiteOrZero(float value) {
        return Float.isFinite(value) ? value : 0.0f;
    }

    private static float finiteOrOne(float value) {
        return Float.isFinite(value) ? value : 1.0f;
    }
}
