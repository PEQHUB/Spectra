package renderer.client.status;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

public final class LifecycleStatusJson {
    private static final Gson GSON = new Gson();

    private LifecycleStatusJson() {
    }

    public static String status(Input input) {
        JsonObject json = new JsonObject();
        json.addProperty("phase", input.phase());
        json.addProperty("nativeLoaded", input.nativeLoaded());
        json.addProperty("rendererReady", input.rendererReady());
        json.addProperty("nativePresentationState", input.nativePresentationState());
        json.addProperty("frameContentMode", input.frameContentMode());
        json.addProperty("frameContentReason", input.frameContentReason());
        json.addProperty("javaPixelTransportRemoved", true);
        json.addProperty("nativePresentArmed", input.nativePresentArmed());
        json.addProperty("nativePresentDisarmedReason", input.nativePresentDisarmedReason());
        json.addProperty("nativeFrameWorldPendingCount", input.nativeFrameWorldPendingCount());
        json.addProperty("nativeFrameGpuBackpressureCount", input.nativeFrameGpuBackpressureCount());
        json.addProperty("nativeFrameWsiTransientCount", input.nativeFrameWsiTransientCount());
        json.addProperty("nativeFrameFailedCount", input.nativeFrameFailedCount());
        json.addProperty("nativeFrameBlockedCount", input.nativeFrameBlockedCount());
        json.addProperty("lastNativeFrameDisposition", input.lastNativeFrameDisposition());
        json.addProperty("lastNativeFrameDispositionPhase", input.lastNativeFrameDispositionPhase());
        json.addProperty("inGame", input.inGame());
        json.addProperty("worldState", input.worldState());
        json.addProperty("worldDimension", input.worldDimension());
        json.addProperty("worldTransitions", input.worldTransitions());
        json.addProperty("windowWidth", input.windowWidth());
        json.addProperty("windowHeight", input.windowHeight());
        json.addProperty("resizeEvents", input.resizeEvents());
        json.addProperty("lastEvent", input.lastEvent());
        json.addProperty("lastError", input.lastError());
        json.addProperty("updatedMillis", input.updatedMillis());
        json.addProperty("runtimeDir", input.runtimeDir());
        json.add("renderFrameExport", input.renderFrameExport());
        json.addProperty("passiveFoundation", true);
        return GSON.toJson(json);
    }

    public record Input(
        String phase,
        boolean nativeLoaded,
        boolean rendererReady,
        String nativePresentationState,
        String frameContentMode,
        String frameContentReason,
        boolean nativePresentArmed,
        String nativePresentDisarmedReason,
        long nativeFrameWorldPendingCount,
        long nativeFrameGpuBackpressureCount,
        long nativeFrameWsiTransientCount,
        long nativeFrameFailedCount,
        long nativeFrameBlockedCount,
        String lastNativeFrameDisposition,
        String lastNativeFrameDispositionPhase,
        boolean inGame,
        String worldState,
        String worldDimension,
        int worldTransitions,
        int windowWidth,
        int windowHeight,
        long resizeEvents,
        String lastEvent,
        String lastError,
        long updatedMillis,
        String runtimeDir,
        JsonObject renderFrameExport) {
    }
}
