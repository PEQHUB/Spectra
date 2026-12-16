package renderer.client.status;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

public final class CaptureStatusJson {
    private static final Gson GSON = new Gson();

    private CaptureStatusJson() {
    }

    public record VanillaSuppressionStatus(
        boolean vanillaWorldSuppressed,
        boolean nativeFrameReady,
        long vanillaWorldSuppressionCount,
        long vanillaWorldLastSuppressedMillis
    ) {
    }

    public static String captureStatus(JsonObject materialSidecar, VanillaSuppressionStatus vanilla) {
        JsonObject root = new JsonObject();
        root.addProperty("contractVersion", 1);
        root.addProperty("source", "capture/status-v1");

        JsonArray blockers = new JsonArray();
        root.add("compiledSectionPayload", disabledCompiledSectionPayload());
        root.add("materialSidecar", materialSidecar);
        appendMaterialSidecarBlockers(materialSidecar, blockers);

        root.addProperty("vanillaWorldSuppressed", vanilla.vanillaWorldSuppressed());
        root.addProperty("vanillaSuppressionReady", vanilla.vanillaWorldSuppressed());
        root.addProperty("nativeFrameReady", vanilla.nativeFrameReady());
        root.addProperty("vanillaWorldSuppressionCount", vanilla.vanillaWorldSuppressionCount());
        root.addProperty("vanillaWorldLastSuppressedMillis", vanilla.vanillaWorldLastSuppressedMillis());
        if (vanilla.vanillaWorldSuppressed()) {
            blockers.add("vanilla-world-suppressed");
        }
        root.add("blockers", blockers);
        if (!root.has("lastError")) {
            root.addProperty("lastError", "");
        }
        return GSON.toJson(root);
    }

    public static JsonObject disabledMaterialSidecarStatus() {
        return MaterialSidecarStatusJson.disabledStatus();
    }

    private static JsonObject disabledCompiledSectionPayload() {
        JsonObject compiled = new JsonObject();
        compiled.addProperty("captureCount", 0);
        compiled.addProperty("storedSectionCount", 0);
        compiled.addProperty("rawVertexBytesStored", false);
        compiled.addProperty("rawIndexBytesStored", false);
        compiled.addProperty("nativeIngested", false);
        compiled.addProperty("reason", "compiled-section-payload-disabled-native-palette-product");
        return compiled;
    }

    private static void appendMaterialSidecarBlockers(JsonObject materialSidecar, JsonArray blockers) {
        if (materialSidecar == null || !materialSidecar.has("blockers") || !materialSidecar.get("blockers").isJsonArray()) {
            return;
        }
        for (JsonElement blocker : materialSidecar.getAsJsonArray("blockers")) {
            if (blocker.isJsonPrimitive()) {
                blockers.add(blocker.getAsString());
            }
        }
    }

}
