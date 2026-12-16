package renderer.client.status;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

public final class MaterialSidecarStatusJson {
    public static final String DISABLED_REASON = "compiled-material-sidecar-retired-native-palette-product";

    private MaterialSidecarStatusJson() {
    }

    public static JsonObject disabledStatus() {
        JsonObject status = new JsonObject();
        status.addProperty("contractVersion", 2);
        status.addProperty("source", "compiled-material-sidecar/retired-status-v2");
        status.addProperty("hook", "retired: product materials come from native resource-pack assets");
        status.addProperty("reason", DISABLED_REASON);
        status.addProperty("sectionKey", "");
        status.addProperty("productPathEnabled", false);
        status.addProperty("compileHookProductPathEnabled", false);
        status.addProperty("available", false);
        status.addProperty("sidecarRecordCount", 0);
        status.addProperty("storedSectionCount", 0);
        status.addProperty("totalSidecarRecordCount", 0);
        status.addProperty("materialSidecarTextureIdentityAvailable", false);
        status.addProperty("resourcePackMaterialIdMappingAvailable", false);
        status.addProperty("lastUpdatedMillis", 0L);
        status.addProperty("lastSectionKey", "");
        status.addProperty("lastError", "");

        JsonArray blockers = new JsonArray();
        blockers.add("compiled-material-sidecar-retired");
        status.add("blockers", blockers);

        JsonObject comparison = new JsonObject();
        comparison.addProperty("contractVersion", 2);
        comparison.addProperty("source", "compiled-material-sidecar/retired-comparison-v2");
        comparison.addProperty("available", false);
        comparison.addProperty("hashCompared", false);
        comparison.addProperty("orderCompared", false);
        comparison.addProperty("reason", DISABLED_REASON);
        status.add("sidecarComparison", comparison);

        JsonObject materialIds = new JsonObject();
        materialIds.addProperty("contractVersion", 2);
        materialIds.addProperty("source", "resource-pack-material-id-map/native-owned-v2");
        materialIds.addProperty("available", false);
        materialIds.addProperty("materialIdCount", 0);
        materialIds.addProperty("reason", "native-resource-pack-material-database-owned-outside-sidecar");
        materialIds.add("entries", new JsonArray());
        status.add("resourcePackMaterialIds", materialIds);

        return status;
    }
}
