package renderer.client.status;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

public final class MaterialSidecarStatusJsonTestMain {
    private MaterialSidecarStatusJsonTestMain() {
    }

    public static void main(String[] args) {
        testEmptyStatusReportsDisabledProductPath();
        testDisabledStatusDoesNotExposeSidecarInputs();
    }

    private static void testEmptyStatusReportsDisabledProductPath() {
        JsonObject status = MaterialSidecarStatusJson.disabledStatus();

        check(!bool(status, "available"), "disabled sidecar status should not be available");
        check(!bool(status, "productPathEnabled"), "compiled material sidecar product path should be disabled");
        check(!bool(status, "compileHookProductPathEnabled"), "compile hook sidecar path should be disabled");
        check(MaterialSidecarStatusJson.DISABLED_REASON.equals(string(status, "reason")), "disabled reason mismatch");
        check(hasBlocker(status, "compiled-material-sidecar-retired"), "disabled status should report retired sidecar");

        String hook = string(status, "hook");
        check(hook.startsWith("retired:"), "hook description should be explicitly retired");
        check(!hook.contains("ModelBlockRenderer"), "hook description should not advertise retired block model mixin");
        check(!hook.contains("FluidRenderer"), "hook description should not advertise retired fluid mixin");
        check(!hook.contains("Indigo"), "hook description should not advertise retired Indigo mixin");

        JsonObject comparison = status.getAsJsonObject("sidecarComparison");
        check(comparison != null, "read-only sidecar comparison should be present");
        check(!bool(comparison, "available"), "read-only comparison should remain unavailable");
        check(MaterialSidecarStatusJson.DISABLED_REASON.equals(string(comparison, "reason")), "comparison reason mismatch");
    }

    private static void testDisabledStatusDoesNotExposeSidecarInputs() {
        JsonObject status = MaterialSidecarStatusJson.disabledStatus();
        check("".equals(string(status, "sectionKey")), "retired status should not preserve section-local sidecar keys");
        check(MaterialSidecarStatusJson.DISABLED_REASON.equals(string(status, "reason")), "retired section reason mismatch");
        check(intValue(status, "storedSectionCount") == 0, "disabled status should not expose stored sidecar sections");
        check(intValue(status, "totalSidecarRecordCount") == 0, "disabled status should not expose sidecar records");
        check(hasBlocker(status, "compiled-material-sidecar-retired"), "retired status should report retired sidecar");
    }

    private static boolean hasBlocker(JsonObject status, String expected) {
        if (status == null || !status.has("blockers") || !status.get("blockers").isJsonArray()) {
            return false;
        }
        JsonArray blockers = status.getAsJsonArray("blockers");
        for (int i = 0; i < blockers.size(); i++) {
            if (expected.equals(blockers.get(i).getAsString())) {
                return true;
            }
        }
        return false;
    }

    private static boolean bool(JsonObject object, String name) {
        return object != null && object.has(name) && object.get(name).getAsBoolean();
    }

    private static int intValue(JsonObject object, String name) {
        return object != null && object.has(name) ? object.get(name).getAsInt() : 0;
    }

    private static String string(JsonObject object, String name) {
        return object != null && object.has(name) && !object.get(name).isJsonNull()
            ? object.get(name).getAsString()
            : "";
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
