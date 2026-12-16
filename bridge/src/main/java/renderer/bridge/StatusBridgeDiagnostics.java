package renderer.bridge;

import com.google.gson.JsonObject;
import java.util.function.Supplier;

final class StatusBridgeDiagnostics {

    private StatusBridgeDiagnostics() {
    }

    static JsonObject captureStatus(JsonObject request) {
        return diagnosticCommand(request, "captureStatus",
            () -> BridgeJson.callJson("captureStatus", BridgeJson.CLIENT_CLASS, "captureStatusJson"));
    }

    private static JsonObject diagnosticCommand(JsonObject request, String diagnosticName, Supplier<JsonObject> action) {
        JsonObject gated = requireDiagnostic(request, diagnosticName);
        if (gated != null) {
            return gated;
        }
        JsonObject response = action.get();
        response.addProperty("diagnosticOnly", true);
        response.addProperty("readOnly", true);
        response.addProperty("diagnosticNamespace", "renderer.diag." + diagnosticName);
        return response;
    }

    private static JsonObject requireDiagnostic(JsonObject request, String diagnosticName) {
        boolean diagnostic = BridgeJson.boolValue(request, "diagnostic", false);
        boolean testMode = BridgeJson.boolValue(request, "testMode", false);
        if (diagnostic || testMode) {
            return null;
        }
        JsonObject response = BridgeJson.error("diagnostic_gate_required",
            "diagnostic gate required for renderer.diag." + diagnosticName
                + "; pass diagnostic=true for read-only capture status");
        response.addProperty("diagnosticOnly", true);
        response.addProperty("readOnly", true);
        response.addProperty("diagnosticNamespace", "renderer.diag." + diagnosticName);
        return response;
    }
}
