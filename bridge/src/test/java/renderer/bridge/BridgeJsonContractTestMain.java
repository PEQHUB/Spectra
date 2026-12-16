package renderer.bridge;

import com.google.gson.JsonObject;
import java.io.BufferedReader;
import java.io.StringReader;

public final class BridgeJsonContractTestMain {

    private BridgeJsonContractTestMain() {
    }

    public static void main(String[] args) throws Exception {
        testReadRequestLineAndValidRequest();
        testGeneratedRequestId();
        testInvalidRequestsFailClosed();
        testEnvelopeAndErrorShape();
        System.out.println("Bridge JSON contract PASSED");
    }

    private static void testReadRequestLineAndValidRequest() throws Exception {
        String line = "{\"cmd\":\"schema\",\"requestId\":\"contract-1\",\"diagnostic\":false}\ntrailing";
        String requestLine = BridgeJson.readRequestLine(new BufferedReader(new StringReader(line)));
        JsonObject request = BridgeJson.parseRequest(requestLine);
        require("schema".equals(BridgeJson.command(request)), "valid command is preserved");
        require("contract-1".equals(BridgeJson.requestId(request)), "valid request id is preserved");
    }

    private static void testGeneratedRequestId() {
        JsonObject request = BridgeJson.parseRequest("{\"cmd\":\"ping\"}");
        String requestId = BridgeJson.requestId(request);
        require(requestId != null && !requestId.isBlank(), "missing request id is generated");
    }

    private static void testInvalidRequestsFailClosed() {
        expectRequestError("{bad-json", "invalid_json");
        expectRequestError("[]", "invalid_request");
        expectRequestError("{\"cmd\":7}", "invalid_command");
        expectRequestError("{\"cmd\":\" ping\"}", "invalid_command");
        expectRequestError("{\"cmd\":\"ping\",\"diagnostic\":\"true\"}", "invalid_field_type");
        expectRequestError("{\"cmd\":\"ping\",\"requestId\":7}", "invalid_request_id");
        expectRequestError("{\"cmd\":\"ping\",\"requestId\":\" " + "x".repeat(128) + " \"}", "invalid_request_id");

        String oversized = "{\"cmd\":\"ping\",\"padding\":\"" + "x".repeat(BridgeJson.MAX_REQUEST_BYTES) + "\"}";
        try {
            BridgeJson.readRequestLine(new BufferedReader(new StringReader(oversized)));
        } catch (BridgeJson.RequestException exception) {
            require("request_too_large".equals(exception.code()), "oversized request uses request_too_large");
            return;
        } catch (Exception exception) {
            throw new AssertionError("oversized request used an unexpected exception", exception);
        }
        throw new AssertionError("expected request_too_large");
    }

    private static void testEnvelopeAndErrorShape() {
        JsonObject response = BridgeJson.withEnvelope(BridgeJson.ok(), "contract-1");
        require(response.get("ok").getAsBoolean(), "success envelope remains successful");
        require(BridgeJson.PROTOCOL_NAME.equals(response.get("protocol").getAsString()), "protocol name is present");
        require(response.get("protocolVersion").getAsInt() == BridgeJson.PROTOCOL_VERSION, "protocol version is present");
        require(BridgeJson.SCHEMA_NAME.equals(response.get("schema").getAsString()), "schema name is present");
        require(response.get("schemaVersion").getAsInt() == BridgeJson.SCHEMA_VERSION, "schema version is present");
        require(response.get("readOnly").getAsBoolean(), "envelope is read-only");
        require("contract-1".equals(response.get("requestId").getAsString()), "response correlation is present");

        JsonObject error = BridgeJson.error("bad code", "line one\u0000line two");
        require(!error.get("ok").getAsBoolean(), "error envelope is not successful");
        require("bad_code".equals(error.get("errorCode").getAsString()), "error code is sanitized");
        require(!error.get("error").getAsString().contains("\u0000"), "control characters are removed from errors");
    }

    private static void expectRequestError(String line, String expectedCode) {
        try {
            BridgeJson.parseRequest(line);
        } catch (BridgeJson.RequestException exception) {
            require(expectedCode.equals(exception.code()), "expected " + expectedCode + " but received " + exception.code());
            return;
        }
        throw new AssertionError("expected request error " + expectedCode);
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
