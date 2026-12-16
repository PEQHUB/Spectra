package renderer.bridge;

import com.google.gson.JsonObject;
import com.google.gson.JsonElement;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import java.io.BufferedReader;
import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

final class BridgeJson {

    static final String CLIENT_CLASS = "renderer.client.RendererClient";
    static final String NATIVE_CLASS = "renderer.client.nativebridge.RendererNative";
    static final String PROTOCOL_NAME = "radser2-status-bridge";
    static final int PROTOCOL_VERSION = 1;
    static final String SCHEMA_NAME = "status-bridge";
    static final int SCHEMA_VERSION = 1;
    static final int MAX_REQUEST_BYTES = 16 * 1024;
    static final int MAX_REQUEST_ID_LENGTH = 128;
    static final int MAX_COMMAND_LENGTH = 96;
    private static final int MAX_ERROR_MESSAGE_LENGTH = 512;

    private BridgeJson() {
    }

    static JsonObject ok() {
        JsonObject response = new JsonObject();
        response.addProperty("ok", true);
        return response;
    }

    static JsonObject error(String message) {
        return error("bridge_error", message);
    }

    static JsonObject error(String code, String message) {
        JsonObject response = new JsonObject();
        response.addProperty("ok", false);
        response.addProperty("errorCode", cleanCode(code));
        response.addProperty("error", cleanMessage(message));
        return response;
    }

    static JsonObject errorFromThrowable(String code, Throwable throwable) {
        return error(code, message(throwable));
    }

    static JsonObject withEnvelope(JsonObject response, String requestId) {
        JsonObject safeResponse = response == null ? error("empty_response", "bridge produced no response") : response;
        safeResponse.addProperty("protocol", PROTOCOL_NAME);
        safeResponse.addProperty("protocolVersion", PROTOCOL_VERSION);
        safeResponse.addProperty("schema", SCHEMA_NAME);
        safeResponse.addProperty("schemaVersion", SCHEMA_VERSION);
        safeResponse.addProperty("readOnly", true);
        safeResponse.addProperty("requestId", requestId == null ? newRequestId() : requestId);
        return safeResponse;
    }

    static String newRequestId() {
        return UUID.randomUUID().toString();
    }

    static String readRequestLine(BufferedReader reader) throws IOException {
        StringBuilder line = new StringBuilder();
        int value;
        while ((value = reader.read()) != -1) {
            if (value == '\n') {
                break;
            }
            if (line.length() >= MAX_REQUEST_BYTES) {
                throw new RequestException("request_too_large", "request exceeds " + MAX_REQUEST_BYTES + " bytes");
            }
            line.append((char) value);
        }
        if (value == -1 && line.isEmpty()) {
            return null;
        }
        if (!line.isEmpty() && line.charAt(line.length() - 1) == '\r') {
            line.deleteCharAt(line.length() - 1);
        }
        if (line.toString().getBytes(StandardCharsets.UTF_8).length > MAX_REQUEST_BYTES) {
            throw new RequestException("request_too_large", "request exceeds " + MAX_REQUEST_BYTES + " bytes");
        }
        return line.toString();
    }

    static JsonObject parseRequest(String line) {
        if (line == null || line.isBlank()) {
            throw new RequestException("invalid_request", "request must contain one JSON object line");
        }
        final JsonElement root;
        try {
            root = JsonParser.parseString(line);
        } catch (JsonParseException | IllegalStateException e) {
            throw new RequestException("invalid_json", "request is not valid JSON");
        }
        if (!root.isJsonObject()) {
            throw new RequestException("invalid_request", "request must be a JSON object");
        }
        JsonObject request = root.getAsJsonObject();
        command(request);
        if (request.has("requestId")) {
            requestId(request);
        }
        validateBoolean(request, "diagnostic");
        validateBoolean(request, "testMode");
        return request;
    }

    static String command(JsonObject request) {
        JsonElement element = request.get("cmd");
        if (element == null || !element.isJsonPrimitive() || !element.getAsJsonPrimitive().isString()) {
            throw new RequestException("invalid_command", "cmd must be a non-empty string");
        }
        String command = element.getAsString();
        if (command.isBlank() || command.length() > MAX_COMMAND_LENGTH || !command.equals(command.trim())) {
            throw new RequestException("invalid_command", "cmd must be a trimmed string of at most " + MAX_COMMAND_LENGTH + " characters");
        }
        return command;
    }

    static String requestId(JsonObject request) {
        JsonElement element = request.get("requestId");
        if (element == null) {
            return newRequestId();
        }
        if (!element.isJsonPrimitive() || !element.getAsJsonPrimitive().isString()) {
            throw new RequestException("invalid_request_id", "requestId must be a non-empty string");
        }
        String requestId = element.getAsString();
        if (requestId.isBlank() || requestId.length() > MAX_REQUEST_ID_LENGTH || !requestId.equals(requestId.trim())) {
            throw new RequestException("invalid_request_id", "requestId must be a trimmed string of at most " + MAX_REQUEST_ID_LENGTH + " characters");
        }
        return requestId;
    }

    private static void validateBoolean(JsonObject request, String name) {
        JsonElement element = request.get(name);
        if (element != null && (!element.isJsonPrimitive() || !element.getAsJsonPrimitive().isBoolean())) {
            throw new RequestException("invalid_field_type", name + " must be a boolean when supplied");
        }
    }

    static void markError(JsonObject response, Throwable throwable) {
        response.addProperty("ok", false);
        response.addProperty("errorCode", "status_provider_failed");
        response.addProperty("error", message(throwable));
    }

    static JsonObject callJson(String responseName, String className, String methodName) {
        return callJson(responseName, className, methodName, new Class<?>[0]);
    }

    static JsonObject callJson(
        String responseName,
        String className,
        String methodName,
        Class<?>[] parameterTypes,
        Object... args
    ) {
        JsonObject response = ok();
        try {
            response.add(responseName, JsonParser.parseString(invokeString(className, methodName, parameterTypes, args)).getAsJsonObject());
        } catch (Throwable t) {
            markError(response, t);
        }
        return response;
    }

    static String invokeString(String className, String methodName, Class<?>[] parameterTypes, Object... args)
        throws ReflectiveOperationException {
        Class<?> targetClass = Class.forName(className);
        Method method = targetClass.getMethod(methodName, parameterTypes);
        return (String) method.invoke(null, args);
    }

    static int intValue(JsonObject request, String name, int defaultValue) {
        return request.has(name) ? request.get(name).getAsInt() : defaultValue;
    }

    static long longValue(JsonObject request, String name, long defaultValue) {
        return request.has(name) ? request.get(name).getAsLong() : defaultValue;
    }

    static float floatValue(JsonObject request, String name, float defaultValue) {
        return request.has(name) ? request.get(name).getAsFloat() : defaultValue;
    }

    static double doubleValue(JsonObject request, String name, double defaultValue) {
        return request.has(name) ? request.get(name).getAsDouble() : defaultValue;
    }

    static boolean boolValue(JsonObject request, String name, boolean defaultValue) {
        return request.has(name) ? request.get(name).getAsBoolean() : defaultValue;
    }

    static String stringValue(JsonObject request, String name, String defaultValue) {
        return request.has(name) ? request.get(name).getAsString() : defaultValue;
    }

    static boolean hasAll(JsonObject request, String... names) {
        for (String name : names) {
            if (!request.has(name)) {
                return false;
            }
        }
        return true;
    }

    private static String message(Throwable throwable) {
        Throwable cause = throwable instanceof InvocationTargetException invocation && invocation.getCause() != null
            ? invocation.getCause()
            : throwable;
        String raw = cause.getMessage() == null ? cause.getClass().getSimpleName() : cause.getMessage();
        return cleanMessage(raw);
    }

    private static String cleanCode(String code) {
        if (code == null || code.isBlank()) {
            return "bridge_error";
        }
        return code.replaceAll("[^A-Za-z0-9_.-]", "_");
    }

    private static String cleanMessage(String message) {
        String clean = message == null || message.isBlank() ? "unknown error" : message;
        clean = clean.replaceAll("[\\p{Cntrl}&&[^\\r\\n\\t]]", " ").trim();
        if (clean.length() <= MAX_ERROR_MESSAGE_LENGTH) {
            return clean;
        }
        return clean.substring(0, MAX_ERROR_MESSAGE_LENGTH) + "...";
    }

    static final class RequestException extends RuntimeException {
        private final String code;

        RequestException(String code, String message) {
            super(message);
            this.code = code;
        }

        String code() {
            return code;
        }
    }
}
