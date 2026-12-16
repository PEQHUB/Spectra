package renderer.bridge;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;

public final class StatusBridgeServer {

    public static final int PORT = 19846;
    private static final long CLIENT_THREAD_TIMEOUT_SECONDS = 5L;
    private static final int REQUEST_READ_TIMEOUT_MILLIS = 5_000;
    private static final Gson PRETTY_GSON = new GsonBuilder().setPrettyPrinting().create();
    private static final AtomicBoolean RUNNING = new AtomicBoolean(false);
    private static final List<String> CLIENT_THREAD_COMMANDS = List.of(
        "status",
        "lifecycleStatus",
        "sceneStatus",
        "sceneStateStatus",
        "rendererStatus",
        "chunkPipelineStatus",
        "renderer.diag.captureStatus"
    );
    private static final List<String> READ_ONLY_COMMANDS = List.of(
        "ping",
        "schema",
        "status",
        "lifecycleStatus",
        "sceneStatus",
        "sceneStateStatus",
        "rendererStatus",
        "chunkPipelineStatus",
        "renderer.diag.captureStatus"
    );
    private static Thread serverThread;

    private StatusBridgeServer() {
    }

    public static void start() {
        if (!RUNNING.compareAndSet(false, true)) {
            return;
        }
        serverThread = new Thread(StatusBridgeServer::serverLoop, "Native Renderer-Bridge");
        serverThread.setDaemon(true);
        serverThread.start();
    }

    private static void serverLoop() {
        try (ServerSocket server = new ServerSocket(PORT, 50, InetAddress.getLoopbackAddress())) {
            while (RUNNING.get()) {
                Socket socket = server.accept();
                socket.setSoTimeout(REQUEST_READ_TIMEOUT_MILLIS);
                Thread handler = new Thread(() -> handleClient(socket), "Native Renderer-Bridge-Client");
                handler.setDaemon(true);
                handler.start();
            }
        } catch (IOException e) {
            StatusBridgeMod.LOGGER.error("Native Renderer bridge stopped", e);
        }
    }

    private static void handleClient(Socket socket) {
        try (socket;
            BufferedReader reader = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
            BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8))) {
            String requestId = BridgeJson.newRequestId();
            String command = null;
            JsonObject response;
            try {
                JsonObject request = BridgeJson.parseRequest(BridgeJson.readRequestLine(reader));
                requestId = BridgeJson.requestId(request);
                command = BridgeJson.command(request);
                response = dispatch(request);
            } catch (BridgeJson.RequestException e) {
                response = BridgeJson.error(e.code(), e.getMessage());
            } catch (IOException e) {
                response = BridgeJson.errorFromThrowable("transport_read_failed", e);
            } catch (Throwable t) {
                response = BridgeJson.errorFromThrowable("request_failed", t);
            }
            if (command != null) {
                response.addProperty("command", command);
            }
            writer.write(PRETTY_GSON.toJson(BridgeJson.withEnvelope(response, requestId)));
            writer.write("\n");
        } catch (IOException e) {
            StatusBridgeMod.LOGGER.warn("Native Renderer bridge client failed", e);
        }
    }

    private static JsonObject dispatch(JsonObject request) {
        String cmd = BridgeJson.command(request);
        if ("ping".equals(cmd)) {
            return ping();
        }
        if ("schema".equals(cmd)) {
            return schema();
        }
        if (!READ_ONLY_COMMANDS.contains(cmd)) {
            return BridgeJson.error("unknown_command", "unknown command: " + cmd);
        }
        return onClientThread(() -> dispatchClient(cmd, request));
    }

    private static JsonObject dispatchClient(String cmd, JsonObject request) {
        return switch (cmd) {
            case "status" -> status();
            case "lifecycleStatus" -> lifecycleStatus();
            case "sceneStatus" -> sceneStatus();
            case "sceneStateStatus" -> sceneStateStatus();
            case "rendererStatus" -> rendererStatus();
            case "chunkPipelineStatus" -> chunkPipelineStatus();
            case "renderer.diag.captureStatus" -> StatusBridgeDiagnostics.captureStatus(request);
            default -> BridgeJson.error("unknown_command", "unknown command: " + cmd);
        };
    }

    private static JsonObject onClientThread(BridgeCall call) {
        Minecraft client = Minecraft.getInstance();
        if (client.isSameThread()) {
            return call.run();
        }
        CompletableFuture<JsonObject> future = new CompletableFuture<>();
        client.execute(() -> {
            try {
                future.complete(call.run());
            } catch (Throwable t) {
                future.complete(BridgeJson.errorFromThrowable("client_thread_call_failed", t));
            }
        });
        try {
            return future.get(CLIENT_THREAD_TIMEOUT_SECONDS, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            return BridgeJson.error("client_thread_timeout", "client-thread status read exceeded " + CLIENT_THREAD_TIMEOUT_SECONDS + " seconds");
        } catch (Throwable t) {
            return BridgeJson.errorFromThrowable("client_thread_dispatch_failed", t);
        }
    }

    private static JsonObject ping() {
        JsonObject response = BridgeJson.ok();
        response.addProperty("pong", true);
        response.addProperty("port", PORT);
        response.addProperty("readOnly", true);
        return response;
    }

    private static JsonObject schema() {
        JsonObject response = BridgeJson.ok();
        response.addProperty("readOnly", true);
        response.addProperty("oneRequestPerConnection", true);
        response.addProperty("requestIdField", "requestId");
        response.addProperty("requestIdGeneratedWhenMissing", true);
        response.addProperty("maxRequestBytes", BridgeJson.MAX_REQUEST_BYTES);
        response.addProperty("errorFields", "errorCode,error");

        JsonArray commands = new JsonArray();
        for (String command : READ_ONLY_COMMANDS) {
            addCommandSchema(commands, command, CLIENT_THREAD_COMMANDS.contains(command), "renderer.diag.captureStatus".equals(command));
        }
        response.add("commands", commands);
        return response;
    }

    private static void addCommandSchema(JsonArray commands, String command, boolean clientThread, boolean diagnosticOnly) {
        JsonObject entry = new JsonObject();
        entry.addProperty("name", command);
        entry.addProperty("readOnly", true);
        entry.addProperty("clientThread", clientThread);
        entry.addProperty("diagnosticOnly", diagnosticOnly);
        commands.add(entry);
    }

    private static JsonObject status() {
        Minecraft client = Minecraft.getInstance();
        JsonObject response = BridgeJson.ok();
        response.addProperty("inGame", client.level != null);
        response.addProperty("hasPlayer", client.player != null);
        response.addProperty("screen", currentScreenName(client));
        response.addProperty("gameDir", client.gameDirectory.getAbsolutePath());
        return response;
    }

    private static JsonObject rendererStatus() {
        return nativeStatus("renderer", "safeStatusJson");
    }

    private static JsonObject chunkPipelineStatus() {
        return nativeStatus("chunkPipelineStatus", "safeChunkPipelineStatusJson");
    }

    private static JsonObject sceneStateStatus() {
        return clientStatus("sceneStateStatus", "sceneStateStatusJson");
    }

    private static JsonObject nativeStatus(String responseName, String methodName) {
        return BridgeJson.callJson(responseName, BridgeJson.NATIVE_CLASS, methodName);
    }

    private static JsonObject clientStatus(String responseName, String methodName) {
        return BridgeJson.callJson(responseName, BridgeJson.CLIENT_CLASS, methodName);
    }

    private static JsonObject lifecycleStatus() {
        return clientStatus("lifecycle", "lifecycleStatusJson");
    }

    private static JsonObject sceneStatus() {
        return clientStatus("scene", "sceneStatusJson");
    }

    // 26.4 keeps the open screen on the Gui (Minecraft.gui.screen()); the old
    // Minecraft.getScreen and its field are gone.
    private static String currentScreenName(Minecraft client) {
        Screen screen = client.gui.screen();
        return screen == null ? "InGame" : screen.getClass().getName();
    }

    @FunctionalInterface
    private interface BridgeCall {
        JsonObject run();
    }
}
