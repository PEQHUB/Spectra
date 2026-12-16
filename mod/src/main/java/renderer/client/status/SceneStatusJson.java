package renderer.client.status;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

public final class SceneStatusJson {
    private static final Gson GSON = new Gson();

    private SceneStatusJson() {
    }

    public static String status(Input input) {
        JsonObject root = new JsonObject();
        root.addProperty("contractVersion", 1);
        root.addProperty("sceneAvailable", input.sceneAvailable());
        root.addProperty("sceneFrameIndex", input.sceneFrameIndex());
        root.addProperty("updatedMillis", input.updatedMillis());
        root.addProperty("lastError", input.lastError());

        JsonObject cameraFrame = new JsonObject();
        cameraFrame.addProperty("available", input.sceneAvailable());
        JsonObject position = new JsonObject();
        position.addProperty("x", input.cameraX());
        position.addProperty("y", input.cameraY());
        position.addProperty("z", input.cameraZ());
        cameraFrame.add("position", position);
        JsonObject orientation = new JsonObject();
        orientation.addProperty("yawDegrees", input.cameraYaw());
        orientation.addProperty("pitchDegrees", input.cameraPitch());
        orientation.addProperty("rollDegrees", input.cameraRoll());
        cameraFrame.add("orientation", orientation);
        JsonObject projection = new JsonObject();
        projection.addProperty("aspectRatio", input.cameraAspectRatio());
        projection.addProperty("source", "minecraft-window");
        cameraFrame.add("projection", projection);
        JsonObject exposure = new JsonObject();
        exposure.addProperty("mode", "not-yet-owned");
        cameraFrame.add("exposure", exposure);
        root.add("cameraFrame", cameraFrame);

        JsonObject worldFrame = new JsonObject();
        worldFrame.addProperty("available", input.sceneAvailable());
        worldFrame.addProperty("dimension", input.sceneDimension());
        worldFrame.addProperty("timeOfDay", input.sceneWorldDayTime());
        worldFrame.addProperty("gameTime", input.sceneWorldGameTime());
        worldFrame.addProperty("weather", input.sceneWeather());
        worldFrame.addProperty("skyLight", "not-yet-owned");
        root.add("worldFrame", worldFrame);

        JsonObject ingest = new JsonObject();
        ingest.addProperty("chunkSnapshots", 0);
        ingest.addProperty("materialCount", 0);
        ingest.addProperty("emissiveCount", 0);
        ingest.addProperty("nativeIngested", false);
        ingest.addProperty("lastSceneUpdateError", input.lastError());
        root.add("ingest", ingest);
        return GSON.toJson(root);
    }

    public record Input(
        boolean sceneAvailable,
        long sceneFrameIndex,
        long updatedMillis,
        String lastError,
        double cameraX,
        double cameraY,
        double cameraZ,
        float cameraYaw,
        float cameraPitch,
        float cameraRoll,
        float cameraAspectRatio,
        String sceneDimension,
        long sceneWorldDayTime,
        long sceneWorldGameTime,
        String sceneWeather) {
    }
}
