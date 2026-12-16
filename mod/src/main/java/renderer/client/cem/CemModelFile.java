package renderer.client.cem;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * A custom entity model as a .jem file gives it (OptiFineDoc cem_model.txt,
 * cem_part.txt): its texture size and its parts, each with boxes,
 * submodels and animations. Part models a part loads from a .jpm file are
 * read in, their own fields giving way to the part's. A malformed file
 * throws IllegalArgumentException.
 */
final class CemModelFile {
    // Box faces, in the order Box.faces holds their UVs.
    static final int DOWN = 0;
    static final int UP = 1;
    static final int NORTH = 2;
    static final int SOUTH = 3;
    static final int WEST = 4;
    static final int EAST = 5;

    record Box(float[] coordinates, float[] textureOffset, float[][] faces, float[] grow) {
    }

    static final class Part {
        String part;
        String id = "";
        boolean attach;
        float scale = 1.0f;
        String invertAxis = "";
        float[] translate;
        float[] rotate;
        String mirrorTexture = "";
        int[] textureSize;
        boolean texture;
        final List<Box> boxes = new ArrayList<>();
        final List<Part> submodels = new ArrayList<>();
        // In the file's order: maps, then their entries, run in turn.
        final List<Map.Entry<String, String>> animations = new ArrayList<>();
    }

    final int[] textureSize;
    final boolean texture;
    final List<Part> parts = new ArrayList<>();
    // Part models (.jpm) a part named that no pack has.
    int missingPartModels;

    private CemModelFile(int[] textureSize, boolean texture) {
        this.textureSize = textureSize;
        this.texture = texture;
    }

    /** jpm: a part model file's contents by the name a part gives it; null when no pack has it. */
    static CemModelFile parse(JsonObject jem, Function<String, JsonObject> jpm) {
        CemModelFile file = new CemModelFile(ints(jem.get("textureSize"), 2), jem.has("texture"));
        JsonArray models = array(jem, "models");
        if (models == null) {
            throw new IllegalArgumentException("no models");
        }
        for (JsonElement element : models) {
            if (!element.isJsonObject()) {
                throw new IllegalArgumentException("a model is not an object");
            }
            JsonObject model = element.getAsJsonObject();
            Part part = new Part();
            if (model.has("model")) {
                JsonObject loaded = jpm.apply(model.get("model").getAsString());
                if (loaded == null) {
                    file.missingPartModels++;
                } else {
                    readPart(loaded, part);
                }
            }
            readPart(model, part);
            part.part = model.has("part") ? model.get("part").getAsString() : null;
            part.attach = model.has("attach") && model.get("attach").getAsBoolean();
            if (model.has("scale")) {
                part.scale = number(model.get("scale"));
            }
            file.parts.add(part);
        }
        return file;
    }

    // A part model's fields, over what the part already holds.
    private static void readPart(JsonObject json, Part part) {
        if (json.has("id")) part.id = json.get("id").getAsString();
        if (json.has("invertAxis")) part.invertAxis = json.get("invertAxis").getAsString();
        if (json.has("translate")) part.translate = floats(json.get("translate"), 3);
        if (json.has("rotate")) part.rotate = floats(json.get("rotate"), 3);
        if (json.has("mirrorTexture")) part.mirrorTexture = json.get("mirrorTexture").getAsString();
        if (json.has("textureSize")) part.textureSize = ints(json.get("textureSize"), 2);
        if (json.has("texture")) part.texture = true;
        JsonArray boxes = array(json, "boxes");
        if (boxes != null) {
            part.boxes.clear();
            for (JsonElement box : boxes) {
                part.boxes.add(box(box.getAsJsonObject()));
            }
        }
        List<JsonObject> children = new ArrayList<>();
        if (json.has("submodel") && json.get("submodel").isJsonObject()) {
            children.add(json.getAsJsonObject("submodel"));
        }
        JsonArray submodels = array(json, "submodels");
        if (submodels != null) {
            for (JsonElement submodel : submodels) {
                children.add(submodel.getAsJsonObject());
            }
        }
        if (!children.isEmpty()) {
            part.submodels.clear();
            for (JsonObject child : children) {
                Part sub = new Part();
                readPart(child, sub);
                part.submodels.add(sub);
            }
        }
        JsonArray animations = array(json, "animations");
        if (animations != null) {
            part.animations.clear();
            for (JsonElement map : animations) {
                for (Map.Entry<String, JsonElement> entry : map.getAsJsonObject().entrySet()) {
                    part.animations.add(Map.entry(entry.getKey(), entry.getValue().getAsString()));
                }
            }
        }
    }

    private static Box box(JsonObject json) {
        float[] coordinates = floats(json.get("coordinates"), 6);
        if (coordinates == null) {
            throw new IllegalArgumentException("a box has no coordinates");
        }
        float[] textureOffset = json.has("textureOffset") ? floats(json.get("textureOffset"), 2) : null;
        float[][] faces = new float[6][];
        faces[DOWN] = face(json, "uvDown", null);
        faces[UP] = face(json, "uvUp", null);
        faces[NORTH] = face(json, "uvNorth", "uvFront");
        faces[SOUTH] = face(json, "uvSouth", "uvBack");
        faces[WEST] = face(json, "uvWest", "uvLeft");
        faces[EAST] = face(json, "uvEast", "uvRight");
        float[] grow = new float[3];
        if (json.has("sizesAdd")) {
            float[] sizes = floats(json.get("sizesAdd"), 3);
            if (sizes != null) {
                grow = sizes;
            }
        } else if (json.has("sizeAdd")) {
            float size = number(json.get("sizeAdd"));
            grow = new float[] {size, size, size};
        }
        return new Box(coordinates, textureOffset, faces, grow);
    }

    private static float[] face(JsonObject json, String name, String alias) {
        JsonElement value = json.has(name) ? json.get(name) : alias != null ? json.get(alias) : null;
        return value == null ? null : floats(value, 4);
    }

    private static JsonArray array(JsonObject json, String name) {
        JsonElement value = json.get(name);
        return value != null && value.isJsonArray() ? value.getAsJsonArray() : null;
    }

    // A model's number: finite and within 10^4 (pixels, degrees, a scale),
    // or the file is refused, before a box or pose could carry it into the
    // frame's geometry.
    private static float number(JsonElement value) {
        float number = value.getAsFloat();
        if (!Float.isFinite(number) || Math.abs(number) > 1.0e4f) {
            throw new IllegalArgumentException("a number out of range: " + value);
        }
        return number;
    }

    private static float[] floats(JsonElement value, int count) {
        if (value == null || !value.isJsonArray() || value.getAsJsonArray().size() != count) {
            return null;
        }
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            out[i] = number(value.getAsJsonArray().get(i));
        }
        return out;
    }

    private static int[] ints(JsonElement value, int count) {
        float[] values = floats(value, count);
        if (values == null) {
            return null;
        }
        int[] out = new int[count];
        for (int i = 0; i < count; i++) {
            out[i] = Math.round(values[i]);
            if (out[i] <= 0) {
                // Only texture sizes are read as integers; UVs divide by them.
                throw new IllegalArgumentException("a texture size of " + out[i]);
            }
        }
        return out;
    }
}
