package renderer.client.cem;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.Reader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import net.minecraft.client.model.Model;
import net.minecraft.client.model.geom.ModelLayerLocation;
import net.minecraft.client.model.geom.ModelPart;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.world.entity.Entity;
import renderer.client.RendererClient;
import renderer.mixin.ModelPartAccessor;

/**
 * OptiFine's custom entity models (OptiFineDoc cem_model.txt, cem_part.txt,
 * cem_animation.txt), applied as Entity Model Features applies them: when
 * Minecraft bakes an entity model layer that a pack gives a .jem for, each
 * of the model's parts becomes a child of the part Minecraft has under its
 * name, which it replaces (its own boxes go, and its children OptiFine does
 * not name are hidden) unless it attaches; and after Minecraft poses the
 * model for a frame, the model's animations run for the entity drawn,
 * setting the parts' translations, rotations, scales and visibility.
 * Packs draw their entity textures for their own models, so without these
 * a pack's mobs show scrambled textures on Minecraft's boxes.
 *
 * What a model asks that is not supported is left out and counted in the
 * reload's log line: textures a model names (the entity's own is used), a
 * part model file no pack has, names no part answers to, and alternative
 * models (models.N); a variant rule with a condition other than the block
 * the entity stands on never matches.
 */
public final class CemModels {
    private record Rule(int index, Set<String> blocks, boolean unsupported) {
    }

    private record Loaded(CemModelFile file, List<Rule> rules) {
    }

    private static volatile Map<String, Loaded> models = Map.of();
    private static final Map<String, CemContext.Name> BUILTINS = new HashMap<>();
    private static long frame;

    static {
        for (CemContext.Name name : CemContext.Name.values()) {
            BUILTINS.put(name.key, name);
        }
    }

    private CemModels() {}

    /** A resource reload's preparation, before any layer is baked: every pack's models. */
    public static void load(ResourceManager manager) {
        Map<String, Loaded> loaded = new HashMap<>();
        int failed = 0;
        int missingPartModels = 0;
        int rules = 0;
        int unsupportedRules = 0;
        Map<Identifier, Resource> files =
            new TreeMap<>(manager.listResources("optifine/cem", id -> id.getPath().endsWith(".jem")));
        for (Map.Entry<Identifier, Resource> entry : files.entrySet()) {
            Identifier id = entry.getKey();
            String path = id.getPath();
            String folder = path.substring(0, path.lastIndexOf('/') + 1);
            String name = path.substring(folder.length(), path.length() - ".jem".length());
            try (Reader reader = entry.getValue().openAsReader()) {
                JsonObject json = JsonParser.parseReader(reader).getAsJsonObject();
                CemModelFile file = CemModelFile.parse(json, model -> partModel(manager, id.getNamespace(), folder, model));
                missingPartModels += file.missingPartModels;
                List<Rule> variantRules = rules(manager, Identifier.fromNamespaceAndPath(
                    id.getNamespace(), folder + name + ".properties"));
                rules += variantRules.size();
                unsupportedRules += (int) variantRules.stream().filter(Rule::unsupported).count();
                loaded.putIfAbsent(name, new Loaded(file, variantRules));
            } catch (Exception failure) {
                failed++;
            }
        }
        models = loaded;
        RendererClient.LOGGER.info(
            "Custom entity models: {} read, {} unreadable, {} part model files missing, {} variant rules ({} with "
                + "conditions not supported)",
            loaded.size(), failed, missingPartModels, rules, unsupportedRules);
    }

    // A part model file a part names (cem_part.txt: "name" in the model's
    // folder, "./" from it, "~/" from optifine/, "folder/name" from
    // assets/minecraft/, "mod:folder/name"); null when no pack has it.
    private static JsonObject partModel(ResourceManager manager, String namespace, String folder, String model) {
        String file = model.endsWith(".jpm") ? model : model + ".jpm";
        Identifier id;
        if (file.contains(":")) {
            id = Identifier.tryParse(file);
        } else if (file.startsWith("./")) {
            id = Identifier.tryBuild(namespace, folder + file.substring(2));
        } else if (file.startsWith("~/")) {
            id = Identifier.tryBuild(namespace, "optifine/" + file.substring(2));
        } else if (file.contains("/")) {
            id = Identifier.tryBuild("minecraft", file);
        } else {
            id = Identifier.tryBuild(namespace, folder + file);
        }
        if (id == null) {
            return null;
        }
        Optional<Resource> resource = manager.getResource(id);
        if (resource.isEmpty()) {
            return null;
        }
        try (Reader reader = resource.get().openAsReader()) {
            return JsonParser.parseReader(reader).getAsJsonObject();
        } catch (Exception failure) {
            return null;
        }
    }

    // The model's variant rules (random_entities.properties, as models.N):
    // a rule matches where each of its conditions does; this one reads the
    // block the entity stands on (blocks.N).
    private static List<Rule> rules(ResourceManager manager, Identifier id) {
        Optional<Resource> resource = manager.getResource(id);
        if (resource.isEmpty()) {
            return List.of();
        }
        Properties properties = new Properties();
        try (Reader reader = resource.get().openAsReader()) {
            properties.load(reader);
        } catch (Exception failure) {
            return List.of();
        }
        Map<Integer, Set<String>> blocks = new TreeMap<>();
        Set<Integer> indices = new HashSet<>();
        Set<Integer> unsupported = new HashSet<>();
        for (String key : properties.stringPropertyNames()) {
            String[] parts = key.split("\\.");
            if (parts.length < 2) {
                continue;
            }
            int index;
            try {
                index = Integer.parseInt(parts[1]);
            } catch (NumberFormatException failure) {
                continue;
            }
            indices.add(index);
            if (parts[0].equals("blocks") && parts.length == 2) {
                Set<String> names = new HashSet<>();
                for (String block : properties.getProperty(key).trim().split("\\s+")) {
                    Identifier blockId = Identifier.tryParse(block.toLowerCase(Locale.ROOT));
                    if (blockId != null) {
                        names.add(blockId.toString());
                    }
                }
                blocks.put(index, names);
            } else if (!parts[0].equals("models") && !parts[0].equals("weights")) {
                unsupported.add(index);
            }
        }
        List<Rule> rules = new ArrayList<>();
        for (int index : new TreeSet<>(indices)) {
            rules.add(new Rule(index, blocks.getOrDefault(index, Set.of()), unsupported.contains(index)));
        }
        return rules;
    }

    // OptiFine's name for a layer's model (cem_model.txt): the layer's model,
    // with its layer when that is not "main".
    static String modelName(ModelLayerLocation layer) {
        String model = layer.model().getPath();
        String part = layer.layer();
        // Boats are "boat/<wood>" and "chest_boat/<wood>": OptiFine's
        // "<wood>_boat" and "<wood>_chest_boat", bamboo's its raft.
        int slash = model.indexOf('/');
        if (slash > 0) {
            String family = model.substring(0, slash);
            String variant = model.substring(slash + 1);
            model = variant.equals("bamboo") ? family.replace("boat", "raft") : variant + "_" + family;
        }
        switch (model) {
            case "pufferfish_big", "pufferfish_medium", "pufferfish_small" -> model = "puffer_fish" + model.substring(10);
            case "tropical_fish_small" -> model = part.equals("pattern") ? "tropical_fish_pattern_a" : "tropical_fish_a";
            case "tropical_fish_large" -> model = part.equals("pattern") ? "tropical_fish_pattern_b" : "tropical_fish_b";
            case "ender_dragon" -> model = "dragon";
            case "leash_knot" -> model = "lead_knot";
            default -> {
            }
        }
        if (model.startsWith("tropical_fish") || part.equals("main")) {
            return model;
        }
        if (model.equals("creeper") && part.equals("armor")) {
            return "creeper_charge";
        }
        return model + "_" + part;
    }

    /** EntityModelSet.bakeLayer: the layer's parts with the model a pack gives it. */
    public static ModelPart bake(ModelLayerLocation layer, ModelPart vanilla) {
        String name = modelName(layer);
        Map<String, Loaded> current = models;
        Loaded loaded = null;
        for (String model = name; model != null && loaded == null; model = fallback(model)) {
            loaded = current.get(model);
        }
        if (loaded == null) {
            return vanilla;
        }
        try {
            Builder builder = new Builder(name, loaded, vanilla);
            ModelPart root = builder.build();
            Animation animation = builder.animation(name);
            if (animation.steps > 0 || !loaded.rules.isEmpty()) {
                ((CemAnimatedPart) (Object) root).renderer$setCemAnimation(animation);
            }
            if (builder.unresolved > 0 || builder.unsupported > 0) {
                RendererClient.LOGGER.info("Custom entity model {}: {} names no part answers to, {} parts or "
                    + "animations not supported", name, builder.unresolved, builder.unsupported);
            }
            return root;
        } catch (RuntimeException failure) {
            RendererClient.LOGGER.warn("Custom entity model {} not applied", name, failure);
            return vanilla;
        }
    }

    // The model OptiFine falls back to where a pack has none for this one
    // (cem_model.txt: "<fallback to ...>"): a baby to its adult but where
    // the doc says "<no fallback>", and the variants listed; null for none.
    // Its parts keep the names of the layer's own model.
    static String fallback(String model) {
        switch (model) {
            case "breeze_wind_charge": return "wind_charge";
            case "parrot_shoulder": return "parrot";
            case "salmon_large", "salmon_small": return "salmon";
            case "spectral_arrow": return "arrow";
            case "trident_hand": return "trident";
            case "cat_collar": return "cat";
            case "wolf_collar": return "wolf";
            case "chest_minecart", "command_block_minecart", "furnace_minecart", "hopper_minecart", "tnt_minecart",
                "spawner_minecart": return "minecart";
            case "enchanting_book", "lectern_book": return "book";
            case "enchanting_screen_book": return "enchanting_book";
            case "armor_stand_small": return "armor_stand";
            default: break;
        }
        if (model.endsWith("_chest_boat")) {
            return "chest_boat";
        }
        if (model.endsWith("_boat") && !model.equals("chest_boat")) {
            return "boat";
        }
        int baby = model.indexOf("_baby");
        if (baby < 0) {
            return null;
        }
        String adult = model.substring(0, baby);
        for (String none : new String[] {"donkey", "horse", "mule", "nautilus", "skeleton_horse", "zombie_horse"}) {
            if (adult.equals(none)) {
                return null;
            }
        }
        return adult + model.substring(baby + "_baby".length());
    }

    /** Once a frame, on the render thread, before entities are drawn. */
    public static void beginFrame() {
        CemContext.beginFrame();
        if (++frame % 600 == 0) {
            ENTITY_VARS.values().removeIf(vars -> vars.frame < frame - 600);
        }
        // Names are numbered as models are baked, which a reload's preparation
        // may do on its own threads; a model is drawn only from the frame after
        // its reload is applied, so the frame's count covers every model drawn.
        synchronized (CemModels.class) {
            frameSlots = VAR_SLOTS.size();
        }
    }

    private static final CemContext RENDER_THREAD_CONTEXT = new CemContext();

    /**
     * Render-thread animation for vanilla's ModelFeatureRenderer (outlines,
     * enchantment glints and VanillaOverPass fallback layers).
     */
    public static void animateOnRenderThread(Model<?> model, Object state) {
        animate(model, state, RENDER_THREAD_CONTEXT);
    }

    /**
     * After Model.setupAnim(state): the model's animations for the entity
     * drawn, with the drawing thread's context. Each entity's models are
     * drawn on one thread in a frame.
     */
    public static void animate(Model<?> model, Object state, CemContext context) {
        if (!(((CemAnimatedPart) (Object) model.root()).renderer$cemAnimation() instanceof Animation animation)
            || !(state instanceof EntityRenderState renderState)) {
            return;
        }
        Entity entity = ((CemEntityHolder) renderState).renderer$cemEntity();
        float partialTick = ((CemEntityHolder) renderState).renderer$cemPartialTick();
        try {
            context.load(renderState, entity, partialTick,
                (animation.reads & RULE_INDEX) != 0 ? animation.ruleIndex(entity) : 0, animation.reads);
            animation.program.run(context.values, entityVars(entity == null ? Integer.MIN_VALUE : entity.getId()));
        } catch (RuntimeException failure) {
            animation.failures++;
        }
    }

    // An entity's own variables (cem_animation.txt: "attached to the
    // rendered entity"), one store for every model drawn for it, as a
    // pig's model and its saddle's share var.position; the frame it was last
    // drawn in.
    private static final class Vars {
        float[] values = new float[0];
        long frame;
    }

    // Every model's var./varb. names, numbered once for all of them, and how
    // many there were when the frame began.
    private static final Map<String, Integer> VAR_SLOTS = new HashMap<>();
    private static int frameSlots;
    // Looked up from every thread drawing entities, each entity from one.
    private static final Map<Integer, Vars> ENTITY_VARS = new ConcurrentHashMap<>();

    static synchronized int varSlot(String name) {
        return VAR_SLOTS.computeIfAbsent(name, key -> VAR_SLOTS.size());
    }

    // The entity's variables, grown to every name numbered so far.
    private static float[] entityVars(int entity) {
        Vars vars = ENTITY_VARS.get(entity);
        if (vars == null) {
            vars = ENTITY_VARS.computeIfAbsent(entity, key -> new Vars());
        }
        if (vars.values.length < frameSlots) {
            vars.values = Arrays.copyOf(vars.values, frameSlots);
        }
        vars.frame = frame;
        return vars.values;
    }

    private static final long RULE_INDEX = CemContext.bits(CemContext.Name.RULE_INDEX);

    private static final class Animation {
        final CemCompiler.Program program;
        final int steps;
        final List<Rule> rules;
        // The CemContext names its animations read (CemContext.load).
        final long reads;
        long failures;

        Animation(CemCompiler.Program program, int steps, List<Rule> rules, long reads) {
            this.program = program;
            this.steps = steps;
            this.rules = rules;
            this.reads = reads;
        }

        int ruleIndex(Entity entity) {
            if (rules.isEmpty() || entity == null) {
                return 0;
            }
            String standingOn = null;
            for (Rule rule : rules) {
                if (rule.unsupported) {
                    continue;
                }
                if (!rule.blocks.isEmpty()) {
                    if (standingOn == null) {
                        standingOn = BuiltInRegistries.BLOCK.getKey(entity.getBlockStateOn().getBlock()).toString();
                    }
                    if (!rule.blocks.contains(standingOn)) {
                        continue;
                    }
                }
                return rule.index;
            }
            return 0;
        }
    }

    // A box: by its texture offset, as Minecraft lays a box's faces out,
    // or by a UV rectangle per face (EMFModelPartCustom.EMFCube), the
    // faces it gives and no others.
    static ModelPart.Cube cube(
        CemModelFile.Box box, int[] textureSize, boolean ix, boolean iy, boolean iz, boolean mirror) {
        float[] c = box.coordinates();
        float x = ix ? -c[0] - c[3] : c[0];
        float y = iy ? -c[1] - c[4] : c[1];
        float z = iz ? -c[2] - c[5] : c[2];
        float[] g = box.grow();
        float tw = textureSize[0];
        float th = textureSize[1];
        if (box.textureOffset() != null) {
            return new ModelPart.Cube((int) box.textureOffset()[0], (int) box.textureOffset()[1],
                x, y, z, c[3], c[4], c[5], g[0], g[1], g[2], mirror, tw, th, EnumSet.allOf(Direction.class));
        }
        float[][] faces = box.faces();
        int present = 0;
        for (float[] face : faces) {
            present += face != null ? 1 : 0;
        }
        if (present == 0) {
            return null;
        }
        Set<Direction> visible = EnumSet.noneOf(Direction.class);
        for (int i = 0; i < present; i++) {
            visible.add(Direction.values()[i]);
        }
        ModelPart.Cube cube = new ModelPart.Cube(
            0, 0, x, y, z, c[3], c[4], c[5], g[0], g[1], g[2], false, tw, th, visible);
        float x1 = x - g[0];
        float y1 = y - g[1];
        float z1 = z - g[2];
        float x2 = x + c[3] + g[0];
        float y2 = y + c[4] + g[1];
        float z2 = z + c[5] + g[2];
        ModelPart.Vertex v1 = new ModelPart.Vertex(x1, y1, z1, 0.0f, 0.0f);
        ModelPart.Vertex v2 = new ModelPart.Vertex(x2, y1, z1, 0.0f, 0.0f);
        ModelPart.Vertex v3 = new ModelPart.Vertex(x2, y2, z1, 0.0f, 0.0f);
        ModelPart.Vertex v4 = new ModelPart.Vertex(x1, y2, z1, 0.0f, 0.0f);
        ModelPart.Vertex v5 = new ModelPart.Vertex(x1, y1, z2, 0.0f, 0.0f);
        ModelPart.Vertex v6 = new ModelPart.Vertex(x2, y1, z2, 0.0f, 0.0f);
        ModelPart.Vertex v7 = new ModelPart.Vertex(x2, y2, z2, 0.0f, 0.0f);
        ModelPart.Vertex v8 = new ModelPart.Vertex(x1, y2, z2, 0.0f, 0.0f);
        // A face's corners and the direction it faces in Minecraft's
        // model space, where y points down and an inverted x swaps west
        // and east.
        Object[][] layout = {
            {CemModelFile.UP, new ModelPart.Vertex[] {v1, v2, v6, v5}, Direction.DOWN},
            {CemModelFile.DOWN, new ModelPart.Vertex[] {v8, v7, v3, v4}, Direction.UP},
            {CemModelFile.WEST, new ModelPart.Vertex[] {v6, v2, v3, v7}, Direction.EAST},
            {CemModelFile.NORTH, new ModelPart.Vertex[] {v2, v1, v4, v3}, Direction.NORTH},
            {CemModelFile.EAST, new ModelPart.Vertex[] {v1, v5, v8, v4}, Direction.WEST},
            {CemModelFile.SOUTH, new ModelPart.Vertex[] {v5, v6, v7, v8}, Direction.SOUTH},
        };
        int at = 0;
        for (Object[] face : layout) {
            float[] uv = faces[(int) face[0]];
            if (uv != null) {
                cube.polygons[at++] = new ModelPart.Polygon((ModelPart.Vertex[]) face[1],
                    uv[0], uv[1], uv[2], uv[3], tw, th, false, (Direction) face[2]);
            }
        }
        return cube;
    }

    // One layer's model: its parts built into Minecraft's, and its
    // animations compiled against them.
    private static final class Builder {
        private record Attached(CemModelFile.Part data, ModelPart part, String target) {
        }

        final Loaded loaded;
        final ModelPart vanilla;
        final Map<String, String> names;
        final Set<String> named = new HashSet<>();
        final List<Attached> attached = new ArrayList<>();
        final Map<String, ModelPart> parts = new HashMap<>();
        final Map<String, ModelPart> ids = new LinkedHashMap<>();
        final Map<ModelPart, Map<String, ModelPart>> childIds = new HashMap<>();
        int unresolved;
        int unsupported;

        Builder(String model, Loaded loaded, ModelPart vanilla) {
            this.loaded = loaded;
            this.vanilla = vanilla;
            this.names = CemPartNames.of(model);
            if (names != null) {
                named.addAll(names.values());
            }
        }

        ModelPart build() {
            CemModelFile file = loaded.file;
            int[] textureSize = file.textureSize != null ? file.textureSize : new int[] {64, 32};
            unsupported += file.texture ? 1 : 0;
            for (CemModelFile.Part data : file.parts) {
                if (data.part == null) {
                    unsupported++;
                    continue;
                }
                attached.add(new Attached(data, custom(data, textureSize), target(data.part)));
            }
            ModelPart root = rebuild("root", vanilla, false);
            for (Attached part : attached) {
                if (!parts.containsKey(part.target)) {
                    unresolved++;
                }
            }
            return root;
        }

        // The name Minecraft gives the part OptiFine names.
        String target(String optifine) {
            return names != null && names.containsKey(optifine) ? names.get(optifine) : optifine;
        }

        // Minecraft's part, rebuilt with the custom parts it carries. A part
        // a custom part replaces keeps none of its own boxes, and hides those
        // of its children OptiFine does not name, all the way down.
        ModelPart rebuild(String name, ModelPart original, boolean hidden) {
            List<Attached> mine = new ArrayList<>();
            for (Attached part : attached) {
                if (part.target.equals(name)) {
                    mine.add(part);
                }
            }
            boolean replaced = mine.stream().anyMatch(part -> !part.data.attach);
            ModelPartAccessor accessor = (ModelPartAccessor) (Object) original;
            List<ModelPart.Cube> cubes = hidden || replaced ? List.of() : accessor.renderer$cubes();
            Map<String, ModelPart> children = new LinkedHashMap<>();
            for (Map.Entry<String, ModelPart> child : accessor.renderer$children().entrySet()) {
                boolean hide = (hidden || replaced) && names != null && !named.contains(child.getKey());
                children.put(child.getKey(), rebuild(child.getKey(), child.getValue(), hide));
            }
            Map<String, ModelPart> customs = new LinkedHashMap<>();
            for (Attached part : mine) {
                children.put(unique(children, "cem_" + part.data.id), part.part);
                customs.putIfAbsent(part.data.id, part.part);
            }
            ModelPart part = new ModelPart(cubes, children);
            part.setInitialPose(original.getInitialPose());
            part.loadPose(original.storePose());
            part.visible = original.visible;
            part.skipDraw = original.skipDraw;
            parts.putIfAbsent(name, part);
            childIds.put(part, customs);
            return part;
        }

        // A custom part and its submodels (EMFPartData.prepare,
        // EMFModelPartCustom): an inverted axis negates the translation and
        // rotation on it, and moves each box to -position - size.
        ModelPart custom(CemModelFile.Part data, int[] parentTextureSize) {
            int[] textureSize = data.textureSize != null ? data.textureSize : parentTextureSize;
            boolean ix = data.invertAxis.indexOf('x') >= 0;
            boolean iy = data.invertAxis.indexOf('y') >= 0;
            boolean iz = data.invertAxis.indexOf('z') >= 0;
            unsupported += data.texture ? 1 : 0;
            List<ModelPart.Cube> cubes = new ArrayList<>();
            for (CemModelFile.Box box : data.boxes) {
                ModelPart.Cube cube = CemModels.cube(box, textureSize, ix, iy, iz, data.mirrorTexture.indexOf('u') >= 0);
                if (cube != null) {
                    cubes.add(cube);
                }
            }
            Map<String, ModelPart> children = new LinkedHashMap<>();
            Map<String, ModelPart> byId = new LinkedHashMap<>();
            for (CemModelFile.Part submodel : data.submodels) {
                ModelPart child = custom(submodel, textureSize);
                children.put(unique(children, "cem_" + submodel.id), child);
                byId.putIfAbsent(submodel.id, child);
            }
            ModelPart part = new ModelPart(cubes, children);
            float[] t = data.translate != null ? data.translate : new float[3];
            float[] r = data.rotate != null ? data.rotate : new float[3];
            part.setPos(ix ? -t[0] : t[0], iy ? -t[1] : t[1], iz ? -t[2] : t[2]);
            part.setRotation(
                (float) Math.toRadians(ix ? -r[0] : r[0]),
                (float) Math.toRadians(iy ? -r[1] : r[1]),
                (float) Math.toRadians(iz ? -r[2] : r[2]));
            part.xScale = data.scale;
            part.yScale = data.scale;
            part.zScale = data.scale;
            part.setInitialPose(part.storePose());
            if (!data.id.isEmpty()) {
                ids.putIfAbsent(data.id, part);
            }
            childIds.put(part, byId);
            return part;
        }

        static String unique(Map<String, ModelPart> children, String name) {
            String candidate = name;
            for (int n = 2; children.containsKey(candidate); n++) {
                candidate = name + "#" + n;
            }
            return candidate;
        }

        // A model reference (cem_animation.txt): "this", "part", a part by
        // OptiFine's name, a custom part by id, or a path of ids through
        // them ("a:b:c"); null when nothing answers.
        ModelPart find(String reference, ModelPart self, ModelPart parent) {
            if (reference.equals("this")) {
                return self;
            }
            if (reference.equals("part")) {
                return parent;
            }
            String[] path = reference.split(":");
            ModelPart current = parts.get(target(path[0]));
            if (current == null) {
                current = ids.get(path[0]);
            }
            for (int i = 1; i < path.length && current != null; i++) {
                current = descendant(current, path[i]);
            }
            return current;
        }

        // The first custom part with the id below the part, nearest first.
        ModelPart descendant(ModelPart part, String id) {
            List<ModelPart> level = List.of(part);
            while (!level.isEmpty()) {
                List<ModelPart> next = new ArrayList<>();
                for (ModelPart at : level) {
                    Map<String, ModelPart> children = childIds.getOrDefault(at, Map.of());
                    ModelPart found = children.get(id);
                    if (found != null) {
                        return found;
                    }
                    next.addAll(children.values());
                }
                level = next;
            }
            return null;
        }

        Animation animation(String model) {
            List<CemCompiler.Step> steps = new ArrayList<>();
            for (Attached part : attached) {
                ModelPart parent = parts.get(part.target);
                for (Map.Entry<String, String> entry : part.data.animations) {
                    CemCompiler.Step step = step(entry.getKey(), entry.getValue(), part.part, parent);
                    if (step != null) {
                        steps.add(step);
                    }
                }
            }
            CemCompiler.Program program = steps.isEmpty()
                ? (values, vars) -> { }
                : CemCompiler.compile(model, steps);
            long reads = 0L;
            for (CemCompiler.Step step : steps) {
                reads |= reads(step.value());
            }
            return new Animation(program, steps.size(), loaded.rules, reads);
        }

        // The CemContext names an expression reads.
        private static long reads(CemExpression.Node node) {
            return switch (node) {
                case CemExpression.Builtin b -> 1L << b.index();
                case CemExpression.Unary u -> reads(u.a());
                case CemExpression.Binary b -> reads(b.a()) | reads(b.b());
                case CemExpression.Call c -> {
                    long reads = 0L;
                    for (CemExpression.Node arg : c.args()) {
                        reads |= reads(arg);
                    }
                    yield reads;
                }
                default -> 0L;
            };
        }

        // One assignment: "<model>.<variable>" or var./varb., its value.
        CemCompiler.Step step(String key, String source, ModelPart self, ModelPart parent) {
            int dot = key.lastIndexOf('.');
            if (dot <= 0) {
                unresolved++;
                return null;
            }
            String model = key.substring(0, dot);
            String variable = key.substring(dot + 1);
            CemExpression.Node value;
            try {
                value = CemExpression.parse(source, name -> resolve(name, self, parent));
            } catch (CemExpression.SyntaxException failure) {
                unsupported++;
                return null;
            }
            if (model.equals("var")) {
                return new CemCompiler.Step(CemCompiler.VAR, null, slot("var." + variable), value);
            }
            if (model.equals("varb")) {
                return new CemCompiler.Step(CemCompiler.VARB, null, slot("varb." + variable), value);
            }
            if (model.equals("render")) {
                // Shadows and leashes are the renderer's own.
                return null;
            }
            ModelPart part = find(model, self, parent);
            if (part == null) {
                unresolved++;
                return null;
            }
            int field = CemExpression.field(variable);
            if (field < 0) {
                unresolved++;
                return null;
            }
            return new CemCompiler.Step(CemCompiler.PART, part, field, value);
        }

        int slot(String name) {
            return varSlot(name);
        }

        // A name an expression reads; 0 for one nothing answers to, counted.
        CemExpression.Node resolve(String name, ModelPart self, ModelPart parent) {
            CemContext.Name builtin = BUILTINS.get(name);
            if (builtin != null) {
                return new CemExpression.Builtin(builtin.ordinal());
            }
            if (name.startsWith("var.") || name.startsWith("varb.")) {
                return new CemExpression.Var(slot(name));
            }
            int dot = name.lastIndexOf('.');
            ModelPart part = dot > 0 ? find(name.substring(0, dot), self, parent) : null;
            int field = dot > 0 ? CemExpression.field(name.substring(dot + 1)) : -1;
            if (part == null || field < 0) {
                unresolved++;
                return CemExpression.ZERO;
            }
            return new CemExpression.Field(part, field);
        }
    }
}
