package renderer.client.entity;

import com.google.common.collect.MapMaker;
import java.io.Reader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.cubemob.Slime;
import renderer.client.RendererClient;

/**
 * OptiFine's random entity textures (OptiFineDoc random_entities.properties):
 * an entity texture "textures/<path>.png" whose packs give variants
 * "optifine/random/<path>N.png" (N from 2; "<path>.N.png" where the path ends
 * in a digit) shows one of them, index 1 being the texture itself. Without
 * "<path>.properties" an entity takes any of them, picked by its UUID; with
 * it, the first rule whose conditions the entity meets picks among its
 * textures.N by weights.N, and no rule leaves the texture as it is. The
 * conditions read are biomes, health (absolute or percent) and slime sizes;
 * a rule with another condition never matches, counted at the reload.
 */
public final class RandomEntityTextures {
    private record Rule(int[] textures, int[] weights, int weightSum, Set<String> biomes, float[][] health,
        boolean healthPercent, Set<Integer> sizes, boolean unsupported) {
    }

    private record Variants(String prefix, String separator, int count, List<Rule> rules, boolean properties) {
    }

    private static volatile Map<String, Variants> variants = Map.of();
    // The biome each entity was first seen in, which biome rules read
    // (OptiFine checks "the entity coordinates when it spawns ... or when it
    // is first seen by the client"), taken the first time the entity is
    // drawn with a texture that has rules; held by the entity object itself
    // (weak keys compared by identity: Entity.equals compares ids, which a
    // new world reuses) while it lives.
    private static final Map<Entity, String> FIRST_BIOME = new MapMaker().weakKeys().makeMap();

    private RandomEntityTextures() {}

    /** A resource reload's preparation: every pack's variants and rules. */
    public static void load(ResourceManager manager) {
        Map<String, TreeSet<Integer>> found = new HashMap<>();
        Map<String, String> namespaces = new HashMap<>();
        for (Identifier id : manager.listResources("optifine/random", id -> id.getPath().endsWith(".png")).keySet()) {
            String path = id.getPath().substring(0, id.getPath().length() - ".png".length());
            if (path.endsWith("_n") || path.endsWith("_s") || path.endsWith("_e")) {
                continue;
            }
            int digits = path.length();
            while (digits > 0 && Character.isDigit(path.charAt(digits - 1))) {
                digits--;
            }
            // A variant's number: at most four digits, so that no name a pack
            // may hold overflows it.
            if (digits == path.length() || digits == 0 || path.length() - digits > 4) {
                continue;
            }
            int index = Integer.parseInt(path.substring(digits));
            String base = path.substring(0, digits);
            if (base.endsWith(".") && digits >= 2 && Character.isDigit(base.charAt(base.length() - 2))) {
                base = base.substring(0, base.length() - 1);
            }
            String key = id.getNamespace() + ":" + base;
            found.computeIfAbsent(key, k -> new TreeSet<>()).add(index);
            namespaces.put(key, id.getNamespace());
        }
        Map<String, Variants> loaded = new HashMap<>();
        int unsupported = 0;
        for (Map.Entry<String, TreeSet<Integer>> entry : found.entrySet()) {
            String key = entry.getKey();
            String namespace = namespaces.get(key);
            String base = key.substring(namespace.length() + 1);
            int count = 1;
            while (entry.getValue().contains(count + 1)) {
                count++;
            }
            if (count < 2) {
                continue;
            }
            String separator = Character.isDigit(base.charAt(base.length() - 1)) ? "." : "";
            Optional<Resource> properties = properties(manager, namespace, base);
            List<Rule> rules = properties.isPresent() ? rules(properties.get(), count) : List.of();
            unsupported += (int) rules.stream().filter(Rule::unsupported).count();
            String texture = namespace + ":textures/" + base.substring("optifine/random/".length()) + ".png";
            loaded.put(texture, new Variants(namespace + ":" + base + separator, separator, count, rules,
                properties.isPresent()));
        }
        variants = loaded;
        RendererClient.LOGGER.info("Random entity textures: {} textures with variants, {} rules with conditions "
            + "not supported", loaded.size(), unsupported);
    }

    // A texture's rules: its own "<path>.properties", or, for one of the
    // textures that go with a base texture (OptiFine: wolf_tame, wolf_angry,
    // "_eyes", "_overlay"), the base texture's.
    private static Optional<Resource> properties(ResourceManager manager, String namespace, String base) {
        Optional<Resource> own = manager.getResource(Identifier.fromNamespaceAndPath(namespace, base + ".properties"));
        if (own.isPresent()) {
            return own;
        }
        for (String suffix : new String[] {"_tame", "_angry", "_eyes", "_overlay"}) {
            if (base.endsWith(suffix)) {
                return manager.getResource(Identifier.fromNamespaceAndPath(
                    namespace, base.substring(0, base.length() - suffix.length()) + ".properties"));
            }
        }
        return Optional.empty();
    }

    private static List<Rule> rules(Resource resource, int count) {
        Properties properties = new Properties();
        try (Reader reader = resource.openAsReader()) {
            properties.load(reader);
        } catch (Exception failure) {
            return List.of();
        }
        Map<Integer, Map<String, String>> byIndex = new TreeMap<>();
        for (String key : properties.stringPropertyNames()) {
            int dot = key.lastIndexOf('.');
            if (dot <= 0) {
                continue;
            }
            try {
                int index = Integer.parseInt(key.substring(dot + 1));
                byIndex.computeIfAbsent(index, k -> new HashMap<>())
                    .put(key.substring(0, dot), properties.getProperty(key).trim());
            } catch (NumberFormatException failure) {
                // a property of another form ("nbt.1.Name") is a condition not supported
                int first = key.indexOf('.');
                try {
                    int index = Integer.parseInt(key.substring(first + 1, key.indexOf('.', first + 1)));
                    byIndex.computeIfAbsent(index, k -> new HashMap<>()).put("unsupported", "");
                } catch (RuntimeException ignored) {
                    // not a rule's property
                }
            }
        }
        List<Rule> rules = new ArrayList<>();
        for (Map<String, String> rule : byIndex.values()) {
            String list = rule.containsKey("textures") ? rule.get("textures") : rule.get("skins");
            if (list == null) {
                continue;
            }
            int[] textures = integers(list);
            int[] weights = rule.containsKey("weights") ? integers(rule.get("weights")) : null;
            int weightSum = 0;
            if (weights != null && weights.length == textures.length) {
                for (int weight : weights) {
                    weightSum += Math.max(weight, 0);
                }
            } else {
                weights = null;
            }
            Set<String> biomes = new HashSet<>();
            if (rule.containsKey("biomes")) {
                for (String biome : rule.get("biomes").split("\\s+")) {
                    Identifier id = Identifier.tryParse(biome.toLowerCase(Locale.ROOT));
                    if (id != null) {
                        biomes.add(id.toString());
                    }
                }
            }
            float[][] health = null;
            boolean percent = false;
            if (rule.containsKey("health")) {
                String value = rule.get("health");
                percent = value.contains("%");
                health = ranges(value.replace("%", ""));
            }
            Set<Integer> sizes = new HashSet<>();
            if (rule.containsKey("sizes")) {
                for (int size : integers(rule.get("sizes"))) {
                    sizes.add(size);
                }
            }
            boolean unsupported = false;
            for (String key : rule.keySet()) {
                unsupported |= !Set.of("textures", "skins", "weights", "biomes", "health", "sizes").contains(key);
            }
            int[] valid = java.util.Arrays.stream(textures).filter(t -> t >= 1 && t <= count).toArray();
            if (valid.length != textures.length) {
                weights = null;
            }
            rules.add(new Rule(valid, weights, weightSum, biomes, health, percent, sizes, unsupported));
        }
        return rules;
    }

    // "1 2 5-7" as its integers.
    private static int[] integers(String list) {
        List<Integer> values = new ArrayList<>();
        for (String token : list.trim().split("\\s+")) {
            try {
                int dash = token.indexOf('-', 1);
                if (dash > 0) {
                    int from = Integer.parseInt(token.substring(0, dash));
                    int to = Integer.parseInt(token.substring(dash + 1));
                    for (int i = from; i <= to && values.size() < 4096; i++) {
                        values.add(i);
                    }
                } else if (!token.isEmpty()) {
                    values.add(Integer.parseInt(token));
                }
            } catch (NumberFormatException ignored) {
                // left out
            }
        }
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    // "0-74 80" as inclusive ranges.
    private static float[][] ranges(String list) {
        List<float[]> ranges = new ArrayList<>();
        for (String token : list.trim().split("\\s+")) {
            try {
                int dash = token.indexOf('-', 1);
                float from = Float.parseFloat(dash > 0 ? token.substring(0, dash) : token);
                float to = dash > 0 ? Float.parseFloat(token.substring(dash + 1)) : from;
                ranges.add(new float[] {from, to});
            } catch (NumberFormatException ignored) {
                // left out
            }
        }
        return ranges.toArray(new float[0][]);
    }

    /** The texture the entity shows for `texture` ("namespace:textures/<path>.png"). */
    static String select(String texture, Entity entity) {
        Variants set = variants.get(texture);
        if (set == null || entity == null) {
            return texture;
        }
        long seed = entity.getUUID().getLeastSignificantBits() ^ entity.getUUID().getMostSignificantBits();
        int random = (int) (mix(seed) & 0x7FFFFFFF);
        int index;
        if (!set.properties) {
            index = 1 + random % set.count;
        } else {
            index = 1;
            String biome = FIRST_BIOME.computeIfAbsent(entity, seen -> seen.level().getBiome(seen.blockPosition())
                .unwrapKey().map(key -> key.identifier().toString()).orElse(""));
            for (Rule rule : set.rules) {
                if (rule.textures.length == 0 || !matches(rule, entity, biome)) {
                    continue;
                }
                index = pick(rule, random);
                break;
            }
        }
        return index <= 1 ? texture : set.prefix + index + ".png";
    }

    private static boolean matches(Rule rule, Entity entity, String biome) {
        if (rule.unsupported) {
            return false;
        }
        if (!rule.biomes.isEmpty()) {
            if (!rule.biomes.contains(biome)) {
                return false;
            }
        }
        if (rule.health != null) {
            if (!(entity instanceof LivingEntity living)) {
                return false;
            }
            float health = rule.healthPercent
                ? 100.0f * living.getHealth() / Math.max(living.getMaxHealth(), 1.0e-6f)
                : living.getHealth();
            boolean inside = false;
            for (float[] range : rule.health) {
                inside |= health >= range[0] && health <= range[1];
            }
            if (!inside) {
                return false;
            }
        }
        if (!rule.sizes.isEmpty()) {
            if (!(entity instanceof Slime slime) || !rule.sizes.contains(slime.getSize() - 1)) {
                return false;
            }
        }
        return true;
    }

    private static int pick(Rule rule, int random) {
        if (rule.weights == null || rule.weightSum <= 0) {
            return rule.textures[random % rule.textures.length];
        }
        int target = random % rule.weightSum;
        for (int i = 0; i < rule.textures.length; i++) {
            target -= Math.max(rule.weights[i], 0);
            if (target < 0) {
                return rule.textures[i];
            }
        }
        return rule.textures[rule.textures.length - 1];
    }

    // SplitMix64's finaliser (Steele, Lea and Flood, OOPSLA 2014).
    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
