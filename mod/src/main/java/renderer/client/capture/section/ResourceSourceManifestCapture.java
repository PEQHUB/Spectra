package renderer.client.capture.section;

import java.io.File;
import java.lang.reflect.Field;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.regex.Pattern;
import net.fabricmc.loader.api.FabricLoader;
import net.fabricmc.loader.api.ModContainer;
import net.minecraft.client.Minecraft;
import net.minecraft.server.packs.FilePackResources;
import net.minecraft.server.packs.FixedPathPackResources;
import net.minecraft.server.packs.OverlayedPackResources;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.PathPackResources;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.resources.ResourceFilterSection;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.host.ResourceSourceManifestExport;
import renderer.seam.R2Abi;

/**
 * Translates Minecraft's selected CLIENT_RESOURCES packs into native's source
 * manifest packet. Opened directory layers and zip/forwarded layers use the same
 * record shape; native chooses byte transport lazily when a resource is requested.
 */
public final class ResourceSourceManifestCapture {
    private static final String FABRIC_MOD_PACK_RESOURCES = "net.fabricmc.fabric.impl.resource.pack.ModNioPackResources";
    private static volatile String sentSignature = "";
    private static volatile long currentGeneration = 1L;
    private static volatile long lastWarnNanos = 0L;
    private static volatile Throwable terminalSubmitFailure;

    private ResourceSourceManifestCapture() {}

    public static long currentGeneration() {
        return currentGeneration;
    }

    public static boolean ensureSent() {
        if (!sentSignature.isEmpty()) {
            return true;
        }
        return refreshAndSend(false, true);
    }

    public static boolean refreshAndSend() {
        return refreshAndSend(false, false);
    }

    public static boolean forceRefreshAndSend() {
        return refreshAndSend(true, false);
    }

    private static boolean refreshAndSend(boolean force, boolean alreadySentIsReady) {
        if (terminalSubmitFailure != null) {
            return false;
        }
        try {
            synchronized (ResourceSourceManifestCapture.class) {
                if (alreadySentIsReady && !force && !sentSignature.isEmpty()) {
                    return true;
                }
                ManifestSnapshot snapshot = buildSnapshot();
                if (!force && snapshot.signature().equals(sentSignature)) {
                    ForwardedPacks.discard();
                    return true;
                }
                long generation = sentSignature.isEmpty() && !force ? currentGeneration : currentGeneration + 1L;
                ByteBuffer packet = ResourceSourceManifestExport.encode(
                    0L,
                    0L,
                    0L,
                    generation,
                    snapshot.sources());
                try {
                    RendererNative.submitTerrainPacket(packet);
                } catch (Throwable error) {
                    ForwardedPacks.discard();
                    terminalSubmitFailure = error;
                    RendererClient.recordFatalNativeAsyncFailure("native-source-manifest-submit-failed", error);
                    return false;
                }
                ForwardedPacks.publish();
                currentGeneration = generation;
                sentSignature = snapshot.signature();
                return true;
            }
        } catch (Throwable t) {
            ForwardedPacks.discard();
            warnRateLimited("Native Renderer source manifest capture failed", t);
            return false;
        }
    }

    private record ManifestSnapshot(ResourceSourceManifestExport.Source[] sources, String signature) {}

    private static ManifestSnapshot buildSnapshot() throws Exception {
        Minecraft minecraft = Minecraft.getInstance();
        Collection<Pack> selected = minecraft.getResourcePackRepository().getSelectedPacks();
        List<ResourceSourceManifestExport.Source> sources = new ArrayList<>();
        StringBuilder signature = new StringBuilder();
        int priority = 0;
        boolean materialsAdded = false;
        for (Pack pack : selected) {
            // A pack opens as an ordered stack of PackResources (vanilla is
            // layered); later entries take precedence, matching layer order.
            List<PackResources> opened = pack.open().toList();
            try {
                List<ResourceSourceManifestExport.Layer> layers = new ArrayList<>();
                List<ResourceSourceManifestExport.Filter> filters = new ArrayList<>();
                for (PackResources resources : opened) {
                    addLayers(resources, resources, layers);
                    filters.addAll(filtersFor(resources));
                }
                int kind = dominantKind(layers);
                ResourceSourceManifestExport.Source source = new ResourceSourceManifestExport.Source(
                    pack.getId(),
                    kind,
                    priority,
                    layers.toArray(ResourceSourceManifestExport.Layer[]::new),
                    filters.toArray(ResourceSourceManifestExport.Filter[]::new),
                    0);
                sources.add(source);
                appendSignature(signature, source);
            } finally {
                for (PackResources resources : opened) {
                    if (!ForwardedPacks.retained(resources)) {
                        resources.close();
                    }
                }
            }
            priority++;
            if (!materialsAdded && pack.getId().equals("vanilla")) {
                materialsAdded = true;
                ResourceSourceManifestExport.Source materials = radser2MaterialsSource(priority);
                if (materials != null) {
                    sources.add(materials);
                    appendSignature(signature, materials);
                    priority++;
                }
            }
        }
        return new ManifestSnapshot(
            sources.toArray(ResourceSourceManifestExport.Source[]::new),
            signature.toString());
    }

    // RADSER2's own material maps (tools/emission-maps.py): the pbr folder of
    // this mod's jar, or of its resources directory in development, which
    // Minecraft does not read. Just above vanilla, so any selected pack's
    // maps override them. Null where the mod has no path of its own (nested
    // in another jar): every emitting block then glows all over, which the
    // native counters count.
    private static ResourceSourceManifestExport.Source radser2MaterialsSource(int priority) {
        List<ResourceSourceManifestExport.Layer> layers = new ArrayList<>();
        try {
            Optional<ModContainer> mod = FabricLoader.getInstance().getModContainer("native_renderer");
            if (mod.isPresent()) {
                for (Path path : mod.get().getOrigin().getPaths()) {
                    Path root = path.toAbsolutePath().normalize();
                    if (Files.isRegularFile(root)) {
                        layers.add(new ResourceSourceManifestExport.Layer(
                            root.toString(), "pbr", R2Abi.SOURCE_KIND_ZIP, 0));
                    } else if (Files.isDirectory(root.resolve("pbr"))) {
                        addDirectoryLayer(layers, root, "pbr", 0);
                    }
                }
            }
        } catch (Throwable unavailable) {
            layers.clear();
        }
        if (layers.isEmpty()) {
            return null;
        }
        return new ResourceSourceManifestExport.Source(
            "radser2:materials",
            dominantKind(layers),
            priority,
            layers.toArray(ResourceSourceManifestExport.Layer[]::new),
            new ResourceSourceManifestExport.Filter[0],
            R2Abi.SOURCE_RADSER2_MATERIALS);
    }

    // A pack's layers, appended lowest precedence first (native reads the
    // last layer that has a file). `owner` is the PackResources Pack.open
    // returned, which a forwarded layer keeps open.
    private static void addLayers(
        PackResources resources,
        PackResources owner,
        List<ResourceSourceManifestExport.Layer> layers) throws Exception {

        // Pack.open wraps a pack whose overlays match the current format
        // (chosen once, when the pack was discovered) in one
        // OverlayedPackResources. Its packResourcesStack is the overlays in
        // reverse declaration order, then the base pack: highest precedence
        // first.
        if (resources instanceof OverlayedPackResources) {
            @SuppressWarnings("unchecked")
            List<PackResources> stack = (List<PackResources>) field(resources, "packResourcesStack");
            for (int i = stack.size() - 1; i >= 0; i--) {
                addLayers(stack.get(i), owner, layers);
            }
            return;
        }

        if (resources instanceof PathPackResources) {
            if (!addFileSystemPathLayer(layers, (Path) field(resources, "root"), 0)) {
                layers.add(ForwardedPacks.layer(resources, owner));
            }
            return;
        }

        if (resources instanceof FilePackResources) {
            Object zipAccess = field(resources, "zipFileAccess");
            File file = (File) field(zipAccess, "file");
            addZipLayer(layers, file.toPath(), safe((String) field(resources, "prefix")), 0);
            return;
        }

        // Vanilla: assets folders, the first that has a file winning
        // (FixedPathPackResources.getResource), in Minecraft's jar and the
        // asset index. Native reads what it cannot open through Java.
        if (resources instanceof FixedPathPackResources) {
            @SuppressWarnings("unchecked")
            Map<PackType, List<Path>> pathsForType = (Map<PackType, List<Path>>) field(resources, "pathsForType");
            List<Path> paths = pathsForType.getOrDefault(PackType.CLIENT_RESOURCES, List.of());
            addRootsFirstWins(resources, owner, paths, R2Abi.SOURCE_LAYER_ROOT_IS_ASSETS_ROOT, layers);
            return;
        }

        // Fabric API's mod resources and the packs mods bundle: pack roots in
        // directories or inside mod jars, the first that has a file winning
        // (ModNioPackResources.getPath).
        if (resources.getClass().getName().equals(FABRIC_MOD_PACK_RESOURCES)) {
            @SuppressWarnings("unchecked")
            List<Path> basePaths = (List<Path>) field(resources, "basePaths");
            addRootsFirstWins(resources, owner, basePaths, 0, layers);
            return;
        }

        layers.add(ForwardedPacks.layer(resources, owner));
    }

    // Roots of which the first that has a file wins, so native, reading the
    // last layer first, gets them reversed. One root native cannot open sends
    // it to Java for the whole pack, below the roots it can.
    private static void addRootsFirstWins(
        PackResources resources,
        PackResources owner,
        List<Path> roots,
        int flags,
        List<ResourceSourceManifestExport.Layer> layers) {

        List<ResourceSourceManifestExport.Layer> readable = new ArrayList<>();
        boolean forwarded = false;
        for (int i = roots.size() - 1; i >= 0; i--) {
            forwarded |= !addFileSystemPathLayer(readable, roots.get(i), flags);
        }
        if (forwarded) {
            layers.add(ForwardedPacks.layer(resources, owner));
        }
        layers.addAll(readable);
    }

    // A pack root on the default file system, or inside a zip or jar file
    // that is itself on it. False for anything else (a jar nested in another
    // jar, an in-memory file system such as the asset index).
    private static boolean addFileSystemPathLayer(
        List<ResourceSourceManifestExport.Layer> layers, Path root, int flags) {

        if (root.getFileSystem() == FileSystems.getDefault()) {
            addDirectoryLayer(layers, root, "", flags);
            return true;
        }
        // Only a zip file system's paths are asked for their URI: Minecraft's
        // link file system (LinkFSPath, the asset index) throws an
        // AssertionError making one.
        if (!"jar".equals(root.getFileSystem().provider().getScheme())) {
            return false;
        }
        URI uri = root.toUri();
        if (!"jar".equals(uri.getScheme())) {
            return false;
        }
        String specific = uri.getRawSchemeSpecificPart();
        int separator = specific.indexOf("!/");
        if (separator < 0) {
            return false;
        }
        try {
            URI archive = new URI(specific.substring(0, separator));
            if (!"file".equals(archive.getScheme())) {
                return false;
            }
            Path file = Path.of(archive);
            if (!Files.isRegularFile(file)) {
                return false;
            }
            // Percent-decoding of a URI path, which keeps a literal '+'.
            String entry = new URI("jar:/" + specific.substring(separator + 2)).getPath();
            addZipLayer(layers, file, entry, flags);
            return true;
        } catch (Exception malformed) {
            return false;
        }
    }

    private static List<ResourceSourceManifestExport.Filter> filtersFor(PackResources resources) {
        try {
            ResourceFilterSection section = resources.getMetadataSection(ResourceFilterSection.TYPE);
            if (section == null) {
                return List.of();
            }
            @SuppressWarnings("unchecked")
            List<Object> patterns = (List<Object>) field(section, "blockList");
            List<ResourceSourceManifestExport.Filter> filters = new ArrayList<>();
            for (Object identifierPattern : patterns) {
                String namespacePattern = patternText(identifierPattern, "namespacePattern");
                String pathPattern = patternText(identifierPattern, "pathPattern");
                filters.add(new ResourceSourceManifestExport.Filter(namespacePattern, pathPattern, 0));
            }
            return filters;
        } catch (Throwable unreadable) {
            // The filter's fields moved (a new Minecraft version): read no
            // filter rather than hide every lower pack.
            warnRateLimited("Native Renderer could not read a pack filter", unreadable);
            return List.of();
        }
    }

    private static String patternText(Object target, String fieldName) throws Exception {
        @SuppressWarnings("unchecked")
        Optional<Pattern> pattern = (Optional<Pattern>) field(target, fieldName);
        return pattern.map(Pattern::pattern).orElse("");
    }

    private static void addDirectoryLayer(
        List<ResourceSourceManifestExport.Layer> layers,
        Path root,
        String prefix,
        int flags) {

        layers.add(new ResourceSourceManifestExport.Layer(
            root.toAbsolutePath().normalize().toString(),
            normalizePrefix(prefix),
            R2Abi.SOURCE_KIND_DIRECTORY,
            flags));
    }

    private static void addZipLayer(
        List<ResourceSourceManifestExport.Layer> layers, Path file, String prefix, int flags) {
        layers.add(new ResourceSourceManifestExport.Layer(
            file.toAbsolutePath().normalize().toString(),
            normalizePrefix(prefix),
            R2Abi.SOURCE_KIND_ZIP,
            flags));
    }

    private static int dominantKind(List<ResourceSourceManifestExport.Layer> layers) {
        if (layers.isEmpty()) {
            return R2Abi.SOURCE_KIND_FORWARDED;
        }
        int kind = layers.get(0).kind();
        for (ResourceSourceManifestExport.Layer layer : layers) {
            if (layer.kind() != kind) {
                return R2Abi.SOURCE_KIND_FORWARDED;
            }
        }
        return kind;
    }

    private static Object field(Object target, String name) throws Exception {
        Class<?> type = target.getClass();
        while (type != null) {
            try {
                Field field = type.getDeclaredField(name);
                field.setAccessible(true);
                return field.get(target);
            } catch (NoSuchFieldException ignored) {
                type = type.getSuperclass();
            }
        }
        throw new NoSuchFieldException(name);
    }

    private static String normalizePrefix(String value) {
        String text = safe(value).replace('\\', '/');
        while (text.startsWith("/")) {
            text = text.substring(1);
        }
        while (text.endsWith("/")) {
            text = text.substring(0, text.length() - 1);
        }
        return text;
    }

    private static void appendSignature(StringBuilder out, ResourceSourceManifestExport.Source source) {
        out.append(source.priorityIndex()).append('|').append(source.packId()).append('|').append(source.kind())
            .append('|').append(source.flags());
        for (ResourceSourceManifestExport.Layer layer : source.layers()) {
            out.append("|L:").append(layer.kind()).append(':').append(layer.flags())
                .append(':').append(layer.rootPath()).append(':').append(layer.prefix());
        }
        for (ResourceSourceManifestExport.Filter filter : source.filters()) {
            out.append("|F:").append(filter.flags())
                .append(':').append(filter.namespacePattern()).append(':').append(filter.pathPattern());
        }
        out.append('\n');
    }

    private static String safe(String value) {
        return value == null ? "" : value;
    }

    private static void warnRateLimited(String message, Throwable t) {
        long now = System.nanoTime();
        long last = lastWarnNanos;
        if (now - last > 5_000_000_000L) {
            lastWarnNanos = now;
            RendererClient.LOGGER.warn(message, t);
        }
    }
}
