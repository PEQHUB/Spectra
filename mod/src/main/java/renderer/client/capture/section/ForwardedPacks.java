package renderer.client.capture.section;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.resources.IoSupplier;
import renderer.host.ResourceSourceManifestExport;
import renderer.seam.R2Abi;

/**
 * Packs native cannot open itself: a mod's resources inside a jar nested in
 * another jar, a pack on a file system other than the default one, or a
 * PackResources type RADSER2 does not know. Native reads and lists their files
 * through these methods from its own worker threads. A forwarded layer's root
 * path is "epoch:index"; the manifest native uses and the one before it, which
 * native may still read while it switches, stay open.
 */
public final class ForwardedPacks {
    // One manifest's forwarded packs: what native reads by index, and the
    // opened packs that own them, closed when the epoch retires.
    private record Epoch(long id, List<PackResources> readers, List<PackResources> owners) {}

    private static final Object LOCK = new Object();
    private static long buildingEpoch = 1L;
    private static final List<PackResources> buildingReaders = new ArrayList<>();
    private static final Set<PackResources> buildingOwners = Collections.newSetFromMap(new IdentityHashMap<>());
    private static volatile Epoch current;
    private static volatile Epoch previous;

    private ForwardedPacks() {}

    // A layer that sends native back here for `reader`'s files. `owner`, the
    // pack Pack.open returned, stays open until a later manifest retires it.
    static ResourceSourceManifestExport.Layer layer(PackResources reader, PackResources owner) {
        synchronized (LOCK) {
            int index = buildingReaders.size();
            buildingReaders.add(reader);
            buildingOwners.add(owner);
            return new ResourceSourceManifestExport.Layer(
                buildingEpoch + ":" + index, "", R2Abi.SOURCE_KIND_FORWARDED, 0);
        }
    }

    // Whether the manifest being built keeps this opened pack.
    static boolean retained(PackResources owner) {
        synchronized (LOCK) {
            return buildingOwners.contains(owner);
        }
    }

    // The manifest built since the last call was sent: its packs become
    // readable, and the packs two manifests back close.
    static void publish() {
        Epoch retired;
        synchronized (LOCK) {
            retired = previous;
            previous = current;
            current = new Epoch(buildingEpoch, List.copyOf(buildingReaders), List.copyOf(buildingOwners));
            startNextEpoch();
        }
        if (retired != null) {
            closeAll(retired.owners());
        }
    }

    // The manifest built since the last call was not sent.
    static void discard() {
        List<PackResources> unsent;
        synchronized (LOCK) {
            unsent = List.copyOf(buildingOwners);
            startNextEpoch();
        }
        closeAll(unsent);
    }

    private static void startNextEpoch() {
        buildingReaders.clear();
        buildingOwners.clear();
        buildingEpoch++;
    }

    private static void closeAll(List<PackResources> packs) {
        for (PackResources pack : packs) {
            try {
                pack.close();
            } catch (Throwable ignored) {
            }
        }
    }

    private static PackResources pack(long epoch, int index) {
        for (Epoch candidate : new Epoch[] {current, previous}) {
            if (candidate != null && candidate.id() == epoch) {
                return index >= 0 && index < candidate.readers().size() ? candidate.readers().get(index) : null;
            }
        }
        return null;
    }

    // Native: the bytes of "assets/<namespace>/<path>", or null.
    public static byte[] read(long epoch, int index, String relative) {
        try {
            PackResources pack = pack(epoch, index);
            Identifier id = identifier(relative);
            if (pack == null || id == null) {
                return null;
            }
            IoSupplier<InputStream> supplier = pack.getResource(PackType.CLIENT_RESOURCES, id);
            if (supplier == null) {
                return null;
            }
            try (InputStream in = supplier.get()) {
                return in.readAllBytes();
            }
        } catch (Throwable unreadable) {
            return null;
        }
    }

    // Native: every file under "assets/<namespace>/<directory>/", as
    // pack-relative paths; null when the pack could not be listed. The
    // namespace "*" lists the directory in every namespace the pack has.
    public static String[] list(long epoch, int index, String relativeDirectory) {
        try {
            PackResources pack = pack(epoch, index);
            String trimmed = relativeDirectory.endsWith("/")
                ? relativeDirectory.substring(0, relativeDirectory.length() - 1)
                : relativeDirectory;
            if (pack == null) {
                return null;
            }
            List<String> files = new ArrayList<>();
            PackResources.ResourceOutput output =
                (id, supplier) -> files.add("assets/" + id.getNamespace() + "/" + id.getPath());
            if (trimmed.startsWith("assets/*/")) {
                String path = trimmed.substring("assets/*/".length());
                for (String namespace : pack.getNamespaces(PackType.CLIENT_RESOURCES)) {
                    pack.listResources(PackType.CLIENT_RESOURCES, namespace, path, output);
                }
                return files.toArray(String[]::new);
            }
            Identifier directory = identifier(trimmed);
            if (directory == null) {
                return null;
            }
            pack.listResources(PackType.CLIENT_RESOURCES, directory.getNamespace(), directory.getPath(), output);
            return files.toArray(String[]::new);
        } catch (Throwable unreadable) {
            return null;
        }
    }

    private static Identifier identifier(String relative) {
        if (!relative.startsWith("assets/")) {
            return null;
        }
        int slash = relative.indexOf('/', "assets/".length());
        if (slash < 0) {
            return null;
        }
        return Identifier.tryBuild(relative.substring("assets/".length(), slash), relative.substring(slash + 1));
    }
}
