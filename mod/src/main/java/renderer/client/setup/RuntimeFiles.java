package renderer.client.setup;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipFile;
import net.fabricmc.loader.api.FabricLoader;
import net.fabricmc.loader.api.entrypoint.PreLaunchEntrypoint;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import renderer.client.nativebridge.RendererNative;

// The files the renderer loads from outside the jar, which the mod may not
// ship (THIRD_PARTY_NOTICES.md): NVIDIA's DLSS Ray Reconstruction DLL, OpenRR,
// which runs its network on GPUs NVIDIA's driver does not (AMD's), the
// Streamline DLLs for DLSS Frame Generation and Reflex, and the Prague sky
// dataset. Before Minecraft starts (Fabric's preLaunch) the renderer DLL is
// loaded and says which it does not find (native/src/seam/runtime_files_jni.cpp);
// RuntimeFilesWindow downloads each from its publisher, or copies a file the
// user picks, into <game>/renderer beside the renderer DLL, where every lookup
// searches. Minecraft starts once they are in place, so the instance and
// device it creates next have them: no restart. Nothing here touches
// Minecraft's classes, which load after this.
public final class RuntimeFiles implements PreLaunchEntrypoint {
    public enum Kind {
        DLSS_RR("DLSS Ray Reconstruction", "Denoises and upscales the path-traced image.",
            48_343_664L, "github.com/NVIDIA/DLSS", "nvngx_dlssd.dll, or a DLSS SDK zip", "*.dll;*.zip"),
        OPENRR("OpenRR", "Runs NVIDIA's Ray Reconstruction network on this graphics card.",
            3_209_400L, "github.com/OpenNeuralRendering/OpenRR", "openrr-0.1.2.zip", "*.zip"),
        STREAMLINE("DLSS Frame Generation and Reflex", "Generated frames and lower latency, through NVIDIA Streamline.",
            10_389_232L, "github.com/NVIDIA-RTX/Streamline", "sl.interposer.dll in the SDK's bin/x64, or the SDK zip",
            "*.dll;*.zip"),
        PRAGUE("Prague sky", "The physically based daytime sky.",
            107_632_816L, "the Prague sky model's authors, on Google Drive", "PragueSkyModelGround.dat", "*.dat");

        public final String title;
        public final String purpose;
        // What a download fetches, shown until the server says.
        final long bytes;
        final String from;
        final String pickName;
        final String pickPattern;

        Kind(String title, String purpose, long bytes, String from, String pickName, String pickPattern) {
            this.title = title;
            this.purpose = purpose;
            this.bytes = bytes;
            this.from = from;
            this.pickName = pickName;
            this.pickPattern = pickPattern;
        }
    }

    // Bytes fetched and their total, or -1 while it is unknown.
    interface Progress {
        void bytes(long done, long total);
    }

    static final Logger LOGGER = LoggerFactory.getLogger("radser2-runtime-files");
    // How long a server may take to answer a request.
    static final Duration ANSWER = Duration.ofSeconds(30);
    // NVIDIA's DLSS releases: the one the renderer is built and measured with
    // (.tmp/sdk/dlss; native/src/ngx/dlss_rr.h, kRrRelease), and the older
    // one OpenRR reads its weights from alone (native/src/ngx/openrr.cpp,
    // kWeightsDllRelease). Their DLLs are both Kind.DLSS_RR.bytes long; a
    // download must hash to its release's DLL.
    private static final String DLSS_TAG = "v310.9.16";
    private static final String DLSS_SHA256 = "b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee";
    private static final String OPENRR_DLSS_TAG = "v310.9.1";
    private static final String OPENRR_DLSS_SHA256 = "4bc7ea5fcb2f32cf86bc2cb072e8d2860914a0be511cbdcb2fc206c1d9d83b80";
    private static final String DLSS_URL =
        "https://raw.githubusercontent.com/NVIDIA/DLSS/%s/lib/Windows_x86_64/rel/nvngx_dlssd.dll";
    private static final String DLSSD = "nvngx_dlssd.dll";
    // The OpenRR release whose interface the renderer is built against
    // (native/third_party/openrr); Kind.OPENRR.bytes is its zip's size, and
    // the zip must hash to OPENRR_SHA256.
    private static final String OPENRR_VERSION = "0.1.2";
    private static final String OPENRR_URL = "https://github.com/OpenNeuralRendering/OpenRR/releases/download/v"
        + OPENRR_VERSION + "/openrr-" + OPENRR_VERSION + ".zip";
    private static final String OPENRR_SHA256 = "7c7401ad0a3caa9db964ed08e578c2a3ac7e806635d9dcfc6fc27db95d3e53d1";
    private static final String OPENRR_DLL = "OpenNrRrRuntime.dll";
    // Where the runtime loads its kernels from (OnrRrCreateInfo.data_dir).
    private static final String OPENRR_KERNELS = "opennr-rr/shaders/";
    private static final String STREAMLINE_ZIP = "https://github.com/NVIDIA-RTX/Streamline/releases/download/v%1$s/streamline-sdk-v%1$s.zip";
    // native/src/present/streamline.cpp, kRequiredDlls.
    private static final List<String> STREAMLINE_DLLS = List.of(
        "sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll", "nvngx_dlssg.dll");
    // Pinned to the release bin/x64 files used to build and validate this version.
    private static final String STREAMLINE_RELEASE = "2.14.16";
    private static final Map<String, String> STREAMLINE_HASHES = Map.of(
        "sl.interposer.dll", "b1d7395aebd7b9722841d64dcf7433680020b6a8e421f851c16d5ba0c2182edf",
        "sl.common.dll", "38eea3b4209afc455636ea372b5933d65fcc13becec6c84d101dcfc4d8648f75",
        "sl.dlss_g.dll", "3ed9538df724993bea8a050195a6a78b9c8c8a566d5b05ade477aab3c390e90f",
        "sl.reflex.dll", "443577e869352436ff7ec8f4d9c90418d3e95368436ce219261e0f4f07a38122",
        "sl.pcl.dll", "5698c38e722318681f215c9fe68e45b9bedd51378acc699d8eee26e961e57770",
        "nvngx_dlssg.dll", "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7");
    private static final Object INSTALL = new Object();
    private static boolean cancelled;

    static void cancelInstallation() {
        synchronized (INSTALL) {
            cancelled = true;
        }
    }

    // The ground-level dataset the Prague sky model's README links.
    private static final String PRAGUE_URL =
        "https://drive.usercontent.google.com/download?id=1IflyFZTJxC_N298yXq_2GK4ycIsVJZk6&export=download&confirm=t";
    private static final String PRAGUE = "PragueSkyModelGround.dat";
    // What that link served on 12-09 (the copy the renderer is built and
    // measured with, .tmp/sdk/prague): native code parses the file, so a
    // download must be that one.
    private static final String PRAGUE_SHA256 = "76bd619dc6dfcbc900c2996436dd6cf68197c03e3982fe5580f2b109ce1c71c2";

    private static Path dir;
    private static volatile String setupStatus = "Up to date";
    public static String setupStatus() { return setupStatus; }

    private static Path preference(Kind kind) {
        return dir.resolve("skip-" + kind.name().toLowerCase(Locale.ROOT));
    }

    static void skip(List<Kind> kinds) {
        for (Kind kind : kinds) {
            try {
                Files.writeString(preference(kind), "1");
                setupStatus = "Some skipped";
            } catch (IOException | SecurityException failure) {
                LOGGER.warn("Could not remember skipped component {}", kind, failure);
            }
        }
    }

    public static void showOnNextLaunch() {
        if (dir == null) return;
        try {
            for (Kind kind : Kind.values()) Files.deleteIfExists(preference(kind));
            setupStatus = "If needed on restart";
        } catch (IOException | SecurityException failure) {
            setupStatus = "Could not save";
            LOGGER.warn("Could not restore optional setup", failure);
        }
    }

    private static String streamlineVersion = "";
    // NVIDIA's DLL is for OpenRR, which takes OPENRR_DLSS_TAG's release alone.
    private static boolean dlssReleaseOnly;

    // Minecraft starts after this returns, whatever happens here. On a PC that
    // cannot run Spectra the user is told why and nothing is fetched. Bench
    // runs are never interrupted.
    @Override
    public void onPreLaunch() {
        try {
            String unsupported = Support.unsupported();
            if (unsupported != null) {
                Support.tell(unsupported);
                return;
            }
            long began = System.nanoTime();
            dir = FabricLoader.getInstance().getGameDir().resolve("renderer");
            RendererNative.load(dir);
            Files.createDirectories(dir);
            // Never clean another launch's staging files. Optional setup can
            // be skipped when a second instance already owns this folder.
            try (var channel = java.nio.channels.FileChannel.open(dir.resolve(".setup.lock"),
                     java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.WRITE);
                 var lock = channel.tryLock()) {
                if (lock == null) return;
                if (!Support.developmentBench()) recoverInstallation(dir);
                List<Kind> missing = missing();
                LOGGER.info("RUNTIME_FILES_CHECKED missing={} dir={} ms={}", missing, dir, (System.nanoTime() - began) / 1_000_000);
                if (missing.isEmpty() || Support.developmentBench()) return;
                if (missing.removeIf(kind -> Files.isRegularFile(preference(kind)))) setupStatus = "Some skipped";
                if (!missing.isEmpty()) RuntimeFilesWindow.run(missing);
            }
        } catch (Throwable failure) {
            LOGGER.warn("RUNTIME_FILES_SETUP_FAILED", failure);
        }
    }

    // What the renderer does not find; empty when it cannot say.
    private static List<Kind> missing() {
        List<Kind> missing = new ArrayList<>();
        String[] names = RendererNative.missingRuntimeFiles();
        if (names == null) return missing;
        for (String name : names) {
            String[] parts = name.split(":", 2);
            switch (parts[0]) {
                case "dlssd" -> {
                    dlssReleaseOnly = parts.length > 1 && parts[1].equals("openrr");
                    missing.add(Kind.DLSS_RR);
                }
                case "openrr" -> missing.add(Kind.OPENRR);
                case "streamline" -> {
                    streamlineVersion = parts.length > 1 ? parts[1] : "";
                    missing.add(Kind.STREAMLINE);
                }
                case "prague" -> missing.add(Kind.PRAGUE);
                default -> { }
            }
        }
        return missing;
    }

    // What the window says `kind` is for: NVIDIA's DLL in place of a copy
    // already here, which OpenRR cannot read or is older than the release,
    // and Streamline's in place of copies older than the renderer's.
    static String purpose(Kind kind) {
        if (kind == Kind.DLSS_RR && Files.exists(dir.resolve(DLSSD)))
            return dlssReleaseOnly
                ? "Replaces the copy here: OpenRR reads only NVIDIA's " + OPENRR_DLSS_TAG.substring(1) + " release."
                : "Replaces the older copy here with NVIDIA's " + DLSS_TAG.substring(1) + " release.";
        if (kind == Kind.STREAMLINE)
            return "Installs the complete NVIDIA Streamline " + streamlineVersion + " runtime for Frame Generation and Reflex.";
        return kind.purpose;
    }

    // Downloads `kind` from its publisher into place. Worker thread; an
    // interrupt stops it, and a failure leaves no partial file behind.
    // Returns what was installed, for the log.
    static String download(Kind kind, Progress progress) throws IOException, InterruptedException {
        HttpClient http = HttpClient.newBuilder()
            .followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(20)).build();
        try {
            Files.createDirectories(dir);
            switch (kind) {
                case DLSS_RR -> {
                    String tag = dlssReleaseOnly ? OPENRR_DLSS_TAG : DLSS_TAG;
                    Path partial = get(http, String.format(DLSS_URL, tag), DLSSD, progress);
                    expectSize(partial, kind.bytes, "GitHub did not send DLSS " + tag);
                    if (!(dlssReleaseOnly ? OPENRR_DLSS_SHA256 : DLSS_SHA256).equals(sha256(partial))) {
                        Files.deleteIfExists(partial);
                        throw new IOException("GitHub did not send DLSS " + tag);
                    }
                    place(kind, Map.of(DLSSD, partial));
                    return "DLSS " + tag;
                }
                case OPENRR -> {
                    Path partial = get(http, OPENRR_URL, "openrr.zip", progress);
                    try {
                        expectSize(partial, kind.bytes, "GitHub did not send OpenRR " + OPENRR_VERSION);
                        placeBytes(kind, openRr(partial), "");
                    } finally {
                        Files.deleteIfExists(partial);
                    }
                    return "OpenRR " + OPENRR_VERSION;
                }
                case STREAMLINE -> {
                    if (streamlineVersion.isBlank()) throw new IOException("the renderer was built without Streamline");
                    Map<String, byte[]> files = RemoteZip.read(http, String.format(STREAMLINE_ZIP, streamlineVersion),
                        prefixed("bin/x64/"), progress);
                    placeBytes(kind, files, "bin/x64/");
                    return "Streamline " + streamlineVersion;
                }
                case PRAGUE -> {
                    Path partial = get(http, PRAGUE_URL, PRAGUE, progress);
                    expectSize(partial, kind.bytes, "Google Drive did not send the dataset");
                    if (!PRAGUE_SHA256.equals(sha256(partial))) {
                        Files.deleteIfExists(partial);
                        throw new IOException("Google Drive did not send the dataset");
                    }
                    place(kind, Map.of(PRAGUE, partial));
                    return "the Prague sky dataset";
                }
            }
            throw new IllegalArgumentException(kind.name());
        } finally {
            http.shutdownNow();
        }
    }

    // Installs `kind` from a file the user picked: the file itself, its
    // siblings (Streamline's DLLs sit together), or the matching entries of
    // an SDK zip. Worker thread.
    static String installFrom(Kind kind, Path picked) throws IOException {
        Files.createDirectories(dir);
        boolean zip = picked.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".zip");
        switch (kind) {
            case DLSS_RR -> {
                Map<String, byte[]> files = zip ? fromZip(picked, Set.of(DLSSD)) : null;
                if (dlssReleaseOnly && !OPENRR_DLSS_SHA256.equals(zip ? sha256(files.get(DLSSD)) : sha256(picked)))
                    throw new IOException(
                        "that is not NVIDIA's " + OPENRR_DLSS_TAG.substring(1) + " release, which OpenRR reads");
                if (zip) placeBytes(kind, files, "");
                else place(kind, Map.of(DLSSD, copy(picked, DLSSD)));
            }
            case STREAMLINE -> {
                if (zip) {
                    placeBytes(kind, fromZip(picked, new LinkedHashSet<>(STREAMLINE_DLLS)), "");
                } else {
                    Path folder = picked.toAbsolutePath().getParent();
                    for (String name : STREAMLINE_DLLS)
                        if (!Files.isRegularFile(folder.resolve(name))) throw new IOException(name + " is not beside it");
                    Map<String, Path> parts = new LinkedHashMap<>();
                    try {
                        for (String name : STREAMLINE_DLLS) parts.put(name, copy(folder.resolve(name), name));
                    } catch (IOException failure) {
                        for (Path partial : parts.values()) Files.deleteIfExists(partial);
                        throw failure;
                    }
                    place(kind, parts);
                }
            }
            case OPENRR -> {
                if (!zip) throw new IOException("that is not openrr-" + OPENRR_VERSION + ".zip");
                placeBytes(kind, openRr(picked), "");
            }
            case PRAGUE -> place(kind, Map.of(PRAGUE, copy(picked, PRAGUE)));
        }
        return picked.getFileName().toString();
    }

    // OpenRR's release zip, once it hashes as the release: its DLL, and its
    // kernels from the zip's opennr-rr.shaders folder into opennr-rr/shaders,
    // where the runtime looks. The DLL, which the renderer looks for, goes
    // into place last.
    private static Map<String, byte[]> openRr(Path zip) throws IOException {
        if (!OPENRR_SHA256.equals(sha256(zip))) throw new IOException("that is not OpenRR " + OPENRR_VERSION);
        Map<String, byte[]> files = new LinkedHashMap<>();
        byte[] dll = null;
        try (ZipFile file = new ZipFile(zip.toFile())) {
            for (var entries = file.entries(); entries.hasMoreElements(); ) {
                var entry = entries.nextElement();
                String name = entry.getName().replace('\\', '/');
                String kernel = name.startsWith("opennr-rr.shaders/") ? name.substring(name.indexOf('/') + 1) : "";
                boolean isKernel = kernel.matches("[A-Za-z0-9_.-]+\\.spv") && !kernel.contains("..");
                if (entry.isDirectory() || !(isKernel || name.equals(OPENRR_DLL))) continue;
                try (InputStream in = file.getInputStream(entry)) {
                    if (isKernel) files.put(OPENRR_KERNELS + kernel, in.readAllBytes());
                    else dll = in.readAllBytes();
                }
            }
        }
        if (dll == null || files.isEmpty()) throw new IOException("OpenRR's zip lacks its DLL or kernels");
        files.put(OPENRR_DLL, dll);
        return files;
    }

    private static String sha256(Path file) throws IOException {
        try (InputStream in = Files.newInputStream(file)) {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] buffer = new byte[1 << 16];
            for (int read; (read = in.read(buffer)) >= 0; ) digest.update(buffer, 0, read);
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException unavailable) {
            throw new IOException(unavailable);
        }
    }

    private static String sha256(byte[] bytes) throws IOException {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException unavailable) {
            throw new IOException(unavailable);
        }
    }

    private static Set<String> prefixed(String prefix) {
        Set<String> names = new LinkedHashSet<>();
        for (String name : STREAMLINE_DLLS) names.add(prefix + name);
        return names;
    }

    // A unique staging file also isolates concurrent game launches.
    private static Path get(HttpClient http, String url, String name, Progress progress)
        throws IOException, InterruptedException {
        HttpResponse<InputStream> response = http.send(
            HttpRequest.newBuilder(URI.create(url)).timeout(ANSWER).build(), HttpResponse.BodyHandlers.ofInputStream());
        Path partial = Files.createTempFile(dir, "spectra-", ".part");
        boolean whole = false;
        try (InputStream in = response.body()) {
            if (response.statusCode() != 200) throw new IOException("HTTP " + response.statusCode());
            if (response.headers().firstValue("Content-Type").orElse("").startsWith("text/html"))
                throw new IOException("the server sent a web page, not the file");
            long length = response.headers().firstValueAsLong("Content-Length").orElse(-1L);
            try (var out = Files.newOutputStream(partial)) {
                byte[] buffer = new byte[1 << 16];
                long done = 0;
                progress.bytes(0, length);
                for (int read; (read = in.read(buffer)) >= 0; ) {
                    if (Thread.interrupted()) throw new InterruptedException();
                    out.write(buffer, 0, read);
                    done += read;
                    progress.bytes(done, length);
                }
            }
            whole = true;
        } finally {
            if (!whole) Files.deleteIfExists(partial);
        }
        return partial;
    }

    // A file of another size is not the one asked for.
    private static void expectSize(Path partial, long bytes, String failure) throws IOException {
        if (Files.size(partial) == bytes) return;
        Files.deleteIfExists(partial);
        throw new IOException(failure);
    }

    private static Path copy(Path source, String name) throws IOException {
        Path partial = Files.createTempFile(dir, "spectra-", ".part");
        Files.copy(source, partial, StandardCopyOption.REPLACE_EXISTING);
        return partial;
    }

    // The named entries of a local zip, anywhere in it; the release build's
    // bin/x64 or lib/.../rel is preferred over development builds.
    private static Map<String, byte[]> fromZip(Path zip, Set<String> names) throws IOException {
        Map<String, byte[]> found = new LinkedHashMap<>();
        try (ZipFile file = new ZipFile(zip.toFile())) {
            for (String name : names) {
                var entry = file.stream()
                    .filter(e -> !e.isDirectory() && (e.getName().equals(name) || e.getName().endsWith("/" + name)))
                    .min(java.util.Comparator.comparingInt(e -> e.getName().contains("/development/") ? 1 : 0))
                    .orElseThrow(() -> new IOException(name + " is not in that zip"));
                try (InputStream in = file.getInputStream(entry)) {
                    found.put(name, in.readAllBytes());
                }
            }
        }
        return found;
    }

    private static void placeBytes(Kind kind, Map<String, byte[]> files, String prefix) throws IOException {
        Map<String, Path> parts = new LinkedHashMap<>();
        try {
            for (Map.Entry<String, byte[]> file : files.entrySet()) {
                String name = file.getKey().substring(prefix.length());
                Path partial = Files.createTempFile(dir, "spectra-", ".part");
                parts.put(name, partial);
                Files.write(partial, file.getValue());
            }
        } catch (IOException failure) {
            for (Path partial : parts.values()) Files.deleteIfExists(partial);
            throw failure;
        }
        place(kind, parts);
    }

    // Checks every part, then moves them all into place. DLLs must be Windows
    // DLLs; NGX and Streamline check NVIDIA's signatures when they load them.
    private static void place(Kind kind, Map<String, Path> parts) throws IOException {
        try {
            for (Map.Entry<String, Path> part : parts.entrySet()) {
                if (!part.getKey().endsWith(".dll")) continue;
                try (InputStream in = Files.newInputStream(part.getValue())) {
                    byte[] head = in.readNBytes(2);
                    if (head.length != 2 || head[0] != 'M' || head[1] != 'Z')
                        throw new IOException(part.getKey() + " is not a Windows DLL");
                }
            }
            if (kind == Kind.STREAMLINE) {
                publishStreamline(dir, parts, streamlineVersion);
            } else {
                synchronized (INSTALL) {
                    checkActive();
                    for (Map.Entry<String, Path> part : parts.entrySet()) {
                        Path destination = dir.resolve(part.getKey());
                        Files.createDirectories(destination.getParent());
                        Files.move(part.getValue(), destination,
                            StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                    }
                }
            }
        } finally {
            for (Path partial : parts.values()) Files.deleteIfExists(partial);
        }
        LOGGER.info("RUNTIME_FILES_INSTALLED kind={} files={} dir={}", kind, parts.keySet(), dir);
    }

    private static boolean plainDirectory(Path path) throws IOException {
        var attributes = Files.readAttributes(path, java.nio.file.attribute.BasicFileAttributes.class,
            java.nio.file.LinkOption.NOFOLLOW_LINKS);
        return attributes.isDirectory() && !attributes.isSymbolicLink() && !attributes.isOther()
            && path.toRealPath().equals(path.toRealPath(java.nio.file.LinkOption.NOFOLLOW_LINKS));
    }

    private static void removeStage(Path folder) throws IOException {
        for (String name : STREAMLINE_DLLS) {
            Path file = folder.resolve(name);
            if (Files.isRegularFile(file, java.nio.file.LinkOption.NOFOLLOW_LINKS)) Files.deleteIfExists(file);
        }
        try { Files.deleteIfExists(folder); }
        catch (java.nio.file.DirectoryNotEmptyException kept) { /* Preserve unrelated files. */ }
    }

    // The only staging names this installer owns are generated by
    // Files.createTempFile and Files.createTempDirectory. Never follow links.
    static void recoverInstallation(Path root) throws IOException {
        Path target = root.resolve("streamline-" + STREAMLINE_RELEASE);
        try (var children = Files.newDirectoryStream(root)) {
            for (Path item : children) {
                String name = item.getFileName().toString();
                try {
                    if (name.matches("spectra-[0-9]+\\.part")
                            && Files.isRegularFile(item, java.nio.file.LinkOption.NOFOLLOW_LINKS)) {
                        Files.deleteIfExists(item);
                    } else if (name.matches("\\.streamline-[0-9]+(\\.previous)?")
                            && plainDirectory(item)) {
                        if (name.endsWith(".previous") && Files.notExists(target) && verifiedSet(item)) {
                            Files.move(item, target, StandardCopyOption.ATOMIC_MOVE);
                        } else {
                            removeStage(item);
                        }
                    }
                } catch (IOException | SecurityException busy) {
                    LOGGER.warn("Could not finish optional setup cleanup for {}", item, busy);
                }
            }
        }
    }

    private static boolean verifiedSet(Path folder) throws IOException {
        for (String name : STREAMLINE_DLLS) {
            Path file = folder.resolve(name);
            if (!Files.isRegularFile(file, java.nio.file.LinkOption.NOFOLLOW_LINKS)
                || !STREAMLINE_HASHES.get(name).equals(sha256(file))) return false;
        }
        return true;
    }

    private static void checkActive() throws IOException {
        if (cancelled || Thread.currentThread().isInterrupted()) throw new IOException("Installation cancelled");
    }

    // Only a complete directory becomes visible to the native loader. A
    // flat installation from an earlier release is never overwritten.
    static void publishStreamline(Path root, Map<String, Path> parts, String version) throws IOException {
        if (!STREAMLINE_RELEASE.equals(version) || !parts.keySet().equals(STREAMLINE_HASHES.keySet())) {
            throw new IOException("Expected the complete Streamline " + STREAMLINE_RELEASE + " runtime");
        }
        for (String name : STREAMLINE_DLLS) {
            if (!STREAMLINE_HASHES.get(name).equals(sha256(parts.get(name)))) {
                throw new IOException(name + " does not match Streamline " + version);
            }
        }
        Path stage = Files.createTempDirectory(root, ".streamline-");
        Path target = root.resolve("streamline-" + version);
        Path backup = null;
        try {
            for (String name : STREAMLINE_DLLS) {
                Files.move(parts.get(name), stage.resolve(name), StandardCopyOption.ATOMIC_MOVE);
            }
            synchronized (INSTALL) {
                checkActive();
                if (Files.exists(target)) {
                    if (!plainDirectory(target)) throw new IOException("Streamline folder is a link. Original kept.");
                    backup = stage.resolveSibling(stage.getFileName() + ".previous");
                    Files.move(target, backup, StandardCopyOption.ATOMIC_MOVE);
                }
                try {
                    Files.move(stage, target, StandardCopyOption.ATOMIC_MOVE);
                } catch (IOException failure) {
                    if (backup != null) {
                        try { Files.move(backup, target, StandardCopyOption.ATOMIC_MOVE); }
                        catch (IOException rollback) { failure.addSuppressed(rollback); }
                    }
                    throw failure;
                }
            }
            // Remove only the old runtime files. Unknown files in a previous
            // directory belong to the player and must survive a repair.
            if (backup != null) {
                try {
                    if (plainDirectory(backup)) removeStage(backup);
                } catch (IOException | SecurityException kept) {
                    LOGGER.warn("Left previous Streamline files in {}", backup, kept);
                }
            }
        } finally {
            if (Files.isDirectory(stage)) {
                for (String name : STREAMLINE_DLLS) Files.deleteIfExists(stage.resolve(name));
                Files.deleteIfExists(stage);
            }
        }
    }
}
