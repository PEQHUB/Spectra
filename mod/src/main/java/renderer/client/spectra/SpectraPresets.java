package renderer.client.spectra;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import renderer.client.spectra.SpectraSettings.Setting;

// Presets are JSON files in config/spectra/presets/: {"format":1,"settings":{...}}.
// A saved preset holds the look (every setting but Output and Interface:
// display peak, tone mapping, camera, white balance, sky, emitters and Ray
// Reconstruction); an export holds every setting. Loading applies what the
// file holds and returns the look settings it omits to their defaults.
final class SpectraPresets {
    static final String REFERENCE = "Reference";
    private static final int MAX_NAME = 48;
    private static final Set<String> RESERVED = Set.of("con", "prn", "aux", "nul",
        "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
        "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9");
    private static final DateTimeFormatter STAMP = DateTimeFormatter.ofPattern("yyyy-MM-dd HH.mm.ss", Locale.ROOT);

    record Preset(String name, Path file) { }

    private SpectraPresets() { }

    static List<Preset> list() {
        List<Preset> presets = new ArrayList<>();
        try {
            Path dir = SpectraSettings.presetDir();
            if (!Files.isDirectory(dir)) return presets;
            try (DirectoryStream<Path> files = Files.newDirectoryStream(dir, "*.json")) {
                for (Path file : files) {
                    String name = file.getFileName().toString();
                    if (Files.isRegularFile(file)) presets.add(new Preset(name.substring(0, name.length() - 5), file));
                }
            }
            presets.sort((a, b) -> a.name().compareToIgnoreCase(b.name()));
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not list Spectra presets");
        }
        return presets;
    }

    // Null when usable as a file name, otherwise why not.
    static String validate(String name) {
        String trimmed = name == null ? "" : name.strip();
        if (trimmed.isEmpty()) return "Type a name";
        if (trimmed.length() > MAX_NAME) return "At most " + MAX_NAME + " characters";
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (c < 32 || "<>:\"/\\|?*".indexOf(c) >= 0) return "Not allowed in a name: " + (c < 32 ? "control" : c);
        }
        if (trimmed.endsWith(".")) return "A name cannot end with a dot";
        String base = trimmed.toLowerCase(Locale.ROOT);
        int dot = base.indexOf('.');
        if (RESERVED.contains(dot < 0 ? base : base.substring(0, dot))) return "Windows reserves that name";
        if (base.equals(REFERENCE.toLowerCase(Locale.ROOT))) return "Reference is built in";
        return null;
    }

    static Path fileFor(String name) { return SpectraSettings.presetDir().resolve(name.strip() + ".json"); }

    static boolean exists(String name) {
        try { return Files.exists(fileFor(name)); } catch (Throwable failure) { return false; }
    }

    // Writes the current look under that name; true on success.
    static boolean save(String name) {
        try {
            JsonObject root = new JsonObject();
            root.addProperty("format", SpectraSettings.FORMAT);
            root.add("settings", SpectraSettings.values(true));
            SpectraSettings.write(fileFor(name), root);
            return true;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not save a Spectra preset");
            return false;
        }
    }

    // Writes every setting to a new timestamped file; its name or null.
    static String export() {
        try {
            String name = "Spectra export " + LocalDateTime.now().format(STAMP);
            JsonObject root = new JsonObject();
            root.addProperty("format", SpectraSettings.FORMAT);
            root.add("settings", SpectraSettings.values(false));
            SpectraSettings.write(fileFor(name), root);
            return name;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not export Spectra settings");
            return null;
        }
    }

    static boolean delete(Preset preset) {
        try { return Files.deleteIfExists(preset.file()); }
        catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not delete a Spectra preset");
            return false;
        }
    }

    // Values to apply, or null when the file is unreadable. Invalid entries
    // are skipped and counted in invalid[0].
    static Map<Setting, Double> read(Preset preset, int[] invalid) {
        try {
            JsonObject root = SpectraSettings.readObject(preset.file());
            JsonElement settings = root.get("settings");
            if (settings == null || !settings.isJsonObject()) return null;
            Map<Setting, Double> values = new LinkedHashMap<>();
            invalid[0] = SpectraSettings.readValues(settings.getAsJsonObject(), values);
            for (Setting setting : SpectraSettings.SETTINGS)
                if (setting.presettable) values.putIfAbsent(setting, setting.def);
            return values;
        } catch (Throwable failure) {
            return null;
        }
    }

    // The built-in Reference: every look setting at its default.
    static Map<Setting, Double> reference() {
        Map<Setting, Double> values = new LinkedHashMap<>();
        for (Setting setting : SpectraSettings.SETTINGS) if (setting.presettable) values.put(setting, setting.def);
        return values;
    }

    static void openFolder() {
        try {
            Path dir = SpectraSettings.presetDir();
            Files.createDirectories(dir);
            com.mojang.blaze3d.Blaze3D.openPath(dir);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not open the Spectra preset folder");
        }
    }
}
