package renderer.client.spectra;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonPrimitive;
import com.google.gson.Strictness;
import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;
import com.mojang.logging.LogUtils;
import java.io.IOException;
import java.io.StringReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.DoubleConsumer;
import java.util.function.DoubleFunction;
import java.util.function.DoubleSupplier;
import java.util.function.DoubleToIntFunction;
import java.util.function.Supplier;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import org.slf4j.Logger;
import renderer.client.RendererClient;
import renderer.client.nativebridge.RendererNative;
import renderer.client.presentation.FlipGpuSurface;
import renderer.seam.R2Settings;

// Spectra's settings: one registry of typed entries, their persistence in
// config/spectra.json and the sinks that hand them to the renderer. A new
// setting is one entry here plus its native consumer; the screen, search,
// presets, undo and persistence pick it up from the registry.
public final class SpectraSettings {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final Gson PRETTY = new GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create();
    static final int FORMAT = 5;

    public enum Category {
        GRAPHICS("graphics", "Graphics",
            "Rendering quality, Ray Reconstruction and path tracing.",
            "Quality", "Upscaling", "World detail", "Path tracing", "Radiance cache", "Loading"),
        DISPLAY("display", "Display",
            "The signal sent to your display, and how frames are paced and generated.",
            "Output", "Frame pacing", "Frame Generation"),
        PICTURE("picture", "Picture",
            "How the scene's light becomes the picture: tone and white balance.",
            "Tone", "White balance"),
        EYE("eye", "Eye",
            "Exposure, and what an eye adds to it: adaptation, glare and night vision.",
            "Exposure", "PsychoVisual", "Glare", "Night"),
        WORLD("world", "World",
            "The sky, the sun and moon, the clouds and the water.",
            "Sky", "Clouds", "Water"),
        LIGHTS("lights", "Lights",
            "Glowing blocks, held torches and the flashlight.",
            "Glowing blocks", "Held torches", "Flashlight"),
        INTERFACE("interface", "Interface",
            "How this menu opens, and whether it pauses the game.",
            "Menu");

        public final String id, label, subtitle;
        // The page's sections, in the order they show.
        final List<String> sections;

        Category(String id, String label, String subtitle, String... sections) {
            this.id = id;
            this.label = label;
            this.subtitle = subtitle;
            this.sections = List.of(sections);
        }

        static Category byId(String id) {
            for (Category category : values()) if (category.id.equals(id)) return category;
            return null;
        }
    }

    public enum Apply {
        LIVE("Live"),
        DISPLAY("Reconfigures display");

        public final String label;

        Apply(String label) { this.label = label; }
    }

    public enum ActionKind { OPEN_KEY_BINDS, SHOW_SETUP }

    // Dirty-flag sinks, flushed in order. A sink also clears the sinks it covers.
    static final class Sink {
        private final Runnable send;
        private Sink[] covers = new Sink[0];
        boolean dirty;

        Sink(Runnable send) { this.send = send; }
    }

    private static final Sink RAY_SINK = new Sink(SpectraSettings::sendRayReconstruction);
    private static final Sink OUTPUT_SINK = new Sink(SpectraSettings::applyOutputControls);
    private static final Sink DISPLAY_SINK = new Sink(SpectraSettings::applyDisplayMode);
    private static final Sink RENDERER_SINK = new Sink(SpectraSettings::sendRenderer);
    private static final Sink PACING_SINK = new Sink(SpectraSettings::sendPacing);
    private static final Sink BOOST_SINK = new Sink(SpectraSettings::sendBoost);
    private static final Sink[] SINKS = {DISPLAY_SINK, OUTPUT_SINK, RAY_SINK, RENDERER_SINK, PACING_SINK, BOOST_SINK};

    static {
        DISPLAY_SINK.covers = new Sink[] {OUTPUT_SINK};
    }

    // ----------------------------------------------------------------- entries

    public abstract static class Entry {
        public final String id, label, description;
        public final Category category;
        public final String section;
        // Behind its section's More row: rarely changed.
        boolean more;
        String meaning = "", source = "";
        // Left out of its category's list while this holds, when the other
        // settings make it meaningless; search still lists it, dimmed by its
        // inertWhen.
        BooleanSupplier hiddenWhen;
        // non-null: what holds now, for the hover card (the active output, the
        // meter's reading, what Reflex or frame generation can do here).
        Supplier<String> status;
        private final String searchText;

        Entry(String id, Category category, String section, String label, String description) {
            this.id = id;
            this.category = category;
            this.section = section;
            this.label = label;
            this.description = description;
            this.searchText = (label + "\n" + description + "\n" + id).toLowerCase(Locale.ROOT);
        }

        boolean matches(String[] terms) {
            for (String term : terms) if (!searchText.contains(term)) return false;
            return true;
        }

        public boolean hidden() {
            try { return hiddenWhen != null && hiddenWhen.getAsBoolean(); } catch (Throwable failure) { return false; }
        }

        public String statusText() {
            try { return status == null ? null : status.get(); } catch (Throwable failure) { return "Unavailable"; }
        }
    }

    public abstract static class Setting extends Entry {
        final double def;
        double value;
        Apply apply = Apply.LIVE;
        boolean historyFree, presettable;
        Sink sink;
        String legacyKey;
        String unit = "";
        BooleanSupplier inertWhen, lockedWhen;
        String inertReason = "", lockedReason = "";
        // non-null: the reason, when it depends on why the setting is inert.
        Supplier<String> inertWhy;
        // Renderer settings packet: its id (r2_settings.h) and this setting's
        // place in the packet; 0 and -1 for the others.
        int wire, slot = -1;
        // The renderer's refusal of this setting's last value, shown on its row
        // until refusalUntil.
        String refusal;
        long refusalUntil;
        // A Minecraft option shown here (mirror): read from and written to
        // Minecraft, never saved, preset or reset by Spectra.
        DoubleSupplier mirrorRead;
        DoubleConsumer mirrorWrite;
        // A value for this session only: sent, never saved or preset.
        boolean sessionOnly;

        Setting(String id, Category category, String section, String label, String description, double def) {
            super(id, category, section, label, description);
            this.def = def;
            this.value = def;
        }

        public double value() { return value; }
        public double defaultValue() { return def; }
        public boolean modified() { return mirrorRead == null && value != def; }

        boolean mirrored() { return mirrorRead != null; }

        // History-free display controls are what A/B compares; a display
        // reconfiguration is never swapped.
        boolean abSwapped() { return historyFree && apply == Apply.LIVE; }

        public boolean inert() {
            try { return inertWhen != null && inertWhen.getAsBoolean(); } catch (Throwable failure) { return false; }
        }

        public boolean locked() {
            try { return lockedWhen != null && lockedWhen.getAsBoolean(); } catch (Throwable failure) { return false; }
        }

        public String inertText() {
            try { return inertWhy != null ? inertWhy.get() : inertReason; } catch (Throwable failure) { return inertReason; }
        }

        // UI input: the nearest valid value, or NaN when nothing is usable.
        abstract double sanitize(double raw);

        // File input: the value, or NaN when invalid or out of range.
        abstract double parse(JsonElement element);

        abstract JsonElement json(double value);

        public abstract String format(double value);

        abstract String domain();

        // The value the renderer settings packet carries.
        double wireValue() { return value; }
    }

    public static final class Slider extends Setting {
        static final double DETENT = 0.08;
        final boolean log;
        final double softMin, softMax, hardMin, hardMax;
        final double fine, normal, coarse;
        final int decimals;
        String zeroLabel; // non-null: 0 is valid below hardMin, shown as this label
        // > 0: values are whole multiples of it, typed ones too.
        double quantum;
        // non-null: what the tooltip says of the range instead.
        String domainText;
        // non-null: named values the row's list offers.
        Picks picks;
        // non-null: the track shows, at each value, the colour the setting
        // gives there (opaque ARGB, emitterArgb).
        DoubleToIntFunction swatch;
        // Double-valued: the renderer settings packet's domains are checked in
        // double, where a float's rounding could step outside them.
        boolean precise;
        DoubleFunction<String> formatter; // non-null: how the value is shown

        Slider(String id, Category category, String section, String label, String description, double def,
               boolean log, double softMin, double softMax, double hardMin, double hardMax,
               double fine, double normal, double coarse, int decimals) {
            super(id, category, section, label, description, def);
            this.log = log;
            this.softMin = softMin;
            this.softMax = softMax;
            this.hardMin = hardMin;
            this.hardMax = hardMax;
            this.fine = fine;
            this.normal = normal;
            this.coarse = coarse;
            this.decimals = decimals;
        }

        @Override double sanitize(double raw) {
            if (Double.isNaN(raw)) return Double.NaN;
            if (zeroLabel != null && raw <= 0) return 0;
            double clamped = Math.clamp(raw, hardMin, hardMax);
            if (quantum > 0) clamped = Math.clamp(Math.rint(clamped / quantum) * quantum, hardMin, hardMax);
            // A whole-number slider takes whole numbers, typed ones too.
            if (decimals == 0) clamped = Math.rint(clamped);
            return precise ? clamped : (float) clamped;
        }

        @Override double parse(JsonElement element) {
            if (element == null || !element.isJsonPrimitive() || !element.getAsJsonPrimitive().isNumber()) return Double.NaN;
            double value = precise ? element.getAsDouble() : (float) element.getAsDouble();
            if (!Double.isFinite(value)) return Double.NaN;
            if (zeroLabel != null && value == 0) return 0;
            return value < hardMin || value > hardMax ? Double.NaN : value;
        }

        @Override JsonElement json(double value) { return precise ? new JsonPrimitive(value) : new JsonPrimitive((float) value); }

        @Override public String format(double value) {
            if (zeroLabel != null && value == 0) return zeroLabel;
            if (formatter != null) return formatter.apply(value);
            return number(value) + unit;
        }

        String number(double value) {
            int places = decimals;
            if (log && value > 0) {
                places = Math.clamp(2 - (int) Math.floor(Math.log10(value)), 0, decimals);
                // A double-valued setting shows the digits it holds: 131.8 km, not 132.
                if (precise) while (places < decimals && round(value, places) != value) places++;
            }
            return String.format(Locale.ROOT, "%." + places + "f", value);
        }

        String bare(double value) {
            if (zeroLabel != null && value == 0) return zeroLabel;
            String text = String.format(Locale.ROOT, "%.6f", value);
            text = text.indexOf('.') < 0 ? text : text.replaceAll("0+$", "").replaceAll("\\.$", "");
            return text;
        }

        // "Range 0–100%", or the slider's span and what may be typed.
        @Override String domain() {
            if (domainText != null) return domainText;
            String soft = number(softMin) + "–" + number(softMax) + unit;
            String hard;
            if (hardMax >= Float.MAX_VALUE) {
                hard = hardMin <= -Float.MAX_VALUE ? "any value" : hardMin == 0 ? "0 or more"
                    : hardMin <= Float.MIN_NORMAL ? "above 0" : bare(hardMin) + unit + " or more";
            } else {
                hard = bare(hardMin) + "–" + bare(hardMax) + unit;
            }
            String range = hard.equals(soft) ? "Range " + soft : "Slider " + soft + " · type " + hard;
            return zeroLabel == null ? range : range + ", or " + zeroLabel;
        }

        // Track position in [0, 1] over the soft range.
        double position(double value) {
            if (zeroLabel != null) {
                if (value <= 0) return 0;
                return DETENT + (1 - DETENT) * inner(value);
            }
            return inner(value);
        }

        double defaultPosition() { return position(def); }

        private double inner(double value) {
            double t;
            if (log) t = value <= 0 ? 0 : (Math.log(value) - Math.log(softMin)) / (Math.log(softMax) - Math.log(softMin));
            else t = (value - softMin) / (softMax - softMin);
            return Double.isFinite(t) ? Math.clamp(t, 0, 1) : 0;
        }

        double fromPosition(double position) {
            double t = Math.clamp(position, 0, 1);
            if (zeroLabel != null) {
                if (t < DETENT * 0.6) return 0;
                t = Math.max(0, (t - DETENT) / (1 - DETENT));
            }
            double value = log ? Math.exp(Math.log(softMin) + t * (Math.log(softMax) - Math.log(softMin)))
                : softMin + t * (softMax - softMin);
            value = log ? significant(value) : round(value, decimals);
            return sanitize(Math.clamp(value, softMin, softMax));
        }

        private double significant(double value) {
            if (value <= 0) return value;
            int places = Math.clamp(2 - (int) Math.floor(Math.log10(value)), 0, decimals);
            return round(value, places);
        }

        // One step; stays inside the soft range when the value already is.
        double step(double value, int direction, double size) {
            double next;
            double lowest = Math.max(softMin, hardMin);
            if (zeroLabel != null && value == 0) {
                if (direction < 0) return 0;
                next = lowest;
            } else {
                next = round(value + direction * size, decimals);
                if (zeroLabel != null && direction < 0 && next < lowest) return value > lowest ? lowest : 0;
            }
            if (value >= softMin && value <= softMax) next = Math.clamp(next, softMin, softMax);
            return sanitize(next);
        }

        double snap(double value) {
            if (zeroLabel != null && value == 0) return 0;
            return sanitize(Math.clamp(round(Math.rint(value / coarse) * coarse, decimals), softMin, softMax));
        }
    }

    public static final class Choice extends Setting {
        final String[] keys, labels, details;
        final int[] codes;
        final boolean stringValued;

        Choice(String id, Category category, String section, String label, String description, int defIndex,
               String[] keys, int[] codes, String[] labels, String[] details) {
            super(id, category, section, label, description, defIndex);
            this.keys = keys;
            this.codes = codes;
            this.labels = labels;
            this.details = details;
            this.stringValued = keys != null;
        }

        int size() { return labels.length; }

        int index() { return index(value); }

        int index(double value) { return Math.clamp((int) Math.rint(value), 0, labels.length - 1); }

        int code(double value) { return codes[index(value)]; }

        String key() { return keys[index()]; }

        @Override double sanitize(double raw) {
            if (Double.isNaN(raw)) return Double.NaN;
            return Math.clamp((int) Math.rint(Math.clamp(raw, -1e6, 1e6)), 0, labels.length - 1);
        }

        @Override double parse(JsonElement element) {
            if (element == null || !element.isJsonPrimitive()) return Double.NaN;
            JsonPrimitive primitive = element.getAsJsonPrimitive();
            if (stringValued) {
                if (!primitive.isString()) return Double.NaN;
                String text = primitive.getAsString();
                for (int i = 0; i < keys.length; i++) if (keys[i].equals(text)) return i;
                return Double.NaN;
            }
            if (!primitive.isNumber()) return Double.NaN;
            double number = primitive.getAsDouble();
            for (int i = 0; i < codes.length; i++) if (codes[i] == number) return i;
            return Double.NaN;
        }

        @Override JsonElement json(double value) {
            int index = index(value);
            return stringValued ? new JsonPrimitive(keys[index]) : new JsonPrimitive(codes[index]);
        }

        @Override public String format(double value) { return labels[index(value)]; }

        @Override String domain() { return "One of " + String.join(", ", labels); }

        @Override double wireValue() { return codes[index()]; }
    }

    public static final class Toggle extends Setting {
        // The switch in its section's heading: the section's other rows hide
        // while it is off.
        boolean heading;

        Toggle(String id, Category category, String section, String label, String description, boolean def) {
            super(id, category, section, label, description, def ? 1 : 0);
        }

        public boolean on() { return value != 0; }

        @Override double sanitize(double raw) { return Double.isNaN(raw) ? Double.NaN : raw != 0 ? 1 : 0; }

        @Override double parse(JsonElement element) {
            if (element == null || !element.isJsonPrimitive()) return Double.NaN;
            JsonPrimitive primitive = element.getAsJsonPrimitive();
            if (primitive.isBoolean()) return primitive.getAsBoolean() ? 1 : 0;
            if (primitive.isNumber()) {
                double number = primitive.getAsDouble();
                return number == 0 || number == 1 ? number : Double.NaN;
            }
            return Double.NaN;
        }

        @Override JsonElement json(double value) { return new JsonPrimitive(value != 0); }

        @Override public String format(double value) { return value != 0 ? "On" : "Off"; }

        @Override String domain() { return "On or Off"; }
    }

    public static final class Readout extends Entry {
        final Supplier<String> value;
        final ActionKind action;
        final String button;

        Readout(String id, Category category, String section, String label, String description,
                Supplier<String> value, ActionKind action, String button) {
            super(id, category, section, label, description);
            this.value = value;
            this.action = action;
            this.button = button;
        }

        public String text() {
            try {
                String text = value.get();
                return text == null ? "" : text;
            } catch (Throwable failure) { return "Unavailable"; }
        }
    }

    // Named values for a slider, picked from its row's list; picking one also
    // sets the mode choice to the index under which the slider applies.
    public static final class Picks extends Entry {
        final Slider target;
        final Choice mode;
        final int modeIndex;
        final double[] values;
        final String[] labels, details;

        Picks(String id, Category category, String section, String label, String description, Slider target,
              Choice mode, int modeIndex, double[] values, String[] labels, String[] details) {
            super(id, category, section, label, description);
            this.target = target;
            this.mode = mode;
            this.modeIndex = modeIndex;
            this.values = values;
            this.labels = labels;
            this.details = details;
        }

        int size() { return values.length; }

        // The pick in effect, or -1.
        int index() {
            if (mode.index() != modeIndex) return -1;
            for (int i = 0; i < values.length; i++) if (target.value == values[i]) return i;
            return -1;
        }

        // The pick nearest the slider's value.
        int nearest() {
            int best = 0;
            for (int i = 1; i < values.length; i++) {
                if (Math.abs(values[i] - target.value) < Math.abs(values[best] - target.value)) best = i;
            }
            return best;
        }
    }

    // ---------------------------------------------------------------- registry

    private static final List<Entry> ENTRY_LIST = new ArrayList<>();
    private static final List<Setting> SETTING_LIST = new ArrayList<>();
    private static final Map<String, Setting> BY_ID = new HashMap<>();
    public static final List<Entry> ENTRIES = Collections.unmodifiableList(ENTRY_LIST);
    public static final List<Setting> SETTINGS = Collections.unmodifiableList(SETTING_LIST);

    private static <T extends Entry> T add(T entry) {
        ENTRY_LIST.add(entry);
        if (entry instanceof Setting setting) {
            SETTING_LIST.add(setting);
            BY_ID.put(setting.id, setting);
        }
        return entry;
    }

    private static <T extends Setting> T live(T setting, Sink sink, String legacyKey, String meaning, String source) {
        setting.sink = sink;
        setting.legacyKey = legacyKey;
        setting.meaning = meaning;
        setting.source = source;
        return setting;
    }

    // A Minecraft option shown in Spectra: Minecraft keeps its value.
    private static <T extends Setting> T mirror(T setting, DoubleSupplier read, DoubleConsumer write,
                                                String meaning, String source) {
        setting.mirrorRead = read;
        setting.mirrorWrite = write;
        setting.meaning = meaning;
        setting.source = source;
        return setting;
    }

    // The renderer settings packet's settings, in packet order.
    private static final List<Setting> RENDERER_LIST = new ArrayList<>();

    // A setting the renderer settings packet carries under `wire`. Its domain
    // must be the native one (seam/renderer_settings.cpp) and its default the
    // native default, so that a fresh config sends what native already has.
    private static <T extends Setting> T renderer(T setting, int wire, String meaning, String source) {
        live(setting, RENDERER_SINK, null, meaning, source);
        setting.wire = wire;
        setting.slot = RENDERER_LIST.size();
        setting.presettable = true;
        RENDERER_LIST.add(setting);
        return add(setting);
    }

    private static Slider precise(String id, Category category, String section, String label, String description,
                                  double def, boolean log, double softMin, double softMax, double hardMin, double hardMax,
                                  double fine, double normal, double coarse, int decimals) {
        Slider slider = new Slider(id, category, section, label, description, def, log, softMin, softMax, hardMin, hardMax,
            fine, normal, coarse, decimals);
        slider.precise = true;
        return slider;
    }

    private static Slider unit(Slider slider, String unit) {
        slider.unit = unit;
        return slider;
    }

    // Shows a sign on positive values: "+0.5 EV".
    private static Slider signed(Slider slider, String unit) {
        String pattern = "%+." + slider.decimals + "f" + unit;
        String plusZero = String.format(Locale.ROOT, pattern, 0.0), minusZero = String.format(Locale.ROOT, pattern, -0.0);
        String zero = plusZero.substring(1);
        slider.unit = unit;
        slider.formatter = value -> {
            String text = String.format(Locale.ROOT, pattern, value);
            return text.equals(plusZero) || text.equals(minusZero) ? zero : text;
        };
        return slider;
    }

    private static Slider tone(String id, String section, String label, String description, double def,
                               boolean log, double softMin, double softMax, double hardMin, double hardMax,
                               double fine, double normal, double coarse, int decimals,
                               String meaning, String source) {
        Slider slider = new Slider("tone." + id, Category.PICTURE, section, label, description, def,
            log, softMin, softMax, hardMin, hardMax, fine, normal, coarse, decimals);
        live(slider, OUTPUT_SINK, id, meaning, source);
        slider.historyFree = true;
        slider.presettable = true;
        return add(slider);
    }

    private static final String TONE_SECTION = "Tone";
    private static final String NEUTRAL = "neutral: the picture as PsychoV35 draws it";
    private static final double MAX = Float.MAX_VALUE, MIN_NORMAL = Float.MIN_NORMAL;

    // Graphics: a preset, and the settings it sets (graphicsSettings),
    // which trade look for speed. They are no part of a look preset.
    private static final String WORLD_DETAIL = "World detail";
    private static final String GRAPHICS_QUALITY = "Quality";
    public static final Choice GRAPHICS_PRESET = add(live(new Choice("graphics.preset", Category.GRAPHICS,
            GRAPHICS_QUALITY, "Quality preset", "Sets cloud quality, water quality, diffuse bounces and pixels traced.", 1,
            new String[] {"ultra", "high", "custom"}, null, new String[] {"Ultra", "High", "Custom"},
            new String[] {"full cloud resolution and refraction through water", "faster clouds and simpler water lighting",
                "your own combination of quality settings"}),
        null, null,
        "Both trace a path from every pixel each frame with up to 8 matte bounces. Ultra traces every pixel's "
            + "clouds and bends sunlight through the water's surface; High traces a quarter of the clouds over the "
            + "frames before and lights the water straight through its surface. Changing one of these settings "
            + "makes it Custom.",
        "the same scene for less where it is dearest"));
    public static final Choice CLOUD_QUALITY = renderer(new Choice("graphics.cloud_quality", Category.GRAPHICS,
            GRAPHICS_QUALITY, "Cloud quality", "How the clouds you look at are traced; lower is faster.", 1,
            new String[] {"ultra", "high"}, new int[] {0, 1}, new String[] {"Ultra", "High"},
            new String[] {"every pixel's clouds traced each frame",
                "a quarter traced each frame, laid over the frames before"}),
        R2Settings.CLOUD_QUALITY,
        "High traces one pixel of each 2 x 2 block each frame, each in turn, and keeps each pixel's mean of what it "
            + "has seen, carried along as the view moves, for about a third of Ultra's cost. Ultra traces every "
            + "pixel every frame.",
        "a quarter traced each frame, laid over the frames before");

    public static final Toggle WHOLE_WORLD_LOAD = add(live(new Toggle("graphics.whole_world_load", Category.GRAPHICS,
            "Loading", "Load the whole world first",
            "In single player, holds the loading screen until everything in your render distance is in place, so "
                + "the world opens whole and smooth. Enter now lets you in as soon as the first frame is ready. On a server, "
                + "which protects you only until the place you stand in is ready, worlds open as vanilla's do.", true),
        null, null,
        "Off opens the world as vanilla does, as soon as the place you stand in is ready, and the rest of it arrives "
            + "around you.",
        "the world whole from its first frame"));

    // Display.
    public static final Choice OUTPUT = add(live(new Choice("display.output", Category.DISPLAY, "Output", "Output format",
            "SDR, or HDR10 for an HDR display with Windows HDR on.", 0,
            new String[] {"sdr", "hdr"}, null, new String[] {"SDR", "HDR10"},
            new String[] {"standard dynamic range in sRGB", "high dynamic range: PQ with BT.2020 colours"}),
        DISPLAY_SINK, "output",
        "SDR is 8-bit sRGB with dither. HDR10 puts reference white at 203 nits (ITU-R BT.2408). Switching to HDR10 "
            + "reloads the renderer once.",
        "works on every display"));
    public static final Slider PEAK = add(live(new Slider("display.hdr_peak_nits", Category.DISPLAY, "Output",
            "Peak brightness", "The brightest the picture may get in HDR10.", 0,
            true, 203, 10000, 203, 10000, 1, 10, 100, 0),
        OUTPUT_SINK, "hdr_peak_nits",
        "Highlights roll off to end here, so nothing is brighter than the display can show.",
        "the peak the display reports; if it reports none, set one here"));

    static {
        OUTPUT.apply = Apply.DISPLAY;
        OUTPUT.historyFree = true;
        OUTPUT.lockedWhen = SpectraSettings::benchOverride;
        OUTPUT.lockedReason = "Set by the benchmark for this run.";
        PEAK.zeroLabel = "Automatic";
        PEAK.unit = " nits";
        PEAK.historyFree = true;
        PEAK.presettable = true;
        PEAK.inertWhen = () -> !hdrRequested();
        PEAK.inertReason = "Output is SDR.";
        OUTPUT.status = () -> "Now " + activeOutputText() + "; the display reports " + maxLuminanceText();
        PEAK.status = () -> "The display reports " + maxLuminanceText() + "; Automatic uses it";
    }

    // PsychoVisual: the eye of native/shaders/world_rt_eye.glsl in the exposure and the present
    // pass, added to PsychoV35's picture (native/shaders/psychov_g.hlsli). Its display
    // controls ride the output controls; its eye's, the renderer settings packet. Every default is
    // the human data's or, where none exist, labelled as a choice.
    private static final String PVS_MAIN = "PsychoVisual", PVS_GLARE = "Glare", PVS_NIGHT = "Night";
    private static final String PV_SOURCES = "psychov-research: research/10-radser2-psychovisual-system.md, "
        + "research/11-evidence-audit.md; harness/psychov_eye.py, psychov_night.py, proto_glare_centred.py.";

    public static final Toggle PSYCHOVISUAL = add(live(new Toggle("psychovisual.enabled", Category.EYE,
            PVS_MAIN, "PsychoVisual", "Adds what an eye does to the tone mapper's picture: night and day brightness, "
                + "adaptation, night vision and glare, from human vision data.", true),
        OUTPUT_SINK, null,
        "Sent as the output controls' source.w. The eye, with Auto exposure, works on the light before the "
            + "PsychoV35 tone mapper draws it: night and day brightness, adaptation and the bleaching "
            + "after-effect, glare and night vision, each below. With it on, the Camera's adaptation speeds and its "
            + "adaptation law idle; the meter, key, range and compensation still set the exposure. The eye adapts to "
            + "the light it sees, measured apart from the meter's cloud discount, caps, window and centre weighting, "
            + "so those change the picture's exposure but not the eye. Its glare and night detail compare your eye at "
            + "the screen with the scene's through PsychoV35's response to grey.",
        PV_SOURCES));
    // Night and day: the eye's exposure.
    public static final Slider PV_LAW_SLOPE = renderer(unit(precise("psychovisual.night_day_contrast",
            Category.EYE, PVS_MAIN, "Night/day contrast",
            "How much darker dim scenes look than daylight, in display EV per scene EV.", 0.165 / 0.41,
            false, 0, 1, 0, 1, 0.01, 0.02, 0.1, 2), " EV/EV"),
        R2Settings.PSYCHOVISUAL_BRIGHTNESS_SLOPE,
        "A scene shows its adapting luminance at key · 2^c, c = clamp(slope (EV_eff − EV_ref), floor, 0). 0 shows "
            + "every scene at the key, as a camera would; 1 shows luminance as it is.",
        "0.40 = 0.165 / 0.41: LUTCHI's brightness slope (Luo et al. 1993) over a viewer's Stevens exponent (Stevens "
            + "& Stevens 1963). A hypothesis from public data (audit R3).");
    public static final Slider PV_REFERENCE_WHITE = renderer(unit(precise("psychovisual.reference_white",
            Category.EYE, PVS_MAIN, "Full-brightness white",
            "Scenes whose white is this bright or brighter show at full brightness; dimmer ones darken.", 843,
            true, 10, 20000, 1, 100000, 1, 10, 100, 0), " cd/m²"),
        R2Settings.PSYCHOVISUAL_REFERENCE_WHITE,
        "EV_ref is the EV100 of a scene whose mean is the key times this white.",
        "843 cd/m², LUTCHI's brightest white; no data say how brighter scenes should grow.");
    public static final Slider PV_FLOOR = renderer(signed(precise("psychovisual.darkest_night", Category.EYE,
            PVS_MAIN, "Darkest night", "The most the night/day law darkens a scene.", -10,
            false, -10, 0, -20, 0, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.PSYCHOVISUAL_FLOOR_EV, "The floor of c.",
        "−10 EV: the law's own slope reaches it at EV100 −14.6, darker than a moonless night under open sky. The "
            + "old −5, the Camera law's playability bound, showed every scene darker than EV100 −2 at the same grey.");

    // Adaptation.
    public static final Slider PV_NEURAL_SECONDS = renderer(unit(precise("psychovisual.light_adaptation",
            Category.EYE, PVS_MAIN, "Light adaptation",
            "How fast the eye's sensitivity follows a change of light.", 0.1,
            false, 0, 2, 0, 60, 0.01, 0.05, 0.25, 2), " s"),
        R2Settings.PSYCHOVISUAL_NEURAL_SECONDS,
        "The adapting luminance follows the metered one in log by 1 − e^(−Δt/τ) each frame; 0 follows at once.",
        "0.1 s: gain settles within 50-150 ms (Hayhoe et al. 1987; Pattanaik et al. 2000).");
    public static final Slider PV_AFTER_EFFECT = renderer(unit(precise("psychovisual.after_effect",
            Category.EYE, PVS_MAIN, "Bleaching after-effect",
            "How much bright light dims what follows while the cones' pigment regenerates; 0 turns it off.", 0,
            false, 0, 2, 0, 4, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.PSYCHOVISUAL_AFTER_EFFECT,
        "The Dowling-Rushton elevation α(1 − p) − log p (α = 3) above its steady state, as a neutral-density-like "
            + "input loss (Geisler 1981), times this. Only recovery is simulated; onset has no data.",
        "0: off. At 1, the threshold data (Hollins & Alpern 1973), a look from sunlit ground into shade dimmed the "
            + "picture by up to 2.5 EV for minutes.");
    public static final Slider PV_PIGMENT_SECONDS = renderer(unit(precise("psychovisual.pigment_recovery",
            Category.EYE, PVS_MAIN, "Pigment recovery",
            "The cone pigment's regeneration time: how long the after-effect lasts.", 105,
            true, 5, 600, 1, 3600, 1, 5, 30, 0), " s"),
        R2Settings.PSYCHOVISUAL_PIGMENT_SECONDS,
        "Rushton kinetics dp/dt = (1 − p)/t0 − I p/(I0 t0), I0 = 30,000 trolands, stepped exactly.",
        "105 s (Hollins & Alpern 1973); cones nearly recover in 4-5 minutes (Hecht, Haig & Chase 1937).");
    public static final Slider PV_BRIGHT_ADAPTATION = renderer(unit(precise("psychovisual.bright_adaptation",
            Category.EYE, PVS_MAIN, "Bright adaptation",
            "Your eyes adapt to a bright sky, a sunlit cloud or a fire you look at, so it keeps its shading "
                + "instead of turning white; 0 shows it as one exposure does.", 0.6,
            false, 0, 1, 0, 1, 0.01, 0.05, 0.1, 2), " EV per EV"),
        R2Settings.PSYCHOVISUAL_BRIGHT_ADAPTATION,
        "Where a region's own light, as the display shows it, stands above half the display's peak, it shows this "
            + "many EV darker per EV it stands over, its detail kept. The region's light is found up a pyramid of "
            + "blurs to about 4 degrees, stopping at any edge of 2 stops or more, so the ground under a bright sky "
            + "keeps its own light. Below half the peak nothing changes.",
        "0.6: SDR's tone curve holds about 3 stops above mid grey, and a sunlit cloud stands 4 to 4.5 stops above "
            + "a forest's mean light. At 0.6 the shaded side of such a cloud shows at about 60% of white rather "
            + "than white, and the sky beside the sun at about 92%.");
    public static final Toggle PV_COLOUR_ADAPTATION = renderer(new Toggle("psychovisual.colour_adaptation",
            Category.EYE, PVS_MAIN, "Colour adaptation",
            "Your eyes adapt to the colour of the light, most of the way under lamps and less under fire: "
                + "torchlight looks warm, and lava stays orange.", false),
        R2Settings.PSYCHOVISUAL_COLOUR_ADAPTATION,
        "Adapts to the light falling on what you see, more fully in brighter light and over about a minute, in "
            + "place of the camera's white balance. Light warmer than 2856 K is adapted to less, and light of "
            + "1091 K not at all.",
        "Off, the owner's choice in game. On follows observers' matches under 15 to 11,100 cd/m² (Breneman "
            + "1987) and, under warmer light, Zhai et al. 2016's fall with colour temperature.");
    public static final Choice PV_FIELD_WEIGHTING = renderer(new Choice("psychovisual.field_weighting",
            Category.EYE, PVS_MAIN, "Field weighting",
            "Which parts of the view the eye adapts to most.", 2,
            new String[] {"centre", "even", "retinal_density"}, new int[] {0, 1, 2},
            new String[] {"Centre", "Even", "Retinal density (experimental)"},
            new String[] {"the camera meter's default centre weighting", "every part of the view alike",
                "Watson 2014's retinal cell density, looking at the centre"}),
        R2Settings.PSYCHOVISUAL_FIELD_WEIGHTING,
        "Weights each part of the view in the light the eye adapts to (pupil, pigment, rods, night and day "
            + "brightness), measured apart from the camera meter. Retinal density gives the central 5° about a "
            + "third of the weight in a 90° view, against 3% for Centre, so a bright thing you look at moves the "
            + "eye far more; it assumes you look at the centre.",
        "Retinal density, the owner's choice in game; no observer data choose between them (psychov-research "
            + "report 13).");
    public static final Toggle PV_VIEWER_WHITE = renderer(new Toggle("psychovisual.viewer_white",
            Category.EYE, PVS_MAIN, "Adapt at the screen's white",
            "Your eyes adapt to colour as bright as your screen's white rather than the scene's light. Bright "
                + "daylight then looks faintly blue, as the model predicts for a screen dimmer than noon.", false),
        R2Settings.PSYCHOVISUAL_VIEWER_WHITE,
        "The viewer's degree of colour adaptation at the screen's paper white instead of the scene's white "
            + "luminance: a D65 noon wall then shows at xy (0.300, 0.311).",
        "Off, as audit E ships it; compare on noon scenes.");
    public static final Slider PV_ROD_SCALE = renderer(unit(precise("psychovisual.rod_recovery",
            Category.EYE, PVS_MAIN, "Rod recovery",
            "How much the rods' slow recovery after bright light dims dark places; 0 leaves only the cones'.", 1,
            false, 0, 2, 0, 2, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.PSYCHOVISUAL_ROD_SCALE,
        "Scales the rods' loss of sensitivity while their pigment regenerates, which takes up to 20 minutes after "
            + "daylight.",
        "1, the measured thresholds (Hecht, Haig & Chase 1937; Bierings et al. 2018); brightness matches suggest "
            + "0.8 (van den Brink 1962).");
    public static final Slider PV_DARK_SLOPE = renderer(unit(precise("psychovisual.dark_slope",
            Category.EYE, PVS_MAIN, "Adaptation dimming",
            "How much darker the world looks while your eyes are still adapting to it.", 0.4,
            false, 0, 1, 0, 1, 0.01, 0.05, 0.1, 2), " EV per EV"),
        R2Settings.PSYCHOVISUAL_DARK_SLOPE,
        "The display dims by this much per stop of sensitivity the eye has still to regain, even in the darkest "
            + "places.",
        "0.4, the night and day law's own slope: adapting trades time for light level as light level does "
            + "(van den Brink 1962). 1 would show the whole loss.");
    public static final Slider PV_SLOW_ADAPTATION = renderer(unit(precise("psychovisual.slow_adaptation",
            Category.EYE, PVS_MAIN, "Slow adaptation",
            "The last part of adapting, which takes your eyes 10 to 15 seconds: the world looks brighter just after "
                + "stepping into daylight and darker just after stepping into shade. Experimental.", 0,
            false, 0, 0.5, 0, 0.5, 0.01, 0.05, 0.1, 2), " EV per EV"),
        R2Settings.PSYCHOVISUAL_SLOW_ADAPTATION,
        "A second, subtractive adaptation that follows the light with a 4-second time constant; the display "
            + "shows this much of what it has still to follow. At 0.1, a step from a cave into daylight keeps "
            + "+1.0 EV after a second and +0.1 EV after ten (Hayhoe, Levin & Koshel 1992).",
        "0: its time course is measured, but no study measured how bright it makes a scene look (audit I §3).");
    public static final Slider PV_REALISM = renderer(unit(precise("psychovisual.realism",
            Category.EYE, PVS_MAIN, "Adaptation speed",
            "1 adapts in real time, up to 20 minutes after daylight; 0.38 in the game's time, so the eye is "
                + "dark adapted by the end of dusk as a real one is; 0 a thousand times faster.", 0.38,
            false, 0, 1, 0, 1, 0.01, 0.05, 0.1, 2), ""),
        R2Settings.PSYCHOVISUAL_REALISM,
        "Every adaptation time is divided by 10 raised to 3 (1 − this).",
        "0.38: a Minecraft day lasts 20 minutes, 72 times less than a real one, and 10^(3 × 0.62) is 72. At 1 "
            + "the rods were still recovering from daylight when the game's night ended.");
    public static final Slider PV_AGE = renderer(unit(precise("psychovisual.age", Category.EYE, PVS_MAIN,
            "Observer age", "The simulated eye's age: older eyes have smaller pupils and scatter more light.", 30,
            false, 20, 80, 20, 83, 1, 1, 5, 0), " years"),
        R2Settings.PSYCHOVISUAL_AGE,
        "Watson & Yellott 2012's pupil adds (age − 28.58)(0.02132 − 0.009562 D); the CIE glare function grows by "
            + "1 + (age/62.5)^4.",
        "30 years. Watson & Yellott's formula holds from 20 to 83.");

    // Glare.
    public static final Toggle PV_GLARE = renderer(new Toggle("psychovisual.glare", Category.EYE, PVS_GLARE,
            "Glare", "Light brighter than the display can show scatters in the eye as a veil.", true),
        R2Settings.PSYCHOVISUAL_GLARE,
        "The CIE glare function's scatter of X − T(X), the light the display transform does not show, summed over "
            + "an image pyramid: only what the viewer's own eye cannot add (Spencer et al. 1995; Yoshida et al. 2008).",
        "On.");
    public static final Slider PV_GLARE_STRENGTH = renderer(unit(precise("psychovisual.glare_strength",
            Category.EYE, PVS_GLARE, "Glare strength", "Scales the veil.", 0.25,
            false, 0, 3, 0, 10, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.PSYCHOVISUAL_GLARE_STRENGTH,
        "Multiplies the CIE function (CIE 135/1999, Vos & van den Berg).",
        "0.25, the owner's choice in game. 1 is the standard glare observer, a population mean; healthy eyes vary "
            + "by about ±0.2 log.");
    public static final Choice PV_EYE_COLOUR = renderer(new Choice("psychovisual.eye_colour", Category.EYE,
            PVS_GLARE, "Eye colour", "Lighter irises let more light scatter at wide angles.", 0,
            new String[] {"very_dark", "brown", "blue_green", "light_blue"}, new int[] {0, 1, 2, 3},
            new String[] {"Very dark", "Brown", "Blue-green", "Light blue"},
            new String[] {"CIE p = 0", "CIE p = 0.5", "CIE p = 1.0", "CIE p = 1.21"}),
        R2Settings.PSYCHOVISUAL_EYE_COLOUR, "The CIE glare function's pigmentation p.",
        "Very dark (p = 0), the owner's choice in game.");
    public static final Slider PV_GLARE_CORE = renderer(unit(precise("psychovisual.glare_core",
            Category.EYE, PVS_GLARE, "Glow around lights",
            "How bright the glow right around a light may get; higher spreads a bright rim around it.", 1,
            true, 1, 1000, 1, 100000, 0.1, 1, 10, 1), "× peak"),
        R2Settings.PSYCHOVISUAL_GLARE_CORE,
        "The eye's scatter within 0.4 degrees of a light carries at most this much light, in multiples of the "
            + "display's peak; wider glare keeps all of it.",
        "1, the owner's choice in game. At 10 displayed glare stops making a light look brighter and starts to "
            + "look like a ring around it (Yoshida et al. 2008).");

    // Night vision.
    public static final Toggle PV_NIGHT_VISION = renderer(new Toggle("psychovisual.night_vision", Category.EYE,
            PVS_NIGHT, "Night vision", "Rods take over in dim light: colours fade and shift towards blue.", true),
        R2Settings.PSYCHOVISUAL_NIGHT_VISION,
        "Wanat & Mantiuk 2014's two-sided model: rods add to the cones (Cao et al. 2008's weights) for the scene "
            + "observer at the local light and for the viewer at the display's, and colour fades by s(Ys)/s(Yv).",
        "On.");
    public static final Slider PV_COLOUR_LOSS = renderer(unit(precise("psychovisual.colour_loss", Category.EYE,
            PVS_NIGHT, "Colour loss", "How much colour fades in dim light; 0 keeps it.", 1,
            false, 0, 2, 0, 4, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.PSYCHOVISUAL_COLOUR_LOSS, "Raises the exponent s(Ys)/s(Yv) to this power.",
        "1: Wanat & Mantiuk 2014's saturation matches.");
    public static final Slider PV_ROD_TINT = renderer(unit(precise("psychovisual.rod_tint", Category.EYE,
            PVS_NIGHT, "Rod tint", "How strongly rods tint dim scenes towards blue.", 1,
            false, 0, 2, 0, 4, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.PSYCHOVISUAL_ROD_TINT, "Scales both observers' rod weights k1 and k2.",
        "1: Cao, Pokorny, Smith & Zele 2008's weights.");
    public static final Slider PV_COLOUR_FLOOR = renderer(unit(precise("psychovisual.colour_floor",
            Category.EYE, PVS_NIGHT, "Colour floor", "Below this light level colour stops fading.", 0.062,
            true, 0.001, 1, 0.0001, 10, 0.001, 0.005, 0.01, 4), " cd/m²"),
        R2Settings.PSYCHOVISUAL_COLOUR_FLOOR, "s(Y) = Y/(Y + 0.108) holds its value below this.",
        "0.062 cd/m², the lowest matched level; colour persists below it (Shin et al. 2004; Pokorny et al. 2006).");
    public static final Toggle PV_NIGHT_DETAIL = renderer(new Toggle("psychovisual.night_detail",
            Category.EYE, PVS_NIGHT, "Night detail",
            "Fine detail and fine colour fade in the dark, as the eye can no longer resolve them.", true),
        R2Settings.PSYCHOVISUAL_NIGHT_DETAIL,
        "Removes, band by band, the detail a dark-adapted eye cannot see, in brightness and in colour, and keeps "
            + "what you would still see at your screen: castleCSF thresholds and Kulikowski's matching.",
        "On (Ashraf et al. 2024; Kim et al. 2025).");
    public static final Slider PV_SCREEN_DEGREES = renderer(unit(precise("psychovisual.screen_degrees",
            Category.EYE, PVS_NIGHT, "Screen width as seen",
            "How wide your screen looks from where you sit, so detail is judged as you see it.", 50,
            false, 15, 120, 5, 150, 1, 1, 5, 0), "°"),
        R2Settings.PSYCHOVISUAL_SCREEN_DEGREES,
        "The angle your screen's width spans at your eyes; a 27-inch screen at 60 cm spans about 53 degrees.",
        "50 degrees, a desktop screen at arm's length.");
    public static final Slider PV_LOCAL_DEGREES = renderer(unit(precise("psychovisual.local_adaptation",
            Category.EYE, PVS_NIGHT, "Local adaptation",
            "The area the eye adapts over in dim light; larger spreads a torch's colour further.", 0.131,
            true, 0.05, 2, 0.01, 10, 0.001, 0.01, 0.05, 3), "°"),
        R2Settings.PSYCHOVISUAL_LOCAL_DEGREES,
        "The exponential of a Gaussian of log luminance this wide, taken between the glare pyramid's levels.",
        "0.131°, Vangorp et al. 2015's model 7.");

    // The viewing room (psychov-research research/10 §7): your eyes adapt to the room as well as the picture,
    // and the screen shows its black and the room's light under it.
    public static final Slider PV_SCREEN_BLACK = renderer(unit(precise("psychovisual.screen_black",
            Category.EYE, PVS_NIGHT, "Screen black",
            "How bright your screen's black is: about 0 for an OLED, 0.05 to 0.1 for most LCDs.", 0,
            false, 0, 1, 0, 10, 0.001, 0.005, 0.05, 3), " cd/m²"),
        R2Settings.PSYCHOVISUAL_SCREEN_BLACK,
        "Lies under the whole picture, so dark detail is judged against it (night detail's viewer threshold, "
            + "audit H §3).",
        "0, an OLED.");
    public static final Slider PV_SCREEN_LUX = renderer(unit(precise("psychovisual.screen_lux",
            Category.EYE, PVS_NIGHT, "Light on the screen",
            "How much room light falls on your screen: 0 in the dark, 100 to 300 in a lit room.", 0,
            false, 0, 1000, 0, 10000, 1, 5, 50, 0), " lx"),
        R2Settings.PSYCHOVISUAL_SCREEN_LUX,
        "The screen sends back this light times its reflection over pi as luminance, under the whole picture.",
        "0, a dark room.");
    public static final Slider PV_SCREEN_REFLECTANCE = renderer(unit(precise("psychovisual.screen_reflectance",
            Category.EYE, PVS_NIGHT, "Screen reflection",
            "How much of that light your screen sends back: about 1% for a glossy screen, 2 to 5% for a matte "
                + "one.", 0.01,
            false, 0, 0.1, 0, 0.25, 0.001, 0.005, 0.01, 3), ""),
        R2Settings.PSYCHOVISUAL_SCREEN_REFLECTANCE,
        "The share of the light on the screen it sends back as a white surface would.",
        "0.01, a glossy screen (research/08's k).");
    public static final Slider PV_SDR_WHITE = renderer(unit(precise("psychovisual.sdr_white", Category.EYE,
            PVS_NIGHT, "Screen white",
            "How bright your screen's white is in SDR. The eye's model of your own eye at the screen uses it; it does "
                + "not change the picture's brightness.", 100,
            true, 80, 400, 50, 1000, 1, 10, 50, 0), " nits"),
        R2Settings.PSYCHOVISUAL_SCREEN_WHITE,
        "SDR output is relative: your monitor sets how bright its white is. Night vision, night detail and glare "
            + "take the screen's luminance as this times the shown value; HDR10's white is 203 nits (BT.2408).",
        "100 nits, the sRGB and BT.1886 reference white.");

    static {
        // What each control needs to act. The eye's need Auto exposure (Manual keeps the camera).
        PSYCHOVISUAL.historyFree = true;
        PSYCHOVISUAL.presettable = true;
        BooleanSupplier noEye = () -> !PSYCHOVISUAL.on() || SpectraSettings.EXPOSURE_MODE.index() == 1;
        PV_SDR_WHITE.inertWhen = () -> noEye.getAsBoolean() || RendererClient.hdrOutputActive();
        PV_SDR_WHITE.inertReason = "Needs PsychoVisual on, Auto exposure and SDR output.";
        for (Setting setting : new Setting[] {PV_LAW_SLOPE, PV_REFERENCE_WHITE, PV_FLOOR, PV_NEURAL_SECONDS,
                PV_AFTER_EFFECT, PV_PIGMENT_SECONDS, PV_AGE, PV_GLARE, PV_NIGHT_VISION,
                PV_ROD_SCALE, PV_DARK_SLOPE, PV_SLOW_ADAPTATION, PV_REALISM, PV_COLOUR_ADAPTATION,
                PV_FIELD_WEIGHTING, PV_BRIGHT_ADAPTATION}) {
            setting.inertWhen = noEye;
            setting.inertReason = "Needs PsychoVisual on and Auto exposure.";
        }
        PV_VIEWER_WHITE.inertWhen = () -> noEye.getAsBoolean() || !PV_COLOUR_ADAPTATION.on();
        PV_VIEWER_WHITE.inertReason = "Needs PsychoVisual on, Auto exposure and Colour adaptation on.";
        for (Setting setting : new Setting[] {PV_GLARE_STRENGTH, PV_EYE_COLOUR, PV_GLARE_CORE}) {
            setting.inertWhen = () -> noEye.getAsBoolean() || !PV_GLARE.on();
            setting.inertReason = "Needs PsychoVisual on, Auto exposure and Glare on.";
        }
        for (Setting setting : new Setting[] {PV_COLOUR_LOSS, PV_ROD_TINT, PV_COLOUR_FLOOR, PV_LOCAL_DEGREES}) {
            setting.inertWhen = () -> noEye.getAsBoolean() || !PV_NIGHT_VISION.on();
            setting.inertReason = "Needs PsychoVisual on, Auto exposure and Night vision on.";
        }
        for (Setting setting : new Setting[] {PV_NIGHT_DETAIL}) {
            setting.inertWhen = noEye;
            setting.inertReason = "Needs PsychoVisual on and Auto exposure.";
        }
        for (Setting setting : new Setting[] {PV_SCREEN_DEGREES, PV_SCREEN_BLACK, PV_SCREEN_LUX,
                PV_SCREEN_REFLECTANCE}) {
            setting.inertWhen = () -> noEye.getAsBoolean() || !PV_NIGHT_DETAIL.on();
            setting.inertReason = "Needs PsychoVisual on, Auto exposure and Night detail on.";
        }
    }

    // Tone mapping: PsychoV35 (ShortFuse's test35.hlsl, RenoDX, MIT). Domains follow
    // customtest31.hlsli; PsychoV35's own section follows test35.hlsl.
    public static final Slider EXPOSURE = tone("exposure", TONE_SECTION, "Brightness",
        "Extra gain on the picture after the camera's exposure; 2 is a stop brighter.", 1,
        true, 0.01, 4, 0, MAX, 0.01, 0.05, 0.25, 3,
        "Multiplies the scene's light before the tone curve.", NEUTRAL);
    public static final Slider HIGHLIGHTS = tone("highlights", TONE_SECTION, "Highlights",
        "Brightens or darkens the tones above mid grey; 1 leaves them.", 1,
        false, -1, 3, -MAX, MAX, 0.01, 0.05, 0.25, 2,
        "Moves the tones 1 to 8 stops above mid grey, fading in smoothly.", NEUTRAL);
    public static final Slider SHADOWS = tone("shadows", TONE_SECTION, "Shadows",
        "Brightens or darkens the tones below mid grey; 1 leaves them.", 1,
        false, -1, 3, -MAX, MAX, 0.01, 0.05, 0.25, 2,
        "Moves the tones 1 to 8 stops below mid grey, fading in smoothly.", NEUTRAL);
    public static final Slider CONTRAST = tone("contrast", TONE_SECTION, "Contrast",
        "Steepens or flattens the tone curve around mid grey; 1 leaves it.", 1,
        true, 0.5, 2, MIN_NORMAL, MAX, 0.01, 0.02, 0.1, 3,
        "Below mid grey a power curve; above it the stops scale, with a soft limit.", NEUTRAL);
    public static final Slider PURITY = tone("purity_scale", TONE_SECTION, "Saturation",
        "How colourful the picture is, at the same brightness; 1 leaves it.", 1,
        false, 0, 2, 0, MAX, 0.01, 0.05, 0.25, 2,
        "Scales each colour's distance from neutral; 0 is greyscale.", NEUTRAL);
    public static final Toggle SDR_SHAPING = add(live(new Toggle("tone.sdr_eotf_emulation", Category.PICTURE, TONE_SECTION,
            "SDR shaping", "Shapes SDR for a typical gamma 2.2 monitor.", false),
        OUTPUT_SINK, "sdr_eotf_emulation",
        "Shows sRGB as a gamma 2.2 display would, with mid grey where ACES 2.0's SDR output puts it.",
        "Off, the owner's choice in game."));
    public static final Slider GAMUT_COMPRESSION = tone("gamut_compression", TONE_SECTION, "Gamut compression",
        "How strongly colours beyond the target gamut are pulled in; 0 is off.", 0,
        false, 0, 1, 0, 1, 0.01, 0.02, 0.1, 2,
        "At 0, Target gamut and Source awareness do nothing either.",
        "0, the owner's choice in game.");
    public static final Choice GAMUT_MODE = add(live(new Choice("tone.gamut_compression_mode", Category.PICTURE, TONE_SECTION,
            "Target gamut", "The range of colours the picture is fitted into.", 1, null, new int[] {0, 1},
            new String[] {"BT.709", "BT.2020"},
            new String[] {"sRGB and SDR displays", "the HDR10 signal's colours"}),
        OUTPUT_SINK, "gamut_compression_mode",
        "A target narrower than the signal keeps saturated colours within what the panel shows. HDR10 only: "
            + "SDR is sRGB, so it always targets BT.709 rather than clipping colours fitted to a wider gamut.",
        NEUTRAL));
    // PsychoV35's own controls (test35.hlsl psychotm_test35).
    private static final String V35 = "PsychoV35's default";
    public static final Slider V35_COMPRESSION = tone("v35_compression", TONE_SECTION, "Response compression",
        "How hard each cone's response bends towards its limit.", 0,
        true, 0.5, 8, 0.125, 32, 0.01, 0.05, 0.25, 3,
        "Automatic splits the eye's 3.7 log units of simultaneous range equally above and below the output "
            + "anchor, from the anchors and the peak, and is never below 1.",
        "Automatic, the owner's choice in game: 2.48 in SDR and 1.26 at a 1,070-nit HDR10 peak, so the shadows "
            + "show alike in both, where a fixed 1 bends SDR's down 2 to 3 times at night. PsychoV35 takes 1.");
    public static final Slider V35_CONE_EXPONENT = tone("v35_cone_response_exponent", TONE_SECTION,
        "Cone response exponent", "Steepens or flattens each cone's response; 1 leaves it.", 1,
        true, 0.5, 2, 0.125, 8, 0.01, 0.02, 0.1, 3,
        "Multiplies Contrast in the response's power.", V35);
    public static final Choice V35_FIT = add(live(new Choice("tone.v35_fit", Category.PICTURE, TONE_SECTION,
            "Target fit", "How colours beyond the target gamut are brought inside it.", 2, null,
            new int[] {0, 1, 2, 3, 4},
            new String[] {"None", "RGB clip", "Exact", "Smooth", "Contrast trade (diagnostic)"},
            new String[] {"the response as it is", "each channel clipped to the target",
                "purity scaled until the colour touches the gamut's faces, its achromatic response held",
                "purity rolled off before the faces, as gently as Fit power says",
                "test35's local shoulder from 95% of the faces' room"}),
        OUTPUT_SINK, "v35_fit", "Gamut compression blends between the response and the fitted colour.", V35));
    public static final Slider V35_FIT_POWER = tone("v35_fit_power", TONE_SECTION, "Fit power",
        "How gently Smooth rolls purity off before the gamut's faces.", 0,
        true, 1, 8, 0.25, 32, 0.01, 0.05, 0.25, 2,
        "Exact reaches the faces; 2 is the Neutwo form.", V35);
    public static final Toggle V35_CONDITIONING = add(live(new Toggle("tone.v35_human_gamut_conditioning",
            Category.PICTURE, TONE_SECTION, "Human gamut conditioning",
            "Brings colours beyond what human cones can see to the human gamut's edge first.", false),
        OUTPUT_SINK, "v35_human_gamut_conditioning",
        "The CIE 170-2 boundary; what lies beyond it becomes exposure at the edge. A pixel it leaves undefined "
            + "shows its colour without it.", V35));
    public static final Toggle V35_GAMUT_FILL = add(live(new Toggle("tone.v35_gamut_fill", Category.PICTURE, TONE_SECTION,
            "Gamut fill", "Lets Smooth reach the gamut's exact faces.", false),
        OUTPUT_SINK, "v35_gamut_fill", "Exact always reaches them.", V35));

    static {
        SDR_SHAPING.historyFree = true;
        SDR_SHAPING.presettable = true;
        SDR_SHAPING.inertWhen = RendererClient::hdrOutputActive;
        SDR_SHAPING.inertReason = "Output is HDR10.";
        GAMUT_MODE.historyFree = true;
        GAMUT_MODE.presettable = true;
        GAMUT_MODE.inertWhen = () -> GAMUT_COMPRESSION.value == 0 || !RendererClient.hdrOutputActive();
        GAMUT_MODE.inertReason = "Gamut compression is 0, or the output is SDR, which always targets BT.709.";
        V35_COMPRESSION.zeroLabel = "Automatic";
        V35_FIT_POWER.zeroLabel = "Exact";
        for (Setting setting : new Setting[] {V35_FIT, V35_CONDITIONING, V35_GAMUT_FILL}) {
            setting.historyFree = true;
            setting.presettable = true;
        }
        V35_GAMUT_FILL.inertWhen = () -> V35_FIT.code(V35_FIT.value) != 3;
        V35_GAMUT_FILL.inertReason = "Target fit is not Smooth.";
        V35_FIT_POWER.inertWhen = () -> V35_FIT.code(V35_FIT.value) != 3 || V35_GAMUT_FILL.on();
        V35_FIT_POWER.inertReason = "Target fit is not Smooth, or Gamut fill is on.";
    }

    // ------------------------------------------- renderer settings packet
    // Ids, domains and defaults: contracts/include/r2/r2_settings.h,
    // native/src/seam/renderer_settings.cpp, frame/world_rt_exposure.h,
    // frame/world_rt_sky.h, sky/celestial.h, material/black_body_emitters.cpp.

    // Camera.
    private static final String CAMERA_EXPOSURE = "Exposure";
    private static final String AUTO_ONLY = "Exposure mode is Manual.";

    public static final Choice EXPOSURE_MODE = renderer(new Choice("camera.exposure_mode", Category.EYE,
            CAMERA_EXPOSURE, "Exposure mode", "Auto follows the scene like an eye; Manual holds a camera exposure.", 0,
            new String[] {"auto", "manual"}, new int[] {0, 1}, new String[] {"Auto", "Manual"},
            new String[] {"metered every frame, adapting like an eye", "a fixed EV100, like a camera"}),
        R2Settings.EXPOSURE_MODE,
        "Auto shows the scene's metered average at the mid-grey target, then applies the low-light darkening, the "
            + "limits and the compensation. Manual uses the EV100 and the target alone.",
        "");
    public static final Slider COMPENSATION = renderer(signed(precise("camera.compensation_ev", Category.EYE,
            CAMERA_EXPOSURE, "Compensation", "Brightens or darkens Auto exposure; +1 EV doubles it.", 0,
            false, -5, 5, -10, 10, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.EXPOSURE_COMPENSATION_EV,
        "Added after the limits, so it holds at their ends too.", "");
    public static final Slider MANUAL_EV100 = renderer(precise("camera.manual_ev100", Category.EYE, CAMERA_EXPOSURE,
            "Manual EV100", "The fixed camera exposure; +1 halves the brightness.", 14.64,
            false, -10, 30, -10, 30, 0.1, 0.5, 1, 1),
        R2Settings.EXPOSURE_MANUAL_EV100,
        "A scene metered at this EV100 (ISO 100) shows its average at the mid-grey target.",
        "the sunny 16 rule: f/16 at 1/100 s and ISO 100");
    public static final Picks EV100_PICKS = new Picks("camera.manual_picks", Category.EYE, CAMERA_EXPOSURE,
        "Quick picks", "Typical scenes' EV100. Picking one switches to Manual.", MANUAL_EV100, EXPOSURE_MODE, 1,
        new double[] {-2, 3, 7, 12, 13, 15},
        new String[] {"Moonlight", "Night street", "Indoor", "Overcast", "Shade", "Sunny 16"},
        new String[] {"a landscape under a full moon", "a lit street at night", "a bright room",
            "a heavy overcast", "open shade on a sunny day", "bright sun: f/16 at 1/125 s and ISO 100"});

    static {
        MANUAL_EV100.picks = EV100_PICKS;
    }
    public static final Slider EXPOSURE_KEY = renderer(precise("camera.key", Category.EYE, CAMERA_EXPOSURE,
            "Mid-grey target", "The level the scene's average is shown at.", 0.18,
            true, 0.01, 1, 0.01, 1, 0.001, 0.01, 0.05, 3),
        R2Settings.EXPOSURE_KEY,
        "The scene's log-average luminance maps to it (Reinhard et al. 2002); Manual exposure scales by it too.",
        "photographic mid grey");
    public static final Slider DARKEN_SECONDS = renderer(unit(precise("camera.darken_seconds", Category.EYE, CAMERA_EXPOSURE,
            "Adapting to darkness", "How quickly exposure rises as the scene darkens.", 2.0,
            false, 0, 10, 0, 600, 0.05, 0.1, 1, 2), " s"),
        R2Settings.EXPOSURE_DARKEN_SECONDS,
        "A time constant: after it, about two-thirds of the change is done. 0 is instant.", "");
    public static final Slider BRIGHTEN_SECONDS = renderer(unit(precise("camera.brighten_seconds", Category.EYE,
            CAMERA_EXPOSURE, "Adapting to brightness", "How quickly exposure falls as the scene brightens.", 0.4,
            false, 0, 5, 0, 600, 0.05, 0.1, 0.5, 2), " s"),
        R2Settings.EXPOSURE_BRIGHTEN_SECONDS,
        "A time constant, like Adapting to darkness; eyes adapt to light faster than to the dark.", "");
    public static final Slider LAW_SLOPE = renderer(precise("camera.law_slope", Category.EYE, CAMERA_EXPOSURE,
            "Darkening", "How much darker dim scenes stay: EV given up per EV below the threshold.", 0.2,
            false, 0, 1, 0, 1, 0.01, 0.02, 0.1, 2),
        R2Settings.EXPOSURE_LAW_SLOPE,
        "At 0.2 a scene 5 EV below the threshold shows 1 EV darker, like the eye's 1:5 rule. It never brightens; "
            + "0 is off.", "");
    public static final Slider LAW_REFERENCE = renderer(precise("camera.law_reference_ev100", Category.EYE, CAMERA_EXPOSURE,
            "Darkening threshold", "The scene EV100 below which dim scenes start showing darker.", 17.45,
            false, -10, 30, -10, 30, 0.1, 0.5, 1, 1),
        R2Settings.EXPOSURE_LAW_REFERENCE_EV100, "See Darkening.", "");
    public static final Slider LAW_FLOOR = renderer(signed(precise("camera.law_floor_ev", Category.EYE, CAMERA_EXPOSURE,
            "Darkening limit", "The most EV the darkening takes away.", -5,
            false, -20, 0, -20, 0, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.EXPOSURE_LAW_FLOOR_EV, "See Darkening.", "");
    public static final Slider MIN_EV100 = renderer(precise("camera.min_ev100", Category.EYE, CAMERA_EXPOSURE,
            "Lowest EV100", "Auto never exposes brighter than a camera at this EV100; dark scenes stay darker.", 10,
            false, -10, 30, -10, 31, 0.1, 0.5, 1, 1),
        R2Settings.EXPOSURE_MIN_EV100,
        "Applied after Darkening and before Compensation. It stays below the highest exposure, 31.1 EV100, far "
            + "above daylight.",
        "10, the owner's choice in game: night and caves stay darker than the eye would see them. At −10 a "
            + "moonless night (−14 EV), −9 after Darkening, is never held back.");

    // White balance.
    private static final String WHITE = "White balance";
    public static final Choice WHITE_MODE = renderer(new Choice("white.mode", Category.PICTURE, WHITE,
            "Balance", "Which light the picture treats as white.", 2,
            new String[] {"none", "black_body", "daylight"}, new int[] {0, 1, 2},
            new String[] {"Off", "Black body", "Daylight"},
            new String[] {"the picture is not corrected", "a glowing body's white at the temperature",
                "daylight's white at the temperature, 4000–25000 K"}),
        R2Settings.WHITE_BALANCE_MODE,
        "The chosen white becomes the display's white (CAT16, Li et al. 2017).",
        "Daylight, the owner's choice in game; at 6504 K it is D65 and balances nothing.");
    public static final Slider WHITE_KELVIN = renderer(unit(precise("white.kelvin", Category.PICTURE, WHITE,
            "Temperature", "The colour temperature of the light to treat as white; warmer light gets a cooler correction.",
            6504, true, 1000, 40000, 1000, 40000, 10, 100, 1000, 0), " K"),
        R2Settings.WHITE_BALANCE_KELVIN,
        "Black body follows the Planckian locus; Daylight follows CIE daylight, which runs from 4000 to 25000 K.",
        "where daylight matches the display's white (D65)");
    public static final Slider WHITE_TINT = renderer(signed(precise("white.tint", Category.PICTURE, WHITE,
            "Tint", "Moves the light's white towards green (+) or magenta (−); the picture shifts the other way.", 0,
            false, -0.05, 0.05, -0.05, 0.05, 0.0005, 0.001, 0.005, 4), ""),
        R2Settings.WHITE_BALANCE_DUV,
        "A signed offset from the chosen white in CIE 1960 uv, along the Planckian locus's normal. A strong green "
            + "tint at a low temperature is no real white: the renderer refuses it and keeps the last one.",
        "");

    // Sky.
    private static final String SKY_SECTION = "Sky";
    private static final String[] MONTHS = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    private static final int[] MONTH_DAYS = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    public static final Slider VISIBILITY = renderer(unit(precise("sky.visibility_km", Category.WORLD, SKY_SECTION,
            "Visibility", "How far you can see through the air; lower is hazier.", 59.4,
            true, 20, 131.8, 20, 131.8, 0.1, 1, 10, 1), " km"),
        R2Settings.SKY_VISIBILITY_KM,
        "Sets the sky's colour and brightness and dims the sun and moon (the Prague sky model, Wilkie et al. 2021). "
            + "It adds no fog between blocks.",
        "the model's reference setting");
    public static final Slider LATITUDE = renderer(unit(precise("sky.latitude", Category.WORLD, SKY_SECTION, "Latitude",
            "How far north or south the Overworld lies: the sun's and moon's paths across the sky.", 45,
            false, -90, 90, -90, 90, 0.1, 1, 5, 1), "°"),
        R2Settings.SKY_LATITUDE_DEGREES,
        "Negative is south. Sunrise and sunset keep Minecraft's timing, except in the polar days and nights "
            + "beyond 66.6°.", "a temperate latitude");
    public static final Choice DATE_MODE = renderer(new Choice("sky.date_mode", Category.WORLD, SKY_SECTION, "Season",
            "Whether the seasons turn with Minecraft's days or stay on one date.", 0,
            new String[] {"minecraft", "fixed"}, new int[] {0, 1},
            new String[] {"Minecraft days", "Fixed date"},
            new String[] {"each Minecraft day is a day of the year, from the March equinox",
                "every day is the date below"}),
        R2Settings.SKY_DATE_MODE, "Time of day always follows Minecraft.", "");
    public static final Slider DAY_OF_YEAR = renderer(precise("sky.day_of_year", Category.WORLD, SKY_SECTION,
            "Date", "The date the sky shows while Season is a fixed date.", 80,
            false, 1, 366, 1, 366, 1, 1, 10, 0),
        R2Settings.SKY_DAY_OF_YEAR,
        "A day of 2000, a leap year: it sets how high the sun and moon climb.", "the March equinox");
    public static final Choice MOON_PATH = renderer(new Choice("sky.moon_path", Category.WORLD, SKY_SECTION,
            "Moon path", "Where the moon stands in the sky.", 0,
            new String[] {"minecraft", "real"}, new int[] {0, 1},
            new String[] {"Minecraft", "Real"},
            new String[] {"opposite the sun every night, as Minecraft draws it",
                "where its phase puts it: a first quarter sets at midnight, a third quarter rises then"}),
        R2Settings.MOON_PATH, "Its phase lights it either way, from the side its sun stands on.", "");
    public static final Slider MOON_SIZE = renderer(unit(precise("sky.moon_size", Category.WORLD, SKY_SECTION,
            "Moon size", "How big the moon is drawn; 0.52° is its real size.", 4,
            false, 0.52, 12, 0.25, 20, 0.01, 0.1, 0.5, 2), "°"),
        R2Settings.MOON_DIAMETER_DEGREES,
        "Only the drawn disc grows, as a long lens shows a rising moon: its surface stays as bright as the real "
            + "moon's, and the light it casts on the world stays the real moon's (Moonlight).",
        "4°, a large but believable moon, about eight times its real size.");
    public static final Slider MOON_BRIGHTNESS = renderer(signed(precise("sky.moon_brightness", Category.WORLD,
            SKY_SECTION, "Moon brightness", "How bright the moon's disc looks; each +1 EV doubles it.", -2.8,
            false, -4, 8, -4, 8, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.MOON_BRIGHTNESS_EV,
        "On the disc as you see it. With PsychoVisual on, it shows as an eye adapted to the night sky sees it, its "
            + "brightness growing as the cube root of its light against its sky (Stevens's exponent for an extended "
            + "source); without it, as the camera's exposure has it.",
        "−2.8, the owner's choice in game; 0 is the disc as the eye sees it.");
    public static final Slider MOONLIGHT = renderer(signed(precise("sky.moonlight", Category.WORLD, SKY_SECTION,
            "Moonlight", "How strongly the moon lights the world.", 2.8,
            false, -4, 14, -4, 14, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.MOONLIGHT_EV,
        "Added to the real moon's light for its phase (Krisciunas & Schaefer 1991): about 0.4 lx at full moon "
            + "and 0.03 lx at a quarter; +14 is 16,384 times that, the light of an overcast day. The moonlit sky "
            + "brightens with it; the disc keeps its own brightness.",
        "+2.8, the owner's choice in game; 0 is the real moon's light.");
    public static final Toggle EARTHSHINE = renderer(new Toggle("sky.earthshine", Category.WORLD, SKY_SECTION,
            "Earthshine", "The moon's dark side, faintly lit by sunlight off the earth.", true),
        R2Settings.MOON_EARTHSHINE,
        "The earth's albedo, 0.30 (Goode et al. 2001), over the solid angle of the earth seen from the moon: "
            + "8.2·10⁻⁵ of the sun's light when the earth is full, at new moon, less as the moon fills.", "On.");
    public static final Slider SUN_SIZE = renderer(unit(precise("sky.sun_size", Category.WORLD, SKY_SECTION,
            "Sun size", "How big the sun is drawn; 0.53° is its real size.", 0.53,
            false, 0.53, 6, 0.25, 20, 0.01, 0.05, 0.5, 2), "°"),
        R2Settings.SUN_DIAMETER_DEGREES,
        "Only the drawn disc grows; its surface stays as bright as the sun's, and its light and shadows stay the "
            + "real sun's.", "0.53°, its real size.");

    // Sky: the clouds.
    private static final String CLOUDS = "Clouds";
    public static final Choice CLOUD_DETAIL = renderer(new Choice("sky.cloud_detail", Category.GRAPHICS, WORLD_DETAIL,
            "Cloud detail", "How finely your view samples the clouds.", 2,
            null, new int[] {24, 48, 96}, new String[] {"Performance", "Balanced", "High"},
            new String[] {"softer edges, the cheapest", "fine detail at a moderate cost", "the finest wisps"}),
        R2Settings.SKY_CLOUD_STEPS,
        "Each view ray steps through the cloud layer from a new random start each frame, which Ray Reconstruction "
            + "smooths; more steps hold thinner wisps. Reflections and lighting use a cheaper fixed march.",
        "High, the owner's choice in game; Balanced is the balance of detail and cost.");
    public static final Choice CLEAR_WEATHER = renderer(new Choice("sky.clear_weather", Category.WORLD, CLOUDS,
            "Sky type", "The cloud pattern when it is not raining; applies immediately.", 3,
            null, new int[] {0, 1, 2, 3, 4, 5, 7, 8, 9, 6},
            new String[] {"Change daily", "Cloudless", "Fair-weather cumulus", "Cirrus", "Altocumulus",
                "Stratocumulus", "Altostratus", "Thunderheads", "Layered sky", "Morning fog"},
            new String[] {"each Minecraft day picks a different sky pattern",
                "clear blue sky with no clouds",
                "puffy low cumulus with flat bases and faint high wisps",
                "sweeping silky cirrus hooks, ice veil with subtle 22° halo and small cumulus",
                "mid-level mottled altocumulus pillow patches with clear-sky lanes",
                "broad rolling low stratocumulus banks with bright sunlit rifts",
                "vast silky pre-frontal altostratus veil softening the sun",
                "towering summer cumulonimbus with sheared tropopause anvils",
                "all three levels at once: low cumulus, mid altocumulus and high cirrus",
                "calm valley radiation fog in the early morning, clearing by mid-morning"}),
        R2Settings.SKY_CLEAR_WEATHER,
        "Changes apply immediately while you tune. In Change daily, a new sky takes over smoothly after midnight. "
            + "Rain and thunderstorms bring in a storm deck over it.",
        "Cirrus; Change daily cycles through every sky type.");
    public static final Slider CLOUD_COVER = renderer(signed(precise("sky.cloud_cover", Category.WORLD, CLOUDS,
            "Cloud cover", "More or less low & mid cloud cover across the sky; −1 clears them, +1 fills the sky.", 0,
            false, -1, 1, -1, 1, 0.01, 0.05, 0.1, 2), ""),
        R2Settings.SKY_CLOUD_COVER,
        "Shifts cumulus, active layered sheets, and storm-deck breaks across the full 0–100% range.",
        "0 (the sky type's own cover)");
    public static final Choice CLOUD_SHEET_STYLE = renderer(new Choice("sky.sheet_style", Category.WORLD, CLOUDS,
            "Mid-level type", "Override the mid/low layered cloud deck independently of Sky type.", 0,
            null, new int[] {0, 1, 2, 3},
            new String[] {"From sky type", "Altocumulus", "Altostratus", "Stratocumulus"},
            new String[] {"use whatever layered deck the chosen Sky type makes",
                "mid-altitude (3.9 km) mottled pillow patches with blue-sky corridors",
                "mid-altitude (3.9 km) silky translucent veil softening the sun",
                "low-altitude (1.05 km) rolling cellular pillow banks with sunlit rifts"}),
        R2Settings.CLOUD_SHEET_STYLE,
        "Selecting Altocumulus, Altostratus or Stratocumulus adds that volumetric sheet layer right away, even over "
            + "Fair-weather cumulus or Thunderheads.",
        "From sky type");
    public static final Slider CLOUD_SHEET_COVER = renderer(signed(precise("sky.sheet_cover", Category.WORLD, CLOUDS,
            "Mid-level cover", "More or less of the mid/low layered sheet independently of cumulus.", 0,
            false, -1, 1, -1, 1, 0.01, 0.05, 0.1, 2), ""),
        R2Settings.CLOUD_SHEET_COVER,
        "Adds or removes Altocumulus, Altostratus or Stratocumulus cover. Raising it on a cumulus or cloudless sky "
            + "brings in mid-level altocumulus.",
        "0 (the sky type's own mid-level cover)");
    public static final Choice CIRRUS_STYLE = renderer(new Choice("sky.cirrus_style", Category.WORLD, CLOUDS,
            "High cloud type", "Override the high-altitude ice clouds independently of Sky type.", 0,
            null, new int[] {0, 1, 2, 3, 4},
            new String[] {"From sky type", "Cirrus wisps", "Cirrostratus & halo", "Cirrocumulus", "Mixed ice sky"},
            new String[] {"use the high clouds the chosen Sky type makes",
                "sweeping silky cirrus fibratus and hooked uncinus fallstreaks",
                "smooth high ice veil with a dispersive 22° solar halo",
                "high dappled mackerel sky cloudlets",
                "cirrus filaments, soft halo veil and cirrocumulus ripples together"}),
        R2Settings.CIRRUS_STYLE,
        "Selecting a high cloud type draws ice clouds at 8–12 km immediately, with curved-Earth sunset alpenglow.",
        "From sky type");
    public static final Slider CIRRUS_COVER = renderer(signed(precise("sky.cirrus_cover", Category.WORLD, CLOUDS,
            "High clouds", "More or less high-altitude ice cloud cover; −1 clears them, +1 fills the high sky.", 0,
            false, -1, 1, -1, 1, 0.01, 0.05, 0.1, 2), ""),
        R2Settings.CIRRUS_COVER,
        "Shifts cirrus, cirrostratus and cirrocumulus cover across the full range.",
        "0 (the sky type's own high clouds)");
    public static final Choice CLOUD_ANVIL = renderer(new Choice("sky.cloud_anvil", Category.WORLD, CLOUDS,
            "Thunderheads", "Whether deep cumulus towers grow into cumulonimbus with sheared anvils.", 0,
            null, new int[] {0, 1, 2},
            new String[] {"From sky type", "Off", "Towering anvils"},
            new String[] {"only in the Thunderheads sky type and live thunderstorms",
                "keep all cumulus as fair-weather towers without tropopause anvils",
                "grow deep supercell towers that flare into flat-topped anvils at the tropopause"}),
        R2Settings.CLOUD_ANVIL,
        "Controls deep convective cumulonimbus towers and tropopause anvils in any cumulus or storm sky.",
        "From sky type");
    public static final Slider CLOUD_DENSITY = renderer(unit(precise("sky.cloud_density", Category.WORLD, CLOUDS,
            "Density", "How optically thick the clouds are across every tier; lower is airier, higher is bolder.", 1,
            true, 0.25, 2.5, 0.25, 2.5, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_DENSITY,
        "Scales droplet and ice extinction across cumulus, altocumulus, stratocumulus, altostratus, storm decks "
            + "and high cirrus (0.068 /m calibrated at 1.0×).",
        "1.0× (calibrated physical liquid water content)");

    // Sky: cloud geometry, motion and altitude tuning (behind More).
    public static final Slider CLOUD_HEIGHT = renderer(signed(precise("sky.cloud_height", Category.WORLD, CLOUDS,
            "Height", "Raises or lowers cumulus, mid-level sheets and the storm deck.", 0,
            false, -1000, 2000, -1500, 3000, 10, 50, 250, 0), " m"),
        R2Settings.CLOUD_HEIGHT_METRES,
        "Added to the base altitude of low cumulus, mid-level sheets and the rain/storm deck; always stays clear of "
            + "the highest terrain.",
        "0 m (natural condensation altitude)");
    public static final Slider CLOUD_THICKNESS = renderer(unit(precise("sky.cloud_thickness", Category.WORLD,
            CLOUDS, "Thickness", "How tall cumulus grow and how deep sheets and storm decks are.", 1,
            true, 0.4, 2.5, 0.4, 2.5, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_THICKNESS,
        "Scales the vertical depth of cumulus towers, layered sheets and storm decks.",
        "1.0×");
    public static final Slider CLOUD_SIZE = renderer(unit(precise("sky.cloud_size", Category.WORLD, CLOUDS,
            "Scale", "How broad cloud formations are across every tier: swells, pillow banks and cirrus bands.", 1,
            true, 0.5, 2, 0.5, 2, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_SIZE,
        "Scales the horizontal wavelength of cumulus clusters and bubbles, altocumulus/stratocumulus/altostratus "
            + "sheets, storm cells and high cirrus bands.",
        "1.0×");
    public static final Slider CLOUD_PUFFINESS = renderer(unit(precise("sky.cloud_puffiness", Category.WORLD,
            CLOUDS, "Puffiness", "How strongly clouds bulge into 3D cauliflower towers and billowing undersides.", 1,
            false, 0.25, 1.8, 0.25, 1.8, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_PUFFINESS,
        "Scales 3D cauliflower sculpting on cumulus towers and underside/top billow relief on stratocumulus, "
            + "altocumulus and storm decks.",
        "1.0×");
    public static final Slider CLOUD_WISPS = renderer(unit(precise("sky.cloud_wisps", Category.WORLD, CLOUDS,
            "Wisps & softness", "How softly cloud fringes fray into wisps, connecting fleece and storm scud.", 1,
            false, 0, 2, 0, 2, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_WISPS,
        "Controls cumulus edge wisps, altocumulus/stratocumulus edge softness and ragged low scud beneath storms; "
            + "0 keeps crisp, hard edges.",
        "1.0×");
    public static final Slider CLOUD_WIND = renderer(unit(precise("sky.cloud_wind", Category.WORLD, CLOUDS,
            "Wind", "How fast the wind carries every cloud layer across the sky; 0 holds them still.", 0.12,
            false, 0, 3, 0, 5, 0.01, 0.05, 0.25, 2), "×"),
        R2Settings.CLOUD_WIND,
        "Scales boundary-layer cloud drift and upper-troposphere jet-stream drift for cirrus.",
        "0.12× (gentle drift); 1.0× is real meteorological wind.");
    public static final Slider CLOUD_EVOLUTION = renderer(unit(precise("sky.cloud_evolution", Category.WORLD,
            CLOUDS, "Evolution", "How fast clouds boil, morph and dissolve; 0 freezes their shapes.", 0.1,
            false, 0, 4, 0, 4, 0.01, 0.1, 0.5, 2), "×"),
        R2Settings.CLOUD_EVOLUTION,
        "Scales convective boiling, sheet morphing and cirrus evolution.",
        "0.1×");
    public static final Slider CIRRUS_HEIGHT = renderer(signed(precise("sky.cirrus_height", Category.WORLD, CLOUDS,
            "High cloud height", "Raises or lowers the high-altitude ice-cloud layer.", 0,
            false, -2000, 2000, -4000, 4000, 10, 100, 500, 0), " m"),
        R2Settings.CIRRUS_HEIGHT_METRES,
        "Added to the high ice-cloud altitude (naturally 8–10 km, clamped to 4–16 km).",
        "0 m");

    // Water and glass.
    private static final String WATER_SECTION = "Water";
    public static final Choice WATER_QUALITY = renderer(new Choice("water.quality", Category.GRAPHICS, GRAPHICS_QUALITY,
            "Water quality", "How much of the water's light RTXPT traces; lower is faster.", 0,
            new String[] {"high", "ultra"}, new int[] {1, 2}, new String[] {"High", "Ultra"},
            new String[] {"the waves, and the sun and sky bent through the surface onto the bottom",
                "and the surface itself moving with the waves, and the sun's shafts in the water"}),
        R2Settings.WATER_QUALITY,
        "High shows the waves on the water's surface and bends the sun and sky through it onto the shallows and "
            + "the bottom; Ultra also moves the surface itself with the longer waves, so a shore's waterline rises "
            + "and falls, and, while you are in the water, lights its shafts, at a cost where water fills the view.",
        "the waves, and the sun and sky bent onto the bottom");

    // How tall the waves stand.
    public static final Slider WATER_WAVE_HEIGHT = renderer(unit(precise("graphics.water_wave_height", Category.GRAPHICS,
            WORLD_DETAIL, "Water wave height",
            "How far the water's surface rises and falls with the waves; where it meets a shore the edge climbs and "
                + "falls with it.", 100,
            false, 25, 300, 0, 1000, 5, 25, 50, 0), " %"),
        R2Settings.WATER_WAVE_HEIGHT_PERCENT,
        "The waves are one field under the wind, the same over every open water: from ripples a few centimetres "
            + "long to waves of 14 m. At Ultra water the surface about you moves with the longer ones and rays meet "
            + "it where they met the flat faces. At 100% a breeze of 5 m/s raises waves about 10 cm from crest to "
            + "trough, a gale of 15 m/s about 30 cm; the height grows with the wind. 0 leaves the water flat.",
        "about 10 cm in a breeze");

    // The relief of a pack's height maps (LabPBR keeps one in its normal maps'
    // alpha), over the blocks near the camera.
    public static final Choice RELIEF = renderer(new Choice("graphics.relief", Category.GRAPHICS, WORLD_DETAIL,
            "Displacement", "Parallax displacement of each texel by its height, with self-shadowing.", 2,
            new String[] {"off", "pack", "high", "ultra"}, new int[] {0, 1, 2, 3},
            new String[] {"Off", "Pack heights", "High", "Ultra"},
            new String[] {"blocks stay as flat as their textures paint them",
                "each texel displaced by the height map a pack ships, with self-shadowing",
                "as Pack heights, and heights worked out from a pack's normal maps where it ships none",
                "the faces of full blocks carved into real geometry from the heights a pack ships"}),
        R2Settings.RELIEF,
        "Moves each texel of a block by its LabPBR height, so a groove recedes and a ridge stands as you move, and "
            + "every light shadows it. Pack heights uses only the height maps a pack ships; High also works heights "
            + "out of a pack's normal maps where it ships none, at the few centimetres their slopes imply; Ultra "
            + "carves the faces of full blocks into real geometry from the heights a pack ships, as fine as the "
            + "image shows them, so edges show their notches, a block casts its relief's shadow on the next, and "
            + "reflections and light bouncing between the walls of a groove meet its true shape.",
        "High (displacement with self-shadowing and normal-derived fallback)");
    public static final Choice RELIEF_FILTER = renderer(new Choice("graphics.relief_filter", Category.GRAPHICS,
            WORLD_DETAIL, "Displacement filtering", "How a height map's texels are read.", 0,
            new String[] {"auto", "pixel", "smooth", "columns"}, new int[] {3, 0, 1, 2},
            new String[] {"Automatic", "Per pixel", "Smooth", "Columns"},
            new String[] {"Per pixel for packs under 128x, Smooth from 128x, as their artists draw them",
                "each texel a column of its own height, lit by the pack's own normals",
                "heights blended between texel centres, so slopes are slopes and steps disappear",
                "each texel a column whose sides catch the light as the walls they are"}),
        R2Settings.RELIEF_FILTER,
        "Per pixel stands each texel of a height map as a flat-topped column and lights it by the pack's own "
            + "normals, as most shader packs do. Columns lights the columns' sides as the walls they are, so a 32x "
            + "texture displaces as pixel art does: blocky steps, crisp edges. Smooth blends the heights between the "
            + "texels' centres, which rounds the steps into slopes, as high-resolution packs are drawn for. "
            + "Automatic picks Per pixel for packs under 128x and Smooth from 128x.",
        "Automatic");
    public static final Toggle RELIEF_SHARP_CORNERS = renderer(new Toggle("graphics.relief_sharp_corners",
            Category.GRAPHICS, WORLD_DETAIL, "Sharp block corners",
            "Keep the texture's full displacement where a floor meets a wall.", true),
        R2Settings.RELIEF_SHARP_CORNERS,
        "At right angles each surface keeps its own heights all the way to the corner. "
            + "Turn off to restore the old stepped height ramp.",
        "On preserves the pack's heights at corners.");
    public static final Choice RELIEF_DETAIL = renderer(new Choice("graphics.relief_detail", Category.GRAPHICS,
            WORLD_DETAIL, "Displacement detail", "How fine Ultra's carved relief is where you see it.", 1,
            new String[] {"low", "high"}, new int[] {0, 1},
            new String[] {"Low", "High"},
            new String[] {"a texel to a pixel of the traced image",
                "a texel to half a pixel, as fine as the image can show without shimmer"}),
        R2Settings.RELIEF_DETAIL,
        "Ultra carves each face as finely as the camera resolves it where you see it: up close every texel, "
            + "further off a texel stands for the few it covers, so far relief costs little and does not shimmer. "
            + "Reflections, shadows and bounced light see the same detail as the camera does there. High carves a "
            + "texel to half a pixel of the traced image; Low a texel to a pixel, which is faster.",
        "High");
    public static final Choice RELIEF_FROM_NORMALS = renderer(new Choice("graphics.relief_from_normals",
            Category.GRAPHICS, WORLD_DETAIL, "Displacement from normal maps",
            "Whether Ultra carves blocks whose pack ships no heights.", 0,
            new String[] {"off", "on"}, new int[] {0, 1},
            new String[] {"Off", "On"},
            new String[] {"the heights a pack ships alone",
                "also the heights a pack's normal maps imply where it ships none, as High displaces by them"}),
        R2Settings.RELIEF_FROM_NORMALS,
        "Many packs ship heights for a few textures alone and normal maps for the rest. A normal map's slopes "
            + "imply the bumps it shades, a few centimetres deep, and High displaces every block by them. On, "
            + "Ultra carves those too: grass, stone, dirt and every other full block whose normal map implies "
            + "relief become real geometry. Nearly every block about you is then carved, which costs more to "
            + "trace and more memory.",
        "Off (the heights a pack ships alone)");
    public static final Slider RELIEF_DEPTH = renderer(unit(precise("graphics.relief_depth_cm", Category.GRAPHICS,
            WORLD_DETAIL, "Displacement depth",
            "How far below its block's face a height map's lowest texel lies.", 25,
            false, 5, 50, 2, 100, 1, 5, 10, 0), " cm"),
        R2Settings.RELIEF_DEPTH_CM,
        "A height map says how deep each texel lies as a share of this depth, 0 to 255 of it. Packs differ in the "
            + "depth they are drawn for; more shows deeper relief.",
        "a quarter of a block, 25 cm");
    public static final Slider RELIEF_DISTANCE = renderer(unit(precise("graphics.relief_distance_m", Category.GRAPHICS,
            WORLD_DETAIL, "Displacement distance",
            "How far from the camera block displacement stays active before fading smoothly to flat.", 48,
            false, 16, 128, 16, 256, 4, 8, 16, 0), " m"),
        R2Settings.RELIEF_DISTANCE_M,
        "World-space range of block displacement: full depth runs out to 65% of this distance and fades smoothly to "
            + "flat by the full distance, independent of viewing angle.",
        "48 blocks (full depth to 31 m, smooth fade to 48 m)");

    static {
        // The Graphics page's settings are no part of a look preset.
        CLOUD_QUALITY.presettable = false;
        WATER_QUALITY.presettable = false;
        WATER_WAVE_HEIGHT.presettable = false;
        WATER_WAVE_HEIGHT.inertWhen = () -> WATER_QUALITY.index() != 1;
        WATER_WAVE_HEIGHT.inertReason = "The water moves its surface at Ultra.";
        RELIEF.presettable = false;
        RELIEF_FILTER.presettable = false;
        RELIEF_FILTER.inertWhen = () -> RELIEF.index() == 0;
        RELIEF_FILTER.inertReason = "Displacement is off.";
        RELIEF_DEPTH.presettable = false;
        RELIEF_DEPTH.inertWhen = () -> RELIEF.index() == 0;
        RELIEF_DEPTH.inertReason = "Displacement is off.";
        RELIEF_SHARP_CORNERS.presettable = false;
        RELIEF_SHARP_CORNERS.inertWhen = () -> RELIEF.index() != 3 || RELIEF_DEPTH.value() == 0;
        RELIEF_SHARP_CORNERS.inertReason = "Requires Ultra displacement with nonzero depth.";
        RELIEF_DETAIL.presettable = false;
        RELIEF_DETAIL.inertWhen = () -> RELIEF.index() != 3;
        RELIEF_DETAIL.inertReason = "Ultra alone carves the blocks.";
        RELIEF_FROM_NORMALS.presettable = false;
        RELIEF_FROM_NORMALS.inertWhen = () -> RELIEF.index() != 3;
        RELIEF_FROM_NORMALS.inertReason = "Ultra alone carves the blocks.";
        RELIEF_DISTANCE.presettable = false;
        RELIEF_DISTANCE.inertWhen = () -> RELIEF.index() == 0 || RELIEF.index() == 3;
        RELIEF_DISTANCE.inertWhy = () -> RELIEF.index() == 0 ? "Displacement is off."
            : "Ultra carves every block, as finely as the detail asks.";
    }

    // Emitters: all of them, then every black-body group with its measured
    // temperature.
    private static final String GLOWING = "Glowing blocks";
    public static final Choice EMITTER_MODE = renderer(new Choice("emitters.colour", Category.LIGHTS, GLOWING,
            "Colour", "Whether glowing blocks take a black body's colour or their texture's.", 0,
            new String[] {"black_body", "texture"}, new int[] {0, 1}, new String[] {"Black body", "Texture colour"},
            new String[] {"incandescent blocks glow at their temperature's colour",
                "every glowing block keeps its texture's colour"}),
        R2Settings.EMITTER_COLOUR_MODE,
        "A black body's colour comes from its Planck spectrum and the CIE 1931 observer. Soul fire, redstone, "
            + "glowstone and other light with no real-world counterpart keep their texture's colour.",
        "the physical colours");
    public static final Slider EMITTER_BRIGHTNESS = renderer(signed(precise("emitters.brightness_ev", Category.LIGHTS,
            GLOWING, "Glow brightness", "Brightens or dims every glowing block; +1 EV doubles it.", 0,
            false, -5, 5, -10, 10, 0.1, 0.5, 1, 1), " EV"),
        R2Settings.EMITTER_BRIGHTNESS_EV,
        "Scales the light of all glowing blocks, soul fire and glowstone included, on their faces and on what they "
            + "light. Held torches and the flashlight keep their own.",
        "the blocks' own emission");
    public static final Slider FLAME_KELVIN = temperature("flame", "Flames",
        "torches, lanterns, jack o'lanterns, fire, campfires and candles", 1819.0, R2Settings.EMITTER_FLAME_KELVIN,
        "a paraffin candle's flame (Jou et al. 2020); wood and pitch flames were never measured");
    public static final Slider EMBERS_KELVIN = temperature("embers", "Embers",
        "furnaces and smokers", 1203.15, R2Settings.EMITTER_EMBERS_KELVIN,
        "maple embers at 930 °C (Kim & Sunderland 2019)");
    public static final Slider SMELTING_HEARTH_KELVIN = temperature("smelting_hearth", "Smelting hearths",
        "blast furnaces", 1473.15, R2Settings.EMITTER_SMELTING_HEARTH_KELVIN,
        "a bloomery's hearth, past 1200 °C (Marks et al. 2020)");
    public static final Slider MOLTEN_BASALT_KELVIN = temperature("molten_basalt", "Lava",
        "lava and lava cauldrons", 1443.15, R2Settings.EMITTER_MOLTEN_BASALT_KELVIN,
        "Kilauea's lava as it erupts, 1170 °C (USGS)");
    public static final Slider LAVA_CRACKS_KELVIN = temperature("lava_cracks", "Magma",
        "magma blocks", 1343.15, R2Settings.EMITTER_LAVA_CRACKS_KELVIN,
        "the hottest cracks of a lava lake, 1070 °C (Spampinato et al. 2008)");

    private static final String HELD = "Held torches", FLASHLIGHT_SECTION = "Flashlight";
    public static final Toggle HELD_TORCHES = renderer(new Toggle("emitters.held_torches", Category.LIGHTS,
            HELD, "Held torches", "In first person, a torch, a lantern or any glowing block in either hand lights the "
            + "world from that hand.", true),
        R2Settings.HELD_TORCHES,
        "Each adds a shadowed point light where its hand holds it, in its block's colour: a torch's light at a "
            + "torch's level 14, going as the square of the level otherwise.", "");
    public static final Slider TORCH_LUMENS = renderer(unit(precise("emitters.torch_lumens", Category.LIGHTS,
            HELD, "Torch brightness", "The light each held torch gives off.", 8000,
            true, 1, 100000, 1, 100000, 1, 10, 100, 1), " lm"),
        R2Settings.HELD_TORCH_LUMENS, "A point light: its light falls off with the square of the distance.",
        "close to a placed torch's output in this renderer (7,969 lm); not yet a physical calibration");
    public static final Toggle FLASHLIGHT = renderer(new Toggle("emitters.flashlight", Category.LIGHTS,
            FLASHLIGHT_SECTION, "Flashlight", "A white beam that follows the camera. Tap the flashlight key (Z unless "
                + "rebound in Controls) to toggle it; hold it and scroll to widen or narrow the beam, or left-click to "
                + "brighten it and right-click to dim it.", false),
        R2Settings.FLASHLIGHT, "A shadowed daylight-white (D65) spotlight from your hand or your head (Beam from), "
            + "indirect light included.",
        "");
    public static final Slider FLASHLIGHT_LUMENS = renderer(unit(precise("emitters.flashlight_lumens", Category.LIGHTS,
            FLASHLIGHT_SECTION, "Beam brightness", "The light the beam gives off.", 1000,
            true, 1, 1000000, 1, MAX, 1, 100, 1000, 1), " lm"),
        R2Settings.FLASHLIGHT_LUMENS,
        "It stays the same when the beam angle changes. Auto exposure adapts to it; compare in Manual.",
        "a bright handheld flashlight's rating, not a measurement");
    public static final Slider FLASHLIGHT_ANGLE = renderer(unit(precise("emitters.flashlight_angle", Category.LIGHTS,
            FLASHLIGHT_SECTION, "Beam angle", "The beam's full width, soft edge included; at 0.1° a laser's dot.", 40,
            false, 0.1, 170, 0.1, 170, 0.1, 1, 10, 1), "°"),
        R2Settings.FLASHLIGHT_FULL_ANGLE, "The bright core is 80% of this angle; the edge fades to nothing.", "");
    public static final Choice FLASHLIGHT_MOUNT = renderer(new Choice("emitters.flashlight_mount", Category.LIGHTS,
            FLASHLIGHT_SECTION, "Beam from", "Where the beam leaves: beside the camera, or a lamp on your head.", 0,
            new String[] {"camera", "hat"}, new int[] {0, 1}, new String[] {"Camera", "Miner hat"},
            new String[] {"a little right of and below your view, where it keeps its place on the screen",
                "a lamp just above your eyes"}),
        R2Settings.FLASHLIGHT_MOUNT,
        "Both sit inside your own body's space, so no block is ever in their way. Camera leaves 0.25 m right of and "
            + "0.15 m below the eyes at a 70° view and points where you look; Miner hat sits at the top of your head, "
            + "16 cm above the eyes, tilted to meet your view 4.5 m ahead. A lamp that near the eyes hides most of "
            + "its own shadows behind what it lights; Camera's, further aside, show more.",
        "");

    // A black-body group's temperature, named for the group.
    private static Slider temperature(String group, String name, String blocks, double def, int wire,
                                      String source) {
        return renderer(unit(precise("emitters." + group + "_kelvin", Category.LIGHTS, GLOWING, name,
                "The colour temperature of " + blocks + ".", def, true, 798, 6000, 798, 40000, 1, 10, 100, 2),
                " K"),
            wire, "Sets the colour alone; the blocks keep their brightness. Glowing starts at 798 K, the Draper point.",
            source);
    }

    static {
        Setting[] autoOnly = {COMPENSATION, DARKEN_SECONDS, BRIGHTEN_SECONDS, LAW_SLOPE, LAW_REFERENCE, LAW_FLOOR,
            MIN_EV100};
        for (Setting setting : autoOnly) {
            setting.inertWhen = () -> EXPOSURE_MODE.index() == 1;
            setting.inertReason = AUTO_ONLY;
        }
        // PsychoVisual's eye sets night and day brightness by its own law (native/shaders/world_rt_eye.glsl);
        // the key, the meter, the range and the exposure's pace toward its target stay. The eye's own state
        // follows its own field (world_rt_exposure.glsl, kExposureFieldHigh), not these meter settings.
        for (Setting setting : new Setting[] {LAW_SLOPE, LAW_REFERENCE, LAW_FLOOR}) {
            setting.inertWhen = () -> EXPOSURE_MODE.index() == 1 || PSYCHOVISUAL.on();
            setting.inertReason = AUTO_ONLY + " PsychoVisual's eye replaces it while PsychoVisual is on.";
        }
        MANUAL_EV100.inertWhen = () -> EXPOSURE_MODE.index() != 1;
        MANUAL_EV100.inertReason = "Exposure mode is Auto.";
        EXPOSURE_MODE.status = () -> "Now: " + meteringText();
        for (Setting setting : new Setting[] {WHITE_KELVIN, WHITE_TINT}) {
            setting.inertWhen = () -> WHITE_MODE.index() == 0;
            setting.inertReason = "White balance is off.";
        }
        LATITUDE.formatter = value -> value == 0 ? "0°"
            : String.format(Locale.ROOT, "%.1f° %s", Math.abs(value), value > 0 ? "N" : "S");
        DAY_OF_YEAR.inertWhen = () -> DATE_MODE.index() == 0;
        DAY_OF_YEAR.inertReason = "Season follows Minecraft's days.";
        DAY_OF_YEAR.formatter = SpectraSettings::dayText;
        CLEAR_WEATHER.status = SpectraSettings::skyTypeStatus;
        for (Slider kelvin : new Slider[] {FLAME_KELVIN, EMBERS_KELVIN, SMELTING_HEARTH_KELVIN, MOLTEN_BASALT_KELVIN,
                LAVA_CRACKS_KELVIN}) {
            // A held glowing block lights in its group's colour whatever the
            // placed blocks do.
            kelvin.inertWhen = () -> EMITTER_MODE.index() == 1 && !HELD_TORCHES.on();
            kelvin.inertReason = "Colour is Texture colour and held torches are off.";
            // The track shows the glow's colour along the slider: the black
            // body's alone, as native's purity is 0.
            kelvin.swatch = value -> emitterArgb(value, 589, 0);
        }
        TORCH_LUMENS.inertWhen = () -> !HELD_TORCHES.on();
        TORCH_LUMENS.inertReason = "Held torches are off.";
        for (Setting setting : new Setting[] {FLASHLIGHT_LUMENS, FLASHLIGHT_ANGLE, FLASHLIGHT_MOUNT}) {
            setting.inertWhen = () -> !FLASHLIGHT.on();
            setting.inertReason = "The flashlight is off.";
        }
    }

    // The colour an emitter group glows in, for a swatch: opaque ARGB at the
    // display's full brightness, sRGB-encoded; 0 when unknown. Cached, since
    // a track asks for the same values every frame.
    private static final Map<Long, Integer> SWATCHES = new HashMap<>();

    static int emitterArgb(double kelvin, double nanometres, double purity) {
        long key = Math.round(kelvin) << 24 | Math.round(nanometres) << 8 | Math.round(purity * 100);
        Integer cached = SWATCHES.get(key);
        if (cached != null) return cached;
        int argb = 0;
        try {
            double[] rgb = RendererNative.emitterColour(Math.round(kelvin), Math.round(nanometres),
                Math.round(purity * 100) / 100.0);
            if (rgb != null && rgb.length == 3) {
                double peak = Math.max(rgb[0], Math.max(rgb[1], rgb[2]));
                if (peak > 0) {
                    argb = 0xFF000000;
                    for (int channel = 0; channel < 3; channel++) {
                        double linear = Math.clamp(rgb[channel] / peak, 0, 1);
                        double encoded = linear <= 0.0031308 ? 12.92 * linear : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
                        argb |= (int) Math.round(encoded * 255) << (16 - 8 * channel);
                    }
                }
            }
        } catch (Throwable notLoaded) {
            return 0;
        }
        if (SWATCHES.size() > 8192) SWATCHES.clear();
        SWATCHES.put(key, argb);
        return argb;
    }

    static String meteringText() {
        try {
            double[] values = RendererNative.exposureReadout();
            if (values == null || values.length != 2) return "Not metered yet";
            return String.format(Locale.ROOT, "Scene %.1f EV100 · camera %.1f EV100", values[0], values[1]);
        } catch (Throwable failure) { return "Unavailable"; }
    }

    static String skyTypeStatus() {
        try {
            Minecraft client = Minecraft.getInstance();
            if (client == null || client.level == null) {
                return "Applies immediately in the Overworld";
            }
            float thunder = client.level.getThunderLevel(1.0f);
            float rain = client.level.getRainLevel(1.0f);
            if (thunder > 0.1f) {
                return "Now: Thunderstorm — storm deck active (/weather clear to preview Sky type)";
            }
            if (rain > 0.1f) {
                return "Now: Raining — storm deck active (/weather clear to preview Sky type)";
            }
            if (CLEAR_WEATHER.index() == 0) {
                return "Now: Clear — changing daily with Minecraft's calendar";
            }
            return "Now: Clear — " + CLEAR_WEATHER.labels[CLEAR_WEATHER.index()] + " active";
        } catch (Throwable ignored) {
            return "";
        }
    }

    // "172 · 20 Jun": the day of the year 2000, a leap year.
    static String dayText(double value) {
        int day = Math.clamp((int) Math.floor(value), 1, 366), rest = day, month = 0;
        while (month < 11 && rest > MONTH_DAYS[month]) rest -= MONTH_DAYS[month++];
        return day + " · " + rest + " " + MONTHS[month];
    }

    // RTXPT in real time (native/src/rtxpt/rtxpt_settings.h): its sample's
    // settings, by default its Balanced preset without the firefly filter.
    private static final String TRACING = "Path tracing", RTXPT_CACHE = "Radiance cache";
    private static final String BALANCED = "RTXPT's Balanced preset", RTXPT_DEFAULT = "RTXPT's default";
    public static final Choice PATH_TRACER = renderer(new Choice("rtxpt.tracer", Category.GRAPHICS, TRACING,
            "Trace mode", "Real time for play, or RTXPT's converged reference to compare against.", 0,
            new String[] {"rtxpt", "rtxpt_reference"}, new int[] {1, 2},
            new String[] {"Real time", "Reference"},
            new String[] {"NVIDIA's RTX Path Tracing, a sample each frame for Ray Reconstruction",
                "the average of every frame's samples while the view holds still, without Ray Reconstruction"}),
        R2Settings.PATH_TRACER,
        "A change pauses for about a second while the mode's shaders are made. The reference converges on the exact "
            + "picture RTXPT traces; it starts over whenever anything moves.",
        "real time");
    public static final Slider RTXPT_BOUNCES = renderer(precise("rtxpt.bounces", Category.GRAPHICS, TRACING,
            "Bounces", "How many times a path may bounce; more is brighter deep indoors, and slower.", 14,
            false, 1, 48, 1, 96, 1, 1, 4, 0),
        R2Settings.RTXPT_BOUNCES,
        "Russian roulette ends most paths sooner, without bias; this cap drops whatever light would remain. RTXPT's "
            + "presets, Ultra Performance to Ultra Quality: 6, 10, 14, 24, 48.",
        BALANCED);
    public static final Slider RTXPT_DIFFUSE_BOUNCES = renderer(precise("rtxpt.diffuse_bounces", Category.GRAPHICS,
            GRAPHICS_QUALITY, "Diffuse bounces", "How many of those bounces may scatter off matte surfaces.", 8,
            false, 0, 8, 0, 96, 1, 1, 1, 0),
        R2Settings.RTXPT_DIFFUSE_BOUNCES,
        "A path ends once it would scatter off more matte surfaces than this; the radiance cache gives back much of "
            + "that light. RTXPT's presets: 1, 1, 2, 3, 3.",
        "8, the owner's choice in game; RTXPT's Balanced preset takes 2.");
    public static final Choice RTXPT_FILL_RATE = renderer(new Choice("rtxpt.fill_rate", Category.GRAPHICS, GRAPHICS_QUALITY,
            "Pixels traced", "The share of pixels that trace a full path each frame; fewer is faster and noisier.", 0,
            new String[] {"every", "three_quarters", "half", "quarter"}, new int[] {0, 1, 2, 3},
            new String[] {"All", "3/4", "1/2", "1/4"},
            new String[] {"every pixel, every frame", "three of every four, each pixel in 3 frames of 4",
                "half of them, each pixel every other frame", "a quarter of them, each pixel in 1 frame of 4"}),
        R2Settings.RTXPT_FILL_RATE,
        "A pixel left out keeps the light of the surfaces it sees directly; each traced path counts for the pixels "
            + "skipped, so the average stays right, and Ray Reconstruction fills in. RTXPT's presets: 1/2, 1/2, 3/4, 3/4, "
            + "3/4.",
        "All, the owner's choice in game; RTXPT's Balanced preset takes 3/4.");

    static {
        // The Graphics preset sets them (graphicsSettings), no look preset.
        RTXPT_DIFFUSE_BOUNCES.presettable = false;
        RTXPT_FILL_RATE.presettable = false;
    }

    public static final Toggle RTXPT_LOW_DISCREPANCY = renderer(new Toggle("rtxpt.low_discrepancy", Category.GRAPHICS,
            TRACING, "Even sampling", "Spreads each pixel's bounce directions evenly over the frames.", true),
        R2Settings.RTXPT_LOW_DISCREPANCY,
        "RTXPT's low-discrepancy sequence, up to a path's first matte bounce. A pixel that skips frames skips part of "
            + "its sequence, which can leave it noisier than random directions; RTXPT's Performance presets turn it off.",
        BALANCED);
    public static final Slider RTXPT_FIREFLY = renderer(precise("rtxpt.firefly_threshold", Category.GRAPHICS, TRACING,
            "Firefly filter", "Tames rare, very bright samples; lower tames more, and dims highlights too.", 0,
            true, 0.01, 2.5, 0.00001, 1000, 0.01, 0.05, 0.1, 5),
        R2Settings.RTXPT_FIREFLY_THRESHOLD,
        "At 1 no path brings more than about 2,400 times the mid grey's light, less after rough bounces. Light it "
            + "removes is lost, so the picture is no longer exact. RTXPT's presets: 0.01, 0.05, 0.1, 0.2, 1.",
        "off, so the picture stays unbiased");
    public static final Toggle RTXPT_AUTO_TEXTURE_BIAS = renderer(new Toggle("rtxpt.auto_texture_bias",
            Category.GRAPHICS, TRACING, "Auto texture bias",
            "Match texture detail to the actual render and display resolutions.", true),
        R2Settings.RTXPT_AUTO_TEXTURE_BIAS,
        "Uses the recommended mip bias for Ray Reconstruction. Turn off to fine-tune it. "
            + "The base value still follows resolution changes.",
        "NVIDIA DLSS Programming Guide, section 3.5");
    public static final Slider RTXPT_TEXTURE_EPSILON = renderer(signed(precise("rtxpt.texture_epsilon",
            Category.GRAPHICS, TRACING, "Bias adjustment",
            "Negative values sharpen textures. Positive values reduce shimmer in motion.", 0,
            false, -0.5, 1, -3, 5, 0.01, 0.05, 0.25, 2), ""),
        R2Settings.RTXPT_TEXTURE_EPSILON,
        "Adds this many mip levels to the automatic value. Try +0.25 if grass or leaves flicker.",
        "Zero uses the recommended bias.");
    static {
        RTXPT_TEXTURE_EPSILON.hiddenWhen = RTXPT_AUTO_TEXTURE_BIAS::on;
        add(new Readout("rtxpt.effective_texture_bias", Category.GRAPHICS, TRACING, "Effective bias",
            "Mip bias used by the last traced frame. Native rendering without reconstruction and reference mode use zero.",
            SpectraSettings::textureBiasText, null, null));
    }

    private static String textureBiasText() {
        if (!RendererClient.rendererRuns()) return "No frame yet";
        float bias = RendererNative.textureLodBias();
        return Float.isFinite(bias) ? String.format(Locale.ROOT, "%.2f", bias) : "No frame yet";
    }

    public static final Slider RTXPT_LIGHT_FEEDBACK = renderer(precise("rtxpt.neeat_feedback", Category.GRAPHICS,
            TRACING, "Light feedback", "How much the choice of lights to sample follows what the last frames found.",
            0.75, false, 0, 0.95, 0, 0.95, 0.01, 0.05, 0.1, 2),
        R2Settings.RTXPT_NEEAT_FEEDBACK,
        "NEE-AT picks lights by their power, steered this much toward the light paths found them giving. Lower can "
            + "steady walls lit at a grazing angle, which one report saw crawl at 0.35 and above under preset F; too "
            + "low spends samples on big lights and can lose the light of torches. Every light stays possible, so "
            + "only the noise changes.",
        RTXPT_DEFAULT);
    public static final Toggle RTXPT_MIRROR_REPLACEMENT = renderer(new Toggle("rtxpt.primary_surface_replacement",
            Category.GRAPHICS, TRACING, "Through mirrors",
            "What a mirror or still water shows is denoised as if seen directly.", true),
        R2Settings.RTXPT_PRIMARY_SURFACE_REPLACEMENT,
        "RTXPT's primary surface replacement: Ray Reconstruction gets the reflected surface's colour, normal, depth "
            + "and motion in place of the mirror's, so reflections stay sharp as you move.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_LAYER_DEPTH = renderer(precise("rtxpt.layer_depth", Category.GRAPHICS, TRACING,
            "Layer depth", "How deep through glass, water and mirrors the denoiser's layers follow a view.", 9,
            false, 2, 15, 2, 15, 1, 1, 2, 0),
        R2Settings.RTXPT_LAYER_DEPTH,
        "RTXPT gives what a pixel sees in glass or water its own layers, one reflected and one behind, following "
            + "them up to this many surfaces from you, never past the Bounces.",
        RTXPT_DEFAULT);
    public static final Toggle RTXPT_SHARC = renderer(new Toggle("rtxpt.sharc", Category.GRAPHICS, RTXPT_CACHE, "SHaRC",
            "Caches indirect light across the world so that paths can end early.", true),
        R2Settings.RTXPT_SHARC,
        "Off traces every path to its last bounce: slower, and noisier indoors. Turning it on starts the cache afresh.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_REACH = renderer(precise("rtxpt.sharc.terminate_threshold",
            Category.GRAPHICS, RTXPT_CACHE, "Cache reach",
            "How blurred a path's view must be before it takes the cache's light; lower takes it sooner.", 3.5,
            true, 0.1, 10, 0.01, 10, 0.1, 0.25, 0.5, 2),
        R2Settings.RTXPT_SHARC_TERMINATE_THRESHOLD,
        "A path ends on the cache once its cone is this many voxels wide: lower is faster and blotchier, higher traces "
            + "on and is noisier. RTXPT calls it the cache's main speed and quality setting.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_HISTORY = renderer(unit(precise("rtxpt.sharc.accumulation_frames",
            Category.GRAPHICS, RTXPT_CACHE, "History",
            "Frames of light each voxel averages; more is smoother but slower to react.", 10,
            false, 1, 60, 1, 60, 1, 1, 5, 0), " frames"),
        R2Settings.RTXPT_SHARC_ACCUMULATION_FRAMES,
        "Counted in rendered frames, so it reacts faster at higher frame rates.", RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_LIFETIME = renderer(unit(precise("rtxpt.sharc.stale_frames", Category.GRAPHICS,
            RTXPT_CACHE, "Lifetime", "Frames a voxel survives without new light.", 64,
            false, 8, 128, 8, 128, 1, 4, 16, 0), " frames"),
        R2Settings.RTXPT_SHARC_STALE_FRAMES,
        "Longer keeps the light of places you looked away from; shorter frees the cache's table sooner.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_SCALE = renderer(precise("rtxpt.sharc.scene_scale", Category.GRAPHICS,
            RTXPT_CACHE, "Voxel scale", "Divides every voxel's size: higher keeps finer detail, with more collisions.", 35,
            false, 1, 100, 1, 100, 0.5, 1, 5, 1),
        R2Settings.RTXPT_SHARC_SCENE_SCALE,
        "Voxels grow with distance from you; this sets their size at every distance. A change empties the cache.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_ROUGHNESS = renderer(precise("rtxpt.sharc.roughness_min", Category.GRAPHICS,
            RTXPT_CACHE, "Roughness floor", "Surfaces count as at least this rough while filling the cache.", 0.4,
            false, 0, 1, 0, 1, 0.01, 0.05, 0.1, 2),
        R2Settings.RTXPT_SHARC_ROUGHNESS_MIN,
        "Keeps glossy highlights, which change with the view, out of the cache; what you see directly stays exact.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_BOUNCES = renderer(precise("rtxpt.sharc.bounces", Category.GRAPHICS,
            RTXPT_CACHE, "Training bounces", "How far each path that fills the cache bounces.", 8,
            false, 1, 16, 1, 96, 1, 1, 2, 0),
        R2Settings.RTXPT_SHARC_BOUNCES,
        "The cache is meant to hold all of the indirect light, so its paths go deeper than the picture's.",
        RTXPT_DEFAULT);
    public static final Slider RTXPT_SHARC_DIFFUSE_BOUNCES = renderer(precise("rtxpt.sharc.diffuse_bounces",
            Category.GRAPHICS, RTXPT_CACHE, "Training diffuse bounces",
            "How many of those bounces may scatter off matte surfaces.", 4,
            false, 0, 8, 0, 96, 1, 1, 1, 0),
        R2Settings.RTXPT_SHARC_DIFFUSE_BOUNCES,
        "As Diffuse bounces, for the paths that fill the cache.", RTXPT_DEFAULT);
    static {
        RTXPT_FIREFLY.zeroLabel = "Off";
        for (Setting setting : new Setting[] {RTXPT_SHARC_REACH, RTXPT_SHARC_HISTORY, RTXPT_SHARC_LIFETIME,
                RTXPT_SHARC_SCALE, RTXPT_SHARC_ROUGHNESS, RTXPT_SHARC_BOUNCES, RTXPT_SHARC_DIFFUSE_BOUNCES}) {
            setting.inertWhen = () -> !RTXPT_SHARC.on();
            setting.inertReason = "SHaRC is off.";
        }
        RTXPT_AUTO_TEXTURE_BIAS.inertWhen = SpectraSettings::reconstructionOff;
        RTXPT_AUTO_TEXTURE_BIAS.inertReason = "Requires Ray Reconstruction.";
        RTXPT_TEXTURE_EPSILON.inertWhen = () -> RTXPT_AUTO_TEXTURE_BIAS.on() || reconstructionOff();
        RTXPT_TEXTURE_EPSILON.inertWhy = () -> reconstructionOff() ? "Requires Ray Reconstruction."
            : "Turn off Auto texture bias to adjust.";
        // RTXPT's reference traces its own 20 bounces at every pixel.
        for (Setting setting : SETTING_LIST) {
            if (!setting.id.startsWith("rtxpt.") || setting == PATH_TRACER) continue;
            BooleanSupplier was = setting.inertWhen;
            Supplier<String> wasWhy = setting.inertWhy;
            String wasReason = setting.inertReason;
            setting.inertWhen = () -> PATH_TRACER.index() == 1 || (was != null && was.getAsBoolean());
            setting.inertWhy = () -> PATH_TRACER.index() == 1 ? "The reference traces its own 20 bounces at every pixel."
                : wasWhy != null ? wasWhy.get() : wasReason;
        }
    }

    private static boolean reconstructionOff() { return RAY_RECONSTRUCTION.index() == 0; }

    // Upscaling: Ray Reconstruction. The index is what the renderer takes.
    private static final String UPSCALING = "Upscaling";
    public static final Choice RAY_RECONSTRUCTION = add(live(new Choice("upscaling.ray_reconstruction",
            Category.GRAPHICS, UPSCALING, "Ray Reconstruction",
            "Denoises the path-traced image and scales it up to the window.", 4,
            new String[] {"off", "ultra-performance", "performance", "balanced", "quality", "dlaa"}, null,
            new String[] {"Off", "Ultra Performance", "Performance", "Balanced", "Quality", "DLAA"},
            new String[] {"the path tracer's raw image", "renders a third of the resolution on each axis",
                "renders half the resolution on each axis", "renders 58% of the resolution on each axis",
                "renders two-thirds of the resolution on each axis", "renders at full resolution"}),
        RAY_SINK, "ray_reconstruction",
        "These are nominal; DLSS picks the exact resolution. Changing it restarts its history.",
        "this renderer's balance of detail and speed"));
    public static final Toggle BOOST = add(live(new Toggle("upscaling.boost", Category.GRAPHICS, UPSCALING,
            "Spectra Boost", "Runs Spectra's own faster GPU code inside NVIDIA's Frame Generation; the picture stays "
                + "the same, bit for bit.", true),
        BOOST_SINK, null,
        "Spectra replaces kernels of DLSS Frame Generation with its own, written for RTX 50 graphics cards and "
            + "checked byte for byte against NVIDIA's. Off runs NVIDIA's own; switching takes effect at once. "
            + "Other graphics cards and other DLSS versions run NVIDIA's own either way.",
        "the same picture, sooner"));
    public static final Choice RR_MODEL = renderer(new Choice("upscaling.rr_model", Category.GRAPHICS, UPSCALING,
            "Ray Reconstruction model", "Which of NVIDIA's networks denoises the image; they differ in cost and look.",
            3, new String[] {"default", "d", "e", "f"}, new int[] {0, 1, 2, 3},
            new String[] {"NVIDIA's pick", "Transformer D", "Transformer E", "Transformer F"},
            new String[] {"the model NVIDIA's driver picks", "the first transformer model",
                "the second transformer model", "the newest transformer model"}),
        R2Settings.RR_MODEL,
        "NVIDIA's driver picks its own model and may update it. Changing the model restarts Ray Reconstruction's "
            + "history.",
        "the newest transformer model, which NVIDIA's path tracing sample runs");
    public static final Choice RR_JITTER_POSITIONS = renderer(new Choice("upscaling.rr_jitter_positions",
            Category.GRAPHICS, UPSCALING, "Sub-pixel positions",
            "How many points inside each pixel the camera's rays cycle through; more can bring out finer still detail.",
            0, new String[] {"standard", "more", "most"}, new int[] {1, 4, 16},
            new String[] {"Standard", "More", "Most"},
            new String[] {"8 for each displayed pixel, at least 32", "32 for each displayed pixel",
                "128 for each displayed pixel"}),
        R2Settings.RR_JITTER_POSITIONS,
        "Ray Reconstruction gathers detail from rays aimed at slightly different points of each pixel, frame after "
            + "frame. NVIDIA's guide asks for at least 8 for each displayed pixel and suggests more. They cost no "
            + "render time.",
        "NVIDIA's minimum");

    static {
        RAY_RECONSTRUCTION.presettable = true;
        BOOST.status = () -> "Here: " + boostStatus();
        // OpenRR (native/src/ngx/openrr.h) runs NVIDIA's default model only.
        RR_MODEL.hiddenWhen = RR_MODEL.inertWhen = RendererNative::openRrServing;
        RR_MODEL.inertReason = "OpenRR runs NVIDIA's default model on this graphics card.";
    }

    // Frame generation & latency (native/src/present/streamline.h). VSync is
    // Minecraft's own option; the rest go to native together, which applies
    // them at its next frame. Streamline needs the DXGI presenter, its SDK and
    // DLLs, and an NVIDIA GPU; without them these change nothing.
    private static final String PACING = "Frame pacing", GENERATION_SECTION = "Frame Generation";
    public static final Toggle VSYNC = add(mirror(new Toggle("frames.vsync", Category.DISPLAY, PACING, "VSync",
            "Shows each frame on a display refresh: no tearing, at most the refresh rate.", true),
        () -> vsync() ? 1 : 0, value -> setVsync(value != 0),
        "Minecraft's own VSync, the same as in Video Settings. With frame generation, Streamline paces the "
            + "generated frames to the refresh.",
        "Minecraft's default"));
    public static final Slider MAX_FRAMERATE = add(mirror(unit(new Slider("frames.max_framerate", Category.DISPLAY,
            PACING, "Max framerate", "Caps the frame rate; Unlimited lets it run free.", 120,
            false, 10, 260, 10, 260, 10, 10, 50, 0), " fps"),
        SpectraSettings::framerateLimit, SpectraSettings::setFramerateLimit,
        "Minecraft's own Max Framerate, the same as in Video Settings. Where Reflex runs, it keeps to it in place of "
            + "Minecraft's limiter, starting a capped frame late instead of making it wait once drawn.",
        "Minecraft's default"));
    public static final Choice REFLEX = add(live(new Choice("frames.reflex", Category.DISPLAY, PACING,
            "NVIDIA Reflex Low Latency", "Starts each frame just in time for the GPU, so it reads the newest input.", 1,
            new String[] {"off", "on", "boost"}, null, new String[] {"Off", "On", "On + Boost"},
            new String[] {"frames start as soon as there is room", "frames start just in time for the GPU",
                "also keeps the GPU's clocks up: lower latency, more power"}),
        PACING_SINK, null,
        "Frame generation needs it and keeps it on.", "NVIDIA's default"));
    public static final Choice FRAME_GENERATION = add(live(new Choice("frames.generation", Category.DISPLAY,
            GENERATION_SECTION, "Frame Generation", "AI frames shown between the rendered ones.", 0,
            new String[] {"off", "auto", "dynamic", "2x", "3x", "4x", "5x", "6x"}, null,
            new String[] {"Off", "Auto", "Dynamic", "2x", "3x", "4x", "5x", "6x"},
            new String[] {"every frame shown is rendered", "2x, paused whenever it would lower the frame rate",
                "the multiplier follows the target frame rate", "one generated frame per rendered frame",
                "two generated frames per rendered frame", "three generated frames per rendered frame",
                "four generated frames per rendered frame", "five generated frames per rendered frame"}),
        PACING_SINK, null,
        "Paused while a menu is open. Above the GPU's highest multiplier, its highest is used; Dynamic needs "
            + "driver 595.41 or later, and runs as Auto without it.",
        ""));
    public static final Slider TARGET_FPS = add(live(new Slider("frames.dynamic_target", Category.DISPLAY,
            GENERATION_SECTION, "Target frame rate", "The frame rate Dynamic aims for, generated frames included.", 0,
            false, 60, 480, 30, 1000, 1, 5, 30, 0),
        PACING_SINK, null, "Automatic targets the display's refresh rate, as does VSync where frame generation "
            + "runs with it.", ""));
    public static final Toggle UI_RECOMPOSITION = add(live(new Toggle("frames.ui_recomposition", Category.DISPLAY,
            GENERATION_SECTION, "Separate HUD", "Generates the world, your hand in it, without the HUD, then puts the HUD back on top.",
            true),
        PACING_SINK, null,
        "Keeps HUD text sharp while the world moves, for a little GPU time and memory.", ""));

    static {
        MAX_FRAMERATE.formatter = value -> value >= 260 ? "Unlimited" : Math.round(value) + " fps";
        MAX_FRAMERATE.quantum = 10;
        MAX_FRAMERATE.domainText = "Range 10–250 fps in steps of 10; 260 is Unlimited";
        TARGET_FPS.zeroLabel = "Automatic";
        TARGET_FPS.unit = " fps";
        FRAME_GENERATION.apply = Apply.DISPLAY;
        BOOST.inertWhen = () -> FRAME_GENERATION.index() == 0 || RendererNative.openRrServing() || boostRefused();
        BOOST.inertWhy = () -> FRAME_GENERATION.index() == 0 ? "Turn on Frame Generation to use Spectra Boost."
            : "Spectra Boost needs a supported RTX 50 GPU and Frame Generation runtime.";
        VSYNC.inertWhen = () -> FRAME_GENERATION.index() != 0 && pacingSupported(RendererNative.PACING_FRAME_GENERATION)
            && !pacingSupported(RendererNative.PACING_VSYNC);
        VSYNC.inertReason = "This driver's frame generation runs without VSync.";
        REFLEX.inertWhen = () -> !pacingSupported(RendererNative.PACING_LOW_LATENCY);
        REFLEX.inertReason = "Reflex Low Latency is not available here.";
        FRAME_GENERATION.inertWhen = () -> !pacingSupported(RendererNative.PACING_FRAME_GENERATION);
        FRAME_GENERATION.inertReason = "It needs Streamline, an RTX 40 or newer GPU and hardware-accelerated GPU "
            + "scheduling.";
        TARGET_FPS.hiddenWhen = () -> FRAME_GENERATION.index() != 2;
        TARGET_FPS.inertWhen = () -> FRAME_GENERATION.index() != 2 || !pacingSupported(RendererNative.PACING_DYNAMIC)
            || vsync() && pacingSupported(RendererNative.PACING_VSYNC);
        TARGET_FPS.inertWhy = () -> FRAME_GENERATION.index() != 2 ? "Frame Generation is not Dynamic."
            : !pacingSupported(RendererNative.PACING_DYNAMIC) ? "Dynamic is unavailable; Auto runs instead."
            : "VSync is on, so Dynamic targets the refresh rate.";
        UI_RECOMPOSITION.hiddenWhen = () -> FRAME_GENERATION.index() == 0;
        UI_RECOMPOSITION.inertWhen = () -> FRAME_GENERATION.index() == 0;
        UI_RECOMPOSITION.inertReason = "Frame Generation is off.";
        REFLEX.status = () -> {
            String state = reflexStatus();
            return "Here: " + state
                + (state.equals("Available") ? "" : "; Reflex needs DXGI presentation, Streamline and an NVIDIA GPU");
        };
        FRAME_GENERATION.status = () -> "Here: " + generationStatus();
    }

    // Interface.
    static {
        add(new Readout("interface.runtime_files", Category.INTERFACE, "Menu", "Optional downloads",
            "Show setup for skipped or missing components when Minecraft next starts. No files are downloaded now.",
            renderer.client.setup.RuntimeFiles::setupStatus, ActionKind.SHOW_SETUP, "Show setup"));
        add(new Readout("interface.open_key", Category.INTERFACE, "Menu", "Open Spectra",
            "The key that opens this menu. Minecraft also uses O for Friends; in game, Spectra takes it.",
            Spectra::keyName, ActionKind.OPEN_KEY_BINDS, "Key Binds…"));
    }

    public static final Toggle PAUSE_GAME = add(live(new Toggle("interface.pause_game", Category.INTERFACE, "Menu",
            "Pause while open", "Freezes a singleplayer world while Spectra is open.", false),
        null, null, "Off keeps lighting and motion live while you tune.", ""));

    // Behind each section's More row: what is rarely changed. A section's
    // switch sits in its heading. Rows a choice or switch of their own section
    // turns off hide; a cause elsewhere dims them, with the reason on hover.
    static {
        more(PATH_TRACER, RTXPT_LOW_DISCREPANCY, RTXPT_FIREFLY, RTXPT_MIRROR_REPLACEMENT, RTXPT_LAYER_DEPTH,
            RTXPT_SHARC_HISTORY, RTXPT_SHARC_LIFETIME, RTXPT_SHARC_SCALE, RTXPT_SHARC_ROUGHNESS, RTXPT_SHARC_BOUNCES,
            RTXPT_SHARC_DIFFUSE_BOUNCES);
        more(SDR_SHAPING, GAMUT_COMPRESSION, GAMUT_MODE, V35_COMPRESSION, V35_CONE_EXPONENT, V35_FIT, V35_FIT_POWER,
            V35_CONDITIONING, V35_GAMUT_FILL);
        more(EXPOSURE_KEY, DARKEN_SECONDS, BRIGHTEN_SECONDS, LAW_SLOPE, LAW_REFERENCE, LAW_FLOOR, MIN_EV100);
        more(PV_LAW_SLOPE, PV_REFERENCE_WHITE, PV_FLOOR, PV_NEURAL_SECONDS, PV_AFTER_EFFECT, PV_PIGMENT_SECONDS,
            PV_FIELD_WEIGHTING, PV_VIEWER_WHITE, PV_ROD_SCALE, PV_DARK_SLOPE, PV_SLOW_ADAPTATION, PV_AGE, PV_EYE_COLOUR,
            PV_GLARE_CORE, PV_COLOUR_LOSS, PV_ROD_TINT, PV_COLOUR_FLOOR, PV_LOCAL_DEGREES, PV_SCREEN_DEGREES,
            PV_SCREEN_BLACK, PV_SCREEN_LUX, PV_SCREEN_REFLECTANCE, PV_SDR_WHITE);
        more(LATITUDE, DATE_MODE, DAY_OF_YEAR, MOON_PATH, EARTHSHINE, CLOUD_HEIGHT, CLOUD_THICKNESS, CLOUD_SIZE,
            CLOUD_PUFFINESS, CLOUD_WISPS, CLOUD_WIND, CLOUD_EVOLUTION, CIRRUS_HEIGHT);
        more(FLAME_KELVIN, EMBERS_KELVIN, SMELTING_HEARTH_KELVIN, MOLTEN_BASALT_KELVIN, LAVA_CRACKS_KELVIN);
        heading(RTXPT_SHARC, PSYCHOVISUAL, PV_GLARE, HELD_TORCHES, FLASHLIGHT);
        hideWhen(() -> !hdrRequested(), PEAK);
        hideWhen(() -> WHITE_MODE.index() == 0, WHITE_KELVIN, WHITE_TINT);
        hideWhen(() -> EXPOSURE_MODE.index() == 1, COMPENSATION, DARKEN_SECONDS, BRIGHTEN_SECONDS, LAW_SLOPE,
            LAW_REFERENCE, LAW_FLOOR, MIN_EV100);
        hideWhen(() -> EXPOSURE_MODE.index() == 0, MANUAL_EV100);
        hideWhen(() -> !PV_NIGHT_VISION.on(), PV_COLOUR_LOSS, PV_ROD_TINT, PV_COLOUR_FLOOR, PV_LOCAL_DEGREES);
        hideWhen(() -> !PV_NIGHT_DETAIL.on(), PV_SCREEN_DEGREES, PV_SCREEN_BLACK, PV_SCREEN_LUX,
            PV_SCREEN_REFLECTANCE);
        hideWhen(() -> DATE_MODE.index() == 0, DAY_OF_YEAR);
        hideWhen(() -> V35_FIT.code(V35_FIT.value) != 3, V35_FIT_POWER, V35_GAMUT_FILL);
        for (Entry entry : ENTRY_LIST) {
            if (!entry.category.sections.contains(entry.section)) {
                LOGGER.warn("Spectra: {} is in no section of {}", entry.id, entry.category.label);
            }
        }
    }

    private static void more(Entry... entries) {
        for (Entry entry : entries) entry.more = true;
    }

    private static void heading(Toggle... toggles) {
        for (Toggle toggle : toggles) {
            toggle.heading = true;
            for (Entry entry : ENTRY_LIST) {
                if (entry != toggle && entry.category == toggle.category && entry.section.equals(toggle.section)) {
                    hideWhen(() -> !toggle.on(), entry);
                }
            }
        }
    }

    private static void hideWhen(BooleanSupplier when, Entry... entries) {
        for (Entry entry : entries) {
            BooleanSupplier was = entry.hiddenWhen;
            entry.hiddenWhen = was == null ? when : () -> was.getAsBoolean() || when.getAsBoolean();
        }
    }

    // ------------------------------------------------------------------- state

    private static boolean preserveSettingsFile;
    private static final JsonObject unknownSettings = new JsonObject();
    private static volatile boolean requestedHdr;
    private static String benchOutput;
    // Reflex, frame generation or Ray Reconstruction's mode set by the
    // bench: the settings are not saved.
    private static boolean benchOverride;
    // The bench snaps the exposure to its target (adaptation time constants
    // of 0) so that a waypoint's screenshot shows the converged exposure
    // whatever came before it. Sent only; never saved.
    private static boolean benchSnapsExposure;
    private static boolean reference, saveDirty, peakEditPending, peakMissingBefore;
    // A mirrored Minecraft option changed: options.txt is saved with Spectra's
    // settings, not on every step of a drag.
    private static boolean minecraftOptionsDirty;
    private static long lastSaveMillis;
    private static int revision;
    private static String uiCategory = Category.GRAPHICS.id;
    private static int uiScroll;
    // Sections whose More row is open, "category/section" to true; the rest
    // are closed.
    private static final Map<String, Boolean> UI_SECTIONS = new HashMap<>();
    private static final Set<String> WARNED = Collections.synchronizedSet(new HashSet<>());
    private static final ByteBuffer BLOCK = ByteBuffer.allocateDirect(160).order(ByteOrder.nativeOrder());
    private static final float MID_GREY = 0.18f;
    // The renderer settings packet, reused; and the values the renderer last
    // accepted, which start as its defaults (the settings' defaults).
    private static final R2Settings PACKET = new R2Settings(RENDERER_LIST.size());
    private static final double[] ACCEPTED = new double[RENDERER_LIST.size()];
    private static final Setting[] WHITE_SETTINGS = {WHITE_MODE, WHITE_KELVIN, WHITE_TINT};
    static final String NOT_A_COLOUR = "Not a real white";
    private static final long REFUSAL_MILLIS = 4000;
    private static final double DAYLIGHT_MIN = 4000, DAYLIGHT_MAX = 25000;
    private static int batch, refusals;
    private static String refusalText = "";

    static {
        for (int i = 0; i < ACCEPTED.length; i++) ACCEPTED[i] = RENDERER_LIST.get(i).def;
        load();
    }

    private SpectraSettings() { }

    public static boolean hdrRequested() { return requestedHdr; }
    public static boolean benchOverride() { return benchOutput != null; }
    public static boolean reference() { return reference; }
    static int revision() { return revision; }
    static String uiCategory() { return uiCategory; }
    static int uiScroll() { return uiScroll; }

    // Whether a section's More row is open.
    static boolean sectionOpen(Category category, String section) {
        return UI_SECTIONS.getOrDefault(category.id + "/" + section, false);
    }

    static void toggleSection(Category category, String section) {
        String key = category.id + "/" + section;
        if (sectionOpen(category, section)) UI_SECTIONS.remove(key);
        else UI_SECTIONS.put(key, true);
        saveDirty = true;
    }
    public static float hdrPeakNits() { return (float) PEAK.value; }

    static Setting byId(String id) { return BY_ID.get(id); }

    static double round(double value, int places) {
        double scale = Math.pow(10, places);
        double rounded = Math.rint(value * scale) / scale;
        return Double.isFinite(rounded) ? rounded : value;
    }

    public static void warnOnce(String message) {
        try { if (WARNED.add(message)) LOGGER.warn("Spectra: {}", message); } catch (Throwable ignored) { }
    }

    private static void updateRequestedHdr() {
        requestedHdr = "hdr".equals(benchOutput == null ? OUTPUT.key() : benchOutput);
    }

    // A bench route's change of the output mode, sent with the menu open as its
    // Output sends one; the override is never saved.
    public static void benchOutput(boolean hdr) {
        benchOutput = hdr ? "hdr" : "sdr";
        updateRequestedHdr();
        DISPLAY_SINK.dirty = true;
    }

    // ------------------------------------------------------------------ change

    // Applies a value through the setting's domain; true when it changed.
    // Outside a batch the value also keeps the settings native checks against
    // each other valid: it stops at its partner, and choosing daylight brings
    // the temperature into the daylight locus (recorded with the open step).
    public static boolean set(Setting setting, double raw) {
        if (setting == null || setting.locked()) return false;
        double value = setting.sanitize(raw);
        if (Double.isNaN(value)) return false;
        if (batch == 0) value = constrain(setting, value);
        if (value == setting.value) return false;
        if (setting == PEAK && !peakEditPending) {
            peakEditPending = true;
            peakMissingBefore = peak(measuredNits()) == 0;
        }
        setting.value = value;
        if (setting.mirrorWrite != null) {
            try { setting.mirrorWrite.accept(value); } catch (Throwable failure) { warnOnce("Could not change " + setting.label); }
        }
        if (setting == OUTPUT) updateRequestedHdr();
        if (setting.sink != null) setting.sink.dirty = true;
        saveDirty = true;
        revision++;
        if (batch == 0 && setting == WHITE_MODE) keepDaylightInRange();
        if (batch == 0 && setting == FRAME_GENERATION) keepReflexOn();
        if (batch == 0 && setting == GRAPHICS_PRESET) applyGraphicsPreset();
        if (batch == 0 && graphicsSetting(setting)) matchGraphicsPreset();
        return true;
    }

    // Several values that hold together only as a whole (a preset, a reset,
    // an undo): set between beginBatch and endBatch, then checked once.
    static void beginBatch() { batch++; }

    static void endBatch() {
        if (batch > 0 && --batch == 0) repairConstraints();
    }

    private static double constrain(Setting setting, double value) {
        if (setting == WHITE_KELVIN && WHITE_MODE.index() == 2) return Math.clamp(value, DAYLIGHT_MIN, DAYLIGHT_MAX);
        // NVIDIA's RTX UI guidelines: Reflex Low Latency stays on while frames
        // are generated.
        if (setting == REFLEX && value == 0 && FRAME_GENERATION.index() != 0) {
            REFLEX.refusal = "Frame Generation needs Reflex on";
            REFLEX.refusalUntil = System.currentTimeMillis() + REFUSAL_MILLIS;
            return REFLEX.value;
        }
        return value;
    }

    private static boolean daylightOutOfRange() {
        return WHITE_MODE.index() == 2 && !(WHITE_KELVIN.value >= DAYLIGHT_MIN && WHITE_KELVIN.value <= DAYLIGHT_MAX);
    }

    private static void keepDaylightInRange() {
        if (daylightOutOfRange()) setRecorded(WHITE_KELVIN, Math.clamp(WHITE_KELVIN.value, DAYLIGHT_MIN, DAYLIGHT_MAX));
    }

    // Turning frame generation on turns Reflex Low Latency on with it.
    private static void keepReflexOn() {
        if (FRAME_GENERATION.index() != 0 && REFLEX.index() == 0) setRecorded(REFLEX, 1);
    }

    // Why native would refuse the current values on its cross checks, or null.
    private static String crossCheckProblem() {
        if (daylightOutOfRange()) return "a daylight white outside 4000-25000 K";
        return null;
    }

    // A file or a batch can hold values that contradict each other: a daylight
    // temperature goes into the locus. Each repair joins the open undo step.
    private static void repairConstraints() {
        keepDaylightInRange();
        keepReflexOn();
        matchGraphicsPreset();
    }

    // The settings the Graphics preset sets, and their values under Ultra and
    // High; the preset shows Custom while they match neither.
    private static Setting[] graphicsSettings() {
        return new Setting[] {CLOUD_QUALITY, WATER_QUALITY, RTXPT_FILL_RATE, RTXPT_DIFFUSE_BOUNCES};
    }

    // A method, not a field: load() runs in the class's static initializer,
    // before fields declared this far down are set.
    private static double[][] graphicsPresetValues() {
        return new double[][] {{0, 1, 0, 8}, {1, 0, 0, 8}};
    }

    private static boolean graphicsSetting(Setting setting) {
        for (Setting member : graphicsSettings()) if (member == setting) return true;
        return false;
    }

    // The chosen preset's values, each recorded with the open step.
    private static void applyGraphicsPreset() {
        int preset = GRAPHICS_PRESET.index();
        if (preset >= graphicsPresetValues().length) return;
        Setting[] settings = graphicsSettings();
        for (int i = 0; i < settings.length; i++) setRecorded(settings[i], graphicsPresetValues()[preset][i]);
    }

    private static int matchingGraphicsPreset() {
        Setting[] settings = graphicsSettings();
        for (int preset = 0; preset < graphicsPresetValues().length; preset++) {
            boolean match = true;
            for (int i = 0; i < settings.length && match; i++) match = settings[i].value == graphicsPresetValues()[preset][i];
            if (match) return preset;
        }
        return graphicsPresetValues().length;
    }

    private static void matchGraphicsPreset() {
        int preset = matchingGraphicsPreset();
        if (GRAPHICS_PRESET.index() != preset) setRecorded(GRAPHICS_PRESET, preset);
    }

    private static void setRecorded(Setting setting, double value) {
        double before = setting.value;
        batch++;
        try {
            if (set(setting, value)) SpectraHistory.SESSION.record(setting, before, setting.value);
        } finally {
            batch--;
        }
    }

    // Sends every dirty sink once. Never throws.
    public static void flush() {
        for (Sink sink : SINKS) {
            if (!sink.dirty) continue;
            sink.dirty = false;
            for (Sink covered : sink.covers) covered.dirty = false;
            try { sink.send.run(); } catch (Throwable failure) { warnOnce("A settings sink failed"); }
        }
    }

    // A/B: while on, the history-free live controls send their defaults.
    public static void setReference(boolean on) {
        if (reference == on) return;
        reference = on;
        OUTPUT_SINK.dirty = true;
        flush();
    }

    public static void tick() {
        flush();
        if (saveDirty && !reference && System.currentTimeMillis() - lastSaveMillis >= 1000) saveLater();
    }

    static void rememberUi(String category, int scroll) {
        if (!category.equals(uiCategory) || scroll != uiScroll) {
            uiCategory = category;
            uiScroll = scroll;
            saveDirty = true;
        }
    }

    // ------------------------------------------------------------------ output

    private static double v(Setting setting) { return reference && setting.abSwapped() ? setting.def : setting.value; }

    private static float f(Setting setting) { return (float) v(setting); }

    static double measuredNits() {
        try { return FlipGpuSurface.outputInfo()[2]; } catch (Throwable failure) { return 0; }
    }

    static float peakFor(double nits, double measuredNits) {
        double chosen = nits == 0 ? measuredNits : nits;
        // Same 203-nit reference and ST 2084 domain as output_modes.hlsl.
        return Double.isFinite(chosen) && chosen >= 203 ? (float) (Math.min(chosen, 10000) / 203) : 0;
    }

    public static float peak(double measuredNits) { return peakFor(PEAK.value, measuredNits); }

    // The peak sent with the controls; A/B never trades a usable peak for a missing one.
    static float activePeak(double measuredNits) {
        float peak = peakFor(v(PEAK), measuredNits);
        return peak == 0 && reference ? peak(measuredNits) : peak;
    }

    private static void applyDisplayMode() {
        peakEditPending = false;
        applyOutput(true);
    }

    private static void applyOutputControls() {
        boolean retry = peakEditPending && peakMissingBefore && peak(measuredNits()) > 0;
        peakEditPending = false;
        applyOutput(retry);
    }

    // Only an Output change or supplying a missing peak retries a failed HDR request.
    private static void applyOutput(boolean retryHdr) {
        try {
            if (retryHdr) RendererClient.retryHdr();
            if (RendererClient.hostCompositeActive()) {
                boolean hdr = RendererClient.hdrOutputActive();
                float peak = hdr ? activePeak(measuredNits()) : 1;
                if (hdr && peak == 0) RendererClient.failHdr("Display MaxLuminance is unavailable; select an explicit HDR peak");
                else if (!sendOutput(hdr, peak)) RendererClient.failHdr("Output controls unavailable");
                FlipGpuSurface.refreshOutputInfo();
            }
        } catch (Throwable failure) { warnOnce("Could not apply output settings"); }
    }

    public static synchronized boolean sendOutput(boolean hdr, float peak) {
        sendRayReconstruction();
        try {
            if (hdr && (!Float.isFinite(peak) || peak < 1)) return false;
            // Ten float4 records in present::OutputControls (output_modes.hlsl).
            // The native side copies the block before it returns. PsychoV35 draws
            // the picture; the fields only PsychoV31 and PsychoV32 read carry
            // their defaults, and the mid-grey anchors are photographic mid grey.
            ByteBuffer block = BLOCK.clear();
            put(block, hdr ? peak : 1, f(EXPOSURE), f(HIGHLIGHTS), f(SHADOWS));
            put(block, f(CONTRAST), 0, 1, 1);
            put(block, f(PURITY), 1, 0, hdr ? 0 : f(SDR_SHAPING));
            put(block, MID_GREY, MID_GREY, MID_GREY, f(GAMUT_COMPRESSION));
            put(block, MID_GREY, MID_GREY, MID_GREY, GAMUT_MODE.code(v(GAMUT_MODE)));
            put(block, 1.5f, 1, 0.5f, 0);
            put(block, 0, 1, 1, f(PSYCHOVISUAL));
            put(block, 35, 0.5f, 4, 0);
            put(block, 1, 0.001f, 0.001f, 1);
            // The fit's mode, plus 8 with human gamut conditioning and 16 with gamut fill
            // (present::kPsychoV35Conditioning, kPsychoV35GamutFill).
            put(block, f(V35_COMPRESSION), f(V35_CONE_EXPONENT),
                V35_FIT.code(v(V35_FIT)) + (v(V35_CONDITIONING) != 0 ? 8 : 0) + (v(V35_GAMUT_FILL) != 0 ? 16 : 0),
                f(V35_FIT_POWER));
            return RendererNative.setOutputOptions(block.flip());
        } catch (Throwable failure) {
            warnOnce("Could not apply output settings");
            return false;
        }
    }

    private static void put(ByteBuffer block, float x, float y, float z, float w) {
        block.putFloat(x).putFloat(y).putFloat(z).putFloat(w);
    }

    // Rides along with every output send. Ray Reconstruction is optional, so
    // a refusal only warns and never fails the output controls.
    private static void sendRayReconstruction() {
        RAY_SINK.dirty = false;
        try {
            if (!RendererNative.setRayReconstruction(RAY_RECONSTRUCTION.index()))
                warnOnce("DLSS Ray Reconstruction setting refused");
        } catch (Throwable failure) { warnOnce("Could not apply the DLSS Ray Reconstruction setting"); }
    }

    // Spectra Boost; native takes it at its next kernel launch. Before the
    // native library loads it waits for the next send.
    public static void sendBoost() {
        BOOST_SINK.dirty = false;
        try {
            RendererNative.setBoost(BOOST.on());
        } catch (UnsatisfiedLinkError notLoaded) {
            BOOST_SINK.dirty = true;
        } catch (Throwable failure) { warnOnce("Could not apply Spectra Boost"); }
    }

    private static long[] boostCounts() {
        try {
            return RendererNative.boostCounts();
        } catch (Throwable notLoaded) {
            return null;
        }
    }

    private static boolean boostRefused() {
        long[] counts = boostCounts();
        return counts != null && counts[RendererNative.BOOST_FG_MODULES] != 0
            && counts[RendererNative.BOOST_FG_REFUSED] != 0 && counts[RendererNative.BOOST_FG_READY] == 0;
    }

    static String boostStatus() {
        long[] counts = boostCounts();
        if (counts == null) return "Not loaded";
        if (FRAME_GENERATION.index() == 0) return "Frame Generation is off";
        if (counts[RendererNative.BOOST_FG_UNHOOKED] != 0) return "NVIDIA's own kernels run; the driver could not be hooked";
        boolean refused = counts[RendererNative.BOOST_FG_REFUSED] != 0;
        if (counts[RendererNative.BOOST_FG_MODULES] == 0) return "Frame Generation has not started";
        long ready = counts[RendererNative.BOOST_FG_READY];
        if (refused && ready == 0) return "NVIDIA kernels active. No replacements loaded.";
        if (ready == 0) return "This DLSS version runs NVIDIA's own kernels";
        String kernels = ready + " of " + counts[RendererNative.BOOST_FG_NAMED] + " Frame Generation kernels";
        return BOOST.on() ? "Boosting " + kernels + (refused ? " (partial support)" : "")
            : "Off. Available replacements cover " + kernels;
    }

    // ------------------------------------------------------ frame pacing

    // Streamline's settings in one call; native applies them at its next
    // frame. Before the native library loads they wait for the next send.
    public static void sendPacing() {
        PACING_SINK.dirty = false;
        try {
            // Native's modes: 0 off, 1 a fixed multiplier, 2 auto, 3 dynamic;
            // Auto generates one frame per rendered frame.
            int choice = FRAME_GENERATION.index();
            int mode = choice == 0 ? 0 : choice == 1 ? 2 : choice == 2 ? 3 : 1;
            RendererNative.dxgiSetPacing(REFLEX.index(), mode, choice >= 3 ? choice - 2 : 1, (float) TARGET_FPS.value,
                UI_RECOMPOSITION.on(), false);
        } catch (UnsatisfiedLinkError notLoaded) {
            PACING_SINK.dirty = true;
        } catch (Throwable failure) { warnOnce("Could not apply the frames & latency settings"); }
    }

    // Minecraft's VSync (Options.enableVsync), which the VSync row shows.
    static boolean vsync() {
        Minecraft minecraft = Minecraft.getInstance();
        return minecraft != null && minecraft.options != null && minecraft.options.enableVsync().get();
    }

    private static void setVsync(boolean on) {
        Minecraft.getInstance().options.enableVsync().set(on);
        minecraftOptionsDirty = true;
    }

    // Minecraft's Max Framerate (Options.framerateLimit): 10 to 260 fps in
    // steps of 10, where 260 is unlimited.
    private static double framerateLimit() {
        Minecraft minecraft = Minecraft.getInstance();
        return minecraft != null && minecraft.options != null ? minecraft.options.framerateLimit().get() : 120;
    }

    private static void setFramerateLimit(double value) {
        Minecraft.getInstance().options.framerateLimit().set(Math.clamp(Math.round(value / 10) * 10, 10, 260));
        minecraftOptionsDirty = true;
    }

    // Mirrored settings take Minecraft's values: Spectra's screen calls this
    // every frame, so a change in Minecraft's own menus shows.
    static void pullMirrors() {
        for (Setting setting : SETTING_LIST) {
            if (setting.mirrorRead == null) continue;
            try {
                double value = setting.sanitize(setting.mirrorRead.getAsDouble());
                if (!Double.isNaN(value) && value != setting.value) {
                    setting.value = value;
                    revision++;
                }
            } catch (Throwable ignored) { }
        }
    }

    private static long[] pacing() {
        try {
            long[] values = RendererNative.dxgiPacingSupport();
            return values != null && values.length == RendererNative.PACING_COUNT ? values : null;
        } catch (Throwable failure) { return null; }
    }

    static boolean pacingSupported(int index) {
        long[] values = pacing();
        return values != null && values[index] != 0;
    }

    private static String reflexStatus() {
        long[] values = pacing();
        if (values == null || values[RendererNative.PACING_STREAMLINE] == 0) return "Not loaded";
        if (values[RendererNative.PACING_REFLEX] == 0) return "Unavailable";
        return values[RendererNative.PACING_LOW_LATENCY] != 0 ? "Available" : "Latency markers only";
    }

    private static String generationStatus() {
        long[] values = pacing();
        if (values == null || values[RendererNative.PACING_STREAMLINE] == 0) return "Not loaded";
        if (values[RendererNative.PACING_FRAME_GENERATION] == 0) return "Unavailable";
        long status = values[RendererNative.PACING_STATUS];
        if (status != 0 && FRAME_GENERATION.index() != 0) return "Stopped: " + generationFailure(status);
        StringBuilder text = new StringBuilder("Up to ").append(values[RendererNative.PACING_MAX_MULTIPLIER]).append('x');
        if (values[RendererNative.PACING_DYNAMIC] != 0) text.append(" · Dynamic");
        if (values[RendererNative.PACING_VSYNC] != 0) text.append(" · VSync");
        return text.toString();
    }

    // A DLSSGStatus (sl_dlss_g.h): its first failure.
    private static String generationFailure(long status) {
        if ((status & 1) != 0) return "resolution too low";
        if ((status & 2) != 0) return "Reflex not detected";
        if ((status & 4) != 0) return "HDR format not supported";
        if ((status & 8) != 0) return "invalid camera constants";
        if ((status & 16) != 0) return "back buffer index not queried";
        return "status 0x" + Long.toHexString(status);
    }

    // ------------------------------------------------------- renderer settings

    static int refusals() { return refusals; }
    static String refusalText() { return refusalText; }

    // Sends the renderer settings with the next flush, changed or not.
    static void resendRenderer() { RENDERER_SINK.dirty = true; }

    // Every renderer setting in one packet, which native applies whole or
    // refuses (logging RENDERER_SETTINGS_REFUSED and keeping what it had).
    // Java checks the same domains and cross checks first, so the only refusal
    // it cannot foresee is a white balance whose white is not a colour. On a
    // refusal the white balance goes back to what was last accepted, and, if
    // that is not enough, every renderer setting does. Never throws.
    // All settings edits and sends run on Minecraft's client thread.
    public static boolean sendRenderer() {
        RENDERER_SINK.dirty = false;
        try {
            String problem = crossCheckProblem();
            if (problem != null) {
                warnOnce("Renderer settings not sent: " + problem + "; kept the last accepted values");
                revertAll("Refused: " + problem);
                return false;
            }
            if (sendPacket()) return true;
            if (revertWhite() && (!differsFromAccepted() || sendPacket())) {
                warnOnce("The renderer refused a white balance whose white is not a colour; kept the last accepted white");
                return false;
            }
            warnOnce("The renderer refused the settings (RENDERER_SETTINGS_REFUSED in the engine log); "
                + "kept the last accepted values");
            revertAll("Refused by the renderer");
            return false;
        } catch (UnsatisfiedLinkError notLoaded) {
            warnOnce("The renderer settings wait for the native renderer");
            return false;
        } catch (Throwable failure) {
            warnOnce("Could not send the renderer settings");
            return false;
        }
    }

    // True, and the values recorded as accepted, when native takes them.
    private static boolean sendPacket() {
        PACKET.clear();
        for (int i = 0; i < RENDERER_LIST.size(); i++) {
            Setting setting = RENDERER_LIST.get(i);
            boolean snapped = benchSnapsExposure && (setting == DARKEN_SECONDS || setting == BRIGHTEN_SECONDS);
            PACKET.put(setting.wire, snapped ? 0 : setting.wireValue());
        }
        if (!RendererNative.setRendererSettings(PACKET.packet(), PACKET.bytes())) return false;
        for (int i = 0; i < ACCEPTED.length; i++) ACCEPTED[i] = RENDERER_LIST.get(i).value;
        return true;
    }

    private static boolean differsFromAccepted() {
        for (int i = 0; i < ACCEPTED.length; i++) if (RENDERER_LIST.get(i).value != ACCEPTED[i]) return true;
        return false;
    }

    private static boolean revertWhite() {
        boolean any = false;
        for (Setting setting : WHITE_SETTINGS) any |= revertOne(setting, NOT_A_COLOUR);
        if (any) refused(NOT_A_COLOUR);
        return any;
    }

    private static void revertAll(String message) {
        boolean any = false;
        for (Setting setting : RENDERER_LIST) any |= revertOne(setting, message);
        if (any) refused(message);
    }

    // Puts a setting back to its accepted value, out of the undo step that
    // changed it, and marks its row.
    private static boolean revertOne(Setting setting, String message) {
        double accepted = ACCEPTED[setting.slot];
        if (setting.value == accepted) return false;
        setting.value = accepted;
        SpectraHistory.SESSION.reconcile(setting, accepted);
        setting.refusal = message;
        setting.refusalUntil = System.currentTimeMillis() + REFUSAL_MILLIS;
        return true;
    }

    private static void refused(String message) {
        refusalText = message;
        refusals++;
        revision++;
        saveDirty = true;
    }

    // ---------------------------------------------------------------- readouts

    static String maxLuminanceText() {
        double nits = measuredNits();
        return Double.isFinite(nits) && nits > 0 ? String.format(Locale.ROOT, "%.0f nits", nits) : "no peak";
    }

    static String activeOutputText() {
        if (!RendererClient.hostCompositeActive()) return "Renderer not running";
        if (RendererClient.hdrOutputActive()) {
            float peak = activePeak(measuredNits());
            return peak > 0 ? String.format(Locale.ROOT, "HDR10 · peak %.0f nits", peak * 203.0) : "HDR10";
        }
        if (hdrRequested()) {
            if (RendererClient.hdrReloadPending()) return "SDR · preparing HDR10…";
            String reason = RendererClient.hdrFailureReason();
            if (reason != null && !reason.isEmpty()) return "SDR · HDR10 failed: " + reason;
            return FlipGpuSurface.hdrAvailable() ? "SDR · HDR10 pending" : "SDR · HDR10 needs DXGI presentation";
        }
        return "SDR";
    }

    // ------------------------------------------------------------- persistence

    private static Path configDir() { return FabricLoader.getInstance().getConfigDir(); }

    static Path file() { return configDir().resolve("spectra.json"); }

    static Path presetDir() { return configDir().resolve("spectra").resolve("presets"); }

    private static Path legacyFile() { return configDir().resolve("radser2-output.json"); }

    // Strict JSON object from a UTF-8 file (a leading BOM is ignored).
    static JsonObject readObject(Path file) throws IOException {
        String text = Files.readString(file, StandardCharsets.UTF_8);
        if (!text.isEmpty() && text.charAt(0) == '﻿') text = text.substring(1);
        JsonReader reader = new JsonReader(new StringReader(text));
        reader.setStrictness(Strictness.STRICT);
        JsonElement root = JsonParser.parseReader(reader);
        if (reader.peek() != JsonToken.END_DOCUMENT || !root.isJsonObject())
            throw new IOException("Not a single JSON object");
        return root.getAsJsonObject();
    }

    // Atomic replace through a sibling .tmp file; UTF-8 without BOM, LF.
    static void write(Path file, JsonElement root) throws IOException {
        // createDirectories throws, and catches, for a folder that is there.
        Path folder = file.getParent();
        if (folder != null && !Files.isDirectory(folder)) Files.createDirectories(folder);
        Path temporary = file.resolveSibling(file.getFileName() + ".tmp");
        Files.writeString(temporary, PRETTY.toJson(root) + "\n", StandardCharsets.UTF_8);
        try {
            Files.move(temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException unsupported) {
            Files.move(temporary, file, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    // Valid values by setting; returns how many entries were invalid. A
    // setting the menu does not recognize is preserved separately on disk.
    static int readValues(JsonObject values, Map<Setting, Double> into) {
        int invalid = 0;
        // RC5 stored a second offset on top of log2(render / display). The
        // old default -2 becomes Auto. Preserve custom offsets for manual use.
        JsonElement oldBias = values.get("rtxpt.texture_lod_bias");
        if (oldBias != null && !values.has(RTXPT_TEXTURE_EPSILON.id)) {
            double old = oldBias.isJsonPrimitive() && oldBias.getAsJsonPrimitive().isNumber()
                ? oldBias.getAsDouble() : Double.NaN;
            if (!(old >= -4 && old <= 4)) invalid++;
            else if (old != -2) into.put(RTXPT_TEXTURE_EPSILON, old + 1);
        }
        for (Map.Entry<String, JsonElement> entry : values.entrySet()) {
            Setting setting = BY_ID.get(entry.getKey());
            if (setting == null) continue;
            double value = setting.mirrored() ? Double.NaN : setting.parse(entry.getValue());
            if (Double.isNaN(value)) invalid++;
            else into.put(setting, value);
        }
        return invalid;
    }

    static JsonObject values(boolean presettableOnly) {
        JsonObject values = new JsonObject();
        for (Setting setting : SETTING_LIST) {
            if (setting.mirrored() || setting.sessionOnly) continue;
            if (!presettableOnly || setting.presettable) values.add(setting.id, setting.json(setting.value));
        }
        return values;
    }


    private static void load() {
        unknownSettings.entrySet().clear();
        preserveSettingsFile = false;
        boolean migrated = false;
        Map<Setting, Double> loaded = new LinkedHashMap<>();
        try {
            Path file = file();
            if (Files.exists(file)) {
                JsonObject root = readObject(file);
                int invalid = 0;
                JsonElement format = root.get("format");
                double version = format != null && format.isJsonPrimitive() ? format.getAsDouble() : 0;
                if (version > FORMAT) {
                    preserveSettingsFile = true;
                    warnOnce("Newer Spectra settings detected. Changes apply to this session only.");
                } else if (version < 1 || version != Math.rint(version)) {
                    throw new IOException("Invalid Spectra settings version");
                }
                if (version < FORMAT && !renderer.client.setup.Support.developmentBench()) {
                    Path backup = file.resolveSibling("spectra.json.v" + (int) version + ".bak");
                    try {
                        if (!Files.isRegularFile(backup)) Files.copy(file, backup);
                    } catch (IOException | SecurityException unavailable) {
                        preserveSettingsFile = true;
                        warnOnce("Settings loaded. Cannot back up the original, so changes apply to this session only.");
                    }
                }
                JsonElement settings = root.get("settings");
                if (settings != null && settings.isJsonObject()) {
                    invalid += readValues(settings.getAsJsonObject(), loaded);
                    for (var entry : settings.getAsJsonObject().entrySet()) {
                        if (!BY_ID.containsKey(entry.getKey())) unknownSettings.add(entry.getKey(), entry.getValue());
                    }
                } else {
                    throw new IOException("Missing settings object");
                }
                if (version == 1) {
                    // Format 1 persisted all values, so its exact old default
                    // is the only identifiable inherited default. Keep every
                    // nonmatching value, including the owner's light tuning.
                    if (loaded.getOrDefault(MIN_EV100, Double.NaN) == 8.09947) loaded.put(MIN_EV100, MIN_EV100.def);
                    if (loaded.getOrDefault(TORCH_LUMENS, Double.NaN) == 50.0) loaded.put(TORCH_LUMENS, TORCH_LUMENS.def);
                    saveDirty = true;
                }
                if (version == 1 || version == 2) {
                    // Format 2 persisted all values too. The bleaching
                    // after-effect's old default, 1, dimmed daylight.
                    if (loaded.getOrDefault(PV_AFTER_EFFECT, Double.NaN) == 1.0) loaded.put(PV_AFTER_EFFECT, PV_AFTER_EFFECT.def);
                    saveDirty = true;
                }
                if (version == 1 || version == 2 || version == 3) {
                    // Format 3 persisted all values too. The eye's old
                    // default speed, 1 (real time), kept nights dark for
                    // longer than the game's night lasts.
                    if (loaded.getOrDefault(PV_REALISM, Double.NaN) == 1.0) loaded.put(PV_REALISM, PV_REALISM.def);
                    saveDirty = true;
                }
                if (version >= 1 && version <= 4) {
                    // Format 4 persisted all values too. The eye's old
                    // floor, -5 EV, lifted every night to one grey.
                    if (loaded.getOrDefault(PV_FLOOR, Double.NaN) == -5.0) loaded.put(PV_FLOOR, PV_FLOOR.def);
                    saveDirty = true;
                }
                JsonElement ui = root.get("ui");
                if (ui != null && ui.isJsonObject()) readUi(ui.getAsJsonObject());
                if (invalid > 0) warnOnce(invalid + " invalid entries in spectra.json fell back to defaults");
            } else if (Files.exists(legacyFile())) {
                migrated = migrate(loaded);
            }
        } catch (Throwable failure) {
            loaded.clear();
            preserveSettingsFile = true;
            if (!renderer.client.setup.Support.developmentBench()) {
                try {
                    Path current = file();
                    if (Files.isRegularFile(current) && Files.isReadable(current)) {
                        Path backup = current.resolveSibling("spectra.json.corrupt-" + java.util.UUID.randomUUID());
                        Files.move(current, backup);
                        preserveSettingsFile = false;
                        warnOnce("Unreadable settings kept as " + backup.getFileName() + ". Using defaults.");
                    }
                } catch (IOException | SecurityException unavailable) {
                    // Keep the original in place. A later write must not replace it.
                }
            }
            if (preserveSettingsFile) warnOnce("Cannot preserve spectra.json. Changes apply to this session only.");
        }
        for (Setting setting : SETTING_LIST) setting.value = loaded.getOrDefault(setting, setting.def);
        repairConstraints();
        if (migrated && !renderer.client.setup.Support.developmentBench()) saveNow();
        try {
            // Only the bench may override the output mode. Gradle forwards
            // -Pradser2.output; the override is never saved.
            if (renderer.client.setup.Support.developmentBench()) {
                benchSnapsExposure = true;
                // Any settings, as id=value pairs split by ';', a leading
                // "defaults" resetting every setting first (tools/bench.ps1
                // -Set); the run's own Reflex, frame generation and Ray
                // Reconstruction modes below apply over them.
                benchSettings(System.getProperty("radser2.benchSet"));
                String override = System.getProperty("radser2.output");
                if ("hdr".equalsIgnoreCase(override)) benchOutput = "hdr";
                else if ("sdr".equalsIgnoreCase(override)) benchOutput = "sdr";
                else if (override != null) warnOnce("Invalid bench output override; using saved output mode");
                benchChoice(REFLEX, System.getProperty("radser2.reflex"));
                // off, auto, dynamic or 2x to 6x (tools/bench.ps1 -FrameGeneration).
                benchChoice(FRAME_GENERATION, System.getProperty("radser2.frameGeneration"));
                // off to dlaa (tools/bench.ps1 -RayReconstruction).
                benchChoice(RAY_RECONSTRUCTION, System.getProperty("radser2.rayReconstruction"));
            }
        } catch (Throwable failure) { warnOnce("Cannot read bench output override; using saved output mode"); }
        updateRequestedHdr();
    }

    // A bench run's Reflex, frame generation or Ray Reconstruction mode
    // (tools/bench.ps1 -Reflex, -FrameGeneration, -RayReconstruction), by the
    // choice's key; never saved.
    private static void benchChoice(Choice choice, String key) {
        if (key == null) return;
        for (int i = 0; i < choice.keys.length; i++) {
            if (choice.keys[i].equalsIgnoreCase(key)) {
                choice.value = i;
                choice.lockedWhen = () -> true;
                choice.lockedReason = "Set by the benchmark for this run only.";
                benchOverride = true;
                return;
            }
        }
        warnOnce("Invalid bench override " + key + " for " + choice.label);
    }

    // A bench run's settings (tools/bench.ps1 -Set "defaults;sharc.scene_scale=32"),
    // for A/B runs over the saved ones or the defaults; never saved.
    // The same for a bench's serve step, while the game runs.
    public static synchronized void benchSet(String pairs) {
        benchSettings(pairs);
    }

    private static void benchSettings(String pairs) {
        if (pairs == null || pairs.isBlank()) return;
        for (String pair : pairs.split(";")) {
            if (pair.trim().equalsIgnoreCase("defaults")) {
                for (Setting setting : SETTING_LIST) {
                    if (!setting.mirrored()) {
                        setting.value = setting.def;
                        if (setting.sink != null) setting.sink.dirty = true;
                    }
                }
                benchOverride = true;
                continue;
            }
            int split = pair.indexOf('=');
            Setting setting = split > 0 ? BY_ID.get(pair.substring(0, split).trim()) : null;
            double value = Double.NaN;
            if (setting != null && !setting.mirrored()) {
                String text = pair.substring(split + 1).trim();
                JsonElement json;
                try {
                    json = JsonParser.parseString(text);
                } catch (RuntimeException notJson) {
                    json = new JsonPrimitive(text);
                }
                value = setting.parse(json);
            }
            if (Double.isNaN(value)) {
                warnOnce("Invalid bench setting " + pair);
                continue;
            }
            setting.value = value;
            if (setting.sink != null) setting.sink.dirty = true;
            benchOverride = true;
            if (setting == GRAPHICS_PRESET && GRAPHICS_PRESET.index() < graphicsPresetValues().length) {
                Setting[] settings = graphicsSettings();
                for (int i = 0; i < settings.length; i++) {
                    settings[i].value = graphicsPresetValues()[GRAPHICS_PRESET.index()][i];
                    if (settings[i].sink != null) settings[i].sink.dirty = true;
                }
            }
        }
    }

    // The settings that differ from their defaults, as spectra.json holds
    // them (the bench's summary.json records them with each run).
    public static synchronized JsonObject changedFromDefaults() {
        JsonObject changed = new JsonObject();
        for (Setting setting : SETTING_LIST) {
            if (!setting.mirrored() && setting.value != setting.def) changed.add(setting.id, setting.json(setting.value));
        }
        return changed;
    }

    private static void readUi(JsonObject ui) {
        try {
            JsonElement category = ui.get("category");
            if (category != null && category.isJsonPrimitive() && Category.byId(category.getAsString()) != null)
                uiCategory = category.getAsString();
            JsonElement scroll = ui.get("scroll");
            if (scroll != null && scroll.isJsonPrimitive() && scroll.getAsJsonPrimitive().isNumber())
                uiScroll = Math.clamp(scroll.getAsInt(), 0, 1_000_000);
            JsonElement sections = ui.get("sections");
            if (sections != null && sections.isJsonObject()) {
                for (Map.Entry<String, JsonElement> entry : sections.getAsJsonObject().entrySet()) {
                    int slash = entry.getKey().indexOf('/');
                    Category page = slash > 0 ? Category.byId(entry.getKey().substring(0, slash)) : null;
                    JsonElement open = entry.getValue();
                    if (page != null && page.sections.contains(entry.getKey().substring(slash + 1))
                        && open.isJsonPrimitive() && open.getAsJsonPrimitive().isBoolean() && open.getAsBoolean()) {
                        UI_SECTIONS.put(entry.getKey(), true);
                    }
                }
            }
        } catch (Throwable ignored) { }
    }

    // Keep the original as a backup even after a successful migration.
    private static boolean migrate(Map<Setting, Double> into) {
        Path legacy = legacyFile();
        int invalid = 0;
        try {
            JsonObject old = readObject(legacy);
            Map<String, Setting> byLegacy = new HashMap<>();
            for (Setting setting : SETTING_LIST) if (setting.legacyKey != null) byLegacy.put(setting.legacyKey, setting);
            for (Map.Entry<String, JsonElement> entry : old.entrySet()) {
                Setting setting = byLegacy.get(entry.getKey());
                double value = setting == null ? Double.NaN : setting.parse(entry.getValue());
                if (Double.isNaN(value)) invalid++;
                else into.put(setting, value);
            }
        } catch (Throwable failure) {
            into.clear();
            warnOnce("Unreadable radser2-output.json. Keeping the original and using defaults.");
            return false;
        }
        if (invalid > 0) warnOnce(invalid + " invalid entries in radser2-output.json fell back to defaults");
        return true;
    }

    // Saves the settings at once; false where the file could not be written.
    public static synchronized boolean saveNow() {
        JsonObject root = snapshot();
        if (root == null) return true;
        try {
            synchronized (FILE_WRITE) {
                write(file(), root);
            }
            return true;
        } catch (Throwable failure) {
            warnOnce("Could not save spectra.json");
            return false;
        }
    }

    // Saves the settings off the render thread: a write there took up to
    // 189 ms while sliders moved (owner's 11-06 run). The settings are read
    // here, the file written by a thread of its own, the latest settings
    // only; one still waiting when Minecraft exits is written then.
    public static synchronized void saveLater() {
        JsonObject root = snapshot();
        if (root == null) return;
        Path file = file();
        synchronized (PENDING_WRITE) {
            pendingRoot = root;
            pendingFile = file;
            if (writer == null) {
                try {
                    Thread thread = new Thread(SpectraSettings::writeLoop, "radser2-settings-writer");
                    thread.setDaemon(true);
                    thread.start();
                    Runtime.getRuntime().addShutdownHook(new Thread(SpectraSettings::writePending, "radser2-settings-exit"));
                    writer = thread;
                } catch (Throwable failure) {
                    pendingRoot = null;
                    warnOnce("Could not start the settings writer; spectra.json is saved on the render thread");
                    saveNow();
                    return;
                }
            }
            PENDING_WRITE.notifyAll();
        }
    }

    // What a save writes, read on the thread that changes the settings, with
    // options.txt saved first; null where nothing is to be written (a bench
    // run's overrides must not become the saved settings).
    private static JsonObject snapshot() {
        if (minecraftOptionsDirty) {
            minecraftOptionsDirty = false;
            try { Minecraft.getInstance().options.save(); } catch (Throwable failure) { warnOnce("Could not save options.txt"); }
        }
        saveDirty = false;
        lastSaveMillis = System.currentTimeMillis();
        if (benchOverride || preserveSettingsFile) return null;
        JsonObject root = new JsonObject();
        root.addProperty("format", FORMAT);
        JsonObject settings = values(false);
        for (var entry : unknownSettings.entrySet()) settings.add(entry.getKey(), entry.getValue());
        root.add("settings", settings);
        JsonObject ui = new JsonObject();
        ui.addProperty("category", uiCategory);
        ui.addProperty("scroll", uiScroll);
        if (!UI_SECTIONS.isEmpty()) {
            JsonObject sections = new JsonObject();
            UI_SECTIONS.forEach(sections::addProperty);
            ui.add("sections", sections);
        }
        root.add("ui", ui);
        return root;
    }

    // One write at a time to spectra.json and its .tmp, from any thread.
    private static final Object FILE_WRITE = new Object();
    // The settings saveLater left for the writer, under PENDING_WRITE.
    private static final Object PENDING_WRITE = new Object();
    private static JsonObject pendingRoot;
    private static Path pendingFile;
    private static Thread writer;

    private static void writeLoop() {
        while (true) {
            try {
                synchronized (PENDING_WRITE) {
                    while (pendingRoot == null) PENDING_WRITE.wait();
                }
                writePending();
            } catch (InterruptedException interrupted) {
                return;
            } catch (Throwable failure) {
                warnOnce("Could not save spectra.json");
            }
        }
    }

    // The latest settings saveLater left, written once any write under way is done.
    private static void writePending() {
        synchronized (FILE_WRITE) {
            JsonObject root;
            Path file;
            synchronized (PENDING_WRITE) {
                root = pendingRoot;
                file = pendingFile;
                pendingRoot = null;
            }
            if (root == null) return;
            try {
                write(file, root);
            } catch (Throwable failure) {
                warnOnce("Could not save spectra.json");
            }
        }
    }
}
