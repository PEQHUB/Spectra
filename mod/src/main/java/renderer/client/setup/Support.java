package renderer.client.setup;

import java.awt.Dialog;
import java.awt.GraphicsEnvironment;
import java.awt.Window;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import javax.swing.JDialog;
import javax.swing.JOptionPane;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;
import javax.swing.WindowConstants;
import net.fabricmc.loader.api.FabricLoader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import renderer.client.nativebridge.RendererNative;

// Whether this PC can run Spectra, asked once before Minecraft's classes load
// (the first caller is the mixin gate, SupportMixinPlugin). On a PC that
// cannot, no mixin applies and the client initializer does nothing, so
// Minecraft starts as plain vanilla, and before it does the user is told why
// in a plain sentence (owner, 11-06: "Have it explain why. Keep it simple").
public final class Support {
    private static final Logger LOGGER = LoggerFactory.getLogger("radser2-support");
    private static boolean asked;
    private static String why;

    public static boolean developmentBench() {
        return !System.getProperty("radser2.bench", "").isBlank()
            && FabricLoader.getInstance().isDevelopmentEnvironment();
    }

    private Support() {
    }

    // Null when Spectra can run here, otherwise what the user is told.
    public static synchronized String unsupported() {
        if (asked) return why;
        asked = true;
        long began = System.nanoTime();
        String code;
        try {
            why = check();
            code = why == null ? "supported" : why;
        } catch (Throwable failure) {
            // A check that cannot finish never turns the PC away.
            why = null;
            code = "check-failed " + failure;
        }
        LOGGER.info("SPECTRA_SUPPORT_CHECKED {} ms={}", code, (System.nanoTime() - began) / 1_000_000);
        return why;
    }

    // Before Minecraft starts: says why Spectra is off, and returns when the
    // user has read it. Bench runs are never interrupted.
    static void tell(String why) throws Exception {
        if (GraphicsEnvironment.isHeadless() || developmentBench()) return;
        // Off Windows the reason is in the log alone (unsupported): on macOS the
        // game's thread is the one AppKit needs, and Swing during preLaunch can
        // hang the launch.
        if (!windows()) return;
        SwingUtilities.invokeAndWait(() -> {
            try {
                UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
            } catch (Exception ignored) {
                // Swing's own look then.
            }
            JOptionPane pane = new JOptionPane(
                "<html><body style='width:360px'><b>Spectra is off on this PC, so Minecraft will start without it.</b>"
                    + "<br><br>" + why + "</body></html>",
                JOptionPane.INFORMATION_MESSAGE, JOptionPane.DEFAULT_OPTION, null, new Object[]{"Start Minecraft"});
            // Unowned, so it has a taskbar button and cannot be lost behind
            // another window while Minecraft waits on it.
            JDialog dialog = new JDialog((Window) null, "Spectra", Dialog.ModalityType.APPLICATION_MODAL);
            dialog.setContentPane(pane);
            dialog.setDefaultCloseOperation(WindowConstants.DISPOSE_ON_CLOSE);
            pane.addPropertyChangeListener(JOptionPane.VALUE_PROPERTY, event -> dialog.dispose());
            dialog.pack();
            dialog.setLocationRelativeTo(null);
            dialog.setVisible(true);
        });
    }

    private static final String CARDS = "an NVIDIA GeForce RTX graphics card (RTX 20 series or newer)";

    private static boolean windows() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("windows");
    }

    private static String check() {
        if (!windows())
            return "Spectra runs only on Windows.";
        // The renderer is built for x64 Windows; an ARM PC's Java cannot load it.
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        if (arch.contains("aarch64") || arch.contains("arm"))
            return "Spectra runs only on Windows PCs with an Intel or AMD processor, not on ARM.";
        // Whatever stops the DLL loading turns the PC away: the mixins call into it.
        try {
            RendererNative.load(FabricLoader.getInstance().getGameDir().resolve("renderer"));
        } catch (Throwable failure) {
            LOGGER.warn("SPECTRA_RENDERER_LOAD_FAILED", failure);
            if (!Files.isRegularFile(Path.of(System.getenv().getOrDefault("SystemRoot", "C:\\Windows"),
                "System32", "vulkan-1.dll")))
                return "This PC has no Vulkan graphics driver. Spectra needs " + CARDS + ", with its maker's"
                    + " latest driver.";
            return "Spectra's renderer could not load. Install the latest driver for your graphics card, then"
                + " start Minecraft again.";
        }
        String[] device = RendererNative.unsupportedDevice();
        if (device == null) return null;
        String name = device[1].isBlank() ? "this PC's graphics card" : device[1];
        boolean nvidia = "10de".equalsIgnoreCase(device[2]);
        boolean amd = "1002".equalsIgnoreCase(device[2]);
        return switch (device[0]) {
            case "nvidia-required" -> "This build needs " + CARDS + ". Minecraft will use its own renderer.";
            case "vulkan-1.3" -> "The graphics driver is too old. Install the latest driver for your graphics card,"
                + " then start Minecraft again.";
            case "no-device" -> "No graphics card on this PC supports Vulkan. Spectra needs " + CARDS + ".";
            case "shared-device-requires-khr-ray-tracing" -> "Spectra needs " + CARDS + ", and " + name
                + " cannot ray trace.";
            default -> nvidia
                ? name + " needs a newer driver for Spectra. Install NVIDIA's latest graphics driver, then start"
                    + " Minecraft again."
                // An RX 9000 card whose driver is too old fails here too.
                : amd ? "On AMD, Spectra needs a Radeon RX 9000 series card with AMD's latest driver. This PC has "
                    + name + "."
                : "Spectra needs " + CARDS + ". This PC has " + name + ".";
        };
    }
}
