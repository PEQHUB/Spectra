import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import jdk.jfr.consumer.RecordedClass;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedThread;
import jdk.jfr.consumer.RecordingFile;

// The classes a world's load loads, for the title screen to load ahead of it
// (RendererClient.preloadClasses), from a bench run of the load route with -Jfr
// (tools/bench.ps1 -Route load -Jfr, whose recording has jdk.ClassLoad): the classes
// first loaded from the player's Play to the player going in, and those the preload
// itself loaded, by name in load order. Hidden classes (lambdas and the like) have no
// name to load them by. Play is the server thread's start less the load timeline's
// stem (game.log, RADSER2_LOAD_TIMELINE), the player in is its entered.
//
// Usage: java tools/load-classes.java <bench run dir> [out]
// out defaults to mod/src/main/resources/renderer/load-classes.txt.
public class LoadClasses {
    // RendererClient's thread that runs the preload.
    private static final String PRELOAD_THREAD = "radser2-protocol-warm";
    // A hidden class's name ends in its address (Name.0x..., Name/0x...).
    private static final Pattern HIDDEN = Pattern.compile("[./]0x[0-9a-fA-F]+$|\\$\\$Lambda");

    record Load(Instant at, String thread, String name) {}

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: java tools/load-classes.java <bench run dir> [out]");
            System.exit(2);
        }
        Path run = Path.of(args[0]);
        Path out = Path.of(args.length > 1 ? args[1] : "mod/src/main/resources/renderer/load-classes.txt");
        Matcher timeline = Pattern.compile("RADSER2_LOAD_TIMELINE .*\\bstem=(\\d+)\\b.*\\bentered=(\\d+)\\b")
            .matcher(Files.readString(run.resolve("game.log"), StandardCharsets.UTF_8));
        if (!timeline.find()) {
            throw new IllegalStateException("no load timeline with stem and entered in " + run.resolve("game.log"));
        }
        long stem = Long.parseLong(timeline.group(1));
        long entered = Long.parseLong(timeline.group(2));

        List<Load> loads = new ArrayList<>();
        Instant serverStart = null;
        try (RecordingFile recording = new RecordingFile(run.resolve("game.jfr"))) {
            while (recording.hasMoreEvents()) {
                RecordedEvent event = recording.readEvent();
                String type = event.getEventType().getName();
                if (type.equals("jdk.ThreadStart")) {
                    RecordedThread thread = event.getThread("thread");
                    if (thread != null && "Server thread".equals(thread.getJavaName()) && serverStart == null) {
                        serverStart = event.getStartTime();
                    }
                } else if (type.equals("jdk.ClassLoad")) {
                    RecordedClass loaded = event.getValue("loadedClass");
                    RecordedThread thread = event.getThread();
                    if (loaded != null) {
                        loads.add(new Load(event.getStartTime(), thread != null ? thread.getJavaName() : null,
                            loaded.getName()));
                    }
                }
            }
        }
        if (loads.isEmpty()) {
            throw new IllegalStateException("no jdk.ClassLoad events: record with tools/bench.ps1 -Jfr");
        }
        if (serverStart == null) {
            throw new IllegalStateException("no start of the server thread in the recording");
        }
        Instant play = serverStart.minusMillis(stem);
        Instant in = play.plusMillis(entered);
        loads.sort(Comparator.comparing(Load::at));
        LinkedHashSet<String> names = new LinkedHashSet<>();
        for (Load load : loads) {
            boolean during = !load.at().isBefore(play) && load.at().isBefore(in);
            if ((during || PRELOAD_THREAD.equals(load.thread())) && !load.name().startsWith("[")
                && !HIDDEN.matcher(load.name()).find()) {
                names.add(load.name());
            }
        }
        Files.createDirectories(out.toAbsolutePath().getParent());
        try (PrintWriter writer = new PrintWriter(Files.newBufferedWriter(out, StandardCharsets.UTF_8))) {
            for (String name : names) {
                writer.print(name);
                writer.print('\n');
            }
        }
        System.out.println("wrote " + names.size() + " classes to " + out + " (stem " + stem + " ms, entered "
            + entered + " ms)");
    }
}
