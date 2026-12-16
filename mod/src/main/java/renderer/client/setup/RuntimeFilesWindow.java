package renderer.client.setup;

import java.awt.Color;
import java.awt.FileDialog;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GraphicsEnvironment;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.net.ConnectException;
import java.net.UnknownHostException;
import java.net.http.HttpTimeoutException;
import java.nio.channels.UnresolvedAddressException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JSeparator;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import javax.swing.UIManager;
import javax.swing.WindowConstants;
import renderer.client.setup.RuntimeFiles.Kind;

// The window Minecraft starts behind while RuntimeFiles reports files missing:
// a row a file, all downloading at once from their publishers. Minecraft
// starts when every row is in place, or when the user starts without the rest,
// which Spectra omits until a later start fetches them. A row that fails, or
// receives nothing for 30 s, offers to try again or to take a copy the user
// has. Workers write only their row's volatile state; a timer on the event
// thread shows it.
final class RuntimeFilesWindow {
    private static final long STALL_NANOS = 30_000_000_000L;
    private static final Color MUTED = new Color(0x5F6368);
    private static final Color GOOD = new Color(0x1E7B34);
    private static final Color BAD = new Color(0xB3261E);

    private enum Phase { OFFERED, WORKING, DONE, FAILED }

    private static final class Row {
        final Kind kind;
        volatile Phase phase = Phase.OFFERED;
        volatile boolean downloading;
        volatile boolean stalled;
        volatile long done;
        volatile long total = -1;
        volatile long heard;
        volatile String failure = "";
        volatile Thread worker;
        JProgressBar bar;
        JLabel status;
        JButton retry;
        JButton choose;

        Row(Kind kind) { this.kind = kind; }
    }

    private final List<Row> rows = new ArrayList<>();
    private final CountDownLatch finished = new CountDownLatch(1);
    private JFrame frame;
    private JLabel overall;
    private JButton start;
    private Timer timer;
    private long opened;

    private RuntimeFilesWindow(List<Kind> kinds) {
        for (Kind kind : kinds) rows.add(new Row(kind));
    }

    // Blocks the launch until every file is in place or the user starts
    // without them. Throws when no window can open; Minecraft then starts
    // without them.
    static void run(List<Kind> kinds) throws Exception {
        if (GraphicsEnvironment.isHeadless()) throw new IllegalStateException("no display for the setup window");
        RuntimeFilesWindow window = new RuntimeFilesWindow(kinds);
        SwingUtilities.invokeAndWait(window::open);
        try {
            window.finished.await();
        } finally {
            // Close publication before the native loader can see any files.
            // Network reads may still be unwinding in isolated staging files.
            RuntimeFiles.cancelInstallation();
            SwingUtilities.invokeAndWait(window::close);
        }
    }

    private void open() {
        try {
            UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
        } catch (Exception ignored) {
            // Swing's own look then.
        }
        frame = new JFrame("Spectra");
        frame.setDefaultCloseOperation(WindowConstants.DO_NOTHING_ON_CLOSE);
        frame.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosing(WindowEvent event) { startWithout(); }
        });

        JPanel content = new JPanel(new GridBagLayout());
        content.setBorder(BorderFactory.createEmptyBorder(18, 22, 16, 22));
        GridBagConstraints at = new GridBagConstraints();
        at.gridx = 0;
        at.gridy = 0;
        at.weightx = 1;
        at.fill = GridBagConstraints.HORIZONTAL;
        at.anchor = GridBagConstraints.WEST;

        JLabel heading = new JLabel("Getting Spectra ready");
        heading.setFont(heading.getFont().deriveFont(Font.BOLD, heading.getFont().getSize2D() + 5f));
        content.add(heading, at);
        at.gridy++;
        at.insets = new Insets(4, 0, 6, 0);
        content.add(new JLabel("Choose which files to download or supply locally. "
            + "You can also start without them."), at);

        for (Row row : rows) {
            at.gridy++;
            at.insets = new Insets(14, 0, 0, 0);
            content.add(rowPanel(row), at);
        }

        at.gridy++;
        at.insets = new Insets(18, 0, 10, 0);
        content.add(new JSeparator(), at);
        at.gridy++;
        at.insets = new Insets(0, 0, 0, 0);
        JPanel bottom = new JPanel(new GridBagLayout());
        overall = new JLabel(" ");
        overall.setForeground(MUTED);
        start = new JButton("Start without them");
        start.setToolTipText("Skip these files. To see setup again, use Spectra's Interface menu.");
        start.addActionListener(event -> startWithout());
        GridBagConstraints side = new GridBagConstraints();
        side.weightx = 1;
        side.anchor = GridBagConstraints.WEST;
        bottom.add(overall, side);
        side.weightx = 0;
        side.anchor = GridBagConstraints.EAST;
        bottom.add(start, side);
        content.add(bottom, at);

        frame.setContentPane(content);
        frame.pack();
        frame.setSize(Math.max(frame.getWidth(), 600), frame.getHeight());
        frame.setResizable(false);
        frame.setLocationRelativeTo(null);
        opened = System.nanoTime();
        refresh();
        frame.setVisible(true);
        frame.toFront();
        timer = new Timer(100, event -> refresh());
        timer.start();
    }

    private JPanel rowPanel(Row row) {
        JPanel panel = new JPanel(new GridBagLayout());
        GridBagConstraints at = new GridBagConstraints();
        at.gridx = 0;
        at.gridy = 0;
        at.gridwidth = 2;
        at.weightx = 1;
        at.fill = GridBagConstraints.HORIZONTAL;
        at.anchor = GridBagConstraints.WEST;

        JLabel title = new JLabel(row.kind.title);
        title.setFont(title.getFont().deriveFont(Font.BOLD));
        panel.add(title, at);
        at.gridy++;
        JLabel purpose = new JLabel(RuntimeFiles.purpose(row.kind));
        purpose.setForeground(MUTED);
        panel.add(purpose, at);
        at.gridy++;
        at.insets = new Insets(5, 0, 3, 0);
        row.bar = new JProgressBar(0, 1000);
        panel.add(row.bar, at);

        at.gridy++;
        at.gridwidth = 1;
        at.insets = new Insets(0, 0, 0, 0);
        row.status = new JLabel(" ");
        panel.add(row.status, at);
        at.gridx = 1;
        at.weightx = 0;
        at.fill = GridBagConstraints.NONE;
        at.anchor = GridBagConstraints.EAST;
        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
        row.retry = new JButton("Download");
        row.retry.addActionListener(event -> download(row));
        row.choose = new JButton("Choose file…");
        row.choose.setToolTipText("Use " + row.kind.pickName + " you already have.");
        row.choose.addActionListener(event -> choose(row));
        buttons.add(row.retry);
        buttons.add(row.choose);
        // Keep the buttons' space while the transfer runs.
        buttons.add(Box.createVerticalStrut(row.retry.getPreferredSize().height));
        panel.add(buttons, at);
        return panel;
    }

    private void download(Row row) {
        if (finished.getCount() == 0 || row.phase == Phase.WORKING) return;
        begin(row, true);
        row.worker = Thread.ofPlatform().daemon().name("radser2-runtime-files-" + name(row)).start(() -> {
            long began = System.nanoTime();
            try {
                String what = RuntimeFiles.download(row.kind, (done, total) -> {
                    row.done = done;
                    row.total = total;
                    row.heard = System.nanoTime();
                });
                RuntimeFiles.LOGGER.info("RUNTIME_FILES_DOWNLOADED kind={} what={} bytes={} ms={}",
                    row.kind, what, row.done, (System.nanoTime() - began) / 1_000_000);
                row.phase = Phase.DONE;
            } catch (Throwable failure) {
                fail(row, "Couldn't download it: " + reason(failure, row.stalled), failure);
            }
        });
    }

    private void choose(Row row) {
        FileDialog dialog = new FileDialog(frame, "Choose " + row.kind.pickName, FileDialog.LOAD);
        dialog.setFile(row.kind.pickPattern);
        dialog.setVisible(true);
        if (dialog.getFile() == null || finished.getCount() == 0 || row.phase == Phase.WORKING) return;
        Path picked = Path.of(dialog.getDirectory(), dialog.getFile());
        begin(row, false);
        row.worker = Thread.ofPlatform().daemon().name("radser2-runtime-files-" + name(row)).start(() -> {
            try {
                String what = RuntimeFiles.installFrom(row.kind, picked);
                RuntimeFiles.LOGGER.info("RUNTIME_FILES_COPIED kind={} from={}", row.kind, what);
                row.phase = Phase.DONE;
            } catch (Throwable failure) {
                fail(row, "Couldn't use it: " + reason(failure, false), failure);
            }
        });
    }

    private static void begin(Row row, boolean downloading) {
        row.downloading = downloading;
        row.stalled = false;
        row.done = 0;
        row.total = -1;
        row.heard = System.nanoTime();
        row.phase = Phase.WORKING;
    }

    private void fail(Row row, String text, Throwable failure) {
        // Starting without it interrupts the download; that is no failure.
        if (finished.getCount() == 0) return;
        RuntimeFiles.LOGGER.warn("RUNTIME_FILES_INSTALL_FAILED kind={}", row.kind, failure);
        row.failure = text;
        row.phase = Phase.FAILED;
    }

    // Event thread, every 100 ms.
    private void refresh() {
        long now = System.nanoTime();
        long done = 0;
        long total = 0;
        int pending = 0;
        for (Row row : rows) {
            Phase phase = row.phase;
            long rowTotal = row.total > 0 ? row.total : row.kind.bytes;
            long rowDone = phase == Phase.DONE ? rowTotal : Math.min(row.done, rowTotal);
            done += rowDone;
            total += rowTotal;
            boolean failed = phase == Phase.FAILED;
            row.retry.setText(failed ? "Try again" : "Download");
            row.retry.setVisible(failed || phase == Phase.OFFERED);
            row.choose.setVisible(failed || phase == Phase.OFFERED);
            row.bar.setIndeterminate(phase == Phase.WORKING && !row.downloading);
            row.bar.setValue((int) (1000 * rowDone / Math.max(1, rowTotal)));
            switch (phase) {
                case OFFERED -> {
                    pending++;
                    show(row, megabytes(row.kind.bytes) + " from " + row.kind.from, MUTED);
                }
                case WORKING -> {
                    if (row.downloading && !row.stalled && now - row.heard > STALL_NANOS) {
                        row.stalled = true;
                        Thread worker = row.worker;
                        if (worker != null) worker.interrupt();
                    }
                    pending++;
                    show(row, !row.downloading ? "Copying…"
                        : row.total < 0 && row.done == 0 ? "Connecting to " + row.kind.from + "…"
                        : megabytes(rowDone) + " of " + megabytes(rowTotal) + " MB from " + row.kind.from, MUTED);
                }
                case DONE -> show(row, "In place", GOOD);
                case FAILED -> {
                    pending++;
                    show(row, row.failure, BAD);
                }
            }
        }
        overall.setText(megabytes(done) + " of " + megabytes(total) + " MB");
        start.setText(pending == rows.size() ? "Start without them" : "Start without the rest");
        if (pending == 0 && finished.getCount() > 0) {
            RuntimeFiles.LOGGER.info("RUNTIME_FILES_READY kinds={} ms={}",
                rows.stream().map(row -> row.kind).toList(), (now - opened) / 1_000_000);
            finished.countDown();
        }
    }

    private static void show(Row row, String text, Color color) {
        if (text.equals(row.status.getText())) return;
        row.status.setText(text);
        row.status.setToolTipText(color == BAD ? text : null);
        row.status.setForeground(color);
    }

    private void startWithout() {
        if (finished.getCount() == 0) return;
        List<Kind> without = new ArrayList<>();
        for (Row row : rows) if (row.phase != Phase.DONE) without.add(row.kind);
        RuntimeFiles.LOGGER.warn("RUNTIME_FILES_STARTED_WITHOUT kinds={} ms={}",
            without, (System.nanoTime() - opened) / 1_000_000);
        RuntimeFiles.cancelInstallation();
        RuntimeFiles.skip(without);
        finished.countDown();
        for (Row row : rows) {
            Thread worker = row.worker;
            if (row.phase == Phase.WORKING && worker != null) worker.interrupt();
        }
    }

    private void close() {
        if (timer != null) timer.stop();
        if (frame != null) frame.dispose();
    }

    private static String reason(Throwable failure, boolean stalled) {
        if (stalled) return "nothing arrived for 30 seconds";
        for (Throwable cause = failure; cause != null; cause = cause.getCause()) {
            if (cause instanceof HttpTimeoutException) return "the server did not answer";
            if (cause instanceof ConnectException || cause instanceof UnknownHostException
                || cause instanceof UnresolvedAddressException) return "no connection to the server";
        }
        String message = failure.getMessage();
        if (message == null || message.isBlank()) return failure.getClass().getSimpleName();
        return message.startsWith("HTTP ") ? "the server answered " + message : message;
    }

    private static String megabytes(long bytes) {
        return String.format(Locale.ROOT, "%.1f", bytes / 1e6);
    }

    private static String name(Row row) {
        return row.kind.name().toLowerCase(Locale.ROOT);
    }
}
