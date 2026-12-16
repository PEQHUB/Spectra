package renderer.client.diag;

import com.google.gson.JsonObject;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Read-only diagnostics for the Java-to-native per-frame export seam.
 *
 * The counters explain whether the hook ran, why capture was skipped, and
 * which half of a frame was accepted without changing product frame recording.
 */
public final class RenderFrameExportStatus {
    private final AtomicLong nextFrameId = new AtomicLong(1L);
    private final AtomicLong attempts = new AtomicLong();
    private final AtomicLong skippedNoWorld = new AtomicLong();
    private final AtomicLong skippedNoCamera = new AtomicLong();
    private final AtomicLong skippedSnapshotUnavailable = new AtomicLong();
    private final AtomicLong cameraPacketsSubmitted = new AtomicLong();
    private final AtomicLong factsPacketsSubmitted = new AtomicLong();
    private final AtomicLong screenFactsSubmitted = new AtomicLong();
    private final AtomicLong completeFramesSubmitted = new AtomicLong();
    private final AtomicLong nativeInvalidations = new AtomicLong();
    private final AtomicLong failures = new AtomicLong();
    private volatile long lastFrameId;
    private volatile String lastEvent = "not-observed";
    private volatile String lastError = "";

    public long allocateFrameId() {
        while (true) {
            long current = nextFrameId.get();
            long next = current == Long.MAX_VALUE ? Long.MAX_VALUE : current + 1L;
            if (nextFrameId.compareAndSet(current, next)) {
                return Math.max(1L, current);
            }
        }
    }

    public void recordAttempt() {
        attempts.incrementAndGet();
        lastEvent = "attempt";
        lastError = "";
    }

    public void recordSkippedNoWorld() {
        skippedNoWorld.incrementAndGet();
        lastEvent = "skipped:no-world";
    }

    public void recordSkippedNoCamera() {
        skippedNoCamera.incrementAndGet();
        lastEvent = "skipped:no-camera";
    }

    public void recordSkippedSnapshotUnavailable() {
        skippedSnapshotUnavailable.incrementAndGet();
        lastEvent = "skipped:snapshot-unavailable";
    }

    public void recordCameraPacketSubmitted(long frameId) {
        cameraPacketsSubmitted.incrementAndGet();
        lastFrameId = frameId;
        lastEvent = "camera-submitted";
    }

    public void recordFactsPacketSubmitted(long frameId) {
        factsPacketsSubmitted.incrementAndGet();
        lastFrameId = frameId;
        lastEvent = "facts-submitted";
    }

    public void recordScreenFactsSubmitted(long frameId) {
        screenFactsSubmitted.incrementAndGet();
        lastFrameId = frameId;
        lastEvent = "screen-facts-submitted";
    }

    public void recordCompleteFrame(long frameId) {
        completeFramesSubmitted.incrementAndGet();
        lastFrameId = frameId;
        lastEvent = "complete-frame-submitted";
        lastError = "";
    }

    public void recordNativeInvalidation(String reason) {
        nativeInvalidations.incrementAndGet();
        lastEvent = "native-invalidated:" + (reason == null || reason.isBlank() ? "unspecified" : reason);
    }

    // Returns the failures counted so far, this one included.
    public long recordFailure(Throwable error) {
        long count = failures.incrementAndGet();
        lastEvent = "failed";
        lastError = error == null ? "unknown error" : errorMessage(error);
        return count;
    }

    public JsonObject statusObject() {
        JsonObject status = new JsonObject();
        status.addProperty("nextFrameId", nextFrameId.get());
        status.addProperty("attempts", attempts.get());
        status.addProperty("skippedNoWorld", skippedNoWorld.get());
        status.addProperty("skippedNoCamera", skippedNoCamera.get());
        status.addProperty("skippedSnapshotUnavailable", skippedSnapshotUnavailable.get());
        status.addProperty("cameraPacketsSubmitted", cameraPacketsSubmitted.get());
        status.addProperty("factsPacketsSubmitted", factsPacketsSubmitted.get());
        status.addProperty("screenFactsSubmitted", screenFactsSubmitted.get());
        status.addProperty("completeFramesSubmitted", completeFramesSubmitted.get());
        status.addProperty("nativeInvalidations", nativeInvalidations.get());
        status.addProperty("failures", failures.get());
        status.addProperty("lastFrameId", lastFrameId);
        status.addProperty("lastEvent", lastEvent);
        status.addProperty("lastError", lastError);
        status.addProperty("readOnly", true);
        return status;
    }

    private static String errorMessage(Throwable error) {
        Throwable current = error;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return message == null || message.isBlank() ? current.getClass().getSimpleName() : message;
    }
}
