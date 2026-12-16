package renderer.client.status;

import com.google.gson.JsonObject;
import renderer.client.diag.RenderFrameExportStatus;

public final class RenderFrameExportStatusTestMain {
    private RenderFrameExportStatusTestMain() {
    }

    public static void main(String[] args) {
        RenderFrameExportStatus status = new RenderFrameExportStatus();
        check(status.allocateFrameId() == 1L, "first render frame id must be nonzero");
        check(status.allocateFrameId() == 2L, "render frame ids must be monotonic");
        status.recordAttempt();
        status.recordSkippedSnapshotUnavailable();
        status.recordNativeInvalidation("snapshot-unavailable");
        status.recordAttempt();
        status.recordCameraPacketSubmitted(2L);
        status.recordFactsPacketSubmitted(2L);
        status.recordCompleteFrame(2L);
        status.recordScreenFactsSubmitted(3L);

        JsonObject snapshot = status.statusObject();
        check(snapshot.get("attempts").getAsLong() == 2L, "render frame attempts are counted");
        check(snapshot.get("skippedSnapshotUnavailable").getAsLong() == 1L,
            "render frame capture skips are counted");
        check(snapshot.get("cameraPacketsSubmitted").getAsLong() == 1L,
            "camera packet submission is counted");
        check(snapshot.get("factsPacketsSubmitted").getAsLong() == 1L,
            "facts packet submission is counted");
        check(snapshot.get("screenFactsSubmitted").getAsLong() == 1L,
            "screen facts submission is counted");
        check(snapshot.get("completeFramesSubmitted").getAsLong() == 1L,
            "complete render frame submissions are counted");
        check(snapshot.get("nativeInvalidations").getAsLong() == 1L,
            "native frame invalidations are counted");
        check(snapshot.get("lastFrameId").getAsLong() == 3L,
            "last render frame id is exposed");
        check("screen-facts-submitted".equals(snapshot.get("lastEvent").getAsString()),
            "last render frame event is exposed");
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
