package renderer.client.presentation;

public final class NativeFrameDisposition {
    public static final int FATAL = 0;
    public static final int RECORDED = 1;
    public static final int SUBMITTED = 2;
    public static final int WORLD_PENDING = 3;
    public static final int GPU_BACKPRESSURE = 4;
    public static final int WSI_TRANSIENT = 5;
    public static final int FAILED = 6;

    private NativeFrameDisposition() {
    }

    public static boolean isRecorded(int disposition) {
        return disposition == RECORDED;
    }

    public static boolean isSubmitted(int disposition) {
        return disposition == SUBMITTED;
    }

    public static String name(int disposition) {
        return switch (disposition) {
            case FATAL -> "fatal";
            case RECORDED -> "recorded";
            case SUBMITTED -> "submitted";
            case WORLD_PENDING -> "world-pending";
            case GPU_BACKPRESSURE -> "gpu-backpressure";
            case WSI_TRANSIENT -> "wsi-transient";
            case FAILED -> "failed";
            default -> "unknown-" + disposition;
        };
    }
}
