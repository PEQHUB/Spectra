package renderer.client.presentation;

import java.lang.reflect.Field;
import renderer.client.RendererClient;

public final class NativeHostGraphicsBackendPolicyTestMain {
    private NativeHostGraphicsBackendPolicyTestMain() {
    }

    public static void main(String[] args) throws Exception {
        require(NativeFrameDisposition.isRecorded(1), "frame disposition 1 is recorded");
        require(NativeFrameDisposition.isSubmitted(2), "frame disposition 2 is submitted");
        require(
            "gpu-backpressure".equals(NativeFrameDisposition.name(4)),
            "frame disposition names remain stable across JNI");
        requiredNativeAsyncFailureBlocksPresentation();
        System.out.println("NativeHostGraphicsBackendPolicyTestMain passed");
    }

    private static void requiredNativeAsyncFailureBlocksPresentation() throws Exception {
        RendererClient.recordFatalNativeAsyncFailure(
            "native-async-contract-test",
            new IllegalStateException("contract-test"));

        require(booleanField("nativeRequiredHookFailed"), "required native failure latch is set");
        require(!booleanField("nativePresentArmed"), "required native failure disarms present");
        require(!booleanField("nativePresentDisarmLogged"), "new failure reason remains available to log");
        require(
            "NATIVE_RENDERER_BLOCKED".equals(objectField("nativePresentationState").toString()),
            "required native failure blocks presentation state");
        require(
            "native-async-contract-test:contract-test".equals(objectField("nativePresentDisarmedReason")),
            "required native failure preserves the originating event and error");
    }

    private static boolean booleanField(String name) throws Exception {
        return (boolean) objectField(name);
    }

    private static Object objectField(String name) throws Exception {
        Field field = RendererClient.class.getDeclaredField(name);
        field.setAccessible(true);
        return field.get(null);
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
