package renderer.client.presentation;

public final class NativeHostGraphicsBackendPolicy {
    public static final class Startup {
        public static final boolean VANILLA_PRESENT = "vanilla".equalsIgnoreCase(System.getProperty("radser2.present", "dxgi"));
        private Startup() {}
    }

    private NativeHostGraphicsBackendPolicy() {
    }
}
