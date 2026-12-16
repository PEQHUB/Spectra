package renderer.client.bench;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.loader.api.FabricLoader;
import renderer.client.setup.Support;

public final class DevelopmentClient implements ClientModInitializer {
    @Override public void onInitializeClient() {
        if (!FabricLoader.getInstance().isDevelopmentEnvironment() || Support.unsupported() != null) return;
        Bench.installIfRequested();
        CloudLooks.register();
    }
}
