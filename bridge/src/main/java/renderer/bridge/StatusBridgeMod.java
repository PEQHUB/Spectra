package renderer.bridge;

import com.mojang.logging.LogUtils;
import net.fabricmc.api.ClientModInitializer;
import org.slf4j.Logger;

public final class StatusBridgeMod implements ClientModInitializer {

    public static final Logger LOGGER = LogUtils.getLogger();

    @Override
    public void onInitializeClient() {
        StatusBridgeServer.start();
        LOGGER.info("BRIDGE_READY port={}", StatusBridgeServer.PORT);
    }
}
