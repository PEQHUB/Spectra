package renderer.client.frame;

import java.nio.ByteBuffer;
import renderer.host.MinecraftFrameFactsExport;
import renderer.seam.R2Abi;

/** Focused byte-layout proof for the fixed Minecraft frame-facts tail. */
public final class MinecraftFrameFactsExportTestMain {
    private MinecraftFrameFactsExportTestMain() {}

    public static void main(String[] args) {
        ByteBuffer packet = MinecraftFrameFactsExport.encodeMinecraftFrameFacts(
            MinecraftFrameFactsExport.allocateMinecraftFrameFactsBuffer(),
            7L,
            11L,
            13L,
            17L,
            19L,
            23L,
            29L,
            31L,
            0.1f,
            0.2f,
            0.3f,
            0.4f,
            0.5f,
            0.6f,
            0.7f,
            0.8f,
            0.9f,
            1.0f,
            1.1f,
            1.2f,
            0.01f,
            0.02f,
            0.03f,
            0.04f,
            16.0f,
            96.0f,
            224.0f,
            256.0f,
            240.0f,
            192.0f,
            R2Abi.MC_CONTENT_WORLD,
            R2Abi.MC_WEATHER_CLEAR,
            R2Abi.MC_FRAME_FACT_PLAYER_VISUAL_EFFECTS
                | R2Abi.MC_FRAME_FACT_UI_COMPOSITION_STATE
                | R2Abi.MC_FRAME_FACT_CAMERA_WATER_COLOR | R2Abi.MC_FRAME_FACT_CAMERA_SKY_LIGHT,
            R2Abi.MC_FRAME_MISSING_SKY_MODEL
                | R2Abi.MC_FRAME_MISSING_UI_COMPOSITION,
            R2Abi.MC_DIMENSION_SKY_LIGHT,
            R2Abi.MC_SKYBOX_OVERWORLD,
            R2Abi.MC_FOG_ATMOSPHERIC,
            3,
            0x112233,
            0x445566,
            R2Abi.MC_SKY_HAS_RENDER_STATE,
            R2Abi.MC_PLAYER_VISUAL_NIGHT_VISION,
            R2Abi.MC_UI_COMPOSITION_GUI_PRESENT
                | R2Abi.MC_UI_COMPOSITION_HUD_VISIBLE,
            R2Abi.MC_FRAME_CAMERA_IN_ICE,
            0x1_0000_0003L,
            0x3F76E4,
            9,
            0.25f,
            0.5f,
            0.75f);

        check(packet.getLong(0) == R2Abi.SCHEMA_HASH_MINECRAFT_FRAME_FACTS, "frame-facts schema hash");
        check(packet.getInt(48) == R2Abi.MINECRAFT_FRAME_FACTS_BYTES, "frame-facts payload size");
        int base = R2Abi.PACKET_HEADER_BYTES;
        check(packet.getFloat(base + 216) == 0.25f && packet.getFloat(base + 220) == 0.5f && packet.getFloat(base + 224) == 0.75f,
            "ambient light");
        check(packet.getLong(base) == 11L, "frame id");
        check(
            packet.getInt(base + 156)
                == (R2Abi.MC_FRAME_MISSING_SKY_MODEL | R2Abi.MC_FRAME_MISSING_UI_COMPOSITION),
            "declared future/UI semantic debt tail");
        check(packet.getInt(base + 188) == R2Abi.MC_PLAYER_VISUAL_NIGHT_VISION, "player visual tail");
        check(
            packet.getInt(base + 192)
                == (R2Abi.MC_UI_COMPOSITION_GUI_PRESENT | R2Abi.MC_UI_COMPOSITION_HUD_VISIBLE),
            "UI composition state tail");
        check(packet.getInt(base + 196) == R2Abi.MC_FRAME_CAMERA_IN_ICE, "camera in ice");
        check(packet.getLong(base + 200) == 0x1_0000_0003L, "texture ticks");
        check(packet.getInt(base + 208) == 0x3F76E4, "camera water colour");
        check(packet.getInt(base + 212) == 9, "camera sky light");
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
