package renderer.host;

import java.nio.ByteBuffer;
import renderer.seam.R2Abi;

public final class BlockStateRegistryExportTestMain {
    public static void main(String[] args) {
        int[] flags = {
            R2Abi.BLOCKSTATE_FLAG_INVISIBLE,
            R2Abi.BLOCKSTATE_FLAG_INVISIBLE | R2Abi.BLOCKSTATE_FLAG_FLUID,
            R2Abi.BLOCKSTATE_FLAG_INVISIBLE | R2Abi.BLOCKSTATE_FLAG_BLOCK_ENTITY
        };
        var entries = new BlockStateRegistryExport.Entry[] {
            new BlockStateRegistryExport.Entry("minecraft:barrier", "", flags[0]),
            new BlockStateRegistryExport.Entry("minecraft:water", "level=0", flags[1], R2Abi.FLUID_KIND_WATER | (8 << R2Abi.FLUID_AMOUNT_SHIFT) | R2Abi.FLUID_SOURCE | R2Abi.FLUID_REPLACE_MODEL),
            new BlockStateRegistryExport.Entry("minecraft:chest", "facing=north", flags[2])
        };
        ByteBuffer packet = BlockStateRegistryExport.encode(1, 2, 3, 4, 5, 0, entries);
        int payload = R2Abi.PACKET_HEADER_BYTES;
        int table = payload + packet.getInt(payload + 8);
        for (int i = 0; i < flags.length; i++) {
            if (packet.getInt(table + i * R2Abi.BLOCK_STATE_ENTRY_BYTES + 16) != flags[i]) {
                throw new AssertionError("render facts lost in binary entry");
            }
        }
        for (var invalid : new BlockStateRegistryExport.Entry[] {
            new BlockStateRegistryExport.Entry("minecraft:stone", "", 1 << 31),
            new BlockStateRegistryExport.Entry("", "", 0),
            new BlockStateRegistryExport.Entry("minecraft:water", "", R2Abi.BLOCKSTATE_FLAG_FLUID),
            new BlockStateRegistryExport.Entry("minecraft:stone", "", 0, R2Abi.FLUID_KIND_WATER),
            new BlockStateRegistryExport.Entry("minecraft:water", "", R2Abi.BLOCKSTATE_FLAG_FLUID, R2Abi.FLUID_KIND_WATER | (9 << R2Abi.FLUID_AMOUNT_SHIFT)),
            new BlockStateRegistryExport.Entry("minecraft:water", "", R2Abi.BLOCKSTATE_FLAG_FLUID, R2Abi.FLUID_KIND_WATER | (7 << R2Abi.FLUID_AMOUNT_SHIFT) | R2Abi.FLUID_SOURCE)
        }) {
            boolean rejected = false;
            try { BlockStateRegistryExport.encode(1, 2, 3, 4, 5, 0, new BlockStateRegistryExport.Entry[] {invalid}); }
            catch (IllegalArgumentException expected) { rejected = true; }
            if (!rejected) throw new AssertionError("invalid registry entry accepted");
        }
        System.out.println("BlockStateRegistryExportTestMain passed");
    }
}
