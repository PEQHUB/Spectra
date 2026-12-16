package renderer.host;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import net.minecraft.SharedConstants;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.LiquidBlock;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.material.Fluids;
import renderer.client.capture.section.FluidStateFactsCapture;
import renderer.seam.R2Abi;

/** Offline pinned-engine oracle. Never loaded by product code. */
public final class FluidStateReferenceTestMain {
    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion(); Bootstrap.bootStrap();
        var body = new ByteArrayOutputStream(); var out = new DataOutputStream(body);
        int count = 0, intrinsic = 0, falling = 0;
        for (var state : Block.BLOCK_STATE_REGISTRY) {
            var fluid = state.getFluidState();
            int observed = FluidStateFactsCapture.capture(state);
            if (fluid.isEmpty()) {
                if (observed != 0) throw new AssertionError("dry state invented fluid");
                continue;
            }
            int kind = fluid.getType() == Fluids.WATER ? 1 : 2;
            boolean isFalling = fluid.isFalling();
            boolean replace = state.getBlock() instanceof LiquidBlock;
            int expected = kind | (fluid.getAmount() << 4) | (fluid.isSource() ? 256 : 0)
                | (isFalling ? 512 : 0) | (replace ? 1024 : 0);
            int flags = R2Abi.BLOCKSTATE_FLAG_FLUID
                | (state.isAir() ? R2Abi.BLOCKSTATE_FLAG_AIR : 0)
                | (state.getRenderShape() == RenderShape.INVISIBLE ? R2Abi.BLOCKSTATE_FLAG_INVISIBLE : 0)
                | (state.hasBlockEntity() ? R2Abi.BLOCKSTATE_FLAG_BLOCK_ENTITY : 0);
            if (observed != expected || !BlockStateFluidFacts.valid(flags, observed))
                throw new AssertionError("captured fluid differs from engine: " + state);
            String name = BuiltInRegistries.BLOCK.getKey(state.getBlock()).toString();
            String text = state.toString(); int open = text.indexOf('[');
            String variant = open < 0 ? "" : text.substring(open+1,text.lastIndexOf(']'));
            var packet = BlockStateRegistryExport.encode(1,2,3,4,5,Block.getId(state),
                new BlockStateRegistryExport.Entry[]{new BlockStateRegistryExport.Entry(name,variant,flags,observed)});
            int entry = R2Abi.PACKET_HEADER_BYTES + R2Abi.BLOCK_STATE_REGISTRY_BYTES;
            if (packet.getInt(entry + 20) != expected) throw new AssertionError("binary fluid facts lost");
            integer(out,Block.getId(state)); integer(out,flags); integer(out,expected);
            integer(out,Float.floatToRawIntBits(fluid.getOwnHeight())); string(out,name); string(out,variant);
            count++; if (isFalling) falling++;
            if (name.equals("minecraft:kelp") || name.equals("minecraft:seagrass") || name.equals("minecraft:bubble_column")) intrinsic++;
        }
        if (intrinsic < 3 || falling < 16) throw new AssertionError("engine oracle missed intrinsic/falling states: count=" + count + ", intrinsic=" + intrinsic + ", falling=" + falling);
        var bytes = new ByteArrayOutputStream(); var header = new DataOutputStream(bytes);
        integer(header,0x5232464c); integer(header,1); integer(header,count); bytes.write(body.toByteArray());
        var fixture = Path.of(System.getProperty("radser2.fluidReference")); var actual = bytes.toByteArray();
        if (args.length == 1 && args[0].equals("--write")) Files.write(fixture,actual);
        else if (!Arrays.equals(Files.readAllBytes(fixture),actual)) throw new AssertionError("fluid reference differs from the pinned Minecraft");
        System.out.println("FluidStateReferenceTestMain passed: " + count + " actual fluid-bearing states, " + falling + " falling levels");
    }
    private static void integer(DataOutputStream out,int value) throws Exception { out.writeInt(Integer.reverseBytes(value)); }
    private static void string(DataOutputStream out,String value) throws Exception {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8); integer(out,bytes.length); out.write(bytes);
    }
}
