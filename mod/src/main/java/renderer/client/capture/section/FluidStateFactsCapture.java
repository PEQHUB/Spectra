package renderer.client.capture.section;

import com.mojang.logging.LogUtils;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.level.block.LiquidBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.Fluids;
import org.slf4j.Logger;
import renderer.seam.R2Abi;

/** Exact cold engine facts. No meshing, model, atlas or rendering work. */
public final class FluidStateFactsCapture {
    private static final Logger LOGGER = LogUtils.getLogger();
    // States whose fluid the seam has no facts for (a mod's fluid, or an
    // amount outside 1..8): they are sent dry, so that fluid is not drawn.
    private static long omittedStates;

    private FluidStateFactsCapture() {}

    /** The state's R2_FLUID_* facts; 0 when it holds no fluid or its fluid is omitted. */
    public static int capture(BlockState state) {
        var fluid = state.getFluidState();
        if (fluid.isEmpty()) return 0;
        var type = fluid.getType();
        int kind = type == Fluids.WATER ? R2Abi.FLUID_KIND_WATER : type == Fluids.LAVA ? R2Abi.FLUID_KIND_LAVA : 0;
        int amount = fluid.getAmount();
        if (kind == 0 || amount < 1 || amount > 8) {
            omittedStates++;
            if (Long.bitCount(omittedStates) == 1) {
                LOGGER.warn("RADSER2_FLUID_OMITTED states={} fluid={} amount={}",
                    omittedStates, BuiltInRegistries.FLUID.getKey(type), amount);
            }
            return 0;
        }
        return kind | (amount << R2Abi.FLUID_AMOUNT_SHIFT)
            | (fluid.isSource() ? R2Abi.FLUID_SOURCE : 0)
            | (fluid.isFalling() ? R2Abi.FLUID_FALLING : 0)
            | (state.getBlock() instanceof LiquidBlock ? R2Abi.FLUID_REPLACE_MODEL : 0);
    }
}
