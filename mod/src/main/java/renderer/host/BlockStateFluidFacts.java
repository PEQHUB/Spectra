package renderer.host;
import renderer.seam.R2Abi;
/** Cold binary fluid observation validation, independent of Minecraft classes. */
public final class BlockStateFluidFacts {
    private BlockStateFluidFacts() {}
    public static boolean valid(int flags, int facts) {
        if ((flags & R2Abi.BLOCKSTATE_FLAG_FLUID) == 0) return facts == 0;
        if ((flags & R2Abi.BLOCKSTATE_FLAG_AIR) != 0 || (facts & ~R2Abi.FLUID_KNOWN_MASK) != 0) return false;
        int kind = facts & R2Abi.FLUID_KIND_MASK;
        int amount = (facts & R2Abi.FLUID_AMOUNT_MASK) >>> R2Abi.FLUID_AMOUNT_SHIFT;
        return (kind == R2Abi.FLUID_KIND_WATER || kind == R2Abi.FLUID_KIND_LAVA)
            && amount >= 1 && amount <= 8 && ((facts & R2Abi.FLUID_SOURCE) == 0 || amount == 8);
    }
}
