package renderer.mixin;

import com.llamalad7.mixinextras.injector.ModifyReturnValue;
import net.minecraft.client.particle.Particle;
import net.minecraft.core.particles.ParticleType;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import renderer.client.particle.ParticleFrameExport;
import renderer.client.particle.ParticleProvenance;

// Every particle carries its ParticleProvenance.
@Mixin(Particle.class)
public abstract class ParticleProvenanceMixin implements ParticleProvenance {
    @Unique private ParticleType<?> renderer$type;
    @Unique private BlockState renderer$blockState;
    @Unique private boolean renderer$weatherImpact;
    @Unique private long renderer$sentFrame;
    @Unique private double renderer$sentX;
    @Unique private double renderer$sentY;
    @Unique private double renderer$sentZ;

    @Shadow protected abstract int getLightCoords(float partialTick);

    // The world's light at the particle, which the particles that glow by
    // themselves add their own to (LightCoordsUtil.withBlock,
    // addSmoothBlockEmission); 0 while ParticleFrameExport reads that own
    // light alone.
    @ModifyReturnValue(method = "getLightCoords", at = @At("RETURN"))
    private int renderer$worldLight(int light) {
        return ParticleFrameExport.ownLightOnly() ? 0 : light;
    }

    @Override
    public ParticleType<?> renderer$type() {
        return renderer$type;
    }

    @Override
    public void renderer$setType(ParticleType<?> type) {
        renderer$type = type;
        renderer$weatherImpact = ParticleFrameExport.weatherImpact && type == net.minecraft.core.particles.ParticleTypes.RAIN;
    }

    @Override
    public boolean renderer$weatherImpact() {
        return renderer$weatherImpact;
    }

    @Override
    public BlockState renderer$blockState() {
        return renderer$blockState;
    }

    @Override
    public void renderer$setBlockState(BlockState state) {
        renderer$blockState = state;
    }

    @Override
    public int renderer$lightCoords(float partialTick) {
        return getLightCoords(partialTick);
    }

    @Override
    public long renderer$sentFrame() {
        return renderer$sentFrame;
    }

    @Override
    public double renderer$sentX() {
        return renderer$sentX;
    }

    @Override
    public double renderer$sentY() {
        return renderer$sentY;
    }

    @Override
    public double renderer$sentZ() {
        return renderer$sentZ;
    }

    @Override
    public void renderer$sent(long frame, double x, double y, double z) {
        renderer$sentFrame = frame;
        renderer$sentX = x;
        renderer$sentY = y;
        renderer$sentZ = z;
    }
}
