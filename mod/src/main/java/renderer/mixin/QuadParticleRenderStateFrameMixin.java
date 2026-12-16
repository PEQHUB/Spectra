package renderer.mixin;

import net.minecraft.client.particle.SingleQuadParticle;
import net.minecraft.client.renderer.state.level.QuadParticleRenderState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import renderer.client.particle.ParticleFrameExport;

// Every quad vanilla extracts goes into the frame's PARTICLE_FRAME packet too.
// ModifyVariable takes add's arguments after the layer it hands back unchanged,
// with no CallbackInfo per quad.
@Mixin(QuadParticleRenderState.class)
public abstract class QuadParticleRenderStateFrameMixin {
    @ModifyVariable(method = "add", at = @At("HEAD"), argsOnly = true)
    private SingleQuadParticle.Layer renderer$captureQuad(
        SingleQuadParticle.Layer unchanged,
        SingleQuadParticle.Layer layer,
        float x,
        float y,
        float z,
        float qx,
        float qy,
        float qz,
        float qw,
        float scale,
        float u0,
        float u1,
        float v0,
        float v1,
        int color,
        int light) {
        ParticleFrameExport.quad(layer, x, y, z, qx, qy, qz, qw, scale, u0, u1, v0, v1, color, light);
        return unchanged;
    }
}
