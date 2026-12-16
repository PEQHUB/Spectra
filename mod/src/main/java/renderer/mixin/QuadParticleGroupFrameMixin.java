package renderer.mixin;

import net.minecraft.client.Camera;
import net.minecraft.client.particle.QuadParticleGroup;
import net.minecraft.client.particle.SingleQuadParticle;
import net.minecraft.client.renderer.state.level.QuadParticleRenderState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.particle.ParticleFrameExport;

// Each particle vanilla extracts is one transaction of the frame's
// PARTICLE_FRAME packet, set here rather than in SingleQuadParticle.extract,
// which shriek and vibration particles override without calling. While the
// packet is filling, a particle whose extraction throws is left out and
// counted; otherwise vanilla's crash report gets the throw as before.
@Mixin(QuadParticleGroup.class)
public abstract class QuadParticleGroupFrameMixin {
    @Redirect(
        method = "extractRenderState",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/client/particle/SingleQuadParticle;extract(Lnet/minecraft/client/renderer/state/level/QuadParticleRenderState;Lnet/minecraft/client/Camera;F)V"))
    private void renderer$extractParticle(
        SingleQuadParticle particle,
        QuadParticleRenderState state,
        Camera camera,
        float partialTick) {
        if (!ParticleFrameExport.capturing()) {
            particle.extract(state, camera, partialTick);
            return;
        }
        ParticleFrameExport.beginParticle(particle, partialTick);
        try {
            particle.extract(state, camera, partialTick);
        } catch (Throwable thrown) {
            ParticleFrameExport.particleThrew();
        }
        ParticleFrameExport.endParticle();
    }
}
