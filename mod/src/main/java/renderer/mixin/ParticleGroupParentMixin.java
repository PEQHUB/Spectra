package renderer.mixin;

import net.minecraft.client.particle.Particle;
import net.minecraft.client.particle.ParticleGroup;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;
import renderer.client.particle.ParticleFrameExport;

// A particle made directly in another's tick, not by ParticleEngine from a
// type (a firework spark's trail), takes the type of the one that made it
// (ParticleFrameExport.adopt). A tick that throws still reaches vanilla's
// crash report.
@Mixin(ParticleGroup.class)
public abstract class ParticleGroupParentMixin {
    @Redirect(
        method = "tickParticle",
        at = @At(value = "INVOKE", target = "Lnet/minecraft/client/particle/Particle;tick()V"))
    private void renderer$tickAsParent(Particle particle) {
        ParticleFrameExport.ticking(particle);
        try {
            particle.tick();
        } finally {
            ParticleFrameExport.ticking(null);
        }
    }
}
