package renderer.mixin;

import java.util.List;
import java.util.Map;
import net.minecraft.client.Camera;
import net.minecraft.client.particle.Particle;
import net.minecraft.client.particle.ParticleEngine;
import net.minecraft.client.particle.ParticleGroup;
import net.minecraft.client.particle.ParticleRenderType;
import net.minecraft.client.particle.QuadParticleGroup;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.state.level.ParticlesRenderState;
import net.minecraft.core.particles.ParticleOptions;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;
import renderer.client.RendererClient;
import renderer.client.entity.EntityFrameExport;
import renderer.client.particle.ParticleFrameExport;
import renderer.client.particle.ParticleProvenance;

// While the path tracer draws the world, vanilla's particle extraction fills
// the frame's PARTICLE_FRAME packet (ParticleFrameExport) with every particle,
// not only those in view: one behind the camera casts shadows and shows in
// reflections.
@Mixin(ParticleEngine.class)
public abstract class ParticleEngineFrameMixin {
    @Shadow @Final private static List<ParticleRenderType> RENDER_ORDER;
    @Shadow @Final private Map<ParticleRenderType, ParticleGroup<?>> particles;

    @ModifyVariable(method = "extract", at = @At("HEAD"), argsOnly = true)
    private Frustum renderer$extractInRange(Frustum frustum) {
        return RendererClient.hostCompositeActive() ? EntityFrameExport.UNBOUNDED_FRUSTUM : frustum;
    }

    @Inject(method = "extract", at = @At("HEAD"))
    private void renderer$beginParticleFrame(
        ParticlesRenderState state,
        Frustum frustum,
        Camera camera,
        float partialTick,
        CallbackInfo ci) {
        if (!RendererClient.hostCompositeActive()) {
            return;
        }
        // Item pickups and elder guardians are drawn as models, not quads.
        int models = 0;
        for (int i = 0; i < RENDER_ORDER.size(); i++) {
            ParticleGroup<?> group = particles.get(RENDER_ORDER.get(i));
            if (group != null && !(group instanceof QuadParticleGroup)) {
                models += group.size();
            }
        }
        ParticleFrameExport.beginExtraction(camera, models);
    }

    @Inject(method = "extract", at = @At("RETURN"))
    private void renderer$endParticleFrame(CallbackInfo ci) {
        ParticleFrameExport.endExtraction();
    }

    // A particle does not keep its type, whose registry id keys its emission.
    @Inject(method = "makeParticle", at = @At("RETURN"))
    private void renderer$keepType(
        ParticleOptions options,
        double x,
        double y,
        double z,
        double xd,
        double yd,
        double zd,
        CallbackInfoReturnable<Particle> cir) {
        if (cir.getReturnValue() instanceof ParticleProvenance made) {
            made.renderer$setType(options.getType());
        }
    }

    @ModifyVariable(method = "add", at = @At("HEAD"), argsOnly = true)
    private Particle renderer$adoptType(Particle particle) {
        ParticleFrameExport.adopt(particle);
        return particle;
    }
}
