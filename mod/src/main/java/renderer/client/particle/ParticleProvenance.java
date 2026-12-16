package renderer.client.particle;

import net.minecraft.core.particles.ParticleType;
import net.minecraft.world.level.block.state.BlockState;

/**
 * What a particle is and where native last saw it, kept on the particle itself
 * (ParticleProvenanceMixin: every Particle is one). A particle does not store
 * its type, so ParticleEngine tags it where it makes one; a particle made
 * directly in another's tick takes that one's type. A particle drawn with a
 * block's sprite (break debris, block markers) keeps the block state it was
 * made from.
 */
public interface ParticleProvenance {
    ParticleType<?> renderer$type();

    void renderer$setType(ParticleType<?> type);

    boolean renderer$weatherImpact();

    BlockState renderer$blockState();

    void renderer$setBlockState(BlockState state);

    // The particle's own getLightCoords (ParticleFrameExport reads it with the
    // world's light at the particle taken as 0).
    int renderer$lightCoords(float partialTick);

    // The last frame native kept the particle in, 0 for none, and its centre
    // there in world space.
    long renderer$sentFrame();

    double renderer$sentX();

    double renderer$sentY();

    double renderer$sentZ();

    void renderer$sent(long frame, double x, double y, double z);
}
