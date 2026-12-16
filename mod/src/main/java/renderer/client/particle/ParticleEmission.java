package renderer.client.particle;

import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;
import net.minecraft.core.particles.ParticleType;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.world.level.block.Block;
import renderer.client.nativebridge.RendererNative;

/**
 * How particles glow (GOAL.md G6), as data keyed by registry id. A particle
 * drawn with a block's sprite glows at the block's own light level, in the
 * black-body group native gives the block. Any other particle takes its type's
 * profile: the light level its texels glow at, its black-body group (1 flame,
 * 2 embers, 3 smelting hearth, 4 molten basalt, 5 lava cracks; 0 keeps the
 * texel's own colour), and whether the glow follows the light the particle
 * gives itself now, which vanilla ramps over its life.
 */
public final class ParticleEmission {
    record Profile(int level, int group, boolean ramp) {
    }

    static final Profile NONE = new Profile(0, 0, false);

    private static final Map<Identifier, Profile> BY_ID = new HashMap<>();
    private static final IdentityHashMap<ParticleType<?>, Profile> byType = new IdentityHashMap<>();
    private static final IdentityHashMap<Block, Integer> blockGroups = new IdentityHashMap<>();

    static {
        profile(14, 1, false, "flame", "small_flame");
        profile(10, 0, false, "soul_fire_flame");
        profile(14, 0, false, "copper_fire_flame");
        // Pointed dripstone's lava drips are the same lava as dripping_lava's.
        profile(15, 4, false, "lava", "dripping_lava", "falling_lava", "landing_lava",
            "dripping_dripstone_lava", "falling_dripstone_lava");
        profile(10, 0, false, "dripping_obsidian_tear", "falling_obsidian_tear", "landing_obsidian_tear");
        profile(11, 0, true, "portal", "reverse_portal");
        profile(15, 0, true, "enchant", "nautilus");
        profile(14, 0, false, "end_rod");
        profile(12, 0, false, "glow", "glow_squid_ink", "sculk_soul");
        profile(15, 0, false, "electric_spark", "firework", "flash");
        profile(10, 0, false, "wax_on", "wax_off", "scrape", "sculk_charge", "sculk_charge_pop", "soul");
        profile(14, 1, false, "trial_spawner_detection");
        profile(14, 0, false, "trial_spawner_detection_ominous");
        profile(12, 1, false, "explosion");
        // Vanilla draws these at block light 15 (their own getLightCoords in
        // 26.4): energy and sculk effects that give off light. The sweep
        // attack's arc and wind gusts, drawn the same way, are no light.
        profile(12, 0, false, "sonic_boom", "totem_of_undying", "ominous_spawning", "vault_connection");
        profile(10, 0, false, "trail", "shriek", "vibration");
        // A firefly's light fades in and out over its life.
        profile(15, 0, true, "firefly");
    }

    private ParticleEmission() {
    }

    private static void profile(int level, int group, boolean ramp, String... ids) {
        Profile profile = new Profile(level, group, ramp);
        for (String id : ids) {
            BY_ID.put(Identifier.withDefaultNamespace(id), profile);
        }
    }

    // NONE for a particle of no type, or of a type the table does not name.
    static Profile of(ParticleType<?> type) {
        if (type == null) {
            return NONE;
        }
        return byType.computeIfAbsent(type, known -> BY_ID.getOrDefault(BuiltInRegistries.PARTICLE_TYPE.getKey(known), NONE));
    }

    // Native is asked once per block. Also the group of a glowing block's
    // item in the camera's hand (EntityFrameHands).
    public static int blockGroup(Block block) {
        Integer group = blockGroups.get(block);
        if (group == null) {
            group = RendererNative.blockEmitterGroup(BuiltInRegistries.BLOCK.getKey(block).toString()) & 15;
            blockGroups.put(block, group);
        }
        return group;
    }
}
