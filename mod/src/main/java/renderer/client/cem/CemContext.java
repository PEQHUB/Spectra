package renderer.client.cem;

import net.minecraft.client.Minecraft;
import net.minecraft.client.model.animal.parrot.ParrotModel;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.entity.state.LivingEntityRenderState;
import net.minecraft.client.renderer.entity.state.ParrotRenderState;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.NeutralMob;
import net.minecraft.world.entity.Pose;
import net.minecraft.world.entity.TamableAnimal;
import net.minecraft.world.level.Level;

/**
 * The values animations read of the entity being drawn (OptiFineDoc
 * cem_animation.txt: render parameters, entity parameters), set before its
 * model's animations run. Angles OptiFine gives in degrees (head_yaw,
 * head_pitch) stay degrees; rot_x and rot_y are radians. Only the values a
 * model's animations read are worked out for it (load's reads): the world's
 * clock, the camera and an attribute lookup for every entity drawn were a
 * tenth of the animations' time (cavern, 2026-10-06).
 *
 * <p>Each thread that draws entities has its own (EntityFrameCollector); the
 * frame's time and counter are taken once a frame, for all of them.
 */
public final class CemContext {
    enum Name {
        LIMB_SWING, LIMB_SPEED, AGE, HEAD_PITCH, HEAD_YAW,
        PLAYER_POS_X, PLAYER_POS_Y, PLAYER_POS_Z, PLAYER_ROT_X, PLAYER_ROT_Y,
        FRAME_TIME, FRAME_COUNTER, DIMENSION, RULE_INDEX,
        HEALTH, HURT_TIME, DEATH_TIME, ANGER_TIME, ANGER_TIME_START, MAX_HEALTH,
        POS_X, POS_Y, POS_Z, ROT_X, ROT_Y, SWING_PROGRESS, ID,
        TIME, DAY_TIME, DAY_COUNT,
        IS_AGGRESSIVE, IS_ALIVE, IS_BURNING, IS_CHILD, IS_GLOWING, IS_HURT, IS_IN_HAND, IS_IN_ITEM_FRAME,
        IS_IN_GROUND, IS_IN_GUI, IS_IN_LAVA, IS_IN_WATER, IS_INVISIBLE, IS_ON_GROUND, IS_ON_HEAD,
        IS_ON_SHOULDER, IS_RIDDEN, IS_RIDING, IS_SITTING, IS_SNEAKING, IS_SPRINTING, IS_TAMED, IS_WET;

        final String key = name().toLowerCase(java.util.Locale.ROOT);
    }

    private static final long CAMERA = bits(Name.PLAYER_POS_X, Name.PLAYER_POS_Y, Name.PLAYER_POS_Z,
        Name.PLAYER_ROT_X, Name.PLAYER_ROT_Y);
    private static final long CLOCK = bits(Name.TIME, Name.DAY_TIME, Name.DAY_COUNT, Name.DIMENSION);
    // What only the entity says, 0 without it.
    private static final Name[] ENTITY_ONLY = {
        Name.HEALTH, Name.MAX_HEALTH, Name.HURT_TIME, Name.ANGER_TIME, Name.ANGER_TIME_START, Name.SWING_PROGRESS,
        Name.IS_AGGRESSIVE, Name.IS_GLOWING, Name.IS_HURT, Name.IS_IN_LAVA, Name.IS_RIDDEN, Name.IS_RIDING,
        Name.IS_SITTING, Name.IS_SNEAKING, Name.IS_SPRINTING, Name.IS_TAMED, Name.IS_WET};
    private static long lastFrameNanos;
    private static float frameTime;
    private static int frameCounter;

    final float[] values = new float[Name.values().length];

    // Once a frame, on the render thread, before any entity is drawn.
    static void beginFrame() {
        long now = System.nanoTime();
        float seconds = lastFrameNanos == 0 ? 0.0f : (now - lastFrameNanos) * 1.0e-9f;
        lastFrameNanos = now;
        frameCounter = (frameCounter + 1) % 27720;
        frameTime = Math.clamp(seconds, 0.0f, 1.0f);
    }

    // A set of names, as load's reads.
    static long bits(Name... names) {
        long bits = 0L;
        for (Name name : names) {
            bits |= 1L << name.ordinal();
        }
        return bits;
    }

    // reads: the names the model's animations read (bits); the others keep
    // what an earlier entity left, which nothing of this model reads.
    void load(EntityRenderState state, Entity entity, float partialTick, int ruleIndex, long reads) {
        LivingEntityRenderState living = state instanceof LivingEntityRenderState l ? l : null;
        set(Name.FRAME_TIME, frameTime);
        set(Name.FRAME_COUNTER, frameCounter);
        set(Name.LIMB_SWING, living != null ? living.walkAnimationPos : 0.0f);
        set(Name.LIMB_SPEED, living != null ? Math.min(living.walkAnimationSpeed, 1.0f) : 0.0f);
        set(Name.AGE, state.ageInTicks);
        set(Name.HEAD_YAW, living != null ? living.yRot : 0.0f);
        set(Name.HEAD_PITCH, living != null ? living.xRot : 0.0f);
        set(Name.POS_X, (float) state.x);
        set(Name.POS_Y, (float) state.y);
        set(Name.POS_Z, (float) state.z);
        set(Name.IS_CHILD, living != null && living.isBaby);
        set(Name.IS_IN_WATER, living != null && living.isInWater);
        set(Name.DEATH_TIME, living != null ? living.deathTime : 0.0f);
        set(Name.IS_INVISIBLE, state.isInvisible);
        set(Name.IS_BURNING, state.displayFireAnimation);
        set(Name.RULE_INDEX, ruleIndex);
        // A parrot on a player's shoulder is drawn from a state of its own
        // (ParrotOnShoulderLayer), with no entity behind it.
        set(Name.IS_ON_SHOULDER, state instanceof ParrotRenderState parrot && parrot.pose == ParrotModel.Pose.ON_SHOULDER);
        Minecraft client = Minecraft.getInstance();
        Entity camera = (reads & CAMERA) != 0 ? client.getCameraEntity() : null;
        if (camera != null) {
            set(Name.PLAYER_POS_X, (float) camera.getX());
            set(Name.PLAYER_POS_Y, (float) camera.getY());
            set(Name.PLAYER_POS_Z, (float) camera.getZ());
            set(Name.PLAYER_ROT_X, (float) Math.toRadians(camera.getXRot()));
            set(Name.PLAYER_ROT_Y, (float) Math.toRadians(camera.getYRot()));
        }
        if (client.level != null && (reads & CLOCK) != 0) {
            long time = client.level.getLevelData().getGameTime();
            long day = client.level.getOverworldClockTime();
            set(Name.TIME, (time % 27720L) + partialTick);
            set(Name.DAY_TIME, day % 24000L);
            set(Name.DAY_COUNT, day / 24000L);
            set(Name.DIMENSION, client.level.dimension() == Level.NETHER ? -1.0f
                : client.level.dimension() == Level.END ? 1.0f : 0.0f);
        }
        if (entity == null) {
            set(Name.ROT_X, 0.0f);
            set(Name.ROT_Y, living != null ? (float) Math.toRadians(living.bodyRot) : 0.0f);
            set(Name.ID, 0.0f);
            set(Name.IS_ALIVE, true);
            set(Name.IS_ON_GROUND, true);
            for (Name name : ENTITY_ONLY) {
                set(name, 0.0f);
            }
            return;
        }
        set(Name.ROT_X, (float) Math.toRadians(entity.getXRot()));
        set(Name.ROT_Y, (float) Math.toRadians(living != null ? living.bodyRot : entity.getYRot()));
        set(Name.ID, entity.getUUID().hashCode());
        set(Name.IS_ALIVE, entity.isAlive());
        set(Name.IS_ON_GROUND, entity.onGround());
        set(Name.IS_IN_LAVA, entity.isInLava());
        set(Name.IS_RIDING, entity.isPassenger());
        set(Name.IS_RIDDEN, entity.isVehicle());
        set(Name.IS_SNEAKING, entity.isCrouching());
        set(Name.IS_SPRINTING, entity.isSprinting());
        set(Name.IS_GLOWING, entity.isCurrentlyGlowing());
        set(Name.IS_WET, entity.isInWaterOrRain());
        if (entity instanceof LivingEntity livingEntity) {
            float hurt = livingEntity.hurtTime > 0 ? Math.max(livingEntity.hurtTime - partialTick, 0.0f) : 0.0f;
            set(Name.HEALTH, livingEntity.getHealth());
            if ((reads & bits(Name.MAX_HEALTH)) != 0) {
                set(Name.MAX_HEALTH, livingEntity.getMaxHealth());
            }
            set(Name.HURT_TIME, hurt);
            set(Name.IS_HURT, hurt > 0.0f);
            set(Name.SWING_PROGRESS, livingEntity.getSwingAnimation(partialTick));
        } else {
            set(Name.HEALTH, 0.0f);
            set(Name.MAX_HEALTH, 0.0f);
            set(Name.HURT_TIME, 0.0f);
            set(Name.IS_HURT, false);
            set(Name.SWING_PROGRESS, 0.0f);
        }
        set(Name.IS_AGGRESSIVE, entity instanceof Mob mob && mob.isAggressive());
        boolean tamed = entity instanceof TamableAnimal tamable && tamable.isTame();
        set(Name.IS_TAMED, tamed);
        set(Name.IS_SITTING, entity instanceof TamableAnimal tamable && tamable.isInSittingPose()
            || entity.getPose() == Pose.SITTING);
        float anger = 0.0f;
        if ((reads & bits(Name.ANGER_TIME)) != 0 && entity instanceof NeutralMob neutral && client.level != null) {
            long end = neutral.getPersistentAngerEndTime();
            anger = end > 0 ? Math.max(end - client.level.getLevelData().getGameTime(), 0L) : 0.0f;
        }
        set(Name.ANGER_TIME, anger);
        set(Name.ANGER_TIME_START, 0.0f);
    }

    private void set(Name name, float value) {
        values[name.ordinal()] = value;
    }

    private void set(Name name, boolean value) {
        values[name.ordinal()] = value ? 1.0f : 0.0f;
    }
}
