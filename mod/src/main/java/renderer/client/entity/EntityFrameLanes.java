package renderer.client.entity;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.LockSupport;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.entity.BatRenderer;
import net.minecraft.client.renderer.entity.BoggedRenderer;
import net.minecraft.client.renderer.entity.CaveSpiderRenderer;
import net.minecraft.client.renderer.entity.ChickenRenderer;
import net.minecraft.client.renderer.entity.CodRenderer;
import net.minecraft.client.renderer.entity.CowRenderer;
import net.minecraft.client.renderer.entity.CreeperRenderer;
import net.minecraft.client.renderer.entity.DrownedRenderer;
import net.minecraft.client.renderer.entity.EndermanRenderer;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.entity.EntityRenderer;
import net.minecraft.client.renderer.entity.GlowSquidRenderer;
import net.minecraft.client.renderer.entity.HorseRenderer;
import net.minecraft.client.renderer.entity.HuskRenderer;
import net.minecraft.client.renderer.entity.LivingEntityRenderer;
import net.minecraft.client.renderer.entity.PigRenderer;
import net.minecraft.client.renderer.entity.PufferfishRenderer;
import net.minecraft.client.renderer.entity.SalmonRenderer;
import net.minecraft.client.renderer.entity.SheepRenderer;
import net.minecraft.client.renderer.entity.SkeletonRenderer;
import net.minecraft.client.renderer.entity.SpiderRenderer;
import net.minecraft.client.renderer.entity.SquidRenderer;
import net.minecraft.client.renderer.entity.StrayRenderer;
import net.minecraft.client.renderer.entity.TropicalFishRenderer;
import net.minecraft.client.renderer.entity.WitherSkeletonRenderer;
import net.minecraft.client.renderer.entity.ZombieRenderer;
import net.minecraft.client.renderer.entity.layers.CarriedBlockLayer;
import net.minecraft.client.renderer.entity.layers.CreeperPowerLayer;
import net.minecraft.client.renderer.entity.layers.CustomHeadLayer;
import net.minecraft.client.renderer.entity.layers.DrownedOuterLayer;
import net.minecraft.client.renderer.entity.layers.EnderEyesLayer;
import net.minecraft.client.renderer.entity.layers.HorseMarkingLayer;
import net.minecraft.client.renderer.entity.layers.HumanoidArmorLayer;
import net.minecraft.client.renderer.entity.layers.ItemInHandLayer;
import net.minecraft.client.renderer.entity.layers.SheepWoolLayer;
import net.minecraft.client.renderer.entity.layers.SheepWoolUndercoatLayer;
import net.minecraft.client.renderer.entity.layers.SimpleEquipmentLayer;
import net.minecraft.client.renderer.entity.layers.SkeletonClothingLayer;
import net.minecraft.client.renderer.entity.layers.SpiderEyesLayer;
import net.minecraft.client.renderer.entity.layers.TropicalFishPatternLayer;
import net.minecraft.client.renderer.entity.layers.WingsLayer;
import net.minecraft.client.renderer.entity.state.CreeperRenderState;
import net.minecraft.client.renderer.entity.state.EndermanRenderState;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.entity.state.EquineRenderState;
import net.minecraft.client.renderer.entity.state.HumanoidRenderState;
import net.minecraft.client.renderer.entity.state.PigRenderState;
import net.minecraft.client.renderer.item.ItemStackRenderState;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.world.item.ItemStack;
import renderer.client.RendererClient;
import renderer.client.cem.CemEntityHolder;
import renderer.mixin.ItemStackLayerRenderStateAccessor;
import renderer.mixin.ItemStackRenderStateLayersAccessor;
import renderer.mixin.LivingEntityRendererLayersAccessor;

/**
 * A frame's entities drawn on the render thread and on worker threads, each
 * into its lane (EntityFrameLane), and merged into the packet in the frame's
 * entity order (EntityFramePacket.merge), so the packet is the one drawing
 * them one after another would make.
 *
 * <p>A renderer poses its models in place: its selected model, the models'
 * parts, their custom animations and scratch, and the entity's animation
 * variables carry from one entity to the next. So every entity of one
 * renderer is drawn in frame order, on one thread at a time: its lane's, then
 * for those a full lane did not reach, the render thread's at the merge. A
 * renderer's entities may go to a worker only where everything they reach
 * was read for it (2026-10-07): the cow, chicken, sheep (with its two wool
 * layers), pig and horse renderers with exactly their own layers, a pig
 * without a saddle and a horse without saddle or armour (whose layers then
 * draw nothing), and an entity behind the state. These reach their own
 * models, metadata-only RenderType factories (concurrent maps), the extracted
 * states, reads of their entities and the level, which nothing writes while
 * entities are drawn, and the custom model and random texture tables, which
 * allow it. Since 2026-11-06 the zombies, skeletons, spiders, creepers,
 * endermen, fish, bats and squid go too, each drawn as it was read
 * (audited, drawnAlike): in the owner's 11-06 run the render thread drew
 * them itself, about 6 ms a frame, and the 20 Hz client tick on top of that
 * made the frames' zipper. Every other entity is drawn on the render thread,
 * as before. A renderer is drawn there too until one frame has measured it.
 *
 * <p>Renderers are given to lanes, costliest first, each to the lane with
 * the least work so far, the render thread's own entities counted first; a
 * renderer's cost is its entities times its measured time per entity.
 * random() without a seed in a custom animation draws from the drawing
 * thread's generator, which is no less random.
 *
 * <p>An entity that throws is left out and counted, on any thread, and never
 * drawn again in the frame: its animations ran, and would run twice. A worker
 * that fails outside its entities fails the frame, which then sends no
 * packet; from then on, as when a worker cannot be started, every entity is
 * drawn on the render thread.
 */
final class EntityFrameLanes {
    private static final int WORKERS = Math.clamp(Integer.getInteger("radser2.entityWorkers", 2), 0, 7);
    // A renderer not yet measured, per entity.
    private static final double UNMEASURED_NANOS = 20_000.0;
    // Less work than this for the workers and the render thread draws it all:
    // waking them costs about as much.
    private static final double MIN_WORKER_NANOS = 100_000.0;
    // How long a woken thread spins for its work before it sleeps again.
    private static final long SPIN_NANOS = 200_000L;
    private static final Comparator<Owner> COSTLIEST_FIRST = (a, b) -> Double.compare(b.cost, a.cost);

    // The entities of one renderer: whether it may be drawn on a worker, its
    // measured time per entity, and its share of the frame.
    private static final class Owner {
        final boolean audited;
        double nanos = -1.0;
        long frame;
        int entities;
        boolean renderThread;
        int lane;
        double cost;
        long frameNanos;
        int frameDrawn;

        Owner(boolean audited) {
            this.audited = audited;
        }
    }

    private final EntityFrameLane[] lanes = new EntityFrameLane[1 + WORKERS];
    private final Thread[] threads = new Thread[1 + WORKERS];
    private final Thread renderThread = Thread.currentThread();
    private final AtomicInteger running = new AtomicInteger();
    private volatile boolean renderThreadWaiting;
    private boolean workersFailed;
    private boolean workersUsed;

    // Renderers are made again at a resource reload; the old ones go.
    private final WeakHashMap<EntityRenderer<?, ?>, Owner> owners = new WeakHashMap<>();
    private final List<Owner> frameOwners = new ArrayList<>();
    private final List<Owner> workerOwners = new ArrayList<>();
    private final double[] load = new double[1 + WORKERS];
    private final int[] cursor = new int[1 + WORKERS];
    private Owner[] stateOwner = new Owner[256];
    // The frame's entities nearest the camera first: each a key of its
    // squared distance's float bits over its index. The lanes draw and the
    // merge takes them in this order, so the packet's caps leave out the
    // farthest.
    private long[] order = new long[256];
    private long frame;

    // The frame being drawn, for the workers.
    private List<EntityRenderState> states;
    private CameraRenderState camera;
    private EntityRenderDispatcher dispatcher;
    private int originX;
    private int originY;
    private int originZ;

    EntityFrameLanes() {
        for (int k = 0; k < lanes.length; k++) {
            lanes[k] = new EntityFrameLane();
        }
        try {
            for (int k = 1; k < lanes.length; k++) {
                EntityFrameLane lane = lanes[k];
                Thread thread = new Thread(() -> work(lane), "radser2-entity-export-" + k);
                thread.setDaemon(true);
                thread.setPriority(Thread.MAX_PRIORITY);
                threads[k] = thread;
                thread.start();
            }
        } catch (Throwable failure) {
            // Those started sleep for good.
            workersFailed("Entity export workers could not be started", failure);
        }
    }

    private void workersFailed(String message, Throwable failure) {
        if (!workersFailed) {
            workersFailed = true;
            RendererClient.LOGGER.error(message + "; entities are drawn on the render thread from now on", failure);
        }
    }

    // Ahead of the frame, so that workers are awake when their work comes.
    void wake() {
        if (workersUsed) {
            for (int k = 1; k < lanes.length; k++) {
                if (lanes[k].sleeping) {
                    LockSupport.unpark(threads[k]);
                }
            }
        }
    }

    // Gives each of the frame's entities a lane.
    void plan(List<EntityRenderState> states, EntityRenderDispatcher dispatcher, CameraRenderState camera) {
        frame++;
        int count = states.size();
        if (stateOwner.length < count) {
            stateOwner = new Owner[Math.max(count, stateOwner.length * 2)];
            order = new long[stateOwner.length];
        }
        for (int i = 0; i < count; i++) {
            EntityRenderState state = states.get(i);
            double dx = state.x - camera.pos.x;
            double dy = state.y - camera.pos.y;
            double dz = state.z - camera.pos.z;
            // A non-negative float orders as its bits do.
            order[i] = (long) Float.floatToIntBits((float) (dx * dx + dy * dy + dz * dz)) << 32 | i;
        }
        Arrays.sort(order, 0, count);
        for (EntityFrameLane lane : lanes) {
            lane.beginFrame();
        }
        Minecraft client = Minecraft.getInstance();
        // Animations read the camera and the level's clock as they are when
        // drawn; without them a value is the last entity's, on its thread.
        boolean workers = !workersFailed && lanes.length > 1 && client.level != null
            && client.getCameraEntity() != null;
        frameOwners.clear();
        for (int i = 0; i < count; i++) {
            EntityRenderState state = states.get(i);
            Owner owner = owner(dispatcher, state);
            stateOwner[i] = owner;
            if (owner == null) {
                continue;
            }
            if (owner.frame != frame) {
                owner.frame = frame;
                owner.entities = 0;
                owner.lane = 0;
                owner.renderThread = !workers || !owner.audited || owner.nanos < 0.0;
                frameOwners.add(owner);
            }
            owner.entities++;
            if (!owner.renderThread && !drawnAlike(state)) {
                owner.renderThread = true;
            }
        }
        Arrays.fill(load, 0.0);
        workerOwners.clear();
        double workerCost = 0.0;
        for (Owner owner : frameOwners) {
            owner.cost = owner.entities * (owner.nanos < 0.0 ? UNMEASURED_NANOS : owner.nanos);
            if (owner.renderThread) {
                load[0] += owner.cost;
            } else {
                workerOwners.add(owner);
                workerCost += owner.cost;
            }
        }
        workersUsed = false;
        if (workerCost >= MIN_WORKER_NANOS) {
            workerOwners.sort(COSTLIEST_FIRST);
            for (Owner owner : workerOwners) {
                int least = 0;
                for (int k = 1; k < load.length; k++) {
                    if (load[k] < load[least]) {
                        least = k;
                    }
                }
                owner.lane = least;
                load[least] += owner.cost;
                workersUsed |= least != 0;
            }
        }
        for (int j = 0; j < count; j++) {
            int i = (int) order[j];
            Owner owner = stateOwner[i];
            lanes[owner == null ? 0 : owner.lane].assign(i);
        }
    }

    // Draws the frame's entities: the workers' shares on the workers, the
    // render thread's here; returns once every lane is done.
    void run(
        List<EntityRenderState> states,
        CameraRenderState camera,
        EntityRenderDispatcher dispatcher,
        int originX,
        int originY,
        int originZ) {
        this.states = states;
        this.camera = camera;
        this.dispatcher = dispatcher;
        this.originX = originX;
        this.originY = originY;
        this.originZ = originZ;
        for (EntityFrameLane lane : lanes) {
            lane.collector.beginFrame(
                (float) (originX - camera.pos.x), (float) (originY - camera.pos.y), (float) (originZ - camera.pos.z));
        }
        int posted = 0;
        for (int k = 1; k < lanes.length; k++) {
            posted += lanes[k].workCount > 0 ? 1 : 0;
        }
        running.set(posted);
        for (int k = 1; k < lanes.length; k++) {
            if (lanes[k].workCount > 0) {
                lanes[k].job++;
                if (lanes[k].sleeping) {
                    LockSupport.unpark(threads[k]);
                }
            }
        }
        try {
            lanes[0].run(states, camera, dispatcher, originX, originY, originZ);
        } finally {
            awaitWorkers();
            for (int k = 1; k < lanes.length; k++) {
                if (lanes[k].failure != null) {
                    workersFailed("Entity export worker failed", lanes[k].failure);
                }
            }
        }
    }

    // The lanes' records into the packet, nearest entity first, each entity a
    // full lane did not reach drawn here when its turn comes; false, with
    // nothing merged, when a worker failed.
    boolean merge(EntityFramePacket packet, int count) {
        try {
            for (int k = 1; k < lanes.length; k++) {
                if (lanes[k].failure != null) {
                    return false;
                }
            }
            Arrays.fill(cursor, 0);
            for (int j = 0; j < count; j++) {
                int i = (int) order[j];
                Owner owner = stateOwner[i];
                int k = owner == null ? 0 : owner.lane;
                EntityFrameLane lane = lanes[k];
                EntityRenderState state = states.get(i);
                if (cursor[k] < lane.planned) {
                    packet.merge(lane, cursor[k]++, state);
                    continue;
                }
                int record = lane.recordCount;
                lane.draw(state, camera, dispatcher, originX, originY, originZ, System.nanoTime());
                if (!packet.merge(lane, record, state)) {
                    lane.dropLast();
                }
            }
            measure();
            return true;
        } finally {
            this.states = null;
            this.camera = null;
            this.dispatcher = null;
        }
    }

    // The frame's block entities, nearest first, after its entities, on the render thread:
    // nothing their renderers reach was read for workers, and a cap leaves them out first.
    void drawBlockEntities(
        EntityFramePacket packet,
        List<BlockEntityRenderState> states,
        BlockEntityRenderDispatcher dispatcher,
        CameraRenderState camera,
        int originX,
        int originY,
        int originZ) {
        int count = states.size();
        if (order.length < count) {
            order = new long[count];
        }
        for (int i = 0; i < count; i++) {
            net.minecraft.core.BlockPos at = states.get(i).blockPos;
            double dx = at.getX() + 0.5 - camera.pos.x;
            double dy = at.getY() + 0.5 - camera.pos.y;
            double dz = at.getZ() + 0.5 - camera.pos.z;
            order[i] = (long) Float.floatToIntBits((float) (dx * dx + dy * dy + dz * dz)) << 32 | i;
        }
        Arrays.sort(order, 0, count);
        EntityFrameLane lane = lanes[0];
        for (int j = 0; j < count; j++) {
            BlockEntityRenderState state = states.get((int) order[j]);
            int record = lane.recordCount;
            lane.drawBlockEntity(state, camera, dispatcher, originX, originY, originZ);
            if (!packet.mergeBlockEntity(lane, record, state.blockPos)) {
                lane.dropLast();
            }
        }
    }

    // The camera's hands, lane 0's records after the entities (EntityFrameHands).
    void drawHands(
        EntityFramePacket packet,
        net.minecraft.client.renderer.state.level.LevelRenderState level,
        CameraRenderState camera,
        int originX,
        int originY,
        int originZ) {
        EntityFrameHands.draw(lanes[0], packet, level, camera, originX, originY, originZ);
    }

    boolean hasVanillaSubmits() {
        for (EntityFrameLane lane : lanes) {
            if (lane.collector.hasVanillaSubmits()) {
                return true;
            }
        }
        return EntityFrameHands.isTraced() && lanes[0].collector.hasHandVanillaSubmits();
    }

    List<SubmitNodeStorage> takeVanillaSubmits() {
        List<SubmitNodeStorage> storages = new ArrayList<>(lanes.length + 1);
        for (EntityFrameLane lane : lanes) {
            SubmitNodeStorage storage = lane.collector.takeVanillaSubmits();
            if (storage != null) {
                storages.add(storage);
            }
        }
        if (EntityFrameHands.isTraced()) {
            SubmitNodeStorage hand = lanes[0].collector.takeHandVanillaSubmits();
            if (hand != null) {
                storages.add(hand);
            }
        } else {
            lanes[0].collector.discardHandVanillaSubmits();
        }
        return storages;
    }

    List<SubmitNodeStorage> takeOutlineSubmits() {
        List<SubmitNodeStorage> storages = new ArrayList<>(lanes.length);
        for (EntityFrameLane lane : lanes) {
            SubmitNodeStorage storage = lane.collector.takeOutlineSubmits();
            if (storage != null) {
                storages.add(storage);
            }
        }
        return storages;
    }

    // Each renderer's time per entity, from the records of the lanes' work.
    private void measure() {
        for (EntityFrameLane lane : lanes) {
            for (int r = 0; r < lane.planned; r++) {
                Owner owner = stateOwner[lane.work[r]];
                if (owner != null) {
                    owner.frameNanos += lane.recordNanos[r];
                    owner.frameDrawn++;
                }
            }
        }
        for (Owner owner : frameOwners) {
            if (owner.frameDrawn > 0) {
                double mean = (double) owner.frameNanos / owner.frameDrawn;
                owner.nanos = owner.nanos < 0.0 ? mean : owner.nanos + (mean - owner.nanos) * 0.25;
                owner.frameNanos = 0L;
                owner.frameDrawn = 0;
            }
        }
    }

    private Owner owner(EntityRenderDispatcher dispatcher, EntityRenderState state) {
        EntityRenderer<?, ?> renderer;
        try {
            renderer = dispatcher.getRenderer(state);
        } catch (RuntimeException failure) {
            // Drawn on the render thread, where it throws again and is counted.
            return null;
        }
        if (renderer == null) {
            return null;
        }
        Owner owner = owners.get(renderer);
        if (owner == null) {
            owner = new Owner(audited(renderer));
            owners.put(renderer, owner);
        }
        return owner;
    }

    // The renderers whose drawing was read for workers, with only their own
    // layers: the farm animals (2026-10-07), and the night's mobs and the
    // fish (2026-11-06), which drew half of the render thread's entities in
    // the owner's 11-06 run. The humanoids' layers draw nothing for a mob
    // without armour or a head item (HumanoidArmorLayer, CustomHeadLayer,
    // WingsLayer); their held items draw from the quads extracted for them
    // (ItemInHandLayer); the eyes, clothing and outer layers draw their own
    // models with fixed render types; a creeper's swirl only when powered and
    // an enderman's block only when it carries one. An enderman's renderer
    // shakes it with its own random, drawn on one thread at a time as its
    // models are. Villagers stay on the render thread: their profession layer
    // fills a plain map from the packs the first time it meets a type.
    private static boolean audited(EntityRenderer<?, ?> renderer) {
        Class<?> type = renderer.getClass();
        if (!(renderer instanceof LivingEntityRenderer<?, ?, ?>)) {
            return false;
        }
        List<?> layers = ((LivingEntityRendererLayersAccessor) renderer).renderer$layers();
        if (type == CowRenderer.class || type == ChickenRenderer.class || type == SalmonRenderer.class
            || type == CodRenderer.class || type == PufferfishRenderer.class || type == BatRenderer.class
            || type == SquidRenderer.class || type == GlowSquidRenderer.class) {
            return layers.isEmpty();
        }
        if (type == SheepRenderer.class) {
            return layers(layers, SheepWoolUndercoatLayer.class, SheepWoolLayer.class);
        }
        if (type == PigRenderer.class) {
            return layers(layers, SimpleEquipmentLayer.class);
        }
        if (type == HorseRenderer.class) {
            return layers(layers, HorseMarkingLayer.class, SimpleEquipmentLayer.class, SimpleEquipmentLayer.class);
        }
        if (type == TropicalFishRenderer.class) {
            return layers(layers, TropicalFishPatternLayer.class);
        }
        if (type == ZombieRenderer.class || type == HuskRenderer.class || type == SkeletonRenderer.class
            || type == WitherSkeletonRenderer.class) {
            return layers(layers, CustomHeadLayer.class, WingsLayer.class, ItemInHandLayer.class,
                HumanoidArmorLayer.class);
        }
        if (type == DrownedRenderer.class) {
            return layers(layers, CustomHeadLayer.class, WingsLayer.class, ItemInHandLayer.class,
                HumanoidArmorLayer.class, DrownedOuterLayer.class);
        }
        if (type == StrayRenderer.class || type == BoggedRenderer.class) {
            return layers(layers, CustomHeadLayer.class, WingsLayer.class, ItemInHandLayer.class,
                HumanoidArmorLayer.class, SkeletonClothingLayer.class);
        }
        if (type == SpiderRenderer.class || type == CaveSpiderRenderer.class) {
            return layers(layers, SpiderEyesLayer.class);
        }
        if (type == CreeperRenderer.class) {
            return layers(layers, CreeperPowerLayer.class);
        }
        if (type == EndermanRenderer.class) {
            return layers(layers, EnderEyesLayer.class, CarriedBlockLayer.class);
        }
        return false;
    }

    private static boolean layers(List<?> layers, Class<?>... types) {
        if (layers.size() != types.length) {
            return false;
        }
        for (int i = 0; i < types.length; i++) {
            if (layers.get(i).getClass() != types[i]) {
                return false;
            }
        }
        return true;
    }

    // An entity of an audited renderer drawn the way that was read: with its
    // entity; no saddle or armour, which reach the shared equipment renderer
    // and its textures; no head item, which may be a skull or a player's
    // head; held items without a special renderer, whose model every entity
    // holding the item shares; a creeper unpowered, an enderman carrying
    // nothing.
    private static boolean drawnAlike(EntityRenderState state) {
        if (((CemEntityHolder) state).renderer$cemEntity() == null) {
            return false;
        }
        if (state instanceof PigRenderState pig) {
            return bare(pig.saddle);
        }
        if (state instanceof EquineRenderState horse) {
            return bare(horse.saddle) && bare(horse.bodyArmorItem);
        }
        if (state instanceof HumanoidRenderState humanoid) {
            return bare(humanoid.headEquipment) && bare(humanoid.chestEquipment) && bare(humanoid.legsEquipment)
                && bare(humanoid.feetEquipment) && humanoid.headItem.isEmpty() && humanoid.wornHeadType == null
                && plainItem(humanoid.rightHandItemState) && plainItem(humanoid.leftHandItemState);
        }
        if (state instanceof CreeperRenderState creeper) {
            return !creeper.isPowered;
        }
        if (state instanceof EndermanRenderState enderman) {
            return enderman.carriedBlock.isEmpty();
        }
        return true;
    }

    private static boolean bare(ItemStack worn) {
        return worn != null && worn.isEmpty();
    }

    // An item drawn from its baked quads alone.
    private static boolean plainItem(ItemStackRenderState item) {
        ItemStackRenderStateLayersAccessor held = (ItemStackRenderStateLayersAccessor) item;
        ItemStackRenderState.LayerRenderState[] layers = held.renderer$layers();
        int count = Math.min(held.renderer$activeLayerCount(), layers.length);
        for (int i = 0; i < count; i++) {
            if (((ItemStackLayerRenderStateAccessor) (Object) layers[i]).renderer$specialRenderer() != null) {
                return false;
            }
        }
        return true;
    }

    private void awaitWorkers() {
        long until = System.nanoTime() + SPIN_NANOS;
        while (running.get() != 0) {
            if (System.nanoTime() < until) {
                Thread.onSpinWait();
                continue;
            }
            renderThreadWaiting = true;
            if (running.get() != 0) {
                LockSupport.park(this);
            }
            renderThreadWaiting = false;
        }
    }

    // A worker: sleeps after its share; woken, spins a while for the next.
    private void work(EntityFrameLane lane) {
        int done = 0;
        while (true) {
            int job;
            long until = 0L;
            while ((job = lane.job) == done) {
                if (System.nanoTime() < until) {
                    Thread.onSpinWait();
                    continue;
                }
                lane.sleeping = true;
                if (lane.job == done) {
                    LockSupport.park(this);
                }
                lane.sleeping = false;
                until = System.nanoTime() + SPIN_NANOS;
            }
            done = job;
            try {
                lane.run(states, camera, dispatcher, originX, originY, originZ);
            } catch (Throwable failure) {
                lane.failure = failure;
            } finally {
                if (running.decrementAndGet() == 0 && renderThreadWaiting) {
                    LockSupport.unpark(renderThread);
                }
            }
        }
    }
}
