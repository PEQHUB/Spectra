package renderer.mixin;

import com.llamalad7.mixinextras.injector.ModifyReturnValue;
import com.mojang.logging.LogUtils;
import java.util.concurrent.ForkJoinWorkerThread;
import net.minecraft.util.Util;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;

// Minecraft's background pool (Worker-Main-*) runs the integrated server's
// world generation on all cores but one. At normal priority it competes with
// the render thread and the native frame threads: while it generated terrain,
// frames that take 2 ms on the GPU took up to 65 ms to present. Below normal
// it still gets every core nothing else needs.
//
// Both thread factories are synthetic lambdas, renumbered by any edit of
// their method, so the hooks are optional (require = 0, full descriptors from
// 26.4-snapshot-4 javap): a lambda that moved leaves its threads at vanilla's
// priority instead of stopping the game. Mixin reports no such miss, so each
// hook logs once when it first runs; a missing RADSER2_SOFT_HOOK line is a
// missed hook (tools/mixin-check.py names it without a launch).
@Mixin(Util.class)
public abstract class UtilWorkerPriorityMixin {
    @Unique private static boolean renderer$workerHookLogged;
    @Unique private static boolean renderer$ioHookLogged;

    // The pool's thread factory; Java priority 3 is THREAD_PRIORITY_BELOW_NORMAL
    // on Windows.
    @ModifyReturnValue(
        method = "lambda$makeExecutor$0(Ljava/lang/String;Ljava/util/concurrent/atomic/AtomicInteger;Ljava/util/concurrent/ForkJoinPool;)Ljava/util/concurrent/ForkJoinWorkerThread;",
        at = @At("RETURN"), require = 0)
    private static ForkJoinWorkerThread renderer$belowNormal(ForkJoinWorkerThread worker) {
        worker.setPriority(Thread.NORM_PRIORITY - 2);
        if (!renderer$workerHookLogged) {
            renderer$workerHookLogged = true;
            LogUtils.getLogger().info("RADSER2_SOFT_HOOK worker-priority active");
        }
        return worker;
    }

    // The IO and download pools' thread factory sets no priority, so a new
    // thread takes its creator's: highest from the render thread, below normal
    // from a Worker-Main thread. They run at normal.
    @ModifyReturnValue(
        method = "lambda$makeIoExecutor$0(Ljava/lang/String;Ljava/util/concurrent/atomic/AtomicInteger;ZLjava/lang/Runnable;)Ljava/lang/Thread;",
        at = @At("RETURN"), require = 0)
    private static Thread renderer$normal(Thread thread) {
        thread.setPriority(Thread.NORM_PRIORITY);
        if (!renderer$ioHookLogged) {
            renderer$ioHookLogged = true;
            LogUtils.getLogger().info("RADSER2_SOFT_HOOK io-priority active");
        }
        return thread;
    }
}
