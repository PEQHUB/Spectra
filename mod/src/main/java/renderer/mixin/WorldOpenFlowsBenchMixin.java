package renderer.mixin;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import net.minecraft.client.gui.screens.worldselection.WorldOpenFlows;
import net.minecraft.world.level.storage.LevelSummary;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import renderer.client.bench.Bench;

// A bench opens a copy of a template world, and each snapshot port makes the
// templates older than the game. 26.4-snapshot-5 javap: without a backup
// question, openWorldCheckVersionCompatibility calls upgradeAndOpenWorld,
// vanilla's own upgrade. Only bench runs skip the question, and only for an
// upgrade to a snapshot; a downgrade or required file fixing still asks.
@Mixin(WorldOpenFlows.class)
public abstract class WorldOpenFlowsBenchMixin {
    @WrapOperation(method = "openWorldCheckVersionCompatibility",
        at = @At(value = "INVOKE", target = "Lnet/minecraft/world/level/storage/LevelSummary$BackupStatus;shouldBackup()Z"))
    private boolean renderer$benchUpgradesWithoutBackup(LevelSummary.BackupStatus status, Operation<Boolean> original) {
        if (status == LevelSummary.BackupStatus.UPGRADE_TO_SNAPSHOT && Bench.requested()) return false;
        return original.call(status);
    }
}
