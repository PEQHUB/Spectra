package renderer.client.entity;

import net.minecraft.client.model.geom.ModelPart;

/**
 * A model part's children as an array (ModelPartEntityFrameMixin), made once
 * from its map, which neither vanilla nor custom models change after the part
 * is made (CemModels.rebuild makes a new part): EntityFrameCollector.part
 * walks every entity's tree every frame, and an iterator a level was most of
 * the render thread's garbage (owner's 11-06 run, 12 MB/s) and the allocation
 * stalls that held a worker 131 ms.
 */
public interface EntityFramePart {
    ModelPart[] renderer$childParts();
}
