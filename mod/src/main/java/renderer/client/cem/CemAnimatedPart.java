package renderer.client.cem;

/**
 * A model's root part, carrying the custom entity model animations baked
 * with it (renderer.mixin.ModelPartCemMixin): they live and go with the
 * model, so no registry holds old models past a reload.
 */
public interface CemAnimatedPart {
    Object renderer$cemAnimation();

    void renderer$setCemAnimation(Object animation);
}
