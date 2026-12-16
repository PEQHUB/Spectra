package renderer.client.frame;

// The ticks Minecraft's animated textures have stepped since the block atlas
// last loaded: TextureAtlas.cycleAnimationFrames, which Minecraft.runTick
// calls once a frame that runs at least one client tick while the level
// runs normally, advances every SpriteContents.AnimationState by one, and
// TextureAtlas.upload starts them over (renderer.mixin.TextureAtlasTicksMixin).
// Native plays its textures' tick tables at this count, so each frame shows
// what vanilla's atlas shows. Render thread only.
public final class TextureTicks {
    private static long ticks;
    private static boolean loaded;

    private TextureTicks() {}

    public static void restart() {
        ticks = 0;
        loaded = true;
    }

    public static void advance() {
        ++ticks;
    }

    // Whether the block atlas has loaded, so that the count means something.
    public static boolean known() {
        return loaded;
    }

    public static long ticks() {
        return ticks;
    }
}
