package renderer.client;

import com.mojang.blaze3d.platform.NativeImage;
import java.io.IOException;
import java.io.InputStream;
import java.util.Collection;
import java.util.Optional;
import java.util.Properties;
import java.util.Set;
import java.util.function.Predicate;
import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.atlas.SpriteResourceLoader;
import net.minecraft.client.resources.metadata.animation.AnimationMetadataSection;
import net.minecraft.client.resources.metadata.animation.FrameSize;
import net.minecraft.client.resources.metadata.texture.TextureMetadataSection;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.metadata.MetadataSectionType;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.server.packs.resources.ResourceMetadata;
import renderer.mixin.SpriteContentsAccessor;

/**
 * What Minecraft's own atlases hold while Spectra draws the world. Spectra reads every pack's
 * textures itself (native texture/texture_loader.h), so vanilla's atlases feed only what vanilla
 * still draws: the GUI's icons and, over the trace, the breaking overlay, flames and what else
 * VanillaOverPass lists. When vanilla draws the world (Spectra off or stopped,
 * RendererClient.drawsWorld) its block and item atlases are vanilla's own, at the pack's size and
 * padded. Built as vanilla builds them, they held a 32x PBR pack's 19 MiB of block
 * textures in a 16384x8192 block atlas (512 MiB at its first level): around every sprite a
 * padding of (1 << mip levels) texels, more with anisotropic filtering (64 with 4 levels and 8x),
 * and every material map the pack has, which vanilla never reads. A 512x PBR pack's would not
 * fit in the largest texture a GPU allows.
 * <ul>
 * <li>A pack's material maps (LabPBR "_n", "_s", and the emissive suffix its
 *     optifine/emissive.properties declares) stay out of every atlas: those of a sprite the same
 *     atlas holds, so a texture whose name merely ends so (particle/sga_n) stays.</li>
 * <li>A block or item sprite is at most {@link #MAX_SIDE} texels a side, halved until it is.</li>
 * <li>The block and item atlases put no padding between sprites, as vanilla did before 26.4.</li>
 * </ul>
 */
public final class VanillaAtlases {
    // A block's or item's icon at the largest GUI scale a 3840x2160 window
    // allows (9) is 144 pixels wide; 128 texels show it as sharp as more do.
    static final int MAX_SIDE = 128;

    private static final Identifier EMISSIVE_PROPERTIES =
        Identifier.withDefaultNamespace("optifine/emissive.properties");

    // sRGB to linear light, per 8-bit value.
    private static final float[] LINEAR = new float[256];

    static {
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            LINEAR[i] = (float) (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
        }
    }

    private VanillaAtlases() {}

    // Whether an atlas was built for the trace this session. Kept once set: Spectra may stop while a
    // reload stitches, one atlas built for the trace and the other not.
    private static volatile boolean builtForTrace;

    /**
     * Whether the atlas at `location` is built for the trace, its sprites capped and unpadded: the
     * block and item atlases, while Spectra draws the world.
     */
    public static boolean capped(Identifier location) {
        if (!TextureAtlas.LOCATION_BLOCKS.equals(location) && !TextureAtlas.LOCATION_ITEMS.equals(location)) {
            return false;
        }
        boolean traced = RendererClient.drawsWorld();
        if (traced) {
            builtForTrace = true;
        }
        return traced;
    }

    /** Whether an atlas was built for the trace this session. */
    public static boolean builtForTrace() {
        return builtForTrace;
    }

    /** The sprites of `sprites` that are a pack's material maps of another sprite there. */
    public static Predicate<Identifier> materialMaps(ResourceManager resources, Collection<Identifier> sprites) {
        Set<Identifier> present = Set.copyOf(sprites);
        String emissive = emissiveSuffix(resources);
        return id -> {
            String path = id.getPath();
            for (String suffix : new String[]{"_n", "_s", emissive}) {
                if (!suffix.isEmpty() && path.length() > suffix.length() && path.endsWith(suffix)
                    && present.contains(id.withPath(path.substring(0, path.length() - suffix.length())))) {
                    return true;
                }
            }
            return false;
        };
    }

    // The highest pack's "suffix.emissive", as OptiFine and Continuity read
    // it; empty when no pack declares one (neither has a default).
    private static String emissiveSuffix(ResourceManager resources) {
        Optional<Resource> file = resources.getResource(EMISSIVE_PROPERTIES);
        if (file.isEmpty()) return "";
        Properties properties = new Properties();
        try (InputStream in = file.get().open()) {
            properties.load(in);
        } catch (IOException | IllegalArgumentException unreadable) {
            return "";
        }
        return properties.getProperty("suffix.emissive", "").trim();
    }

    /** `vanilla`, its block and item sprites over {@link #MAX_SIDE} texels a side made smaller. */
    public static SpriteResourceLoader capping(SpriteResourceLoader vanilla, Set<MetadataSectionType<?>> types) {
        return (id, resource) -> {
            SpriteContents contents = vanilla.loadSprite(id, resource);
            return contents == null ? null : capped(id, resource, contents, types);
        };
    }

    private static SpriteContents capped(Identifier id, Resource resource, SpriteContents contents,
                                         Set<MetadataSectionType<?>> types) {
        String path = id.getPath();
        // Vanilla draws these over the trace up close, or across the screen
        // (the burning overlay): they keep the pack's own.
        if (!(path.startsWith("block/") || path.startsWith("item/")) || path.startsWith("block/destroy_stage_")
            || path.startsWith("block/fire_") || path.startsWith("block/soul_fire_")) {
            return contents;
        }
        int width = contents.width();
        int height = contents.height();
        int factor = 1;
        while (Math.max(width, height) / factor > MAX_SIDE && width % (factor * 2) == 0
            && height % (factor * 2) == 0) {
            factor *= 2;
        }
        NativeImage image = ((SpriteContentsAccessor) contents).renderer$originalImage();
        if (factor == 1 || image == null || image.format() != NativeImage.Format.RGBA) {
            return contents;
        }
        NativeImage smaller = null;
        try {
            ResourceMetadata metadata = resource.metadata();
            smaller = downscaled(image, factor);
            SpriteContents result = new SpriteContents(id, new FrameSize(width / factor, height / factor), smaller,
                metadata.getSection(AnimationMetadataSection.TYPE), metadata.getTypedSections(types),
                metadata.getSection(TextureMetadataSection.TYPE));
            contents.close();
            return result;
        } catch (IOException | RuntimeException failure) {
            // The pack's own size, as vanilla loaded it.
            if (smaller != null) smaller.close();
            return contents;
        }
    }

    // Each factor x factor block of texels as one: colour averaged in linear
    // light weighted by alpha (as if premultiplied), so clear texels lend no
    // colour; alpha averaged.
    private static NativeImage downscaled(NativeImage image, int factor) {
        int width = image.getWidth() / factor;
        int height = image.getHeight() / factor;
        NativeImage out = new NativeImage(width, height, false);
        float texels = factor * factor;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                float alpha = 0.0f;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
                for (int j = 0; j < factor; j++) {
                    for (int i = 0; i < factor; i++) {
                        int texel = image.getPixel(x * factor + i, y * factor + j);
                        float a = (texel >>> 24) / 255.0f;
                        float l0 = LINEAR[(texel >>> 16) & 0xFF];
                        float l1 = LINEAR[(texel >>> 8) & 0xFF];
                        float l2 = LINEAR[texel & 0xFF];
                        alpha += a;
                        c0 += l0 * a;
                        c1 += l1 * a;
                        c2 += l2 * a;
                        p0 += l0;
                        p1 += l1;
                        p2 += l2;
                    }
                }
                // All clear: the plain mean, so that what filtering reaches
                // of it is the colour around it, not black.
                boolean clear = alpha <= 0.0f;
                float w = clear ? texels : alpha;
                out.setPixel(x, y, (Math.round(alpha / texels * 255.0f) << 24)
                    | (encoded((clear ? p0 : c0) / w) << 16) | (encoded((clear ? p1 : c1) / w) << 8)
                    | encoded((clear ? p2 : c2) / w));
            }
        }
        return out;
    }

    private static int encoded(float linear) {
        double c = Math.clamp(linear, 0.0f, 1.0f);
        double s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055;
        return (int) Math.round(s * 255.0);
    }
}
