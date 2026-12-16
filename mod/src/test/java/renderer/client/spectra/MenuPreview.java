package renderer.client.spectra;

import com.mojang.blaze3d.platform.Window;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.VertexConsumer;
import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.device.DeviceFeatures;
import com.mojang.renderpearl.api.device.DeviceInfo;
import com.mojang.renderpearl.api.device.DeviceLimits;
import com.mojang.renderpearl.api.device.DeviceType;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.api.device.HintsAndWorkarounds;
import com.mojang.renderpearl.api.textures.AddressMode;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import java.util.zip.DeflaterOutputStream;
import javax.imageio.ImageIO;
import net.fabricmc.loader.impl.FabricLoaderImpl;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.GuiPipeline;
import net.minecraft.client.gui.font.FontManager;
import net.minecraft.client.gui.font.TextRenderable;
import net.minecraft.client.gui.navigation.ScreenRectangle;
import net.minecraft.client.gui.render.TextureSetup;
import net.minecraft.client.renderer.state.gui.GuiElementRenderState;
import net.minecraft.client.renderer.state.gui.GuiRenderState;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.client.resources.ClientPackSource;
import net.minecraft.client.resources.IndexedAssetSource;
import net.minecraft.client.resources.model.sprite.AtlasManager;
import net.minecraft.server.packs.resources.PreparableReloadListener;
import net.minecraft.server.packs.resources.ResourceManager;
import org.joml.Matrix3x2fc;
import org.joml.Matrix4f;

/**
 * Renders the Spectra menu offline: the real SpectraScreen and SpectraSettings,
 * vanilla's GUI extraction and fonts, rasterized on the CPU over a screenshot.
 * No window, no GPU, no game. Arguments are key=value:
 *   out=<png>  page=<category id>  mouse=<x>,<y> (GUI units)  scroll=<n>
 *   size=<w>x<h>  scale=<gui scale>  bg=<png>  config=<spectra.json>
 */
public final class MenuPreview {
    private static final Map<String, String> ARGS = new HashMap<>();
    private static long started;

    public static void main(String[] args) throws Throwable {
        started = System.nanoTime();
        for (String arg : args) {
            int eq = arg.indexOf('=');
            if (eq > 0) ARGS.put(arg.substring(0, eq), arg.substring(eq + 1));
        }
        Path root = Path.of(arg("root", ".")).toAbsolutePath().normalize();
        Path work = root.resolve(".tmp/menu-preview");
        Path out = Path.of(arg("out", root.resolve("results/menu/menu.png").toString()));
        String[] size = arg("size", "3840x2160").split("x");
        int width = Integer.parseInt(size[0]), height = Integer.parseInt(size[1]);
        int scale = Integer.parseInt(arg("scale", "3"));

        // A fresh game directory each run: the owner's settings are copied, never written.
        Path run = work.resolve("run");
        Path config = run.resolve("config");
        Files.createDirectories(config);
        Files.copy(Path.of(arg("config", work.resolve("spectra.json").toString())), config.resolve("spectra.json"),
            StandardCopyOption.REPLACE_EXISTING);
        Path options = work.resolve("options.txt");
        if (Files.exists(options)) Files.copy(options, run.resolve("options.txt"), StandardCopyOption.REPLACE_EXISTING);
        set(FabricLoaderImpl.INSTANCE, "gameDir", run);
        set(FabricLoaderImpl.INSTANCE, "configDir", config);

        net.minecraft.SharedConstants.tryDetectVersion();
        // Vanilla's GPU device, on the CPU.
        setStatic(RenderSystem.class, "DEVICE", CpuDevice.create());
        RenderSystem.initRenderThread();
        RenderSystem.getSamplerCache().initialize();

        Window window = allocate(Window.class);
        set(window, "width", width);
        set(window, "height", height);
        set(window, "framebufferWidth", width);
        set(window, "framebufferHeight", height);
        set(window, "guiScale", scale);
        set(window, "guiScaledWidth", (int) Math.ceil(width / (double) scale));
        set(window, "guiScaledHeight", (int) Math.ceil(height / (double) scale));

        Minecraft minecraft = allocate(Minecraft.class);
        setStatic(Minecraft.class, "instance", minecraft);
        set(minecraft, "window", window);
        set(minecraft, "lastInputType", net.minecraft.client.InputType.MOUSE);
        mark("statics");

        Path assets = Path.of(arg("assets", "C:/RADSER2/.tmp/gradle-home-worktrees/caches/fabric-loom/assets"));
        Path indexFs = IndexedAssetSource.createIndexFs(assets, arg("assetIndex", "26.4-36"));
        Method vanillaPack = ClientPackSource.class.getDeclaredMethod("createVanillaPackSource", Path.class);
        vanillaPack.setAccessible(true);
        ResourceManager resources = ((net.minecraft.server.packs.VanillaPackResources) vanillaPack.invoke(null, indexFs)).asResourceManager();
        TextureManager textures = new TextureManager(resources);
        set(minecraft, "textureManager", textures);
        AtlasManager atlases = new AtlasManager(textures, 0);
        set(minecraft, "atlasManager", atlases);
        // options.txt is current: a data fixer that changes nothing.
        set(minecraft, "fixerUpper", Proxy.newProxyInstance(MenuPreview.class.getClassLoader(),
            new Class<?>[] {com.mojang.datafixers.DataFixer.class}, (proxy, method, call) -> method.getName().equals("update") ? call[1] : null));
        set(minecraft, "options", new Options(minecraft, run.toFile()));
        loadGuiSprites(resources, textures, atlases);
        mark("resources");

        FontManager fonts = new FontManager(textures, atlases, null);
        Executor direct = Runnable::run;
        // Sprites in text need loaded atlases; the menu has none, so the font reload sees no atlases.
        @SuppressWarnings("unchecked")
        Map<Object, Object> atlasById = (Map<Object, Object>) get(atlases, "atlasById");
        Map<Object, Object> allAtlases = new HashMap<>(atlasById);
        atlasById.clear();
        fonts.reload(new PreparableReloadListener.SharedState(resources), direct, new PreparableReloadListener.PreparationBarrier() {
            @Override
            public <T> CompletableFuture<T> wait(T value) {
                return CompletableFuture.completedFuture(value);
            }
        }, direct).join();
        atlasById.putAll(allAtlases);
        set(minecraft, "fontManager", fonts);
        set(minecraft, "font", fonts.createFont());
        set(minecraft, "fontFilterFishy", fonts.createFontFilterFishy());
        mark("fonts");

        // What the running renderer reports in game.
        setStatic(renderer.client.RendererClient.class, "hdrOutputActive", true);
        setStatic(renderer.client.RendererClient.class, "rendererReady", true);
        setStatic(Minecraft.class, "fps", Integer.parseInt(arg("fps", "240")));

        // pages=graphics,display,... renders one image per page (<out>-<page>.png); page=<id> or none, one image.
        List<String> pages = ARGS.containsKey("pages") ? List.of(ARGS.get("pages").split(",")) : java.util.Collections.singletonList(ARGS.get("page"));
        int mouseX = -1, mouseY = -1;
        if (ARGS.containsKey("mouse")) {
            String[] xy = ARGS.get("mouse").split(",");
            mouseX = Integer.parseInt(xy[0].trim());
            mouseY = Integer.parseInt(xy[1].trim());
        }
        int[] backdrop = background(work, Path.of(arg("bg", work.resolve("background.png").toString())), width, height);
        String name = out.getFileName().toString().replaceFirst("\\.png$", "");
        Files.createDirectories(out.toAbsolutePath().getParent());
        for (String page : pages) {
            SpectraScreen screen = new SpectraScreen(null);
            screen.width = window.getGuiScaledWidth();
            screen.height = window.getGuiScaledHeight();
            screen.init();
            if (page != null) {
                Method setCategory = SpectraScreen.class.getDeclaredMethod("setCategory", SpectraSettings.Category.class);
                setCategory.setAccessible(true);
                setCategory.invoke(screen, SpectraSettings.Category.byId(page.trim()));
            }
            if (ARGS.containsKey("scroll")) {
                double scroll = Double.parseDouble(ARGS.get("scroll"));
                set(screen, "scroll", scroll);
                set(screen, "scrollTarget", scroll);
            }
            GuiRenderState state = frame(minecraft, screen, mouseX, mouseY);
            if (mouseX >= 0) {
                // Hover cards wait 350 ms: age the hover and draw again.
                set(screen, "hoverSince", System.currentTimeMillis() - 5000);
                state = frame(minecraft, screen, mouseX, mouseY);
            }
            int[] image = backdrop.clone();
            new Raster(image, width, height, scale).draw(state);
            Path file = pages.size() > 1 ? out.resolveSibling(name + "-" + page.trim() + ".png") : out;
            String stem = file.getFileName().toString().replaceFirst("\\.png$", "");
            writePng(file, image, width, height, 0, 0, width, height);
            int panelX0 = (int) get(screen, "panelX0"), panelX1 = (int) get(screen, "panelX1");
            float ui = (float) get(screen, "ui");
            int cropX0 = Math.max(0, Math.round((panelX0 - 8) * ui * scale));
            int cropX1 = Math.min(width, Math.round((panelX1 + 8) * ui * scale));
            writePng(file.resolveSibling(stem + "-panel.png"), image, width, height, cropX0, 0, cropX1 - cropX0, height);
            System.out.println("menu preview: " + file.toAbsolutePath());
        }
        mark("done");
        for (String warning : warnings()) System.out.println("menu warning: " + warning);
    }

    // GUI sprites, each loaded the first time the menu asks for it, as its own
    // texture (vanilla stitches an atlas with a render pass and the registries).
    private static void loadGuiSprites(ResourceManager resources, TextureManager textures, AtlasManager atlases) throws ReflectiveOperationException {
        net.minecraft.client.renderer.texture.TextureAtlas atlas = atlases.getAtlasOrThrow(net.minecraft.data.AtlasIds.GUI);
        net.minecraft.client.renderer.texture.atlas.SpriteResourceLoader loader = net.minecraft.client.renderer.texture.atlas.SpriteResourceLoader.create(
            Set.of(net.minecraft.client.resources.metadata.gui.GuiMetadataSection.TYPE));
        GpuDevice device = RenderSystem.getDevice();
        Map<net.minecraft.resources.Identifier, net.minecraft.client.renderer.texture.TextureAtlasSprite> sprites = new HashMap<>() {
            @Override
            public net.minecraft.client.renderer.texture.TextureAtlasSprite getOrDefault(Object key,
                net.minecraft.client.renderer.texture.TextureAtlasSprite fallback) {
                return computeIfAbsent((net.minecraft.resources.Identifier) key, id -> load(id));
            }

            @Override
            public net.minecraft.client.renderer.texture.TextureAtlasSprite get(Object key) {
                return getOrDefault(key, null);
            }

            private net.minecraft.client.renderer.texture.TextureAtlasSprite load(net.minecraft.resources.Identifier id) {
                net.minecraft.resources.Identifier file = id.withPath(path -> "textures/gui/sprites/" + path + ".png");
                var resource = resources.getResource(file).orElse(null);
                net.minecraft.client.renderer.texture.SpriteContents contents = resource == null ? null : loader.loadSprite(id, resource);
                if (contents == null) {
                    System.out.println("menu warning: missing GUI sprite " + id);
                    contents = net.minecraft.client.renderer.texture.MissingTextureAtlasSprite.create();
                }
                CpuTexture texture = (CpuTexture) device.createTexture(id.toString(), 5, GpuFormat.RGBA8_UNORM,
                    contents.width(), contents.height(), 1, 1);
                net.minecraft.resources.Identifier location = net.minecraft.resources.Identifier.fromNamespaceAndPath("menu_preview",
                    "sprite/" + id.getNamespace() + "/" + id.getPath());
                var sprite = new net.minecraft.client.renderer.texture.TextureAtlasSprite(location, contents, contents.width(), contents.height(), 0, 0, 0) { };
                sprite.uploadFirstFrame(texture, 0);
                textures.registerProvider(location, new net.minecraft.client.renderer.texture.ExternalTextureProvider(
                    new net.minecraft.client.renderer.texture.TextureResources(texture, device.createTextureView(texture),
                        RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST))));
                return sprite;
            }
        };
        set(atlas, "texturesByName", sprites);
    }

    private static GuiRenderState frame(Minecraft minecraft, SpectraScreen screen, int mouseX, int mouseY) {
        GuiRenderState state = new GuiRenderState();
        GuiGraphicsExtractor graphics = new GuiGraphicsExtractor(minecraft, state, mouseX, mouseY);
        screen.extractRenderState(graphics);
        if (warnings().stream().anyMatch(w -> w.contains("drawing failed"))) {
            // The screen swallows its failures; draw again without its guard to show the cause.
            try {
                Method draw = SpectraScreen.class.getDeclaredMethod("frame", GuiGraphicsExtractor.class, int.class, int.class);
                draw.setAccessible(true);
                draw.invoke(screen, new GuiGraphicsExtractor(minecraft, new GuiRenderState(), mouseX, mouseY), mouseX, mouseY);
            } catch (java.lang.reflect.InvocationTargetException failure) {
                failure.getCause().printStackTrace();
            } catch (ReflectiveOperationException ignored) { }
        }
        graphics.extractDeferredElements();
        return state;
    }

    @SuppressWarnings("unchecked")
    private static Set<String> warnings() {
        try {
            return (Set<String>) getStatic(SpectraSettings.class, "WARNED");
        } catch (Throwable failure) {
            return Set.of();
        }
    }

    private static String arg(String key, String fallback) {
        return ARGS.getOrDefault(key, fallback);
    }

    private static void mark(String phase) {
        if (ARGS.containsKey("timing")) System.out.printf("  %-11s %6.0f ms%n", phase, (System.nanoTime() - started) / 1e6);
    }

    // ------------------------------------------------------------ background

    private static int[] background(Path work, Path png, int width, int height) throws IOException {
        int[] pixels = new int[width * height];
        if (!Files.exists(png)) {
            java.util.Arrays.fill(pixels, 0x202830);
            return pixels;
        }
        Path cache = work.resolve("background-" + width + "x" + height + ".rgb");
        if (Files.exists(cache) && Files.getLastModifiedTime(cache).compareTo(Files.getLastModifiedTime(png)) >= 0) {
            ByteBuffer bytes = ByteBuffer.wrap(Files.readAllBytes(cache)).order(ByteOrder.LITTLE_ENDIAN);
            bytes.asIntBuffer().get(pixels);
            return pixels;
        }
        java.awt.image.BufferedImage source = ImageIO.read(png.toFile());
        for (int y = 0; y < height; y++) {
            int sy = y * source.getHeight() / height;
            for (int x = 0; x < width; x++) pixels[y * width + x] = source.getRGB(x * source.getWidth() / width, sy) & 0xFFFFFF;
        }
        ByteBuffer bytes = ByteBuffer.allocate(pixels.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asIntBuffer().put(pixels);
        Files.write(cache, bytes.array());
        return pixels;
    }

    // ------------------------------------------------------------ PNG

    private static void writePng(Path path, int[] rgb, int stride, int height, int x0, int y0, int w, int h) throws IOException {
        ByteArrayOutputStream idat = new ByteArrayOutputStream(w * h);
        Deflater deflater = new Deflater(1);
        try (DeflaterOutputStream z = new DeflaterOutputStream(idat, deflater, 1 << 16)) {
            byte[] row = new byte[1 + w * 3];
            for (int y = y0; y < y0 + h; y++) {
                row[0] = 0;
                int base = y * stride + x0;
                for (int x = 0; x < w; x++) {
                    int p = rgb[base + x];
                    row[1 + x * 3] = (byte) (p >> 16);
                    row[2 + x * 3] = (byte) (p >> 8);
                    row[3 + x * 3] = (byte) p;
                }
                z.write(row);
            }
        }
        deflater.end();
        try (DataOutputStream png = new DataOutputStream(new java.io.BufferedOutputStream(Files.newOutputStream(path), 1 << 16))) {
            png.write(new byte[] {(byte) 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'});
            ByteBuffer header = ByteBuffer.allocate(13);
            header.putInt(w).putInt(h).put((byte) 8).put((byte) 2).put((byte) 0).put((byte) 0).put((byte) 0);
            chunk(png, "IHDR", header.array());
            chunk(png, "IDAT", idat.toByteArray());
            chunk(png, "IEND", new byte[0]);
        }
    }

    private static void chunk(DataOutputStream png, String type, byte[] data) throws IOException {
        png.writeInt(data.length);
        byte[] name = type.getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        png.write(name);
        png.write(data);
        CRC32 crc = new CRC32();
        crc.update(name);
        crc.update(data);
        png.writeInt((int) crc.getValue());
    }

    // ------------------------------------------------------------ rasterizer

    // A glyph as GuiRenderer queues it, minus the lightmap lookup it does not use in the GUI.
    private record Glyph(Matrix3x2fc pose, TextRenderable renderable, ScreenRectangle scissorArea) implements GuiElementRenderState {
        @Override
        public void buildVertices(VertexConsumer consumer) {
            renderable.render(new Matrix4f().mul(pose), consumer, 15728880, true);
        }

        @Override
        public GuiPipeline pipeline() {
            return renderable.guiPipeline();
        }

        @Override
        public TextureSetup textureSetup() {
            return TextureSetup.singleTexture(renderable.textureView(), RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST));
        }

        @Override
        public ScreenRectangle bounds() {
            return null;
        }
    }

    private static final Comparator<ScreenRectangle> SCISSOR_ORDER = Comparator.nullsFirst(
        Comparator.comparing(ScreenRectangle::top).thenComparing(ScreenRectangle::bottom)
            .thenComparing(ScreenRectangle::left).thenComparing(ScreenRectangle::right));
    private static final Comparator<GuiElementRenderState> ELEMENT_ORDER = Comparator
        .comparing(GuiElementRenderState::scissorArea, SCISSOR_ORDER)
        .thenComparing(GuiElementRenderState::pipeline, Comparator.comparing(GuiPipeline::getSortKey))
        .thenComparing(GuiElementRenderState::textureSetup, Comparator.nullsFirst(Comparator.comparing(TextureSetup::getSortKey)));

    private static final class Raster implements VertexConsumer {
        private final int[] rgb;
        private final int width, height, scale;
        private final float[] vx = new float[64], vy = new float[64], vu = new float[64], vv = new float[64];
        private final float[] vr = new float[64], vg = new float[64], vb = new float[64], va = new float[64];
        private int count;

        Raster(int[] rgb, int width, int height, int scale) {
            this.rgb = rgb;
            this.width = width;
            this.height = height;
            this.scale = scale;
        }

        void draw(GuiRenderState state) {
            state.forEachText(text -> {
                Matrix3x2fc pose = text.pose;
                ScreenRectangle scissor = text.scissor;
                text.ensurePrepared().visit(new Font.GlyphVisitor() {
                    @Override
                    public void acceptRenderable(TextRenderable renderable) {
                        state.addGlyphToCurrentLayer(new Glyph(pose, renderable, scissor));
                    }
                });
            });
            state.sortElements(ELEMENT_ORDER);
            state.forEachElement(this::element, GuiRenderState.TraverseRange.ALL);
        }

        private GuiPipeline pipeline;
        private CpuTexture texture;
        private int clipX0, clipY0, clipX1, clipY1;

        private void element(GuiElementRenderState element) {
            pipeline = element.pipeline();
            GpuTextureView view = element instanceof Glyph glyph ? glyph.renderable().textureView() : element.textureSetup().texure0();
            texture = view == null ? null : (CpuTexture) view.texture();
            ScreenRectangle scissor = element.scissorArea();
            clipX0 = 0;
            clipY0 = 0;
            clipX1 = width;
            clipY1 = height;
            if (scissor != null) {
                clipX0 = Math.max(0, scissor.left() * scale);
                clipY0 = Math.max(0, scissor.top() * scale);
                clipX1 = Math.min(width, scissor.right() * scale);
                clipY1 = Math.min(height, scissor.bottom() * scale);
                if (clipX1 <= clipX0 || clipY1 <= clipY0) return;
            }
            count = 0;
            element.buildVertices(this);
            for (int q = 0; q + 3 < count; q += 4) {
                triangle(q, q + 1, q + 2);
                triangle(q, q + 2, q + 3);
            }
        }

        // Pixel centres inside the triangle, with a fill rule that gives a
        // shared edge to exactly one of the two triangles of a quad.
        private void triangle(int i0, int i1, int i2) {
            double x0 = vx[i0] * scale, y0 = vy[i0] * scale;
            double x1 = vx[i1] * scale, y1 = vy[i1] * scale;
            double x2 = vx[i2] * scale, y2 = vy[i2] * scale;
            double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if (area == 0) return;
            if (area < 0) {
                int t = i1; i1 = i2; i2 = t;
                double tx = x1; x1 = x2; x2 = tx;
                double ty = y1; y1 = y2; y2 = ty;
                area = -area;
            }
            int minX = Math.max(clipX0, (int) Math.floor(Math.min(x0, Math.min(x1, x2))));
            int maxX = Math.min(clipX1 - 1, (int) Math.ceil(Math.max(x0, Math.max(x1, x2))));
            int minY = Math.max(clipY0, (int) Math.floor(Math.min(y0, Math.min(y1, y2))));
            int maxY = Math.min(clipY1 - 1, (int) Math.ceil(Math.max(y0, Math.max(y1, y2))));
            for (int py = minY; py <= maxY; py++) {
                double cy = py + 0.5;
                for (int px = minX; px <= maxX; px++) {
                    double cx = px + 0.5;
                    double w0 = edge(x1, y1, x2, y2, cx, cy);
                    double w1 = edge(x2, y2, x0, y0, cx, cy);
                    double w2 = edge(x0, y0, x1, y1, cx, cy);
                    if (!inside(w0, x2 - x1, y2 - y1) || !inside(w1, x0 - x2, y0 - y2) || !inside(w2, x1 - x0, y1 - y0)) continue;
                    double l0 = w0 / area, l1 = w1 / area, l2 = w2 / area;
                    shade(py * width + px, l0, l1, l2, i0, i1, i2);
                }
            }
        }

        private static double edge(double ax, double ay, double bx, double by, double px, double py) {
            return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        }

        private static boolean inside(double w, double dx, double dy) {
            return w > 0 || w == 0 && (dy > 0 || dy == 0 && dx > 0);
        }

        private void shade(int index, double l0, double l1, double l2, int i0, int i1, int i2) {
            double r = (l0 * vr[i0] + l1 * vr[i1] + l2 * vr[i2]) / 255.0;
            double g = (l0 * vg[i0] + l1 * vg[i1] + l2 * vg[i2]) / 255.0;
            double b = (l0 * vb[i0] + l1 * vb[i1] + l2 * vb[i2]) / 255.0;
            double a = (l0 * va[i0] + l1 * va[i1] + l2 * va[i2]) / 255.0;
            boolean text = pipeline == GuiPipeline.TEXT || pipeline == GuiPipeline.TEXT_GRAYSCALE;
            if (texture != null) {
                double u = l0 * vu[i0] + l1 * vu[i1] + l2 * vu[i2];
                double v = l0 * vv[i0] + l1 * vv[i1] + l2 * vv[i2];
                int tx = Math.clamp((int) Math.floor(u * texture.width), 0, texture.width - 1);
                int ty = Math.clamp((int) Math.floor(v * texture.height), 0, texture.height - 1);
                int bpp = texture.bytesPerPixel;
                int at = (ty * texture.width + tx) * bpp;
                double tr, tg, tb, ta;
                if (bpp == 1 || pipeline == GuiPipeline.TEXT_GRAYSCALE) {
                    tr = tg = tb = ta = (texture.data[at] & 0xFF) / 255.0;
                } else {
                    tr = (texture.data[at] & 0xFF) / 255.0;
                    tg = (texture.data[at + 1] & 0xFF) / 255.0;
                    tb = (texture.data[at + 2] & 0xFF) / 255.0;
                    ta = (texture.data[at + 3] & 0xFF) / 255.0;
                }
                r *= tr;
                g *= tg;
                b *= tb;
                a *= ta;
            }
            if (text ? a < 0.1 : a == 0) return;
            int dst = rgb[index];
            double dr = (dst >> 16 & 0xFF) / 255.0, dg = (dst >> 8 & 0xFF) / 255.0, db = (dst & 0xFF) / 255.0;
            double or, og, ob;
            if (pipeline == GuiPipeline.INVERT) {
                or = (1 - dr) * r + dr * (1 - r);
                og = (1 - dg) * g + dg * (1 - g);
                ob = (1 - db) * b + db * (1 - b);
            } else if (pipeline == GuiPipeline.TEXT_HIGHLIGHT) {
                or = r + dr;
                og = g + dg;
                ob = b + db;
            } else if (pipeline == GuiPipeline.TEXTURED_PREMULTIPLIED_ALPHA) {
                or = r + dr * (1 - a);
                og = g + dg * (1 - a);
                ob = b + db * (1 - a);
            } else if (pipeline == GuiPipeline.OPAQUE_TEXTURED_BACKGROUND) {
                or = r;
                og = g;
                ob = b;
            } else {
                or = r * a + dr * (1 - a);
                og = g * a + dg * (1 - a);
                ob = b * a + db * (1 - a);
            }
            rgb[index] = channel(or) << 16 | channel(og) << 8 | channel(ob);
        }

        private static int channel(double value) {
            return (int) Math.round(Math.clamp(value, 0.0, 1.0) * 255.0);
        }

        @Override
        public VertexConsumer addVertex(float x, float y, float z) {
            if (count == vx.length) throw new IllegalStateException("Too many vertices in one GUI element");
            vx[count] = x;
            vy[count] = y;
            vu[count] = vv[count] = 0;
            vr[count] = vg[count] = vb[count] = va[count] = 255;
            count++;
            return this;
        }

        @Override
        public VertexConsumer setColor(int r, int g, int b, int a) {
            vr[count - 1] = r;
            vg[count - 1] = g;
            vb[count - 1] = b;
            va[count - 1] = a;
            return this;
        }

        @Override
        public VertexConsumer setColor(int argb) {
            return setColor(argb >> 16 & 0xFF, argb >> 8 & 0xFF, argb & 0xFF, argb >>> 24);
        }

        @Override
        public VertexConsumer setUv(float u, float v) {
            vu[count - 1] = u;
            vv[count - 1] = v;
            return this;
        }

        @Override
        public VertexConsumer setUv1(int u, int v) {
            return this;
        }

        @Override
        public VertexConsumer setUv2(int u, int v) {
            return this;
        }

        @Override
        public VertexConsumer setUv3(float u, float v) {
            return this;
        }

        @Override
        public VertexConsumer setNormal(float x, float y, float z) {
            return this;
        }

        @Override
        public VertexConsumer setLineWidth(float width) {
            return this;
        }
    }

    // ------------------------------------------------------------ CPU device

    private static final class CpuTexture implements GpuTexture {
        final String label;
        final int usage, width, height, depth, mips, bytesPerPixel;
        final GpuFormat format;
        final byte[] data;
        boolean closed;

        CpuTexture(String label, int usage, GpuFormat format, int width, int height, int depth, int mips) {
            this.label = label;
            this.usage = usage;
            this.format = format;
            this.width = width;
            this.height = height;
            this.depth = depth;
            this.mips = mips;
            this.bytesPerPixel = format.blockSize();
            this.data = new byte[width * height * bytesPerPixel];
        }

        @Override public int getWidth(int mipLevel) { return width >> mipLevel; }
        @Override public int getHeight(int mipLevel) { return height >> mipLevel; }
        @Override public int getDepthOrLayers() { return depth; }
        @Override public int getMipLevels() { return mips; }
        @Override public GpuFormat getFormat() { return format; }
        @Override public int usage() { return usage; }
        @Override public String getLabel() { return label; }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() { closed = true; }

        // Rows of `rowPixels` pixels from `source` (at `offset`) into this texture's top mip.
        void write(ByteBuffer source, long offset, int rowPixels, int srcX, int srcY, int dstX, int dstY, int w, int h) {
            for (int row = 0; row < h; row++) {
                int y = dstY + row;
                if (y < 0 || y >= height) continue;
                for (int col = 0; col < w; col++) {
                    int x = dstX + col;
                    if (x < 0 || x >= width) continue;
                    long from = offset + ((long) (srcY + row) * rowPixels + srcX + col) * bytesPerPixel;
                    int to = (y * width + x) * bytesPerPixel;
                    for (int c = 0; c < bytesPerPixel; c++) data[to + c] = source.get((int) from + c);
                }
            }
        }
    }

    private static final class CpuView implements GpuTextureView {
        final CpuTexture texture;
        final int base, mips;
        boolean closed;

        CpuView(CpuTexture texture, int base, int mips) {
            this.texture = texture;
            this.base = base;
            this.mips = mips;
        }

        @Override public boolean isClosed() { return closed; }
        @Override public GpuTexture texture() { return texture; }
        @Override public int baseMipLevel() { return base; }
        @Override public int mipLevels() { return mips; }
        @Override public int getWidth(int mipLevel) { return texture.getWidth(mipLevel + base); }
        @Override public int getHeight(int mipLevel) { return texture.getHeight(mipLevel + base); }
        @Override public void close() { closed = true; }
    }

    private record CpuSampler(AddressMode u, AddressMode v, FilterMode min, FilterMode mag, int anisotropy, OptionalDouble lod)
        implements GpuSampler {
        @Override public AddressMode getAddressModeU() { return u; }
        @Override public AddressMode getAddressModeV() { return v; }
        @Override public FilterMode getMinFilter() { return min; }
        @Override public FilterMode getMagFilter() { return mag; }
        @Override public int getMaxAnisotropy() { return anisotropy; }
        @Override public OptionalDouble getMaxLod() { return lod; }
        @Override public boolean isClosed() { return false; }
        @Override public void close() { }
    }

    private static final class CpuBuffer implements GpuBuffer {
        final ByteBuffer data;
        final int usage;

        CpuBuffer(int usage, long size) {
            this.usage = usage;
            this.data = ByteBuffer.allocateDirect((int) size).order(ByteOrder.nativeOrder());
        }

        @Override public long size() { return data.capacity(); }
        @Override public int usage() { return usage; }
        @Override public boolean isClosed() { return false; }
        @Override public void close() { }

        @Override
        public GpuBufferSlice.MappedView map(long offset, long length, boolean read, boolean write) {
            ByteBuffer view = data.slice((int) offset, (int) length).order(ByteOrder.nativeOrder());
            return new GpuBufferSlice.MappedView(new GpuBufferSlice(this, offset, length), view, () -> { });
        }
    }

    private static final class CpuDevice {
        static GpuDevice create() throws ReflectiveOperationException {
            DeviceLimits limits = new DeviceLimits(16, 256, 16384, 1L << 31, 1 << 16, 1 << 16, 1 << 27);
            DeviceInfo info = new DeviceInfo("CPU", "MenuPreview", "", true, "cpu", 1.0f, limits,
                allocate(DeviceFeatures.class), Set.of(), allocate(HintsAndWorkarounds.class), DeviceType.values()[0]);
            CommandEncoder encoder = (CommandEncoder) Proxy.newProxyInstance(MenuPreview.class.getClassLoader(),
                new Class<?>[] {CommandEncoder.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "writeToTexture" -> {
                        CpuTexture target = (CpuTexture) args[0];
                        ByteBuffer source = (ByteBuffer) args[1];
                        int w = (int) args[6], h = (int) args[7];
                        if ((int) args[2] == 0) target.write(source, source.position(), w, 0, 0, (int) args[4], (int) args[5], w, h);
                        yield null;
                    }
                    case "copyBufferToTexture" -> {
                        GpuBufferSlice slice = (GpuBufferSlice) args[0];
                        CpuTexture target = (CpuTexture) args[5];
                        if ((int) args[10] == 0) {
                            target.write(((CpuBuffer) slice.buffer()).data, slice.offset(), (int) args[3], (int) args[1], (int) args[2],
                                (int) args[6], (int) args[7], (int) args[8], (int) args[9]);
                        }
                        yield null;
                    }
                    case "submit", "clearColorTexture", "clearDepthTexture", "clearStencilTexture", "clearColorAndDepthTextures" -> null;
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    case "toString" -> "CpuCommandEncoder";
                    default -> throw new UnsupportedOperationException("MenuPreview: CommandEncoder." + method.getName());
                });
            return (GpuDevice) Proxy.newProxyInstance(MenuPreview.class.getClassLoader(), new Class<?>[] {GpuDevice.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "createCommandEncoder" -> encoder;
                    case "getDeviceInfo" -> info;
                    case "createSampler" -> new CpuSampler((AddressMode) args[0], (AddressMode) args[1], (FilterMode) args[2],
                        (FilterMode) args[3], (int) args[4], (OptionalDouble) args[5]);
                    case "createTexture" -> new CpuTexture(args[0] instanceof java.util.function.Supplier<?> label ? String.valueOf(label.get())
                        : String.valueOf(args[0]), (int) args[1], (GpuFormat) args[2], (int) args[3], (int) args[4], (int) args[5], (int) args[6]);
                    case "createTextureView" -> args.length == 1 ? new CpuView((CpuTexture) args[0], 0, ((CpuTexture) args[0]).mips)
                        : new CpuView((CpuTexture) args[0], (int) args[1], (int) args[2]);
                    case "createBuffer" -> args[2] instanceof ByteBuffer bytes ? filled((int) args[1], bytes)
                        : new CpuBuffer((int) args[1], (long) args[2]);
                    case "isDebuggingEnabled" -> false;
                    case "getLastDebugMessages" -> List.of();
                    case "close" -> null;
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    case "toString" -> "CpuGpuDevice";
                    default -> throw new UnsupportedOperationException("MenuPreview: GpuDevice." + method.getName());
                });
        }

        private static CpuBuffer filled(int usage, ByteBuffer bytes) {
            CpuBuffer buffer = new CpuBuffer(usage, bytes.remaining());
            buffer.data.put(bytes.duplicate());
            buffer.data.clear();
            return buffer;
        }
    }

    // ------------------------------------------------------------ reflection

    private static final sun.misc.Unsafe UNSAFE;

    static {
        try {
            Field field = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            field.setAccessible(true);
            UNSAFE = (sun.misc.Unsafe) field.get(null);
        } catch (ReflectiveOperationException failure) {
            throw new ExceptionInInitializerError(failure);
        }
    }

    @SuppressWarnings("unchecked")
    private static <T> T allocate(Class<T> type) throws InstantiationException {
        return (T) UNSAFE.allocateInstance(type);
    }

    private static Field field(Class<?> type, String name) throws NoSuchFieldException {
        for (Class<?> at = type; at != null; at = at.getSuperclass()) {
            try {
                Field field = at.getDeclaredField(name);
                field.setAccessible(true);
                return field;
            } catch (NoSuchFieldException ignored) { }
        }
        throw new NoSuchFieldException(type.getName() + "." + name);
    }

    private static void set(Object target, String name, Object value) throws ReflectiveOperationException {
        field(target.getClass(), name).set(target, value);
    }

    private static Object get(Object target, String name) throws ReflectiveOperationException {
        return field(target.getClass(), name).get(target);
    }

    private static void setStatic(Class<?> type, String name, Object value) throws ReflectiveOperationException {
        field(type, name).set(null, value);
    }

    private static Object getStatic(Class<?> type, String name) throws ReflectiveOperationException {
        return field(type, name).get(null);
    }

    private MenuPreview() { }
}
