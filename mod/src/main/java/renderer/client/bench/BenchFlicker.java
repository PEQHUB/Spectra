package renderer.client.bench;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.mojang.blaze3d.platform.NativeImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

// How much a still view changes from frame to frame (BenchRoute.Burst): each
// pixel's luma, Rec. 709 weights on its 8-bit sRGB values, across the
// burst's frames; the mean of those standard deviations over the image and
// their 99th percentile, in 8-bit luma steps, beside the mean luma. Then the
// same for the mean luma of each TILE x TILE pixel tile, the flicker too wide
// for one pixel to show (a wall that crawls, a light that breathes), and that
// tile signal's correlation with itself LAGS frames later, which stays near 1
// where the picture drifts slowly and near 0 where it only grains.
//
// And how a view settles after a change (BenchRoute.Toggle, BenchRoute.Recover):
// each frame's mean absolute luma difference from the settled picture, the
// mean of the last SETTLED frames, against the noise those frames show among
// themselves; it has settled from the first frame after which every frame
// stays within twice that noise plus half a luma step.
final class BenchFlicker {
    static final int TILE = 16;
    static final int LAGS = 5;
    static final int SETTLED = 4;

    private BenchFlicker() {
    }

    // Luma of an image, or null when it cannot be read.
    private static float[] luma(Path frame, int[] size) {
        try (NativeImage image = NativeImage.read(Files.readAllBytes(frame))) {
            int[] pixels = image.getPixels();
            size[0] = image.getWidth();
            size[1] = image.getHeight();
            float[] luma = new float[pixels.length];
            for (int i = 0; i < pixels.length; i++) {
                int pixel = pixels[i];
                luma[i] = (float) (0.2126 * ((pixel >> 16) & 0xFF) + 0.7152 * ((pixel >> 8) & 0xFF)
                    + 0.0722 * (pixel & 0xFF));
            }
            return luma;
        } catch (Exception failure) {
            return null;
        }
    }

    // The mean luma of each whole TILE x TILE tile.
    private static float[] tiles(float[] luma, int width, int height) {
        int across = width / TILE;
        int down = height / TILE;
        float[] tiles = new float[across * down];
        for (int y = 0; y < down * TILE; y++) {
            int row = (y / TILE) * across;
            for (int x = 0; x < across * TILE; x++) {
                tiles[row + x / TILE] += luma[y * width + x];
            }
        }
        for (int i = 0; i < tiles.length; i++) {
            tiles[i] /= TILE * TILE;
        }
        return tiles;
    }

    static JsonObject measure(List<Path> frames) {
        JsonObject json = new JsonObject();
        double[] sums = null;
        double[] squares = null;
        List<float[]> tileFrames = new ArrayList<>();
        int[] size = new int[2];
        int[] first = null;
        int measured = 0;
        for (Path frame : frames) {
            float[] luma = luma(frame, size);
            if (luma == null) {
                continue; // A frame that cannot be read is left out and counted.
            }
            if (sums == null) {
                sums = new double[luma.length];
                squares = new double[luma.length];
                first = size.clone();
            } else if (luma.length != sums.length || size[0] != first[0]) {
                continue;
            }
            for (int i = 0; i < luma.length; i++) {
                sums[i] += luma[i];
                squares[i] += (double) luma[i] * luma[i];
            }
            tileFrames.add(tiles(luma, size[0], size[1]));
            measured++;
        }
        json.addProperty("frames", frames.size());
        json.addProperty("measured", measured);
        if (measured < 2) {
            return json;
        }
        float[] deviations = new float[sums.length];
        double lumaTotal = 0.0;
        double deviationTotal = 0.0;
        for (int i = 0; i < sums.length; i++) {
            double mean = sums[i] / measured;
            double variance = Math.max(squares[i] / measured - mean * mean, 0.0) * measured / (measured - 1);
            deviations[i] = (float) Math.sqrt(variance);
            lumaTotal += mean;
            deviationTotal += deviations[i];
        }
        Arrays.sort(deviations);
        json.addProperty("meanLuma", BenchRecorder.round(lumaTotal / sums.length));
        json.addProperty("meanStdDev", BenchRecorder.round(deviationTotal / sums.length));
        json.addProperty("p99StdDev", BenchRecorder.round(deviations[(int) (0.99 * (deviations.length - 1))]));

        // The tiles: their temporal deviation, and the residual's
        // autocorrelation at each lag, pooled over the tiles.
        int count = tileFrames.get(0).length;
        double tileDeviationTotal = 0.0;
        double[] lagProducts = new double[LAGS + 1];
        double[] lagPairs = new double[LAGS + 1];
        double[] residual = new double[measured];
        for (int tile = 0; tile < count; tile++) {
            double mean = 0.0;
            for (int t = 0; t < measured; t++) {
                mean += tileFrames.get(t)[tile];
            }
            mean /= measured;
            double variance = 0.0;
            for (int t = 0; t < measured; t++) {
                residual[t] = tileFrames.get(t)[tile] - mean;
                variance += residual[t] * residual[t];
            }
            tileDeviationTotal += Math.sqrt(variance / (measured - 1));
            for (int lag = 0; lag <= LAGS && lag < measured; lag++) {
                for (int t = 0; t + lag < measured; t++) {
                    lagProducts[lag] += residual[t] * residual[t + lag];
                }
                lagPairs[lag] += measured - lag;
            }
        }
        json.addProperty("tileStdDev", BenchRecorder.round(count > 0 ? tileDeviationTotal / count : 0.0));
        JsonArray autocorrelation = new JsonArray();
        double variance = lagPairs[0] > 0 ? lagProducts[0] / lagPairs[0] : 0.0;
        for (int lag = 1; lag <= LAGS && lag < measured; lag++) {
            autocorrelation.add(BenchRecorder.round(variance > 0.0 ? lagProducts[lag] / lagPairs[lag] / variance : 0.0));
        }
        json.add("tileAutocorrelation", autocorrelation);
        return json;
    }

    // `frames` from the change on, the first `before` taken before it. Each
    // frame is read once for the settled picture and once for its distance.
    static JsonObject response(List<Path> frames, int before) {
        JsonObject json = new JsonObject();
        json.addProperty("frames", frames.size());
        int[] size = new int[2];
        if (frames.size() - before < SETTLED + 2) {
            return json;
        }
        float[] settled = null;
        for (int t = frames.size() - SETTLED; t < frames.size(); t++) {
            float[] luma = luma(frames.get(t), size);
            if (luma == null || (settled != null && luma.length != settled.length)) {
                return json;
            }
            if (settled == null) {
                settled = new float[luma.length];
            }
            for (int i = 0; i < luma.length; i++) {
                settled[i] += luma[i] / SETTLED;
            }
        }
        double[] distance = new double[frames.size()];
        JsonArray curve = new JsonArray();
        JsonArray means = new JsonArray();
        for (int t = 0; t < frames.size(); t++) {
            float[] luma = luma(frames.get(t), size);
            if (luma == null || luma.length != settled.length) {
                return json;
            }
            double total = 0.0;
            double mean = 0.0;
            for (int i = 0; i < luma.length; i++) {
                total += Math.abs(luma[i] - settled[i]);
                mean += luma[i];
            }
            distance[t] = total / luma.length;
            curve.add(BenchRecorder.round(distance[t]));
            means.add(BenchRecorder.round(mean / luma.length));
        }
        double noise = 0.0;
        for (int t = frames.size() - SETTLED; t < frames.size(); t++) {
            noise += distance[t] / SETTLED;
        }
        double bound = 2.0 * noise + 0.5;
        int settledAt = frames.size();
        while (settledAt > before && distance[settledAt - 1] <= bound) {
            settledAt--;
        }
        json.addProperty("measured", frames.size());
        json.addProperty("before", before);
        json.addProperty("noise", BenchRecorder.round(noise));
        json.addProperty("settleFrames", settledAt - before);
        json.addProperty("settleMillis", (settledAt - before) * 50);
        json.add("distance", curve);
        json.add("meanLuma", means);
        return json;
    }
}
