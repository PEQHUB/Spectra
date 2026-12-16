"""Heatmaps of where each pixel's GPU time goes, from a dev build's capture (native/src/diag/gpu_cost.h).

usage: python -I tools/gpu-cost.py <capture dir> [--image <screenshot>] [--passes <bench summary.json | engine.log>]

The capture holds, per pass and pixel, the time its work took (the device clock, ns on NVIDIA) summed over the captured frames and how
many frames worked it. Per pass this draws the time a frame spends on each pixel (the sum over the frames:
a sub-sampled pass's pixels count only the frames that traced them), log-scaled in false colour over the
scene, and their sum over the passes; and prints how the cost gathers: the share of the pass's time in its
costliest 1, 5 and 25 % of pixels, and in each cell of a 16 x 9 grid over the image. With the passes' GPU
times (a bench summary's medians, or an engine log's last RTXPT_PASSES and GPU_PASSES lines), each pixel's
time is turned into its share of its pass's milliseconds. The time is one thread's, not the SM's
throughput: its sum ranks where the work is, as its share of a pass's time estimates it.
Writes heat_<pass>.png, heat_total.png and gpu_cost_report.json into the capture dir.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# The passes' GPU time names in a bench summary (gpu.byLeg or gpu, p50) and in the engine log.
SUMMARY_PASS = {"rtxpt_build": "rtxptBuildMillis", "rtxpt_fill": "rtxptFillMillis", "sharc_training": "rtxptCacheMillis",
                "clouds_view": "overlayMillis"}
LOG_PASS = {"rtxpt_build": ("RTXPT_PASSES", "build"), "rtxpt_fill": ("RTXPT_PASSES", "fill"),
            "sharc_training": ("RTXPT_PASSES", "cache"), "clouds_view": ("GPU_PASSES", "overlay")}


def turbo(x):
    """Google's Turbo colormap, polynomial fit (Mikhailov 2019), x in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)[..., None]
    r = np.array([0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943])
    g = np.array([0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604])
    b = np.array([0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973])
    powers = np.concatenate([x ** k for k in range(6)], axis=-1)
    return np.clip(np.stack([powers @ r, powers @ g, powers @ b], axis=-1), 0.0, 1.0)


def pass_millis(source, names):
    """Each pass's GPU milliseconds from a bench summary or an engine log, where they are there."""
    if source is None:
        return {}
    text = Path(source).read_text(encoding="utf-8", errors="replace")
    found = {}
    if source.endswith(".json"):
        gpu = json.loads(text)["gpu"]
        for name in names:
            key = SUMMARY_PASS.get(name)
            if key and key in gpu:
                found[name] = gpu[key]["p50"]
        return found
    for name in names:
        tag, field = LOG_PASS.get(name, (None, None))
        if tag is None:
            continue
        lines = [line for line in text.splitlines() if f"] {tag} " in line]
        if lines:
            match = re.search(rf"\b{field}=([\d.]+)", lines[-1])
            if match:
                found[name] = float(match.group(1))
    return found


def background(path, width, height):
    """The scene, resized to the render's pixels and dimmed to grey under the heat."""
    if path is None:
        return np.full((height, width, 3), 0.15)
    image = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    grey = np.asarray(image, dtype=np.float64).mean(axis=-1, keepdims=True) / 255.0
    return np.repeat(grey, 3, axis=-1) * 0.55


def draw(per_frame, base, title, path):
    """Log-scaled heat (the 1st to the 99.9th percentile of the worked pixels) over the dimmed scene."""
    worked = per_frame[per_frame > 0]
    if worked.size == 0:
        return
    low, high = np.percentile(worked, 1.0), np.percentile(worked, 99.9)
    level = np.log(np.maximum(per_frame, low) / low) / max(np.log(high / low), 1e-9)
    colour = turbo(level)
    alpha = np.where(per_frame > 0, 0.35 + 0.6 * np.clip(level, 0.0, 1.0), 0.0)[..., None]
    picture = base * (1.0 - alpha) + colour * alpha
    image = Image.fromarray((picture * 255.0 + 0.5).astype(np.uint8))
    canvas = ImageDraw.Draw(image)
    height = image.height
    bar = turbo(np.linspace(0.0, 1.0, 256))
    for i in range(256):
        canvas.line([(20 + i, height - 40), (20 + i, height - 22)], fill=tuple(int(c * 255) for c in bar[i]))
    canvas.text((20, height - 60), f"{title}: ns a frame per pixel, log scale", fill=(255, 255, 255))
    canvas.text((20, height - 18), f"{low:,.0f}", fill=(255, 255, 255))
    canvas.text((240, height - 18), f"{high:,.0f}", fill=(255, 255, 255))
    image.save(path)


def gathering(per_frame):
    """The share of the time in the costliest 1, 5 and 25 % of pixels, and a 16 x 9 grid's shares."""
    flat = np.sort(per_frame.ravel())[::-1]
    total = flat.sum()
    if total <= 0:
        return {}, None
    shares = {f"top{p}%": float(flat[: max(1, int(flat.size * p / 100))].sum() / total) for p in (1, 5, 25)}
    height, width = per_frame.shape
    grid = np.zeros((9, 16))
    for row in range(9):
        for column in range(16):
            cell = per_frame[row * height // 9:(row + 1) * height // 9, column * width // 16:(column + 1) * width // 16]
            grid[row, column] = cell.sum() / total
    return shares, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("capture")
    parser.add_argument("--image")
    parser.add_argument("--passes")
    args = parser.parse_args()
    out = Path(args.capture)
    meta = json.loads((out / "gpu_cost.json").read_text(encoding="utf-8"))
    width, height, frames, names = meta["width"], meta["height"], meta["frames"], meta["passes"]
    cells = np.fromfile(out / "gpu_cost.bin", dtype=np.float32).reshape(len(names), height, width, 2)
    base = background(args.image, width, height)
    millis = pass_millis(args.passes, names)
    report = {"width": width, "height": height, "frames": frames, "passes": {}}
    total = np.zeros((height, width))
    print(f"{width} x {height}, {frames} frames")
    print(f"{'pass':16} {'worked':>8} {'ns/visit':>10} {'ms-sum':>9} {'ms':>6} {'top1%':>6} {'top5%':>6} {'top25%':>7}")
    for index, name in enumerate(names):
        summed, count = cells[index, ..., 0].astype(np.float64), cells[index, ..., 1]
        per_frame = summed / max(frames, 1)
        worked = float((count > 0).mean())
        shares, grid = gathering(per_frame)
        if not shares:
            print(f"{name:16} {'none':>8}")
            continue
        mean_worked = float(summed[count > 0].sum() / max(count[count > 0].sum(), 1))
        ms = millis.get(name)
        print(f"{name:16} {worked:8.0%} {mean_worked:10,.0f} {per_frame.sum() / 1e6:9.2f} "
              f"{ms if ms is not None else float('nan'):6.2f} {shares['top1%']:6.1%} {shares['top5%']:6.1%} {shares['top25%']:7.1%}")
        draw(per_frame, base, name, out / f"heat_{name}.png")
        total += per_frame
        entry = {"worked": worked, "ns_per_visit": mean_worked, "thread_ms_per_frame": per_frame.sum() / 1e6,
                 "gathering": shares, "grid16x9": np.round(grid, 4).tolist()}
        if ms is not None:
            entry["ms"] = ms
            # Each grid cell's share of the pass's milliseconds.
            entry["grid16x9_ms"] = np.round(grid * ms, 4).tolist()
        report["passes"][name] = entry
    draw(total, base, "all passes", out / "heat_total.png")
    (out / "gpu_cost_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"written: {out / 'heat_total.png'} and heat_<pass>.png, {out / 'gpu_cost_report.json'}")


if __name__ == "__main__":
    main()
