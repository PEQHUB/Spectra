"""Offline water lab: pictures of the water in seconds, no game, no GPU.

A CPU port of the engine's water shading on an open lake, seen by a pinhole camera at the frame's
internal resolution: the wave field (native/src/frame/water_waves.cpp), its sum filtered to the pixel's
anisotropic footprint with the filtered-away ripples leaning the facets (WaterWaveSlope, WaterLean) and
the bend to the view (WaterViewNormal) of native/shaders/rtxpt/minecraft_water.hlsli, a mirror of a sky
with a sun and Fresnel's equations. Every constant the engine holds as a named one is read from its
source, so the lab follows it; the lab's own are the camera, the sky and the water's body colour.

    python tools/water-lab.py still  <name> [--yaw 20 --pitch 30 --height 2.5 --wind 4 --time 0]
    python tools/water-lab.py frames <name> [--seconds 2 --fps 30]    (stills a frame apart, and their flicker)

A picture is one sample a pixel, as the path tracer's primary ray gives it, beside the same scene's mean
of 16 jittered samples (`_ideal`); a crop of the sun's glitter, where aliasing shows first, is `_glitter`.
Output goes to results/water-lab/. It does not model Ray Reconstruction, frame generation, the mesh, the
shore or the bottom: it judges the waves, the footprint filter and the glitter (owner, 11-24: "boxy and
squarey", "an ordered grid"), which 2 cm ripples drew as a grid of pixel-sized dashes.
"""
import argparse
import math
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return f.read()


def constant(text, name):
    return float(re.search(r'\b' + name + r'\b\s*(?:=|\s)\s*([0-9.]+)', text).group(1))


CPP = source('native/src/frame/water_waves.cpp')
HEADER = source('native/src/frame/water_waves.h')
HLSLI = source('native/shaders/rtxpt/minecraft_water.hlsli')
COUNT = int(constant(HEADER, 'kWaterWaveCount'))
TIME_SCALE = constant(HEADER, 'kWaterTimeScale')
SHORTEST = constant(CPP, 'kShortestWavelength')
LONGEST = constant(CPP, 'kLongestWavelength')
SHARE = constant(CPP, 'kSlopeShare')
DAMPING = float(re.search(r'std::pow\(length / 0\.3, ([0-9.]+)\)', CPP).group(1))
FILTER_WIDTH = constant(HLSLI, 'kWaterFilterWidth')
GRAZE = constant(HLSLI, 'kWaterGraze')
CAPILLARY = constant(CPP, 'kCapillary')
SPREAD = constant(CPP, 'kSpread')
MASK = (1 << 64) - 1


class Chance:
    """SplitMix64, as water_waves.cpp's."""

    def __init__(self):
        self.state = 0x9E3779B97F4A7C15

    def uniform(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        z ^= z >> 31
        return (z >> 11) * (1.0 / 9007199254740992.0)


def make_waves(wind, seconds, heading=0.0, gain=1.0, spread_override=None):
    """The field's waves: (kx, kz, height amplitude, phase at the origin now), make_water_waves."""
    chance = Chance()
    peak = 1.2 + 0.25 * wind
    ratio = (LONGEST / SHORTEST) ** (1.0 / COUNT)
    raw = []
    variance = 0.0
    for i in range(COUNT):
        length = SHORTEST * ratio ** (i + chance.uniform())
        x = length / peak
        slope = 1.0 if x <= 1.0 else x ** -1.25
        if length < 0.3:
            slope *= (length / 0.3) ** DAMPING
        slope *= min(max(math.sqrt(-2.0 * math.log(1.0 - 0.999 * chance.uniform())), 0.3), 2.2)
        spread = (2.0 * chance.uniform() - 1.0) * math.radians(spread_override or SPREAD)
        slope *= math.sqrt(0.35 + 0.65 * math.cos(spread) ** 2)
        raw.append((length, slope, heading + spread, 2.0 * math.pi * chance.uniform()))
        variance += 0.5 * slope * slope
    scale = math.sqrt(SHARE * (0.003 + 0.00512 * wind) / variance) * gain
    waves = []
    for length, slope, theta, phi in raw:
        k = 2.0 * math.pi / length
        omega = TIME_SCALE * math.sqrt(9.81 * k * (1.0 + (k / CAPILLARY) ** 2))
        waves.append((k * math.cos(theta), k * math.sin(theta), slope * scale / k, phi - omega * seconds))
    return waves


def sky(d, sun):
    up = np.clip(d[..., 1], 0.0, 1.0)
    horizon = np.exp(-up * 5.0)
    base = np.stack([0.30 + 0.45 * horizon, 0.45 + 0.35 * horizon, 0.85 + 0 * horizon], -1)
    base *= (0.55 + 0.45 * horizon)[..., None]
    c = np.clip((d * sun).sum(-1), 0.0, 1.0)
    glow = (c ** 600) * 400.0 + (c ** 20) * 0.8
    return base + glow[..., None] * np.array([1.0, 0.92, 0.8])


def fresnel(cos_i):
    n = 1.333
    sin_t2 = (1 - cos_i ** 2) / n ** 2
    cos_t = np.sqrt(np.maximum(1 - sin_t2, 0))
    rs = (cos_i - n * cos_t) / (cos_i + n * cos_t)
    rp = (n * cos_i - cos_t) / (n * cos_i + cos_t)
    return 0.5 * (rs * rs + rp * rp)


def view_normal(n, tov):
    """WaterViewNormal over a level face."""
    face = np.array([0.0, 1.0, 0.0])
    normal = np.where(((n * face).sum(-1) > 0)[:, None], n, face)
    facing = (normal * tov).sum(-1)
    bent = normal + (GRAZE - facing)[:, None] * tov
    bent /= np.linalg.norm(bent, axis=-1, keepdims=True)
    normal = np.where((facing < GRAZE)[:, None], bent, normal)
    refl = -tov - 2 * ((-tov) * normal).sum(-1, keepdims=True) * normal
    rise = refl[:, 1]
    fix = refl + (np.maximum(-rise, GRAZE) - rise)[:, None] * face
    fix /= np.linalg.norm(fix, axis=-1, keepdims=True)
    fix = fix + tov
    fix /= np.linalg.norm(fix, axis=-1, keepdims=True)
    return np.where((rise < GRAZE)[:, None], fix, normal)


def shade(waves, hit_xz, footprint, tov):
    """WaterWaveSlope with its footprint filter, WaterLean, WaterViewNormal: the mirror's normal."""
    c = np.maximum(np.abs(tov[:, 1]), 0.04)
    flat = np.hypot(tov[:, 0], tov[:, 2])
    along = np.stack([tov[:, 0], tov[:, 2]], -1) / np.maximum(flat, 1e-4)[:, None]
    across = np.stack([-along[:, 1], along[:, 0]], -1)
    width_along = footprint / np.sqrt(c) * FILTER_WIDTH
    width_across = footprint * np.sqrt(c) * FILTER_WIDTH
    slope = np.zeros((len(c), 2))
    unresolved = np.zeros(len(c))
    for kx, kz, amplitude, phase in waves:
        k = math.hypot(kx, kz)
        a = (kx * along[:, 0] + kz * along[:, 1]) * width_along
        p = (kx * across[:, 0] + kz * across[:, 1]) * width_across
        kept = np.exp(-0.5 * (a * a + p * p))
        ak = amplitude * k
        live = np.where(kept > 0.002, ak * kept * np.cos(phase + kx * hit_xz[:, 0] + kz * hit_xz[:, 1]), 0.0)
        slope[:, 0] += live * kx / k
        slope[:, 1] += live * kz / k
        lean = (kx * along[:, 0] + kz * along[:, 1]) / k
        unresolved += 0.5 * ak * ak * (1 - kept * kept) * lean * lean
    t = np.sqrt(np.maximum(1 - c * c, 0)) / np.maximum(c, 0.02)
    s = np.sqrt(unresolved)
    slope -= (unresolved * t / (1 + s * t))[:, None] * along
    n = np.stack([-slope[:, 0], np.ones(len(c)), -slope[:, 1]], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return view_normal(n, tov)


def render(waves, camera, yaw, pitch, width=1920, height=1080, vfov=70.0, samples=1, rows=None, seed=1):
    """The lake as the camera sees it: pixel samples (one centred, or `samples` jittered), linear radiance."""
    rng = np.random.default_rng(seed)
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(pitch) * math.cos(yaw), -math.sin(pitch), math.cos(pitch) * math.sin(yaw)])
    right = np.array([-math.sin(yaw), 0, math.cos(yaw)])
    up = np.cross(right, fwd)
    half = math.tan(math.radians(vfov) / 2)
    spread = 2 * half / height
    sun = np.array([0.55, 0.5, 0.3])
    sun /= np.linalg.norm(sun)
    y0, y1 = rows if rows else (0, height)
    ys, xs = np.mgrid[y0:y1, 0:width]
    total = np.zeros((ys.size, 3))
    for s in range(samples):
        jx = rng.random(ys.shape) if samples > 1 else 0.5
        jy = rng.random(ys.shape) if samples > 1 else 0.5
        u = ((xs + jx) / width * 2 - 1) * half * width / height
        v = -((ys + jy) / height * 2 - 1) * half
        d = fwd + u[..., None] * right + v[..., None] * up
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        down = d[:, 1] < -0.003
        t = np.where(down, -camera[1] / np.minimum(d[:, 1], -1e-6), 1e4)
        hit = np.stack([d[:, 0] * t + 50.0, d[:, 2] * t + 50.0], -1)
        tov = -d
        footprint = spread * t / np.sqrt(np.maximum(np.abs(d[:, 1]), 0.04))
        n = shade(waves, hit, footprint, tov)
        refl = d - 2 * (d * n).sum(-1, keepdims=True) * n
        f = fresnel(np.clip((tov * n).sum(-1), 0, 1))[:, None]
        body = np.array([0.02, 0.06, 0.07])
        radiance = np.where(down[:, None], f * sky(refl, sun) + (1 - f) * body, sky(d, sun))
        total += radiance
    return (total / samples).reshape(ys.shape + (3,))


def tonemap(image):
    x = image / (1 + image * 0.6)
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def save(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(tonemap(image)).save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['still', 'frames'])
    parser.add_argument('name')
    parser.add_argument('--yaw', type=float, default=20.0)
    parser.add_argument('--pitch', type=float, default=30.0)
    parser.add_argument('--height', type=float, default=2.5)
    parser.add_argument('--wind', type=float, default=4.0)
    parser.add_argument('--gain', type=float, default=1.0)
    parser.add_argument('--time', type=float, default=0.0)
    parser.add_argument('--spread', type=float, default=None, help='directional spread either side of the wind (degrees)')
    parser.add_argument('--seconds', type=float, default=2.0)
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height-px', type=int, default=1080)
    args = parser.parse_args()
    out = os.path.join(ROOT, 'results', 'water-lab', args.name)
    camera = np.array([0.0, args.height, 0.0])
    size = dict(width=args.width, height=args.height_px)
    print('waves', COUNT, 'from', SHORTEST, 'm; share', SHARE, '; time scale', TIME_SCALE, '; filter', FILTER_WIDTH)
    if args.mode == 'still':
        waves = make_waves(args.wind, args.time, gain=args.gain, spread_override=args.spread)
        one = render(waves, camera, args.yaw, args.pitch, **size)
        save(out + '.png', one)
        ideal = render(waves, camera, args.yaw, args.pitch, samples=16, **size)
        save(out + '_ideal.png', ideal)
        h, w = one.shape[:2]
        box = (int(w * 0.36), int(h * 0.45), int(w * 0.80), int(h * 0.88))
        crop = np.concatenate([one[box[1]:box[3], box[0]:box[2]], ideal[box[1]:box[3], box[0]:box[2]]], axis=0)
        save(out + '_glitter.png', crop)
        print(out + '.png', ' 1 sample vs 16: mean abs difference', float(np.abs(one - ideal).mean()))
    else:
        frames = int(args.seconds * args.fps)
        previous = None
        flicker = []
        for i in range(frames):
            image = render(make_waves(args.wind, args.time + i / args.fps, gain=args.gain, spread_override=args.spread), camera, args.yaw,
                           args.pitch, **size)
            save('%s_%03d.png' % (out, i), image)
            if previous is not None:
                flicker.append(float(np.abs(tonemap(image).astype(float) - tonemap(previous).astype(float)).mean()))
            previous = image
        print('mean change between frames (of 255):', round(float(np.mean(flicker)), 2), 'max', round(max(flicker), 2))


if __name__ == '__main__':
    main()
