"""Wave-model candidates for the water, in the offline lab: the same lake, camera and sky, different surfaces.

The engine's present waves are 64 travelling sines (tools/water-lab.py); each octave holds about eight of them, too few for
a wind sea's directional spectrum, so they interfere into contour rings and blobby glitter ("pattern, no fluidity, no
life", owner 11-26). These surfaces are made as the sea is: FFT cascades of a wind spectrum (Tessendorf 2001; JONSWAP-like
peak, a k^-3 saturated tail and a capillary roll-off; Donelan-Banner heading spread), each cascade a band of wavelengths,
the finest in two independent tiles at other scales and turns so no tile's repeat shows, their slopes in mip chains read by
the pixel's anisotropic footprint (the filtered-away slope variance leaning the facets, as the engine's WaterWaveSlope).

    python tools/water-lab-spectral.py still  chop [--yaw 20 --pitch 28 --height 2.0 --time 3.0]
    python tools/water-lab-spectral.py video  chop,gusts,calm,current [--seconds 2 --fps 60]

Models: current (the engine's sines), chop (a plain wind sea), swell (chop and a long crossing swell), gusts (ripples in
patches that drift downwind), calm (glassy), pick (the chop with the gusts at half depth, as the engine has it). Output goes to results/water-lab/candidates/. It judges the wave field and the
glitter at one sample a pixel; not Ray Reconstruction, the mesh, the shore or the bottom.
"""
import argparse
import importlib.util
import math
import os
import subprocess
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('waterlab', os.path.join(HERE, 'water-lab.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

G = 9.81
TENSION = 7.28e-5


# ---------------------------------------------------------------- environment (what the water mirrors)
_FIELDS = {}


def gauss_field(x, y, seed, count=40, lo=0.5, hi=8.0, t=0.0, drift=(0.0, 0.0), speed=0.0):
    """A smooth random field of unit variance: `count` plane waves, wavelengths lo..hi (log spaced), random headings;
    each travels at `speed` (m/s along its heading) and the whole drifts by `drift` (m/s)."""
    key = (seed, count, lo, hi)
    if key not in _FIELDS:
        rng = np.random.default_rng(seed)
        lam = lo * (hi / lo) ** ((np.arange(count) + rng.random(count)) / count)
        th = rng.random(count) * 2 * np.pi
        ph = rng.random(count) * 2 * np.pi
        _FIELDS[key] = (2 * np.pi / lam, th, ph)
    k, th, ph = _FIELDS[key]
    out = np.zeros_like(x)
    xx = x - drift[0] * t
    yy = y - drift[1] * t
    for i in range(len(k)):
        out += np.cos(k[i] * (xx * np.cos(th[i]) + yy * np.sin(th[i])) - speed * k[i] * t + ph[i])
    return out * math.sqrt(2.0 / len(k))


SUN = np.array([0.55, 0.5, 0.3])
SUN /= np.linalg.norm(SUN)


def environment(d):
    """Radiance seen along unit directions d (N,3): a Minecraft-ish sky, clouds, two ridges and a tree line, the sun."""
    up = np.clip(d[:, 1], -1, 1)
    horizon = np.exp(-np.clip(up, 0, 1) * 4.0)
    zenith = np.array([0.16, 0.34, 0.78])
    haze = np.array([0.62, 0.72, 0.85])
    sky = zenith[None] * (1 - horizon)[:, None] + haze[None] * horizon[:, None]
    ok = up > 0.03
    cx = d[:, 0] / np.maximum(up, 0.05) * 3.0
    cz = d[:, 2] / np.maximum(up, 0.05) * 3.0
    c = gauss_field(cx, cz, 3, 48, 1.2, 14.0)
    cover = np.clip((c - 0.05) * 0.9 + 0.35, 0, 1)
    cover = cover * cover * (3 - 2 * cover) * ok * np.clip(up * 7, 0, 1)
    sky = sky * (1 - 0.85 * cover)[:, None] + np.array([0.97, 0.97, 0.98])[None] * (0.85 * cover)[:, None]
    cs = np.clip((d * SUN[None]).sum(-1), 0, 1)
    glow = (cs ** 1500) * 350.0 + (cs ** 25) * 0.6
    sky = sky + glow[:, None] * np.array([1.0, 0.93, 0.8])[None] * (1 - 0.7 * cover)[:, None]
    az = np.arctan2(d[:, 2], d[:, 0])
    far = 0.035 + 0.045 * (gauss_field(az * 2.0, az * 0, 11, 12, 0.3, 4.0) * 0.5 + 0.5)
    near = 0.012 + 0.030 * (gauss_field(az * 3.0, az * 0, 12, 12, 0.3, 3.0) * 0.5 + 0.5)
    trees = 0.007 * (gauss_field(az * 90.0, az * 0, 7, 30, 0.1, 2.0) * 0.5 + 0.5)
    far_c = 0.5 * np.array([0.34, 0.46, 0.55]) + 0.5 * haze
    far_c = np.broadcast_to(far_c, sky.shape) * (0.9 + 0.1 * np.clip((far - up) / 0.05, 0, 1))[:, None]
    shade = 0.5 + 0.5 * gauss_field(az * 140.0, up * 600.0, 5, 40, 0.1, 3.0)
    near_c = np.stack([0.045 + 0.04 * shade, 0.085 + 0.06 * shade, 0.04 + 0.025 * shade], -1) * np.clip(0.55 + (near + trees - up) * 18, 0.55, 1.2)[:, None]
    out = np.where((up < far)[:, None], far_c, sky)
    out = np.where((up < near + trees)[:, None], near_c, out)
    return out


def fresnel(cos_i):
    return base.fresnel(cos_i)


# ---------------------------------------------------------------- surfaces
class PlaneSum:
    """The engine's present field: a sum of travelling sines, shaded by water-lab.py's own."""

    def __init__(self, wind):
        self.wind = wind
        self.name = 'current'

    def at(self, t):
        self.waves = base.make_waves(self.wind, t)
        return self


def spectrum_grid(L, N, band, wind, heading, spreadfun, rng):
    """h0(k) for a periodic tile: JONSWAP-like wind sea with k^-3 saturation and a capillary roll-off, windowed to a band
    (wavelengths lo..hi, m) with smooth edges. Returns (h0 complex NxN, kx, kz, omega)."""
    n = np.fft.fftfreq(N, 1.0 / N)
    kx, kz = np.meshgrid(2 * np.pi * n / L, 2 * np.pi * n / L, indexing='xy')
    k = np.hypot(kx, kz)
    k[0, 0] = 1e-6
    theta = np.arctan2(kz, kx) - heading
    omega = np.sqrt(G * k + TENSION * k ** 3)
    # Elfouhaily-style omnidirectional curvature spectrum B(k) = k^3 F(k): long wave peak, saturated tail ~ constant to the
    # capillary range, then capillary fall. Peak wavenumber from the wind (fetch-limited lake).
    U = wind
    kp = G / max(U, 1.0) ** 2 * 3.0       # peak (rad/m): a lake's short fetch peak, wavelength ~ U^2 / (1.5 g)
    cp = np.sqrt(G / kp)
    B = 0.5 * 0.0081 * np.exp(-1.25 * (kp / k) ** 2) * (3.3 ** np.exp(-((np.sqrt(k / kp) - 1) ** 2) / (2 * 0.08 ** 2))) / (1 + (k / 363.0) ** 2)
    # elevation spectrum F(k) = B / k^3 over the 2D plane with spreading D(theta)
    D = spreadfun(k, kp, theta)
    S = B / k ** 4 * D / (2 * np.pi)      # S(kx,kz) = F(k) D / k, F = B/k^3
    dk = (2 * np.pi / L) ** 2
    amp = np.sqrt(np.maximum(S, 0) * dk)
    lo, hi = band
    kk = 2 * np.pi / np.maximum(k, 1e-6)  # wavelength
    # smooth log windows
    wl = 1 / (1 + (lo / kk) ** 6) if lo else 1.0
    wh = 1 / (1 + (kk / hi) ** 6) if hi else 1.0
    amp = amp * wl * wh
    amp[0, 0] = 0
    xi = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2)
    return amp * xi, kx, kz, omega


def sech_spread(k, kp, theta, narrow=1.0):
    r = np.maximum(k / kp, 1e-3)
    beta = np.where(r < 0.95, 2.61 * r ** 1.3, np.where(r < 1.6, 2.28 * r ** -1.3, 10 ** (-0.4 + 0.8393 * np.exp(-0.567 * np.log(r * r)))))
    beta = beta * narrow
    c = np.cosh(np.minimum(beta * np.abs(((theta + np.pi) % (2 * np.pi)) - np.pi), 40))
    return beta / (2 * np.tanh(beta * np.pi) * c * c)


class Cascade:
    def __init__(self, L, N, band, wind, heading, seed, gain=1.0, rot=0.0, narrow=1.0, spread_floor=0.0):
        rng = np.random.default_rng(seed)
        sf = lambda k, kp, th: sech_spread(k, kp, th, narrow) * (1 - spread_floor) + spread_floor / (2 * np.pi)
        self.h0, self.kx, self.kz, self.om = spectrum_grid(L, N, band, wind, heading, sf, rng)
        # complex conj partner at -k
        self.h0m = np.conj(np.roll(np.flip(self.h0, (0, 1)), 1, (0, 1)))
        self.L, self.N, self.gain, self.rot = L, N, gain, rot
        self.cr, self.sr = math.cos(rot), math.sin(rot)

    def slopes(self, t, tscale=1.0, choppy=0.0):
        e = np.exp(1j * self.om * t * tscale)
        hk = self.h0 * e + self.h0m * np.conj(e)
        sx = np.fft.ifft2(1j * self.kx * hk).real * self.N * self.N * self.gain
        sz = np.fft.ifft2(1j * self.kz * hk).real * self.N * self.N * self.gain
        out = [sx, sz]
        if choppy > 0:
            k = np.maximum(np.hypot(self.kx, self.kz), 1e-6)
            Dx = np.fft.ifft2(-1j * self.kx / k * hk).real * self.N * self.N * self.gain
            Dz = np.fft.ifft2(-1j * self.kz / k * hk).real * self.N * self.N * self.gain
            Dxx = np.fft.ifft2(self.kx * self.kx / k * hk).real * self.N * self.N * self.gain
            Dzz = np.fft.ifft2(self.kz * self.kz / k * hk).real * self.N * self.N * self.gain
            Dxz = np.fft.ifft2(self.kx * self.kz / k * hk).real * self.N * self.N * self.gain
            # displaced surface normal: s' = s (I + choppy gradD)^-1
            a, b, c, d = 1 + choppy * Dxx, choppy * Dxz, choppy * Dxz, 1 + choppy * Dzz
            det = a * d - b * c
            det = np.where(np.abs(det) < 0.25, 0.25 * np.sign(det + 1e-9), det)
            sx2 = (sx * d - sz * c) / det
            sz2 = (-sx * b + sz * a) / det
            out = [sx2, sz2]
            self.jac = det
        return out


def mips(sx, sz):
    """Box mip chain of slope and its second moments, (N,N,5): sx, sz, sx^2, sz^2, sx*sz."""
    f = np.stack([sx, sz, sx * sx, sz * sz, sx * sz], -1)
    chain = [f]
    while chain[-1].shape[0] > 1:
        a = chain[-1]
        n = a.shape[0] // 2
        chain.append(a.reshape(n, 2, n, 2, 5).mean((1, 3)))
    return chain


def sample_chain(chain, L, u, v, level):
    """Trilinear sample of the chain at tile coordinates (u,v in metres), mip level (float array)."""
    N = chain[0].shape[0]
    res = np.zeros(u.shape + (5,))
    lv = np.clip(level, 0, len(chain) - 1.001)
    l0 = np.floor(lv).astype(int)
    fr = lv - l0
    for l in np.unique(l0):
        for off, wgt in ((0, 1 - fr), (1, fr)):
            sel = (l0 == l)
            if not sel.any():
                continue
            ll = min(l + off, len(chain) - 1)
            a = chain[ll]
            n = a.shape[0]
            x = u[sel] / L * n - 0.5
            y = v[sel] / L * n - 0.5
            x0 = np.floor(x).astype(int)
            y0 = np.floor(y).astype(int)
            fx = (x - x0)[:, None]
            fy = (y - y0)[:, None]
            x0 %= n
            y0 %= n
            x1 = (x0 + 1) % n
            y1 = (y0 + 1) % n
            val = (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x1] * fx * (1 - fy) + a[y1, x0] * (1 - fx) * fy + a[y1, x1] * fx * fy)
            res[sel] += val * wgt[sel][:, None]
    return res


class Spectral:
    """Sum of periodic FFT cascades; each cascade can have a rotation and two independent tiles of the same band."""

    def __init__(self, cascades, tscale=1.0, choppy=0.0, name='spectral', mods=None):
        self.cascades = cascades
        self.tscale = tscale
        self.choppy = choppy
        self.name = name
        self.mods = mods or [None] * len(cascades)

    def at(self, t):
        self.chains = []
        for i, c in enumerate(self.cascades):
            ts = self.tscale[i] if isinstance(self.tscale, (list, tuple)) else self.tscale
            sx, sz = c.slopes(t, ts, self.choppy)
            self.chains.append(mips(sx, sz))
        self.t = t
        return self

    def slope(self, hit, footprint, tov, ntap=4):
        """anisotropic filtered slope (N,2) and unresolved variance along the view (N,)."""
        c = np.maximum(np.abs(tov[:, 1]), 0.04)
        flat = np.hypot(tov[:, 0], tov[:, 2])
        along = np.stack([tov[:, 0], tov[:, 2]], -1) / np.maximum(flat, 1e-4)[:, None]
        # footprint widths (as the engine: along wider by 1/sqrt(c), across narrower by sqrt(c))
        w_al = footprint / np.sqrt(c) * base.FILTER_WIDTH
        w_ac = footprint * np.sqrt(c) * base.FILTER_WIDTH
        slope = np.zeros((len(c), 2))
        var_al = np.zeros(len(c))
        for cas, chain, mod in zip(self.cascades, self.chains, self.mods):
            texel = cas.L / cas.N
            # taps along 'along' covering +-1 sigma of the footprint
            acc = np.zeros((len(c), 5))
            lvl = np.log2(np.maximum(w_ac * 1.6 / texel, 1e-6))
            for j in range(ntap):
                off = ((j + 0.5) / ntap - 0.5) * 2.0 * w_al * 1.0
                p = hit + along * off[:, None]
                u = p[:, 0] * cas.cr + p[:, 1] * cas.sr
                v = -p[:, 0] * cas.sr + p[:, 1] * cas.cr
                u = u % cas.L
                v = v % cas.L
                # level: across width isotropic per tap, plus the along-span each tap covers
                tapw = np.hypot(w_ac, w_al * 2.0 / ntap)
                level = np.log2(np.maximum(tapw * 1.6 / texel, 1e-6))
                acc += sample_chain(chain, cas.L, u, v, level) / ntap
            sxy = np.stack([acc[:, 0], acc[:, 1]], -1)
            # rotate slopes back from the cascade's frame
            sxw = sxy[:, 0] * cas.cr - sxy[:, 1] * cas.sr
            szw = sxy[:, 0] * cas.sr + sxy[:, 1] * cas.cr
            m = mod(hit, self.t) if mod else 1.0
            slope[:, 0] += sxw * m
            slope[:, 1] += szw * m
            # unresolved variance: E[s^2] - E[s]^2, projected on 'along', in the cascade frame (rotate along into it)
            al_x = along[:, 0] * cas.cr + along[:, 1] * cas.sr
            al_z = -along[:, 0] * cas.sr + along[:, 1] * cas.cr
            exx = acc[:, 2] - acc[:, 0] ** 2
            ezz = acc[:, 3] - acc[:, 1] ** 2
            exz = acc[:, 4] - acc[:, 0] * acc[:, 1]
            var_al += np.maximum(exx * al_x ** 2 + ezz * al_z ** 2 + 2 * exz * al_x * al_z, 0) * m * m
        return slope, var_al, along


def shade_spectral(surface, hit, footprint, tov):
    slope, unresolved, along = surface.slope(hit, footprint, tov)
    c = np.maximum(np.abs(tov[:, 1]), 0.04)
    t = np.sqrt(np.maximum(1 - c * c, 0)) / np.maximum(c, 0.02)
    s = np.sqrt(unresolved)
    slope = slope - (unresolved * t / (1 + s * t))[:, None] * along
    n = np.stack([-slope[:, 0], np.ones(len(c)), -slope[:, 1]], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return base.view_normal(n, tov)


def render(surface, camera, yaw, pitch, width=1280, height=720, vfov=70.0, samples=1, seed=1, plane=False):
    rng = np.random.default_rng(seed)
    yaw_r, pitch_r = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(pitch_r) * math.cos(yaw_r), -math.sin(pitch_r), math.cos(pitch_r) * math.sin(yaw_r)])
    right = np.array([-math.sin(yaw_r), 0, math.cos(yaw_r)])
    up = np.cross(right, fwd)
    half = math.tan(math.radians(vfov) / 2)
    spread = 2 * half / height
    ys, xs = np.mgrid[0:height, 0:width]
    total = np.zeros((ys.size, 3))
    for s in range(samples):
        jx = rng.random(ys.shape) if samples > 1 else 0.5
        jy = rng.random(ys.shape) if samples > 1 else 0.5
        u = ((xs + jx) / width * 2 - 1) * half * width / height
        v = -((ys + jy) / height * 2 - 1) * half
        d = fwd + u[..., None] * right + v[..., None] * up
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        down = d[:, 1] < -0.003
        dd = d[down]
        t = -camera[1] / dd[:, 1]
        hit = np.stack([dd[:, 0] * t + 50.0, dd[:, 2] * t + 50.0], -1)
        tov = -dd
        footprint = spread * t / np.sqrt(np.maximum(np.abs(dd[:, 1]), 0.04))
        if plane:
            n = base.shade(surface.waves, hit, footprint, tov)
        else:
            n = shade_spectral(surface, hit, footprint, tov)
        refl = dd - 2 * (dd * n).sum(-1, keepdims=True) * n
        f = fresnel(np.clip((tov * n).sum(-1), 0, 1))[:, None]
        bodyc = np.array([0.025, 0.07, 0.075])
        radiance = np.empty((len(d), 3))
        radiance[down] = f * environment(refl) + (1 - f) * bodyc
        radiance[~down] = environment(d[~down])
        total += radiance
    return (total / samples).reshape(ys.shape + (3,))


def tonemap(image):
    x = image / (1 + image * 0.6)
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


# ---------------------------------------------------------------- candidates
CM = lambda U: 0.003 + 0.00512 * U
TS4 = [1.4, 1.4, 1.0, 1.0]


def calibrate(casc, target):
    tot = 0.0
    for c in casc:
        sx, sz = c.slopes(0.0)
        tot += float((sx ** 2 + sz ** 2).mean())
    g = (target / tot) ** 0.5
    for c in casc:
        c.gain = g


def gust(scale, lo_gain, hi_gain, heading, speed, seed, coverage=0.0):
    """A modulation: patches of `scale` m that drift downwind at `speed`, between lo_gain (glassy) and hi_gain (gust)."""
    drift = (speed * math.cos(heading), speed * math.sin(heading))

    def f(hit, t):
        g = gauss_field(hit[:, 0], hit[:, 1], seed, 30, scale * 0.5, scale * 2.5, t=t, drift=drift, speed=0.15)
        w = np.clip((g + coverage) * 1.1 + 0.5, 0, 1)
        w = w * w * (3 - 2 * w)
        return lo_gain + (hi_gain - lo_gain) * w
    return f


def make_candidate(name, wind_heading=0.0):
    h = wind_heading
    if name == 'current':
        return PlaneSum(4.0)
    if name == 'chop':      # a plain wind sea
        U = 4.0
        casc = [Cascade(200, 256, (3.0, None), U, h, 1), Cascade(24.3, 256, (0.35, 3.0), U, h, 2),
                Cascade(6.1, 512, (0.04, 0.35), U, h, 3, rot=0.3), Cascade(4.4, 512, (0.04, 0.35), U, h, 4, rot=-0.5)]
        for c in casc[2:]:
            c.gain = 1
        calibrate(casc, 0.35 * CM(U))
        return Spectral(casc, tscale=TS4, name='chop')
    if name == 'swell':     # the chop with a long gentle swell crossing it from another heading
        U = 4.0
        casc = [Cascade(200, 256, (3.0, None), U, h, 11), Cascade(24.3, 256, (0.35, 3.0), U, h, 12),
                Cascade(6.1, 512, (0.04, 0.35), U, h, 13, rot=0.3), Cascade(4.4, 512, (0.04, 0.35), U, h, 14, rot=-0.5)]
        calibrate(casc, 0.30 * CM(U))
        sw = Cascade(200, 256, (6.0, None), 9.0, h + 1.0, 15, narrow=3.0)
        sx, sz = sw.slopes(0.0)
        sw.gain = math.sqrt(0.0016 / float((sx ** 2 + sz ** 2).mean()))
        return Spectral([sw] + casc, tscale=[1.4] + TS4, name='swell')
    if name == 'gusts':     # ripples come and go in patches that drift downwind
        U = 5.0
        casc = [Cascade(200, 256, (3.0, None), U, h, 21), Cascade(24.3, 256, (0.35, 3.0), U, h, 22),
                Cascade(6.1, 512, (0.04, 0.35), U, h, 23, rot=0.3), Cascade(4.4, 512, (0.04, 0.35), U, h, 24, rot=-0.5)]
        calibrate(casc, 0.35 * CM(U))
        g1 = gust(14.0, 0.25, 1.5, h, 0.7, 101)
        g2 = gust(9.0, 0.15, 1.6, h, 0.6, 102, coverage=0.1)
        return Spectral(casc, tscale=TS4, name='gusts', mods=[None, g1, g2, g2])
    if name == 'pick':      # the chop, its ripples in the gusts' patches at half their depth (the engine's)
        U = 4.0
        casc = [Cascade(200, 256, (3.0, None), U, h, 1), Cascade(24.3, 256, (0.35, 3.0), U, h, 2),
                Cascade(6.1, 512, (0.04, 0.35), U, h, 3, rot=0.3), Cascade(4.4, 512, (0.04, 0.35), U, h, 4, rot=-0.5)]
        calibrate(casc, 0.35 * CM(U))
        g1 = gust(14.0, 0.625 / 0.979, 1.25 / 0.979, h, 0.13 * U, 101)
        g2 = gust(9.0, 0.575 / 1.020, 1.3 / 1.020, h, 0.13 * U, 102, coverage=0.1)
        return Spectral(casc, tscale=TS4, name='pick', mods=[None, g1, g2, g2])
    if name == 'calm':      # low wind: glassy, a gentle roll, faint ripples
        U = 2.0
        casc = [Cascade(200, 256, (3.0, None), U, h, 31), Cascade(24.3, 256, (0.35, 3.0), U, h, 32),
                Cascade(6.1, 512, (0.04, 0.35), U, h, 33, rot=0.3), Cascade(4.4, 512, (0.04, 0.35), U, h, 34, rot=-0.5)]
        calibrate(casc, 0.0022)
        return Spectral(casc, tscale=TS4, name='calm')
    raise KeyError(name)


# ---------------------------------------------------------------- command line
NAMES = ['current', 'chop', 'swell', 'gusts', 'calm', 'pick']
OUT = os.path.join(os.path.dirname(HERE), 'results', 'water-lab', 'candidates')
_CACHE = {}


def _frame(job):
    name, view, yaw, pitch, height, t, width, rows, path = job
    if name not in _CACHE:
        _CACHE[name] = make_candidate(name)
    surface = _CACHE[name].at(t)
    image = render(surface, np.array([0.0, height, 0.0]), yaw, pitch, width=width, height=rows, plane=(name == 'current'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(tonemap(image)).save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['still', 'video'])
    parser.add_argument('models', help='comma-separated: ' + ', '.join(NAMES))
    parser.add_argument('--yaw', type=float, default=20.0)
    parser.add_argument('--pitch', type=float, default=28.0)
    parser.add_argument('--height', type=float, default=2.0)
    parser.add_argument('--time', type=float, default=3.0)
    parser.add_argument('--seconds', type=float, default=2.0)
    parser.add_argument('--fps', type=int, default=60)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--rows', type=int, default=540)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    names = args.models.split(',')
    frames = 1 if args.mode == 'still' else int(args.seconds * args.fps)
    jobs = [(n, 'v', args.yaw, args.pitch, args.height, args.time + i / args.fps, args.width, args.rows,
             os.path.join(OUT, n, 'f_%03d.png' % i)) for i in range(frames) for n in names]
    with Pool(args.workers) as pool:
        for path in pool.imap_unordered(_frame, jobs):
            pass
    if args.mode == 'video':
        for n in names:
            out = os.path.join(OUT, n + '.mp4')
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', os.path.join(OUT, n, 'f_%03d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '14', out], check=True)
            print(out)
    else:
        for n in names:
            print(os.path.join(OUT, n, 'f_000.png'))


if __name__ == '__main__':
    main()
