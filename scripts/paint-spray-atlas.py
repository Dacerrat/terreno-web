"""Paints the water that waves throw into the air: public/textures/spray.webp, 4 x 2 pictures.

Each is a cloud of thousands of drops flung along ragged threads, as a splash looks when its flight is frozen:
  top row     torn sheets and fingers of water, fresh from the blow
  bottom row  two of drops falling back in streaks, two of mist
Channels: R how much it covers, G the order in which it wears away (thin parts first), B light that gets to it from above.

    python scripts/paint-spray-atlas.py [out.webp]
"""
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

TILE = 256
S = TILE * 2  # painted at twice the size
rng = np.random.default_rng(20261223)


def fbm(size, octaves=5, start=4):
    out = np.zeros((size, size), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = start * 2**o
        out += amp * cv2.resize(rng.random((n + 1, n + 1)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        amp *= 0.55
    return (out - out.min()) / (out.max() - out.min())


def drops(canvas, x, y, r, blur=None):
    """Adds round drops (or short vertical strokes) with soft edges, by size."""
    for lo, hi in ((0, 0.8), (0.8, 1.3), (1.3, 2.1), (2.1, 3.4), (3.4, 9)):
        pick = (r >= lo) & (r < hi)
        if not pick.any():
            continue
        layer = np.zeros_like(canvas)
        ix, iy = x[pick].astype(int), y[pick].astype(int)
        ok = (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
        np.add.at(layer, (iy[ok], ix[ok]), (r[pick][ok] ** 2) * 3.0)
        mean = float(r[pick].mean())
        canvas += gaussian_filter(layer, (mean * 0.62 if blur is None else blur * mean, mean * 0.62)) * 1.0


def splash():
    cover = np.zeros((S, S), np.float32)
    foot = np.array([0.5 + rng.normal(0, 0.03), 0.93])
    for _ in range(rng.integers(9, 14)):
        angle = rng.normal(0, 0.36)
        length = rng.uniform(0.42, 0.86)
        bend = rng.normal(0, 0.35)
        start = foot + np.array([rng.normal(0, 0.085), 0.0])
        n = int(5200 * length)
        s = rng.random(n) ** 0.8
        heading = angle + bend * s
        px = start[0] + np.sin(heading) * length * s
        py = start[1] - np.cos(heading) * length * s
        # The thread thins out towards its tip and sheds drops to the sides.
        width = 0.05 * (1 - s) ** 1.2 + 0.006 + 0.02 * np.abs(np.sin(s * rng.uniform(9, 20) + rng.uniform(0, 6)))
        off = rng.standard_t(2.1, n) * width * 0.55
        px += np.cos(heading) * off
        py += np.sin(heading) * off + rng.normal(0, 0.008, n)
        size = np.minimum(8, 0.62 * (1 - rng.random(n)) ** (-1 / 2.4))
        drops(cover, px * S, py * S, size)
    # A few loose drops far from the rest.
    n = 260
    a, d = rng.normal(0, 0.75, n), rng.uniform(0.2, 0.88, n)
    drops(cover, (foot[0] + np.sin(a) * d) * S, (foot[1] - np.cos(a) * d) * S, np.minimum(6, 0.8 * (1 - rng.random(n)) ** (-1 / 1.8)))
    yy, xx = np.mgrid[0:S, 0:S] / S
    body = np.exp(-(((xx - foot[0]) / 0.2) ** 2 + ((yy - 0.84) / 0.17) ** 2)) * (0.35 + 1.5 * fbm(S, 6, 6) ** 2)
    return 1 - np.exp(-(cover * 0.42 + body * 1.5))


def falling():
    cover = np.zeros((S, S), np.float32)
    clumps = gaussian_filter(rng.random((S, S)).astype(np.float32), (70, 13))
    clumps = np.clip((clumps - np.percentile(clumps, 45)) / (np.percentile(clumps, 99) - np.percentile(clumps, 45)), 0, 1)
    yy, xx = np.mgrid[0:S, 0:S] / S
    fade = np.clip(1 - ((xx - 0.5) / 0.44) ** 2, 0, 1) * np.clip(1 - ((yy - 0.5) / 0.47) ** 2, 0, 1)
    p = (clumps**1.4 * fade + 0.03 * fade).ravel()
    at = rng.choice(S * S, 15000, p=p / p.sum())
    size = np.minimum(5, 0.6 * (1 - rng.random(at.size)) ** (-1 / 2.6))
    drops(cover, (at % S).astype(float), (at // S).astype(float), size, blur=5.0)
    return 1 - np.exp(-cover * 1.5)


def mist():
    yy, xx = np.mgrid[0:S, 0:S] / S - 0.5
    d = np.hypot(xx, yy) * 2
    return np.clip(fbm(S, 6, 3) * 1.25 - 0.18, 0, 1) * np.clip(1 - d, 0, 1) ** 1.3


def finish(cover):
    edge = np.minimum.reduce([np.arange(S), np.arange(S)[::-1]]) / 26
    cover = cover * np.clip(edge, 0, 1)[None, :] * np.clip(edge, 0, 1)[:, None]
    thick = gaussian_filter(cover, 9)
    order = np.clip(0.62 * thick / max(thick.max(), 1e-6) + 0.38 * fbm(S, 6, 8), 0, 1)
    above = np.cumsum(gaussian_filter(cover, 5), axis=0) / S
    light = np.exp(-above * 3.2)
    out = np.stack([cover, order, light], -1)
    return cv2.resize(out.astype(np.float32), (TILE, TILE), interpolation=cv2.INTER_AREA)


rows = [np.hstack([finish(splash()) for _ in range(4)]), np.hstack([finish(falling()), finish(falling()), finish(mist()), finish(mist())])]
atlas = (np.clip(np.vstack(rows), 0, 1) * 255 + 0.5).astype(np.uint8)
target = sys.argv[1] if len(sys.argv) > 1 else "public/textures/spray.webp"
cv2.imwrite(target, atlas[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 88])
print(target, atlas.shape)
