"""Paints the short, grazed turf of the real maps seen from above: public/textures/grass/turf_{diff,nor}.webp

    python scripts/paint-turf.py [preview.png]

A patch of ground that repeats without a seam: tens of thousands of blades lying every way, each lit by how high it
stands, with some dry ones and the odd clover leaf. Nothing in it stands out, or the eye would find the repeat. Its mean colour is always MEAN (linear), because the ground shader
divides by it (`TURF_MEAN` in src/terrain/layeredRock.ts) and gives each field its own.
Needs numpy, opencv and Pillow.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "public" / "textures" / "grass"
SIZE, SS, METRES = 1024, 2, 1.6
MEAN = np.array([0.2, 0.24, 0.08])
N = SIZE * SS
PPM = N / METRES


def clumps(rng, cells):
    """Smooth 0-1 noise that repeats."""
    g = rng.random((cells, cells)).astype(np.float32)
    big = cv2.resize(np.tile(g, (3, 3)), (N * 3 // 4, N * 3 // 4), interpolation=cv2.INTER_CUBIC)
    third = big.shape[0] // 3
    return np.clip(cv2.resize(big[third : 2 * third, third : 2 * third], (N, N), interpolation=cv2.INTER_LINEAR), 0, 1)


def main():
    r = np.random.default_rng(3)
    colour = np.full((N, N, 3), (52, 50, 30), np.uint8)
    normal = np.full((N, N, 3), (128, 128, 255), np.uint8)
    thick = clumps(r, 9) * 0.6 + clumps(r, 23) * 0.4

    def fill(points, c, n):
        lo, hi = points.min(0), points.max(0)
        for dx in (-N, 0, N):
            for dy in (-N, 0, N):
                if hi[0] + dx < 0 or lo[0] + dx > N or hi[1] + dy < 0 or lo[1] + dy > N:
                    continue
                px = np.round((points + (dx, dy)) * 8).astype(np.int32)
                cv2.fillPoly(colour, [px], c, cv2.LINE_AA, 3)
                cv2.fillPoly(normal, [px], n, cv2.LINE_AA, 3)

    blades = 52000
    for i in range(blades):
        high = i / blades  # drawn from the ground up
        at = r.random(2) * N
        lush = thick[int(at[1]), int(at[0])]
        if r.random() > 0.8 + 0.2 * lush:
            continue
        turn = r.uniform(0, 2 * np.pi)
        d = np.array([np.cos(turn), np.sin(turn)])
        side = np.array([-d[1], d[0]])
        light = (0.5 + 0.55 * high) * (0.92 + 0.16 * lush) * r.uniform(0.84, 1.16)
        if r.random() < 0.012:
            size = r.uniform(0.004, 0.0062) * PPM
            for k in range(3):
                a = turn + k * 2.094
                c = at + np.array([np.cos(a), np.sin(a)]) * size
                ring = np.linspace(0, 2 * np.pi, 9)[:-1]
                pts = c + np.stack([np.cos(ring), np.sin(ring)], 1) * size * 0.92
                tone = np.array([92, 122, 58]) * light * r.uniform(0.92, 1.1)
                fill(pts, np.clip(tone, 0, 255).tolist(), (128 + 26 * np.cos(a), 128 - 26 * np.sin(a), 246))
            continue
        length = r.uniform(0.022, 0.062) * PPM * (0.75 + 0.5 * lush)
        width = r.uniform(0.0022, 0.0038) * PPM / 2
        bend = r.normal() * 0.35
        s = np.linspace(0, 1, 5)[:, None]
        rib = at + d * length * s + side * length * bend * s * s
        half = side * width * (1 - s**1.6)
        dry = r.random()
        tone = np.array([168, 156, 96]) if dry < 0.09 else np.array([124, 134, 66]) if dry < 0.3 else np.array([98, 124, 56])
        tone = (tone + r.normal() * 8) * light
        for sign, shade in ((1, 1.1), (-1, 0.88)):
            n = side * sign * 0.45
            fill(np.vstack([rib, (rib + half * sign)[::-1]]), np.clip(tone * shade, 0, 255).tolist(), (128 + 110 * n[0], 128 - 110 * n[1], 236))

    small = cv2.resize(colour.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lin = (small / 255) ** 2.2
    lin *= MEAN / lin.mean((0, 1))
    out = np.clip(lin, 0, 1) ** (1 / 2.2) * 255
    Image.fromarray(out.astype(np.uint8)).save(OUT / "turf_diff.webp", quality=88, method=5)
    nor = cv2.resize(normal, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    Image.fromarray(nor).save(OUT / "turf_nor.webp", quality=82, method=5)
    print("color medio (lineal)", ((out / 255) ** 2.2).mean((0, 1)).round(3), "contraste", ((out / 255) ** 2.2 @ [0.3, 0.59, 0.11]).std().round(3))
    if len(sys.argv) > 1:
        Image.fromarray(np.tile(out.astype(np.uint8), (1, 2, 1))).save(sys.argv[1])


if __name__ == "__main__":
    main()
