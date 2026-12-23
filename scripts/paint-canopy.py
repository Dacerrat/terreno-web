"""Paints the scrub of the real maps as it is seen from the air: public/textures/grass/canopy.webp

    python scripts/paint-canopy.py [preview.png]

Beyond a few hundred metres the ground itself has to look like the plants that stand on it. This is 112 x 112 m of them,
without a seam: some nine thousand bushes in thickets, with smaller plants between them, of the sizes `scrubPlant` (src/vegetation/wildScrub.ts) gives them.
Left half: light that reaches each point from the whole sky, times the plant's own tone; 0.5 on average. Right half:
height, 0 to 3.2 m. The shader (`canopyAt` in src/terrain/layeredRock.ts) adds the sun, wherever it stands.
Needs numpy, opencv and Pillow.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "public" / "textures" / "grass" / "canopy.webp"
N, METRES, TOP = 1024, 112.0, 3.2
PPM = N / METRES
CELLS = 17  # thickets per side, 6.6 m apart


def soft(img, metres):
    """Blur that wraps around."""
    pad = min(N // 2, int(metres * PPM * 3) + 2)
    return cv2.GaussianBlur(np.pad(img, pad, "wrap"), (0, 0), metres * PPM)[pad:-pad, pad:-pad]


def main():
    r = np.random.default_rng(12)
    height = np.zeros((N, N), np.float32)
    tone = np.ones((N, N), np.float32)
    own = r.random((CELLS, CELLS, 5))
    step = METRES / CELLS

    def thicket(x, z):
        """How far from the middle of its thicket a point is (1 at the rim), and how tall and dark that thicket is."""
        gx, gz = x / step, z / step
        best = (9.0, 0.5, 0.5)
        for j in range(int(gz) - 1, int(gz) + 2):
            for i in range(int(gx) - 1, int(gx) + 2):
                o = own[j % CELLS, i % CELLS]
                d = np.hypot(gx - (i + 0.15 + 0.7 * o[0]), gz - (j + 0.15 + 0.7 * o[1])) / (0.4 + 0.5 * o[2])
                if d < best[0]:
                    best = (d, o[3], o[4])
        return best

    under = 11000  # heather, young gorse and grass that fill the gaps
    for i in range(under + 9400):
        x, z = r.random(2) * METRES
        t, tall, dark = thicket(x, z)
        rim = min(t, 1.0)
        if i < under:
            h = r.uniform(0.12, 0.42)
            w = r.uniform(0.5, 1.15)
        else:
            h = (0.35 + 1.25 * tall**1.4) * np.sqrt(1 - 0.78 * rim * rim) * np.exp((r.random(3).sum() - 1.5) * 0.45)
            h = float(np.clip(h * (1.5 if r.random() > 0.97 else 1.0), 0.22, 3.0))
            w = (0.8 + 0.85 * min(h, 2.0)) * r.uniform(0.84, 1.26)
        half = int(w * 0.62 * PPM) + 2
        cx, cz = x * PPM, z * PPM
        ix, iz = np.arange(int(cx) - half, int(cx) + half + 1), np.arange(int(cz) - half, int(cz) + half + 1)
        dx, dz = np.meshgrid((ix - cx) / PPM, (iz - cz) / PPM)
        a = np.arctan2(dz, dx)
        p = r.uniform(0, 6.28, 3)
        outline = 1 + 0.13 * np.sin(3 * a + p[0]) + 0.1 * np.sin(5 * a + p[1]) + 0.07 * np.sin(9 * a + p[2])
        q = (dx * dx + dz * dz) / (w / 2 * outline) ** 2
        dome = np.where(q < 1, h * np.sqrt(np.clip(1 - q, 0, 1)) ** 0.85, 0)
        dome *= 1 + 0.2 * (r.random(dome.shape) - 0.5)
        sel = np.ix_(iz % N, ix % N)
        now = height[sel]
        wins = dome > now
        height[sel] = np.where(wins, dome, now)
        tone[sel] = np.where(wins, (0.9 + 0.2 * r.random()) * (0.92 + 0.16 * dark), tone[sel])

    # Sprays of leaves, a hand or two wide.
    height *= 1 + 0.35 * (soft(r.random((N, N)).astype(np.float32), 0.14) - 0.5) * 4
    height = np.clip(height, 0, TOP)
    sky = np.ones((N, N), np.float32)
    for reach, weight in ((0.3, 0.5), (0.8, 0.75), (2.0, 0.6)):
        sky *= 1 / (1 + weight * np.clip(soft(height, reach) - height, 0, None) / (reach * 0.6))
    ground = np.clip(1 - height / 0.18, 0, 1)
    shade = sky * tone * (0.82 + 0.3 * np.clip(height / 1.6, 0, 1)) * (1 - 0.35 * ground)
    shade /= shade.mean() * 2
    print(f"tapado {(height > 0.1).mean():.2f}  altura media {height.mean():.2f} m  luz {np.percentile(shade, [2, 50, 98]).round(2)}")
    both = np.hstack([np.clip(shade, 0, 1), height / TOP])
    Image.fromarray((both * 255).round().astype(np.uint8)).convert("RGB").save(OUT, quality=90, method=5)
    print(OUT.stat().st_size // 1024, "KB")
    if len(sys.argv) > 1:
        # As the shader lights it: olive scrub, sun from the upper left.
        gz, gx = np.gradient(height, 1 / PPM)
        n = np.dstack([-gx * 0.6, -gz * 0.6, np.ones_like(gx)])
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        sun = np.array([-0.55, -0.45, 0.7])
        cast = np.roll(height, (int(0.65 * 1.5 * PPM), int(0.78 * 1.5 * PPM)), (0, 1)) - height - 1.5 * 0.98
        light = 0.35 + 0.95 * np.clip(n @ (sun / np.linalg.norm(sun)), 0, 1) * (1 - 0.55 * np.clip((cast + 0.2) / 0.7, 0, 1))
        rgb = np.array([0.08, 0.085, 0.031]) * (shade * 2 * light)[..., None] * 1.6
        Image.fromarray((np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(sys.argv[1])


if __name__ == "__main__":
    main()
