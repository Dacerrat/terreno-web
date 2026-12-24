"""Paints the plants of the real maps' scrub: public/textures/foliage/scrub_{albedo,normal}.webp

    python scripts/paint-scrub-atlas.py [preview.png]

Each plant is grown in 3D (stems, twigs, leaves and flowers with their own place and direction), lit by how deep it
lies in the crown, and drawn from the side, far parts first. Gorse and the bracken frond come from the island's atlas.
Needs numpy, scipy, opencv and Pillow. The layout is repeated in `scrubPicture` (src/vegetation/ProceduralGrass.ts):

    broom   | tree heath | bracken | flowers    512 x 1024 each
    gorse                | bramble              1024 x 1024
    heather              | gorse in flower      1024 x 1024
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

FOLIAGE = Path(__file__).resolve().parent.parent / "public" / "textures" / "foliage"
SS = 3  # supersampling
UP = np.array([0.0, 1.0, 0.0])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lumps(p, size):
    """0.62-1.25: light and shade by whole sprays, which is what survives when the plant is seen from afar."""
    x, y, z = np.asarray(p) / size
    n = np.sin(x * 2.1 + 1.3 * np.sin(y * 1.7 + 0.4)) * np.cos(y * 1.9 + 1.1 * np.sin(x * 1.3 + z)) + 0.5 * np.sin(z * 2.3 + x * 3.1 + y)
    return 0.62 + 0.63 * ramp(-0.9, 0.9, n)


class Plant:
    """Collects flat pieces in metres (x right, y up, z towards the viewer) and draws them back to front."""

    def __init__(self, width, height, metres, seed, base=0.0):
        self.w, self.h = width, height
        self.ppm = height / metres
        self.base = base
        self.rng = np.random.default_rng(seed)
        self.pieces = []

    def add(self, points, colour, light, normal):
        points = np.asarray(points)
        if normal[2] < 0:
            normal = -normal
        self.pieces.append((points[:, 2].mean(), points[:, :2], np.clip(np.asarray(colour) * light, 0, 255), normal))

    def stem(self, path, w0, w1, colour, light=1.0):
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            d = b - a
            side = unit(np.array([-d[1], d[0], 0.0]))
            f0, f1 = i / (len(path) - 1), (i + 1) / (len(path) - 1)
            wa, wb = (w0 + (w1 - w0) * f0) / 2, (w0 + (w1 - w0) * f1) / 2
            self.add([a - side * wa, b - side * wb, b, a], colour, light * 1.12, unit(np.array([-side[0], -side[1], 1.2])))
            self.add([a, b, b + side * wb, a + side * wa], colour, light * 0.8, unit(np.array([side[0], side[1], 1.2])))

    def needle(self, at, d, length, width, colour, light):
        """A leaf too small to have a shape of its own."""
        side = unit(np.cross(d, self.rng.normal(size=3))) * width / 2
        tip = at + d * length
        self.add([at - side * 0.7, at + d * length * 0.5 - side, tip, at + d * length * 0.5 + side, at + side * 0.7], colour, light, unit(np.cross(side, d)))

    def leaf(self, at, d, side, length, width, colour, light, teeth=0, droop=0.0, fold=0.35):
        """A leaf with midrib: its two halves catch the light differently."""
        n = unit(np.cross(side, d))
        s = np.linspace(0, 1, 9)
        half = np.sin(np.pi * s**0.8) ** 0.9 * width / 2
        if teeth:
            half = half * (1 + teeth * np.where(np.arange(9) % 2, 0.16, -0.1))
        rib = at + np.outer(s, d) * length - np.outer(s * s, UP) * droop * length
        for sign in (-1, 1):
            edge = rib + np.outer(half * sign, side) + np.outer(half * fold, n)
            nn = unit(n - side * sign * fold)
            self.add(np.vstack([rib, edge[::-1]]), colour, light * (1.1 if sign < 0 else 0.88), nn)

    def disc(self, at, radius, colour, light, squash=1.0, turn=0.0, sides=7):
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False) + turn
        x, y = np.cos(a) * radius, np.sin(a) * radius * squash
        c, s = np.cos(turn), np.sin(turn)
        pts = at + np.stack([x * c - y * s, x * s + y * c, np.zeros_like(x)], 1)
        self.add(pts, colour, light, unit(np.array([self.rng.normal() * 0.4, 0.4, 1.0])))

    def path(self, at, d, length, n, bend=(0, 0, 0), wander=0.0):
        pts = [np.asarray(at, float)]
        d = unit(np.asarray(d, float))
        for _ in range(n):
            d = unit(d + np.asarray(bend) / n + self.rng.normal(size=3) * wander / np.sqrt(n))
            pts.append(pts[-1] + d * length / n)
        return np.array(pts)

    def draw(self):
        W, H = self.w * SS, self.h * SS
        rgb = np.zeros((H, W, 3), np.uint8)
        nor = np.zeros((H, W, 3), np.uint8)
        cover = np.zeros((H, W), np.uint8)
        k = self.ppm * SS
        for _, pts, colour, n in sorted(self.pieces, key=lambda p: p[0]):
            px = np.round(np.stack([W / 2 + pts[:, 0] * k, H - self.base * SS - pts[:, 1] * k], 1)).astype(np.int32)
            cv2.fillPoly(rgb, [px], colour.tolist())
            cv2.fillPoly(nor, [px], ((n * 0.5 + 0.5) * 255).tolist())
            cv2.fillPoly(cover, [px], 255)
        return shrink(rgb, nor, cover, self.w, self.h)


def shrink(rgb, nor, cover, w, h):
    a = cover.astype(np.float32) / 255
    size = (w, h)
    alpha = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    colour = cv2.resize(rgb.astype(np.float32) * a[..., None], size, interpolation=cv2.INTER_AREA)
    normal = cv2.resize(nor.astype(np.float32) * a[..., None], size, interpolation=cv2.INTER_AREA)
    div = np.maximum(alpha, 1e-4)[..., None]
    return bleed(colour / div, normal / div, alpha)


def bleed(colour, normal, alpha):
    """Colour under the transparent part, or mipmaps would draw a dark rim around every leaf."""
    near = ndimage.distance_transform_edt(alpha < 0.35, return_distances=False, return_indices=True)
    return colour[tuple(near)], normal[tuple(near)], alpha


# ---------------------------------------------------------------- upright plants


def broom():
    """Cytisus: a vase of straight green rods, taller than a man, with the last flowers of May."""
    p = Plant(512, 1024, 2.4, 11)
    r = p.rng
    for i in range(26):
        a = r.uniform(0, 2 * np.pi)
        lean = r.uniform(0.04, 0.5)
        tall = r.uniform(1.25, 2.3) * (1.08 - lean * 0.75)
        d = np.array([np.cos(a) * lean, 1, np.sin(a) * lean])
        main = p.path([np.cos(a) * 0.05, 0, np.sin(a) * 0.05], d, tall * 0.8, 9, (0, 0.5, 0), 0.12)
        depth = ramp(-0.4, 0.45, main[-1][2])
        p.stem(main, 0.02, 0.008, (92, 92, 62), 0.5 + depth * 0.4)
        for _ in range(r.integers(13, 19)):
            f = r.uniform(0.1, 1.0)
            at = main[int(f * 9)]
            b = r.uniform(0, 2 * np.pi)
            dd = unit(np.array([np.cos(b) * 0.42, 1.0, np.sin(b) * 0.42]) + d * 0.4)
            branch = p.path(at, dd, r.uniform(0.18, 0.42), 4, (0, 0.5, 0), 0.1)
            blooming = r.random() < 0.06 and f > 0.4
            for _ in range(r.integers(4, 7)):
                c = r.uniform(0, 2 * np.pi)
                at2 = branch[r.integers(0, 5)]
                twig = p.path(at2, unit(np.array([np.cos(c) * 0.26, 1.0, np.sin(c) * 0.26]) + dd * 0.5), r.uniform(0.16, 0.42), 6, (0, 0.3, 0), 0.08)
                out = np.hypot(twig[-1][0], twig[-1][2])
                light = (0.56 + 0.3 * ramp(-0.35, 0.4, twig[3][2]) + 0.16 * ramp(0.05, 0.42, out)) * (0.8 + 0.26 * ramp(0.3, 1.7, twig[3][1])) * r.uniform(0.88, 1.12)
                light *= lumps(twig[3], 0.11)
                green = np.array([106, 118, 64]) + r.normal() * 7
                p.stem(twig, 0.0085, 0.0055, green, light)
                for k in range(1, 7):
                    for _ in range(3):
                        t = twig[k] + (twig[k - 1] - twig[k]) * r.random()
                        q = unit(np.array([r.normal(), 0.9, r.normal()]))
                        p.needle(t, q, r.uniform(0.016, 0.03), 0.011, green * 1.12, light * r.uniform(0.85, 1.2))
                    if blooming and k >= 3:
                        for _ in range(2):
                            t = twig[k] + r.normal(size=3) * 0.012
                            turn = r.uniform(0, 6.28)
                            p.disc(t + [0, 0, 0.012], r.uniform(0.012, 0.018), (232, 192, 34), light * r.uniform(0.95, 1.2), 0.78, turn)
                            p.disc(t + [0.004, -0.007, 0.018], 0.0075, (214, 146, 18), light, 0.8, turn, 5)
    return p.draw()


def tree_heath():
    """Erica arborea and E. australis: soft dark plumes, past their flowers."""
    p = Plant(512, 1024, 2.2, 29)
    r = p.rng
    for i in range(24):
        a = r.uniform(0, 2 * np.pi)
        lean = r.uniform(0.03, 0.34)
        tall = r.uniform(1.0, 1.9) * (1.05 - lean * 0.75)
        d = np.array([np.cos(a) * lean, 1, np.sin(a) * lean])
        main = p.path([np.cos(a) * 0.06, 0, np.sin(a) * 0.06], d, tall, 12, (0, 0.25, 0), 0.22)
        p.stem(main, 0.018, 0.004, (104, 84, 62), 0.7)
        for _ in range(int(48 * tall)):
            f = r.uniform(0.12, 1.0) ** 0.75
            at = main[int(f * 12)]
            b = r.uniform(0, 2 * np.pi)
            reach = r.uniform(0.1, 0.32) * (1.25 - f * 0.6)
            shoot = p.path(at, [np.cos(b), 0.7, np.sin(b)], reach, 8, (0, 1.0, 0), 0.22)
            out = np.hypot(shoot[-1][0], shoot[-1][2])
            light = (0.58 + 0.27 * ramp(-0.3, 0.36, shoot[4][2]) + 0.2 * ramp(0.04, 0.36, out)) * (0.78 + 0.28 * ramp(0.2, 1.6, shoot[4][1])) * r.uniform(0.87, 1.13)
            light *= lumps(shoot[5], 0.085)
            green = (np.array([94, 104, 58]) if r.random() < 0.86 else np.array([120, 98, 66])) + r.normal() * 7
            p.stem(shoot, 0.007, 0.004, (96, 84, 56), light)
            for k in range(1, 9):
                tip = k / 8
                for _ in range(11):
                    t = shoot[k] + (shoot[k - 1] - shoot[k]) * r.random()
                    q = unit(np.array([r.normal(), 0.8 + r.normal() * 0.6, r.normal()]))
                    p.needle(t, q, r.uniform(0.009, 0.018), 0.0052, green * (0.86 + 0.42 * tip), light * r.uniform(0.85, 1.2))
    return p.draw()


def bracken(frond_rgb, frond_nor, frond_a):
    """Pteridium: single stalks to chest height, each carrying one broad frond that arches over the next."""
    w, h = 512, 1024
    r = np.random.default_rng(37)
    W, H = w * 2, h * 2
    rgb = np.zeros((H, W, 3), np.float32)
    nor = np.zeros((H, W, 3), np.float32)
    cover = np.zeros((H, W), np.float32)
    fh, fw = frond_a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def frond(x0, y0, angle, bend, length, width, light, tint):
        """The scanned frond laid along an arc: inverse mapping of every pixel to (along, across)."""
        d = np.array([np.sin(angle), -np.cos(angle)])
        side = np.array([-d[1], d[0]]) * np.sign(bend)
        radius = length / abs(bend)
        cx, cy = x0 + side[0] * radius, y0 + side[1] * radius
        dx, dy = xx - cx, yy - cy
        dist = np.hypot(dx, dy)
        e1 = -side
        along = np.arctan2(dx * d[0] + dy * d[1], dx * e1[0] + dy * e1[1]) * radius / length
        across = (radius - dist) / width * np.sign(bend)
        inside = (along > 0) & (along < 1) & (np.abs(across) < 0.5)
        ys, xs = np.nonzero(inside)
        if len(ys) == 0:
            return
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        mx = ((across[y1:y2, x1:x2] + 0.5) * fw).astype(np.float32)
        my = ((1 - along[y1:y2, x1:x2]) * fh * 0.86).astype(np.float32)
        m = inside[y1:y2, x1:x2]
        a = cv2.remap(frond_a, mx, my, cv2.INTER_LINEAR) * m
        c = cv2.remap(frond_rgb, mx, my, cv2.INTER_LINEAR) * tint * light
        n = cv2.remap(frond_nor, mx, my, cv2.INTER_LINEAR)
        # The far half of an arching frond turns away from the sky.
        c = c * (1.12 - 0.3 * along[y1:y2, x1:x2])[..., None]
        a3 = a[..., None]
        rgb[y1:y2, x1:x2] = rgb[y1:y2, x1:x2] * (1 - a3) + np.clip(c, 0, 255) * a3
        nor[y1:y2, x1:x2] = nor[y1:y2, x1:x2] * (1 - a3) + n * a3
        cover[y1:y2, x1:x2] = np.maximum(cover[y1:y2, x1:x2], a)

    stalks = []
    for i in range(13):
        depth = i / 12
        stalks.append((depth, r.uniform(-0.13, 0.13) * W, r.uniform(0.34, 0.8) * (1 if i % 4 else 1.1)))
    for depth, off, tall in stalks:
        light = 0.66 + 0.36 * depth
        bx, by = W / 2 + off * 0.55, H - 1
        tx, ty = W / 2 + off, H - tall * H * 0.86
        side = 1 if (off + r.normal() * W * 0.12) > 0 else -1
        a = np.array([[bx - 5, by], [bx + 5, by], [tx + 4, ty], [tx - 4, ty]], np.int32)
        layer = np.zeros((H, W), np.uint8)
        cv2.fillPoly(layer, [a], 255)
        m = (layer > 0)
        rgb[m] = np.array([112, 116, 56]) * light
        nor[m] = (128, 128, 255)
        cover[m] = 1
        tint = np.array([1.3, 1.34, 1.1])
        length = r.uniform(0.25, 0.35) * H
        # One blade over the top, two smaller pinnae lower down.
        frond(tx, ty + 6, side * r.uniform(0.1, 0.7), side * r.uniform(0.7, 1.5), length, length * r.uniform(0.42, 0.6), light * r.uniform(0.92, 1.12), tint)
        for s in (-1, 1):
            frond(tx, ty + r.uniform(8, 50), s * r.uniform(1.0, 1.5), s * r.uniform(0.3, 0.8), length * r.uniform(0.5, 0.72), length * r.uniform(0.24, 0.34), light * r.uniform(0.8, 1.05), tint)
    return shrink(rgb, nor, (cover * 255).astype(np.uint8), w, h)


def flowers():
    """Three tall flowers side by side: foxglove, white asphodel and wild carrot or angelica."""
    out = []
    for kind in range(3):
        p = Plant(170, 1024, 1.45, 51 + kind)
        r = p.rng
        if kind == 0:
            stalk = p.path([0, 0, 0], [0.02, 1, 0], 1.38, 24, (0.03, 0, 0), 0.05)
            p.stem(stalk, 0.013, 0.005, (118, 136, 84), 0.95)
            for i in range(16):
                a = r.uniform(0, 6.28)
                y = r.uniform(0, 0.42)
                d = unit(np.array([np.cos(a), 0.75, np.sin(a)]))
                p.leaf(stalk[int(y / 1.4 * 24)], d, unit(np.cross(d, UP)), r.uniform(0.08, 0.13), 0.05, (98, 122, 66), 0.7 + 0.4 * ramp(-1, 1, np.sin(a)), 0, 0.7)
            for i in range(60):
                f = i / 60
                y = 0.5 + 0.86 * f
                at = stalk[min(24, int(y / 1.38 * 24))] * [1, 0, 1] + [0, y, 0]
                a = r.normal() * 0.9 + (0.5 if i % 2 else 2.6)
                size = 0.044 * (1 - f) ** 0.6 + 0.007
                d = unit(np.array([np.cos(a), -0.62 + 0.9 * f * f, abs(np.sin(a)) * 0.7 + 0.1]))
                side = unit(np.cross(d, [0, 0, 1.0])) * size * 0.3
                colour = np.array([196, 84, 142]) * r.uniform(0.85, 1.15) if f < 0.86 else np.array([146, 160, 92])
                mouth = at + d * size
                p.add([at - side * 0.35, mouth - side, mouth + side, at + side * 0.35], colour, 0.92, unit(np.array([d[0], 0.3, 1])))
                p.add([at - side * 0.35, mouth - side, mouth, at], colour, 1.12, unit(np.array([-0.4, 0.4, 1])))
                if f < 0.8:
                    p.disc(mouth + [0, 0, 0.004], size * 0.24, (232, 182, 208), 0.98, 0.62, a, 8)
        elif kind == 1:
            for i in range(11):
                a = r.uniform(-0.55, 0.55)
                blade = p.path([r.normal() * 0.02, 0, r.normal() * 0.03], [a, 1, r.normal() * 0.3], r.uniform(0.35, 0.6), 7, (a * 0.7, -0.8, 0), 0.05)
                p.stem(blade, 0.016, 0.004, (112, 136, 92), r.uniform(0.65, 1.0))
            stalk = p.path([0, 0, 0], [-0.02, 1, 0], 1.3, 20, (0, 0, 0), 0.04)
            p.stem(stalk, 0.011, 0.005, (124, 142, 96), 0.95)
            spikes = [(stalk[-9:], 1.0)] + [(p.path(stalk[k], [s * 0.42, 1, 0.1], ln, 8, (0, 0.5, 0), 0.05), 0.8) for k, s, ln in ((10, 1, 0.3), (12, -1, 0.24))]
            for spike, scale in spikes:
                p.stem(spike, 0.006, 0.004, (128, 138, 96), 0.95)
                for i in range(46):
                    f = i / 46
                    at = spike[min(len(spike) - 1, int(f * len(spike)))] + r.normal(size=3) * [0.017, 0.012, 0.02] * scale
                    if f > 0.72:
                        p.disc(at, 0.007, (168, 134, 104), r.uniform(0.85, 1.1), 1.6, 1.57)
                        continue
                    turn = r.uniform(0, 6.28)
                    for k in range(6):
                        b = turn + k * np.pi / 3
                        d = np.array([np.cos(b), np.sin(b), 0.25])
                        p.leaf(at, unit(d), unit(np.cross(d, [0, 0, 1.0])), 0.019 * scale, 0.0085, (236, 232, 226), r.uniform(0.82, 1.02))
        else:
            stalk = p.path([0, 0, 0], [0.03, 1, 0], 1.18, 20, (-0.05, 0, 0), 0.05)
            p.stem(stalk, 0.014, 0.007, (122, 140, 80), 0.92)
            for i in range(9):
                k = r.integers(1, 12)
                s = 1 if i % 2 else -1
                rib = p.path(stalk[k], [s * 0.75, 0.75, r.normal() * 0.4], r.uniform(0.08, 0.13), 5, (0, -0.6, 0), 0.05)
                p.stem(rib, 0.005, 0.003, (112, 134, 70), 0.85)
                for q in rib[1:]:
                    for t in (-1, 1):
                        d = unit(np.array([s * 0.5, 0.35 * t + 0.3, r.normal() * 0.3]))
                        p.leaf(q, d, unit(np.cross(d, UP)), 0.042, 0.021, (96, 126, 54), r.uniform(0.75, 1.1), 1)
            for at, d, size in ((stalk[-1], [0, 1, 0.1], 0.084), (stalk[13], [0.7, 1, 0.1], 0.052), (stalk[11], [-0.8, 1, -0.1], 0.044)):
                neck = p.path(at, d, 0.04 if size > 0.06 else 0.17, 4, (0, 0.8, 0), 0.03)
                p.stem(neck, 0.007, 0.005, (122, 140, 80), 0.9)
                for i in range(26):
                    a, q = r.uniform(0, 6.28), np.sqrt((i + 0.5) / 26)
                    end = neck[-1] + np.array([np.cos(a) * q * size, 0.062 - 0.028 * q * q, np.sin(a) * q * size])
                    p.stem(np.array([neck[-1], end]), 0.0035, 0.0025, (136, 152, 96), 0.85)
                    for _ in range(9):
                        e = end + r.normal(size=3) * [0.0085, 0.004, 0.0085]
                        p.disc(e, r.uniform(0.0038, 0.006), (232, 230, 212), r.uniform(0.78, 1.04), 0.75, 0.0, 6)
        out.append(p.draw())
    pad = 512 - 170 * 3
    parts = []
    for layer in range(3):
        img = np.concatenate([o[layer] for o in out], 1)
        parts.append(np.pad(img, ((0, 0), (0, pad)) + ((0, 0),) * (img.ndim - 2), "edge"))
    parts[2][:, 510:] = 0
    return tuple(parts)


# ---------------------------------------------------------------- mounds


def bramble():
    """Rubus and blackthorn: a tangle of dark leaves with long canes that arch out of it."""
    p = Plant(1024, 1024, 2.3, 71)
    r = p.rng
    top = lambda x, z: 1.36 * np.sqrt(max(0.0, 1 - (np.hypot(x, z) / 0.98) ** 2)) * (0.8 + 0.2 * np.sin(x * 5.1 + 1.3) * np.cos(z * 4.2) + 0.1 * np.sin(x * 11.0))

    def spray(at, d, scale, light):
        """Three or five leaflets on a stalk."""
        side = unit(np.cross(d, r.normal(size=3)))
        tone = r.random()
        colour = np.array([86, 100, 54]) + r.normal() * 6
        if tone > 0.985:
            colour = np.array([128, 94, 62])
        elif tone > 0.86:
            colour = np.array([108, 120, 66])
        for k in range(5 if r.random() < 0.35 else 3):
            a = (0, 1.05, -1.05, 2.0, -2.0)[k]
            dd = unit(d * np.cos(a) + side * np.sin(a))
            p.leaf(at + dd * 0.008, dd, unit(np.cross(dd, unit(np.cross(d, side) + r.normal(size=3) * 0.25))), scale * (1.0 if k == 0 else 0.82) * r.uniform(0.85, 1.12), scale * 0.6, colour, light * r.uniform(0.88, 1.14), 1, 0.12, 0.28)

    for _ in range(26):  # bare wood seen through the gaps
        a = r.uniform(0, 6.28)
        cane = p.path([r.normal() * 0.2, 0, r.normal() * 0.2], [np.cos(a) * 0.7, 1, np.sin(a) * 0.7], r.uniform(0.7, 1.4), 12, (np.cos(a), -0.6, np.sin(a)), 0.2)
        p.stem(cane, 0.014, 0.006, (92, 70, 54), 0.55)
    for _ in range(7600):
        q, a = np.sqrt(r.random()) * 0.97, r.uniform(0, 6.28)
        x, z = np.cos(a) * q, np.sin(a) * q
        y = top(x, z)
        sink = r.random() ** 1.7
        at = np.array([x * (1 - 0.3 * sink), y * (1 - 0.55 * sink) * r.uniform(0.86, 1.03) + 0.02, z * (1 - 0.3 * sink)])
        n = unit(np.array([x * 1.1, 0.75, z * 1.1]) + r.normal(size=3) * 0.35)
        d = unit(np.cross(n, r.normal(size=3)) + n * 0.25 - UP * 0.15)
        light = (0.46 + 0.58 * (1 - sink) ** 1.3) * (0.82 + 0.24 * ramp(0.1, 1.2, at[1])) * (0.8 + 0.2 * ramp(-0.8, 0.5, z)) * lumps(at, 0.12)
        spray(at, d, r.uniform(0.032, 0.054), light)
    for _ in range(26):  # canes beyond the outline
        a = r.uniform(0, 6.28)
        x, z = np.cos(a) * r.uniform(0.2, 0.7), np.sin(a) * r.uniform(0.2, 0.7)
        cane = p.path([x, top(x, z) * 0.86, z], [np.cos(a) * 0.55, 1.0, np.sin(a) * 0.5], r.uniform(0.4, 0.85), 14, (np.cos(a) * 1.6, -2.1, np.sin(a) * 1.2), 0.12)
        light = 0.74 + 0.3 * ramp(-0.8, 0.6, z)
        p.stem(cane, 0.011, 0.005, (124, 88, 62), light)
        for k in range(1, 15):
            for _ in range(3):
                d = unit(np.array([r.normal(), r.normal() * 0.6 + 0.35, r.normal()]))
                spray(cane[k] + (cane[k - 1] - cane[k]) * r.random(), d, 0.046 * (1.05 - k / 28), light * 1.05)
    for _ in range(9):
        q, a = np.sqrt(r.random()) * 0.85, r.uniform(0, 6.28)
        x, z = np.cos(a) * q, np.sin(a) * q
        at = np.array([x, top(x, z) * 1.01 + 0.02, z + 0.05])
        turn = r.uniform(0, 6.28)
        for k in range(5):
            b = turn + k * 1.2566
            d = np.array([np.cos(b), np.sin(b), 0.3])
            p.leaf(at, unit(d), unit(np.cross(d, [0, 0, 1.0])), 0.012, 0.01, (206, 190, 184), 0.9)
        p.disc(at + [0, 0, 0.012], 0.003, (150, 142, 84), 1.0)
    return p.draw()


def heather():
    """Erica vagans, E. cinerea and Calluna: a cushion of hundreds of upright sprigs."""
    p = Plant(1024, 1024, 0.86, 83)
    r = p.rng
    petals = [(168, 122, 138), (142, 86, 116), (176, 142, 146), (150, 98, 124)]
    for _ in range(820):
        q, a = np.sqrt(r.random()), r.uniform(0, 6.28)
        x, z = np.cos(a) * q, np.sin(a) * q
        group = petals[int((np.sin(x * 3.1 + 0.7) * np.cos(z * 2.7 + 1.9) + 1) * 1.99)]
        tall = (0.62 - 0.3 * q**1.8) * r.uniform(0.66, 1.14)
        sprig = p.path([x * 0.27, -0.02, z * 0.27], [x * 0.5, 1, z * 0.5], tall, 16, (x * 0.1, 0.35, z * 0.1), 0.12)
        light = (0.54 + 0.3 * ramp(-0.8, 0.7, z) + 0.22 * ramp(0.35, 1.0, q)) * r.uniform(0.88, 1.12)
        p.stem(sprig, 0.0055, 0.0025, (112, 84, 60), light * 0.8)
        kind = r.random()
        flowers_from = 13 if kind < 0.16 else 17
        dead = kind > 0.84
        green = np.array([98, 104, 60]) + r.normal() * 7
        for k in range(1, 17):
            f = k / 16
            lit = light * (0.62 + 0.46 * f)
            if k >= flowers_from or (dead and k > 9):
                colour = np.array((128, 98, 70) if dead else group) * r.uniform(0.85, 1.14)
                for _ in range(8):
                    at = sprig[k] + (sprig[k - 1] - sprig[k]) * r.random() + r.normal(size=3) * [0.0062, 0.003, 0.0062]
                    p.disc(at, r.uniform(0.0034, 0.0052) * (1.2 - 0.5 * f), colour, lit * r.uniform(0.85, 1.18), 1.3, r.uniform(0, 3.1), 6)
            for _ in range(7):
                at = sprig[k] + (sprig[k - 1] - sprig[k]) * r.random()
                d = unit(np.array([r.normal(), 1.0 + r.normal() * 0.4, r.normal()]))
                p.needle(at, d, r.uniform(0.012, 0.02), 0.0042, green * (0.85 + 0.35 * f), lit * r.uniform(0.85, 1.2))
    return p.draw()


def fewer_flowers(rgb):
    """The scanned gorse is dotted with yellow and pink all over: leaves that to a third of its shoots."""
    red, green, blue = (rgb[..., i] for i in range(3))
    flower = np.clip(ramp(8, 34, red - green) + ramp(50, 100, np.minimum(red, green) - blue), 0, 1)
    flower = cv2.GaussianBlur(flower.astype(np.float32), (0, 0), 1.6)
    h, w = flower.shape
    where = cv2.resize(np.random.default_rng(5).random((9, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    m = (flower * (1 - ramp(0.66, 0.8, where)))[..., None]
    return rgb * (1 - m) + rgb.mean(2, keepdims=True) * np.array([0.88, 0.95, 0.52]) * m


def gorse_in_flower(rgb, nor, a):
    """The island's gorse, its shoots covered in yellow."""
    r = np.random.default_rng(97)
    big = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    alpha = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    n = cv2.resize(nor, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    luma = cv2.GaussianBlur(big.mean(2) * alpha, (0, 0), 7)
    h, w = alpha.shape
    ys, xs = np.nonzero((alpha > 0.7) & (np.arange(h)[:, None] < h * 0.86))
    weight = (luma[ys, xs] / luma[ys, xs].mean()) ** 2.2 * (1.25 - ys / h)
    pick = r.choice(len(ys), 1500, p=weight / weight.sum(), replace=False)
    canvas = np.clip(big, 0, 255).astype(np.uint8).copy()
    cover = (alpha * 255).astype(np.uint8)
    normal = np.clip(n, 0, 255).astype(np.uint8).copy()
    for i in pick:
        x, y = int(xs[i]), int(ys[i])
        shade = 0.62 + 0.5 * min(1.0, luma[y, x] / 90)
        for _ in range(r.integers(1, 4)):
            cx, cy = x + int(r.normal() * 9), y + int(r.normal() * 9)
            size = r.uniform(5.5, 10.5)
            turn = r.uniform(0, 180)
            c = np.array([206, 170, 52]) * shade * r.uniform(0.85, 1.12)
            cv2.ellipse(canvas, (cx, cy), (int(size), int(size * 0.7)), turn, 0, 360, np.clip(c, 0, 255).tolist(), -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx + 2, cy + 3), (int(size * 0.55), int(size * 0.35)), turn, 0, 360, (np.array([176, 128, 34]) * shade).tolist(), -1, cv2.LINE_AA)
            cv2.ellipse(cover, (cx, cy), (int(size), int(size * 0.7)), turn, 0, 360, 255, -1, cv2.LINE_AA)
    return bleed(*(cv2.resize(i.astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_AREA) for i in (canvas, normal)), cv2.resize(cover.astype(np.float32) / 255, (w // 2, h // 2), interpolation=cv2.INTER_AREA))


# Mean colour of each plant (linear). In photographs of this coast the kinds hardly differ: what changes, from one patch
# to the next, is how dry they are (`scrubPicture`).
COLOUR = {
    "broom": (0.084, 0.09, 0.032),
    "tree heath": (0.078, 0.08, 0.031),
    "bracken": (0.088, 0.1, 0.031),
    "gorse": (0.084, 0.085, 0.031),
    "bramble": (0.074, 0.083, 0.029),
    "heather": (0.09, 0.078, 0.036),
    "gorse in flower": (0.114, 0.098, 0.028),
}


def recolour(colour, alpha, mean, contrast):
    lin = (np.clip(colour, 0, 255) / 255) ** (2.2 * contrast)
    return 255 * (lin * (np.array(mean) / lin[alpha > 0.5].mean(0))) ** (1 / 2.2)


def main():
    old = cv2.cvtColor(cv2.imread(str(FOLIAGE / "atlas_albedo.webp"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA).astype(np.float32)
    old_n = cv2.cvtColor(cv2.imread(str(FOLIAGE / "atlas_normal.webp")), cv2.COLOR_BGR2RGB).astype(np.float32)

    def cell(x, y, w, h):
        a = old[y : y + h, x : x + w]
        return bleed(a[..., :3], old_n[y : y + h, x : x + w], a[..., 3] / 255)

    gorse = cell(0, 1024, 1024, 1024)
    gorse = (fewer_flowers(gorse[0]), *gorse[1:])
    frond = cell(1536, 1024, 512, 1024)
    with ProcessPoolExecutor() as pool:
        cells = [
            (0, 0, "broom", pool.submit(broom)),
            (512, 0, "tree heath", pool.submit(tree_heath)),
            (1024, 0, "bracken", pool.submit(bracken, *frond)),
            (1536, 0, "flowers", pool.submit(flowers)),
            (0, 1024, "gorse", pool.submit(tuple, gorse)),
            (1024, 1024, "bramble", pool.submit(bramble)),
            (0, 2048, "heather", pool.submit(heather)),
            (1024, 2048, "gorse in flower", pool.submit(gorse_in_flower, *gorse)),
        ]
        cells = [(x, y, name, f.result()) for x, y, name, f in cells]
    rgba = np.zeros((3072, 2048, 4), np.float32)
    normal = np.zeros((3072, 2048, 3), np.float32)
    for x, y, name, (c, n, a) in cells:
        h, w = a.shape
        if name in COLOUR:
            # The scanned gorse has the brightest tips: they would turn white.
            c = recolour(c, a, COLOUR[name], 0.82 if "gorse" in name else 1.1)
        # A clear rim, so neighbours never leak into each other's mipmaps.
        rim = np.zeros_like(a)
        rim[5:-1, 6:-6] = 1
        rgba[y : y + h, x : x + w] = np.dstack([c, a * rim * 255])
        normal[y : y + h, x : x + w] = n
        lin = (np.clip(c, 0, 255) / 255) ** 2.2
        solid = a > 0.5
        print(f"{name:16s} cubre {solid.mean():.2f}  color medio (lineal) {np.round(lin[solid].mean(0), 3)}")
    rgba, normal = np.clip(rgba, 0, 255).astype(np.uint8), np.clip(normal, 0, 255).astype(np.uint8)
    from PIL import Image

    Image.fromarray(rgba, "RGBA").save(FOLIAGE / "scrub_albedo.webp", quality=88, method=5, exact=True)
    Image.fromarray(normal, "RGB").save(FOLIAGE / "scrub_normal.webp", quality=82, method=5)
    if len(sys.argv) > 1:
        a = rgba[..., 3:].astype(np.float32) / 255
        sky = np.array([150, 170, 195], np.float32)
        Image.fromarray((rgba[..., :3] * a + sky * (1 - a)).astype(np.uint8)).save(sys.argv[1])


if __name__ == "__main__":
    main()
