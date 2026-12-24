"""Cuts the sounds of the scene out of field recordings: public/sounds/*.ogg, index.json and CREDITS.md

    python scripts/build-sounds.py <folder with the recordings> [sheet.png]

Every recording is in the public domain (CC0) and comes from Freesound through FSD50K, an open archive for research
(https://zenodo.org/records/4060432). `SOURCES` lists them; the folder holds each one as <number>.wav. Waves, blows and
calls are cut out one by one, so that the scene can play each when the water shows it. What never stops is turned into
loops: the end is blended into the beginning, as games do, and the slow swells of level are evened out.

Needs numpy, scipy and ffmpeg with libopus. `index.json` says where each take starts in its file and how long it is, in
samples at 48 kHz (a loop has to close to the sample), and how loud.
"""
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

RATE = 48000
OUT = Path(__file__).resolve().parent.parent / "public" / "sounds"
CLIPS = Path(sys.argv[1])
GAP = 0.25  # seconds of silence between takes of a file
PAD = 0.12  # seconds of a loop repeated before and after it, so that the codec has no seam to smooth

# number: (author, title)
SOURCES = {
    77466: ("ra_gun", "Sea-waves gargle gully"), 77467: ("ra_gun", "Sea-waves medium 01"), 82270: ("ra_gun", "Wind-sea 03"),
    154881: ("pawsound", "wave"), 164764: ("rucisko", "rolling stones"), 222468: ("theodoros_mix", "Furious sea-waves hit coast's rocks"),
    222638: ("tec studios", "Ocean waves Kauai"), 245674: ("TicAshfield", "Pebbles On The Beach 01"), 245683: ("TicAshfield", "The Sea 01"),
    276535: ("blukotek", "sea waves beach Poland Sopot"), 279047: ("Eelke", "Sea waves in a cave"), 321737: ("Skjor1", "Waves Medium Strength, St. Ives 03"),
    333923: ("norfolksoundman9", "Cley beach waves"), 334690: ("artesmediales", "Mar, Lima"), 364694: ("alegemaate", "Water Waves"),
    364701: ("alegemaate", "Water Splashes"), 376796: ("amholma", "Gentle Waves - Quiet Beach 2"), 376799: ("amholma", "Crashing Waves into Rocks 1"),
    380646: ("TommyNF", "surge breakers, starke Brandung 1"), 391974: ("brentsimpson", "Waves and Rocks"),
    392647: ("corkob", "Beach medium waves splash, Estoril"), 400660: ("tomattka", "The Black Sea - waves' rustle"), 404684: ("johnderekbishop", "Ocean Crete"),
    418366: ("SomeoneCool14", "Ocean Waves Rough"), 424736: ("Joaofmms", "Sea Fonte da Telha"), 425072: ("hmilleo", "sea 03"),
    425073: ("hmilleo", "sea 02"), 425074: ("hmilleo", "sea 01"),
    212143: ("qubodup, blaukreuz", "SPLASH"), 243519: ("audiosmedia", "water splash"), 399577: ("WolffVisuals", "Splash into water"),
    249806: ("spookymodem", "Dripping Water"), 343741: ("rucisko", "cave 02"),
    29530: ("eliasheuninck", "wind1"), 113173: ("Fasolt", "wind_howling_01"), 113176: ("Fasolt", "wind_howling_04"), 180328: ("Aeonemi", "Soft Wind Blowing"),
    344887: ("thearxx08", "Sound Of Strong Wind"), 380941: ("mricken1", "wind in bushes edited"), 381192: ("bfederi1", "Shaking Shrub"),
    411846: ("SamuelGremaud", "Wind crossing reeds 2"), 161000: ("Mafon2", "stormy weather 120612"),
    73497: ("nigelcoop", "Gull"), 75195: ("nigelcoop", "Seagull trill and whine"), 174885: ("toiletrolltube", "110713_01 seagulls (3)"),
    174888: ("toiletrolltube", "110713_01 seagulls (8)"), 174899: ("toiletrolltube", "110717_02 (4) seagull"),
    174902: ("toiletrolltube", "110728_01 (3) seagull"), 331685: ("LouisDirector", "GullsChatter"),
    134772: ("kvgarlic", "CricketFallEveningNov2011"), 263865: ("ceich93", "cricket"), 268866: ("cydon", "Cricket"),
    265627: ("director89", "Rain-Atmo"), 319403: ("Tito Lahaye", "tropical rain 2"), 320063: ("macdaddyno1", "Heavy rain"), 323427: ("Sevin7", "rainfall"),
    418165: ("toiledejouy84", "2016-12-23 Colombia rainstorm"),
    328995: ("davenatale", "Rain in Discovery Park"), 379340: ("Leafs67", "Rain In An English Garden"), 382582: ("macdaddyno1", "Heavy rain close up"),
    2689: ("Pingel", "th_loud"), 178632: ("obhas", "Thunder at Azaruja, 1st Aug 2003"), 186907: ("Rowy101", "Lightning direct hit"),
    187772: ("csengeri", "6th May 2013 distant thunder"), 191992: ("pyer75", "thunder"), 200990: ("rayjensen", "thunder-crack"),
    236996: ("supercell10", "Thunder distant"), 242013: ("Samulis", "Thunder Powerful"), 242015: ("Samulis", "Thunder Long 1"),
    243778: ("bastipictures", "peal of thunder close"), 253953: ("Yoyodaman234", "Thunder 1"), 347562: ("mikala_oidua", "Distant Thunder Clap Gentle"),
    347855: ("cognito perceptu", "thunder boom"), 394959: ("parabolix", "thunder boomer raw"), 397952: ("Kinoton", "Thunder Clap And Rumble"),
    414064: ("dr19", "Distant Thunder isolated"),
}

used = set()
cache = {}


def clip(n):
    """A recording, mono at 48 kHz."""
    used.add(n)
    if n not in cache:
        path = next(CLIPS.glob(f"*{n}.wav"))
        with wave.open(str(path)) as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), {2: np.int16, 4: np.int32}[w.getsampwidth()]).astype(np.float64)
            x = raw.reshape(-1, w.getnchannels()).mean(1) / 2.0 ** (8 * w.getsampwidth() - 1)
            g = np.gcd(RATE, w.getframerate())
            cache[n] = resample_poly(x, RATE // g, w.getframerate() // g)
    return cache[n]


def cut(x, kind, hz, order=2):
    return sosfiltfilt(butter(order, hz, kind, fs=RATE, output="sos"), x)


def fade(x, start, end):
    x = x.copy()
    a, b = int(start * RATE), int(end * RATE)
    if a:
        x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b:
        x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def slower(x, rate):
    """Played at another speed, as a tape would: lower and longer below 1."""
    n = int(len(x) / rate)
    return np.interp(np.arange(n) * rate, np.arange(len(x)), x)


def clean(x, strength=1.0, floor=0.06, quiet=20):
    """Takes the steady noise of place and recorder out from under a sound: each band stays only while above its own floor."""
    f, t, z = stft(x, RATE, nperseg=2048, noverlap=1536)
    m = np.abs(z)
    base = np.percentile(m, quiet, axis=1, keepdims=True) * 1.9 * strength
    keep = np.clip((m - base) / np.maximum(m, 1e-12), 0, 1) ** 0.8
    keep = gaussian_filter1d(gaussian_filter1d(keep, 1.2, axis=0), 1.5, axis=1)
    return istft(z * np.maximum(keep, floor), RATE, nperseg=2048, noverlap=1536)[1][: len(x)]


def take(n, a, b, low=45, start=0.25, end=0.7, rate=1.0):
    """Seconds `a` to `b` of a recording, without what lies under `low` hertz."""
    x = clip(n)
    x = cut(x[max(0, int((a - 0.2) * RATE)) : int((b + 0.2) * RATE)], "highpass", low)
    off = int(min(a, 0.2) * RATE)
    x = x[off : off + int((b - a) * RATE)]
    if rate != 1:
        x = slower(x, rate)
    return fade(x, start, end)


def layer(*parts):
    """Several sounds at once: (sound, gain, seconds later). Gains are relative to their loudest half second."""
    n = max(len(x) + int(at * RATE) for x, _, at in parts)
    out = np.zeros(n)
    for x, g, at in parts:
        i = int(at * RATE)
        out[i : i + len(x)] += x * g / loudness(x)
    return out


def envelope(x, seconds, per=400):
    """Power of a sound smoothed over some seconds, worked out `per` times a second and drawn back to its full length."""
    step = RATE // per
    n = len(x) // step
    e = gaussian_filter1d((x[: n * step].reshape(n, step) ** 2).mean(1), seconds * per, mode="reflect")
    return np.interp(np.arange(len(x)), (np.arange(n) + 0.5) * step, e)


def shaped(noise, like, smooth=0.12):
    """A steady sound that rises and falls as another one does."""
    n = len(like)
    e = np.sqrt(envelope(like, smooth))
    return np.resize(noise, n) * e / e.max()


def even(x, seconds=1.6, amount=0.85):
    """Takes out slow changes of level, which would come round with every turn of a loop."""
    e = np.sqrt(envelope(x, seconds) + 1e-12)
    return x * (np.median(e) / e) ** amount


def loop(x, blend=1.6):
    """Turns a steady sound into one without beginning or end: its last seconds are blended into its first."""
    n = int(blend * RATE)
    w = np.linspace(0, np.pi / 2, n)
    head = x[:n] * np.sin(w) + x[-n:] * np.cos(w)
    return np.concatenate([head, x[n:-n]])


def bed(n, a, b, low=45, high=None, seconds=1.6, amount=0.85, rate=1.0, blend=1.6):
    x = clip(n)[int(a * RATE) : int(b * RATE)]
    x = cut(x, "highpass", low)
    if high:
        x = cut(x, "lowpass", high)
    if rate != 1:
        x = slower(x, rate)
    return loop(even(x, seconds, amount), blend)


def soft(x, most=6.0, ring=5.0):
    """Rain on grass and leaves is a hush without hard hits: what jumps out of it for an instant, or rings, is held back (dB)."""
    f, t, z = stft(x, RATE, nperseg=1024, noverlap=768)
    m = 20 * np.log10(np.abs(z) + 1e-9)
    usual = median_filter(m, size=(1, 141), mode="nearest")
    over = m - usual
    held = usual + np.where(over > most, most + (over - most) * 0.12, over)
    around = median_filter(held, size=(25, 1), mode="nearest") + most + ring
    held = np.where(held > around, around + (held - around) * 0.12, held)
    return istft(z * 10 ** ((held - m) / 20), RATE, nperseg=1024, noverlap=768)[1][: len(x)]


def loudness(x, whole=False):
    """Loudest half second, or the whole of a loop."""
    if whole:
        return float(np.sqrt(np.mean(x**2)))
    s = RATE // 2
    if len(x) <= s:
        return float(np.sqrt(np.mean(x**2)))
    c = np.concatenate([[0], np.cumsum(x**2)])
    return float(np.sqrt(np.max(c[s:] - c[:-s]) / s))


def onset(x):
    """Seconds to the moment of most power, which is when a wave comes down."""
    return float(np.argmax(envelope(cut(x, "highpass", 150), 0.09)) / RATE)


def calls(n, spans, low=700, strength=1.4):
    x = clean(cut(clip(n), "highpass", low, 4), strength, 0.0)
    return [fade(x[int(a * RATE) : int(b * RATE)], 0.03, 0.15) for a, b in spans]


def thunder(n, a, b, low=22, tidy=0.5, start=0.02):
    x = cut(clip(n), "highpass", low)
    if tidy:
        x = clean(x, tidy, 0.1, 10)
    return fade(x[int(a * RATE) : int(b * RATE)], start, min(3.0, (b - a) * 0.3))


def big(x, rate, seed):
    """A breaker taller than any that was recorded: slower and deeper, with the rumble of a stormy sea under it."""
    x = slower(x, rate)
    rumble = cut(np.roll(clip(82270), seed * 97001), "lowpass", 260)
    fizz = slower(take(376796, 3.0, 6.9, start=0.6, end=2.0), 0.9)
    return fade(layer((x, 1.0, 0), (shaped(cut(rumble, "highpass", 30), x, 0.25), 0.85, 0), (fizz, 0.22, onset(x) + 0.7)), 0.3, 1.4)


def blast(wave_, splash, seed, rate=0.8):
    """Sea against rock: the slap, the thud one feels, and the water that comes down after it."""
    slap = slower(wave_, rate)
    at = onset(slap)
    thud = fade(cut(slower(clip(77466)[int((0.9 + seed * 0.13) * RATE) : int((3.2 + seed * 0.13) * RATE)], 0.7), "lowpass", 170), 0.05, 1.8)
    t = np.arange(int(4.2 * RATE)) / RATE
    rain = cut(clip(382582)[int((0.4 + seed) * RATE) :][: len(t)], "highpass", 350) * (1 - np.exp(-t / 0.5)) * np.exp(-((t / 1.7) ** 1.6))
    return fade(layer((slap, 1.0, 0), (thud, 0.95, max(0, at - 0.12)), (slower(splash, 0.62), 0.6, max(0, at - 0.1)), (rain, 0.3, at + 0.45)), 0.05, 1.2)


def groups():
    """Name: (is it a loop, what the codec may spend on it, takes)."""
    t = take
    splash = [cut(clip(212143), "highpass", 60), cut(clip(243519)[int(1.1 * RATE) : int(3.6 * RATE)], "highpass", 60), cut(clip(399577)[int(0.5 * RATE) : int(2.4 * RATE)], "highpass", 60)]
    splash = [fade(s, 0.01, 0.5) for s in splash]
    yield "roar", True, 56, [bed(424736, 0.6, 15.8, 60, 6000), bed(245683, 0.5, 21.5), bed(77467, 0.5, 24.5, 90), bed(222638, 0.4, 19.4, 60, 7000)]
    yield "surf", True, 56, [bed(82270, 0.3, 14.6, 32), bed(222468, 0.3, 14.8, 32), bed(82270, 13.5, 27.8, 32, rate=0.93), bed(380646, 0.4, 16.5, 32)]
    yield "wash", True, 48, [bed(404684, 0.3, 29.3, 90, amount=0.55), bed(400660, 1.2, 29.0, 90, amount=0.7), bed(276535, 0.2, 28.0, 90, amount=0.6)]
    yield "breakerSmall", False, 56, [t(276535, 2.6, 5.4), t(276535, 6.0, 9.4), t(276535, 17.5, 20.3), t(376796, 2.0, 7.0, 90), t(376796, 8.3, 13.0, 90), t(400660, 2.2, 6.6), t(404684, 20.9, 23.6, 90), t(276535, 12.1, 14.3)]
    yield "breakerMedium", False, 56, [t(404684, 6.2, 10.7, 70), t(404684, 11.4, 15.6, 70), t(404684, 24.2, 28.1, 70), t(425072, 5.4, 8.7, 45, 0.3), t(425072, 8.5, 12.9, 45, 0.3), t(425073, 7.7, 12.4, 45), t(321737, 0.9, 4.9, 45, 0.4), t(404684, 16.3, 20.0, 70)]
    yield "breakerBig", False, 64, [big(t(392647, 13.5, 20.6), 0.86, 1), big(t(425074, 0.0, 5.2, start=0.5), 0.76, 2), big(t(425074, 5.8, 11.7), 0.78, 3), big(t(425073, 13.1, 17.2), 0.74, 4), big(t(392647, 23.6, 28.0, 45, 0.6), 0.84, 5), big(t(425072, 8.5, 12.9), 0.72, 6)]
    yield "sandUp", False, 48, [t(376796, 15.3, 19.8, 120, 0.5, 1.4), t(400660, 20.4, 27.2, 120, 0.8, 2.0), t(376796, 3.0, 7.0, 120, 0.6, 1.4), t(425074, 8.6, 13.0, 120, 0.8, 1.5)]
    yield "stonesUp", False, 56, [t(391974, 6.5, 10.6, 60), t(391974, 15.8, 18.7, 60), t(333923, 2.3, 7.0, 60, 0.6), t(333923, 15.8, 18.6, 60)]
    yield "stonesBack", False, 56, [t(391974, 10.8, 14.0, 80, 0.3), t(391974, 18.7, 22.9, 80, 0.3), t(333923, 6.9, 10.6, 80, 0.4), t(164764, 0.7, 6.4, 120, 0.7, 2.2), t(164764, 1.6, 7.4, 120, 0.8, 2.2, rate=0.86), t(391974, 2.2, 5.0, 80, 0.3)]
    yield "lap", False, 48, [t(364694, 2.1, 4.2, 90, 0.2, 0.5), t(364694, 6.4, 9.4, 90, 0.2, 0.5), t(364694, 9.5, 11.7, 90, 0.2, 0.5), t(364694, 12.3, 14.2, 90, 0.2, 0.5), t(154881, 0.4, 3.2, 60, 0.15), t(154881, 3.7, 6.8, 60, 0.2), t(364701, 1.9, 3.8, 90, 0.2, 0.5), t(279047, 10.4, 15.2, 60, 0.3, 1.2), t(279047, 15.9, 19.4, 60, 0.3, 1.0)]
    yield "blowSmall", False, 64, [t(376799, 4.4, 8.6, 60, 0.15), t(376799, 11.0, 14.4, 60, 0.15), t(154881, 6.6, 10.0, 50, 0.08), t(364701, 3.8, 5.8, 70, 0.08), layer((t(376799, 4.4, 8.6, 60, 0.1, rate=1.12), 1, 0), (splash[2], 0.5, 1.0))]
    yield "blowBig", False, 72, [blast(t(376799, 0.1, 4.4, 45, 0.1, 1.2), splash[0], 0), blast(t(376799, 18.6, 23.4, 45, 0.06, 1.2), splash[1], 1, 0.84), blast(t(376799, 18.6, 23.4, 45, 0.06, 1.2), splash[0], 2, 0.7), blast(t(376799, 0.1, 4.4, 45, 0.1, 1.2), splash[1], 3, 0.72), blast(t(376799, 4.4, 8.6, 45, 0.1, 1.2), splash[2], 4, 0.68)]
    yield "caveSea", True, 48, [bed(279047, 0.6, 19.2, 60, amount=0.5)]
    yield "air", True, 48, [bed(344887, 0.4, 19.2, 70, 3000, 1.0), bed(180328, 0.8, 7.8, 60, 3000, 0.7, 0.95, blend=1.2)]
    yield "ears", True, 48, [bed(161000, 0.2, 5.9, 25, 900, 0.35, 0.9, blend=0.9)]
    yield "whistle", True, 48, [bed(113173, 0.2, 11.0, 150), bed(113176, 0.1, 7.4, 150, blend=1.2), bed(29530, 1.2, 12.0, 250, amount=0.8)]
    grass = cut(clip(411846), "highpass", 500)
    dry = clip(380941)[int(6.0 * RATE) : int(19.0 * RATE)]
    yield "grass", True, 56, [loop(even(grass[int(0.3 * RATE) : int(9.8 * RATE)], 0.8), 1.2), loop(even(cut(dry, "highpass", 1100), 0.35, 0.92), 1.4)]
    shrub = cut(clip(381192), "highpass", 350)
    yield "leaves", True, 56, [loop(even(shrub[int(0.2 * RATE) : int(5.9 * RATE)], 0.4, 0.9), 1.0), loop(even(cut(dry, "highpass", 420), 0.3, 0.95), 1.4)]
    yield "gullCall", False, 48, calls(174899, [(6.0, 6.9), (7.1, 8.0), (8.3, 9.2), (9.5, 10.3)]) + calls(174902, [(3.0, 3.9), (4.8, 5.7), (6.4, 7.5)])
    yield "gullLong", False, 48, calls(174888, [(1.0, 8.2)], 800) + calls(331685, [(9.2, 14.6)], 800, 1.2) + calls(174885, [(4.0, 11.0)], 800) + calls(174899, [(3.0, 9.4)], 700)
    yield "gullMew", False, 48, calls(75195, [(0.05, 1.1)], 600, 0.6) + calls(73497, [(0.0, 1.5), (1.7, 3.1)], 600, 0.6)
    yield "cricket", True, 40, [loop(clean(cut(clip(263865)[int(0.2 * RATE) : int(7.0 * RATE)], "highpass", 3200, 4), 1.5, 0.0), 0.4), loop(clean(cut(clip(134772)[int(0.5 * RATE) : int(13.5 * RATE)], "highpass", 3200, 4), 1.6, 0.0), 0.5), loop(clean(cut(clip(268866)[int(0.3 * RATE) : int(10.2 * RATE)], "highpass", 3200, 4), 1.7, 0.0), 0.4)]
    drops = clean(cut(clip(249806), "highpass", 250), 0.8, 0.0)
    yield "drip", False, 48, singles(drops, 7)
    yield "grinding", True, 56, [bed(164764, 1.4, 8.0, 70, seconds=0.6, blend=1.4)]
    # In gardens, woods and open country: neither roofs nor puddles, which give away that there is something else underneath.
    yield "rainSoft", True, 48, [soft(bed(379340, 0.4, 23.4, 150)), soft(bed(328995, 0.4, 28.0, 160))]
    yield "rainMid", True, 48, [soft(bed(265627, 0.4, 28.6, 160)), soft(bed(323427, 0.1, 11.3, 160))]
    yield "rainHard", True, 56, [soft(bed(320063, 0.4, 14.5, 160)), soft(bed(319403, 0.4, 14.9, 220)), soft(bed(418165, 0.4, 16.0, 170))]
    yield "thunderNear", False, 72, [thunder(253953, 1.75, 17.5, tidy=0.3), thunder(178632, 1.95, 15.0), thunder(243778, 0.9, 18.0), thunder(186907, 5.2, 21.0), thunder(191992, 1.45, 19.0, tidy=0.3), thunder(2689, 0.25, 11.0), thunder(394959, 0.3, 12.5)]
    yield "thunderMid", False, 64, [thunder(397952, 0.25, 17.0, tidy=0.2), thunder(347855, 0.15, 17.0, tidy=0.3), thunder(200990, 0.35, 20.0), thunder(242013, 0.0, 10.0, start=0.05)]
    yield "thunderFar", False, 56, [thunder(347562, 0.3, 17.0, tidy=0.3, start=0.4), thunder(414064, 0.4, 15.0, tidy=0.0, start=0.6), thunder(187772, 2.4, 18.0, start=0.5), thunder(242015, 0.2, 16.0, start=0.8), thunder(236996, 1.0, 13.0, start=0.5)]


def singles(x, most):
    """Single drops, each from just before it lands to where it has died away."""
    e = gaussian_filter1d(np.abs(x), 0.004 * RATE)
    base = np.median(e)
    out = []
    taken = np.zeros(len(x), bool)
    for p in np.argsort(-e[:: RATE // 500]) * (RATE // 500):
        a, b = p - int(0.03 * RATE), p + int(0.55 * RATE)
        if e[p] < base * 6 or len(out) == most:
            break
        if a < 0 or b >= len(x) or taken[a:b].any():
            continue
        taken[a:b] = True
        out.append(fade(x[a:b], 0.008, 0.3))
    return out


def echoes():
    """How a cave answers, and a bay ringed by cliffs: noise that dies away, sooner in the treble, different in each ear."""
    rng = np.random.default_rng(8)
    n = int(1.9 * RATE)
    t = np.arange(n) / RATE
    edges = np.geomspace(60, 16000, 12)
    cave, bay = np.zeros((n, 2)), np.zeros((n, 2))
    walls = [(0.13 + 1.1 * rng.random() ** 1.3, 0.012 + 0.05 * rng.random(), 0.4 + 0.6 * rng.random()) for _ in range(11)]
    swell = 0.05 * np.clip((t - 0.08) / 0.22, 0, 1) * np.exp(-t / 0.45) + sum(g * np.exp(-at / 0.42 - ((t - at) / wide) ** 2) for at, wide, g in walls)
    for lo, hi in zip(edges, edges[1:]):
        mid = np.sqrt(lo * hi)
        last = np.interp(np.log10(mid), [2.1, 3.95], [1.75, 0.4])
        for ear in (0, 1):
            cave[:, ear] += cut(rng.normal(size=n), "bandpass", [lo, hi]) * np.exp(-6.9 * t / last) * np.sqrt(mid / 1000) ** -0.4
            bay[:, ear] += cut(rng.normal(size=n), "bandpass", [lo, hi]) * swell * np.exp(-((np.log2(mid / 700) / 1.7) ** 2))
    for name, x in (("caveEcho", cave), ("bayEcho", bay)):
        yield name, x * 0.9 / np.abs(x).max()


def encode(x, target, kbps):
    x = x.reshape(len(x), -1)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "a.wav"
        with wave.open(str(raw), "wb") as w:
            w.setnchannels(x.shape[1])
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-c:a", "libopus", "-b:a", f"{kbps}k", "-map_metadata", "-1", str(target)], check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index, sheet = {}, []
    for name, lasting, kbps, takes in groups():
        parts, entries, at = [], [], 0
        for x in takes:
            peak = np.abs(x).max()
            x = x * 0.86 / peak
            entry = {"at": 0, "for": len(x), "gain": round(1 / loudness(x, lasting), 4)}
            if lasting:
                n = int(PAD * RATE)
                x = np.concatenate([x[-n:], x, x[:n]])
                entry["at"] = at + n
            else:
                entry["at"] = at
                entry["lead"] = round(onset(x), 3)
            sheet.append((name, x))
            entries.append(entry)
            parts += [x, np.zeros(int(GAP * RATE))]
            at += len(x) + int(GAP * RATE)
        y = np.concatenate(parts)
        encode(y, OUT / f"{name}.ogg", kbps)
        index[name] = {"loop": lasting, "takes": entries}
        print(f"{name:14} {len(takes)} tomas {len(y) / RATE:6.1f} s {(OUT / f'{name}.ogg').stat().st_size / 1024:6.0f} KB")
    for name, x in echoes():
        encode(x, OUT / f"{name}.ogg", 96)
        index[name] = {"loop": False, "takes": [{"at": 0, "for": len(x), "gain": 1, "lead": 0}]}
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf8")
    lines = ["# Sounds", "", "Cut with `scripts/build-sounds.py` from these field recordings, all in the public domain (CC0), found on Freesound", "through [FSD50K](https://zenodo.org/records/4060432) (Fonseca et al., 2022). Thank you to everyone who recorded them.", ""]
    lines += [f"- [{SOURCES[n][1]}](https://freesound.org/s/{n}/){' by ' + SOURCES[n][0] if SOURCES[n][0] else ''}" for n in sorted(used)]
    (OUT / "CREDITS.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    print("total", round(sum(f.stat().st_size for f in OUT.glob("*.ogg")) / 1e6, 2), "MB,", len(used), "grabaciones")
    if len(sys.argv) > 2:
        draw(sheet, sys.argv[2])


def draw(sheet, target):
    """Spectrograms of every take, to look for speech, clicks and cuts."""
    from PIL import Image, ImageDraw

    w, h, cols = 230, 84, 8
    page = Image.new("RGB", ((w + 4) * cols, (h + 4) * ((len(sheet) + cols - 1) // cols)), (18, 18, 22))
    pen = ImageDraw.Draw(page)
    for i, (name, x) in enumerate(sheet):
        z = np.abs(stft(x, RATE, nperseg=1024, noverlap=512)[2])
        d = 20 * np.log10(z + 1e-7)
        d = np.clip((d - d.max() + 72) / 72, 0, 1)
        rows = np.clip((np.geomspace(50, 18000, h) / (RATE / 2) * (z.shape[0] - 1)).astype(int), 0, z.shape[0] - 1)[::-1]
        a = d[rows]
        rgb = np.stack([np.clip(a * 1.7 - 0.2, 0, 1), np.clip(a * 1.8 - 0.75, 0, 1), np.clip(0.3 + a * 0.6 - a * a * 0.8, 0, 1)], -1)
        px, py = (i % cols) * (w + 4), (i // cols) * (h + 4)
        page.paste(Image.fromarray((rgb * 255).astype(np.uint8)).resize((w, h)), (px, py))
        pen.text((px + 3, py + 1), f"{name} {len(x) / RATE:.1f}s", fill=(255, 255, 255))
    page.save(target)


main()
