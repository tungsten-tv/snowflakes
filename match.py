"""Bentley's twelve photographs (1902) against our flakes: the outline of each photograph, averaged over its six arms, and the closest of ours.
match.py <out.png> [how many each]"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from many import N, IN, FULL, OUT
TILES = {889: (0, 0, 312, 272), 890: (382, 0, 727, 272), 891: (798, 0, 1124, 275), 892: (0, 352, 310, 655), 893: (384, 350, 727, 655), 894: (798, 350, 1124, 660), 895: (0, 738, 313, 1050), 896: (386, 732, 731, 1058), 897: (801, 732, 1124, 1025), 898: (0, 1118, 314, 1400), 899: (390, 1110, 731, 1415), 900: (801, 1106, 1124, 1395)}


def photo(no):
    """The photograph's tile, the middle of its flake, how long its arms are (pixels) and their angle."""
    im = np.asarray(Image.open(R / "data/bentley-1902.jpg").convert("L"), float) / 255; x0, y0, x1, y1 = TILES[no]; t = im[y0:y1, x0:x1]; m = nd.binary_fill_holes(nd.binary_closing(nd.gaussian_filter(t, 1) > .22, iterations=2)); l, n = nd.label(m); k = 1 + np.argmax(nd.sum(m, l, range(1, n + 1))); m = l == k; best = (-1,)
    y, x = np.nonzero(m); cy, cx = y.mean(), x.mean()
    for dy in np.arange(-6, 6.1, 1.5):
        for dx in np.arange(-6, 6.1, 1.5):                                   # the point about which the outline turns into itself best
            q = np.zeros(m.shape); u, v = x - cx - dx, y - cy - dy; s = 0
            for a in (60, 120, 180): c, w = np.cos(np.radians(a)), np.sin(np.radians(a)); p = np.round(cx + dx + c * u - w * v).astype(int), np.round(cy + dy + w * u + c * v).astype(int); ok = (p[0] >= 0) & (p[1] >= 0) & (p[0] < m.shape[1]) & (p[1] < m.shape[0]); s += m[p[1][ok], p[0][ok]].sum()
            if s > best[0]: best = (s, cx + dx, cy + dy)
    _, cx, cy = best; th = np.arctan2(y - cy, x - cx); r = np.hypot(x - cx, y - cy); a = (np.round(th / (np.pi / 3)) * np.pi / 3); along = r * np.cos(th - a); near = abs(th - a) < .12; return t, m, cx, cy, np.percentile(along[near], 99.7), 0.


def wedge(m, cx, cy, arm, tilt=0.):
    """The outline averaged over the twelve mirror images, on the simulation's cells."""
    a, b = np.mgrid[0:N + 1, 0:N + 1]; px, py = (a + b / 2) * arm / FULL, b * np.sqrt(3) / 2 * arm / FULL; s = np.zeros(a.shape)
    for k in range(6):
        for sg in (1, -1): c, w = np.cos(k * np.pi / 3 + tilt), np.sin(k * np.pi / 3 + tilt); s += nd.map_coordinates(m.astype(float), [cy + w * px + c * sg * py, cx + c * px - w * sg * py], order=1)
    return s / 12


def ours(): f = sorted(OUT.glob("[0-9]*.npz")); z = [np.load(x) for x in f]; return np.concatenate([np.arange(int(x.stem) * 500, int(x.stem) * 500 + 500) for x in f]), np.concatenate([q["mask"] for q in z]), np.concatenate([q["when"][:, -1] for q in z])


if __name__ == "__main__":
    from paint import ice, film; from flake import grow, picture; from cloud import path, weather
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4; ids, M, w = ours(); n = int(IN.sum()); a, b = np.mgrid[0:N + 1, 0:N + 1]; W = np.where((b == 0) | (a == b), 6, 12)[IN].astype(np.float32); full = w > 0; ids, M = ids[full], M[full]; rows = []; print(len(ids), "flakes")
    for no in TILES:
        t, m, cx, cy, arm, tilt = photo(no); P = wedge(m, cx, cy, arm)[IN].astype(np.float32); o = np.zeros(len(ids)); pw = (P * W).sum()
        for i in range(0, len(ids), 4000): Q = np.unpackbits(M[i:i + 4000], axis=1, count=n).astype(np.float32); s = Q @ (P * W); o[i:i + 4000] = s / (Q @ W + pw - s)
        r = np.argsort(-o)[:k]; print(no, round(arm, 1), [(int(ids[x]), round(float(o[x]), 3)) for x in r], flush=True); g = 220; L = [np.repeat(nd.map_coordinates(t, np.mgrid[0:g, 0:g] * (2 * arm * 1.04 / g) + np.array([cy, cx])[:, None, None] - arm * 1.04, order=1, cval=0)[..., None], 3, 2)]
        for x in r: T, c, _, _ = grow(weather(*path(int(ids[x]), 40000, 14 * 40000 / 30000)), N, 1, 120, FULL); L.append(np.rot90(film(ice(T, c, g, 240)[0])))
        rows.append(np.hstack(L))
    h = (len(rows) + 1) // 2; Image.fromarray((np.clip(np.hstack([np.vstack(rows[:h]), np.vstack(rows[h:])]), 0, 1) * 255).astype(np.uint8)).save(sys.argv[1])
