"""Grow many flakes, each in its own weather (its number is its seed). Keeps, for each: its outline at thirteen sizes as a 64-bit fingerprint,
its full-size outline, and when it got to each size.   many.py <from> <to> <processes>"""
import sys, time, pathlib; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np, multiprocessing as mp
from numba import njit
from flake import grow
from cloud import path, weather
OUT = R / "out/many"; N, FULL = 260, 230; SIZES = np.array([2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80, 120, 160, 230])
a, b = np.mgrid[0:N + 1, 0:N + 1]; IN = (b <= a) & (a + b <= N); KEY = np.random.default_rng(1).integers(0, 2**63, (N + 1, N + 1), dtype=np.int64).astype(np.uint64)


@njit(cache=True)
def prints(T, K, when):
    h = np.zeros(len(when), np.uint64)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            t = T[i, j]
            if t:
                for s in range(len(when)):
                    if t <= when[s]: h[s] ^= K[i, j]
    return h


def one(seed, steps=40000):
    T, c, tips, n = grow(weather(*path(seed, steps, 14 * steps / 30000)), N, 1, 120, FULL); when = np.array([np.searchsorted(tips, s) + 1 if tips[-1] >= s else 0 for s in SIZES], np.int64); return prints(T, KEY, when), when.astype(np.uint16), np.packbits(T[IN] > 0)


def chunk(k):
    f = OUT / f"{k:04d}.npz"
    if f.exists(): return
    q = [one(s) for s in range(k * 500, k * 500 + 500)]; np.savez(OUT / f".{k:04d}.npz", h=np.array([x[0] for x in q]), when=np.array([x[1] for x in q]), mask=np.array([x[2] for x in q])); (OUT / f".{k:04d}.npz").rename(f); print(time.strftime("%H:%M:%S"), k, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); lo, hi, n = (int(x) for x in sys.argv[1:4])
    with mp.get_context("spawn").Pool(n) as p: p.map(chunk, range(lo // 500, (hi + 499) // 500), 1)
