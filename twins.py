"""How many of the flakes still have an exact twin at each size (fingerprints), and the two most alike at full size (outlines)."""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from numba import njit, prange
from many import SIZES, OUT, N, IN


@njit(parallel=True, cache=True, fastmath=True)
def nearest(B, area, order, k0=.80):
    """For each flake the best match (overlap = shared cells / cells in either) among the others; B (n, words) uint64, sorted by area."""
    n, w = B.shape; best = np.zeros(n); who = np.full(n, -1, np.int64)
    for i in prange(n):
        for j in range(i + 1, n):
            if area[j] * max(best[i], k0) > area[i]: break
            s = 0
            for l in range(w):
                x = B[i, l] & B[j, l]; x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555)); x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333)); x = (x + (x >> np.uint64(4))) & np.uint64(0x0f0f0f0f0f0f0f0f); s += (x * np.uint64(0x0101010101010101)) >> np.uint64(56)
            o = s / (area[i] + area[j] - s)
            if o > best[i]: best[i] = o; who[i] = j
    return best, who


def load(lim=None): f = sorted(OUT.glob("[0-9]*.npz")); z = [np.load(x) for x in f]; ids = np.concatenate([np.arange(int(x.stem) * 500, int(x.stem) * 500 + 500) for x in f]); return ids, *(np.concatenate([q[k] for q in z]) for k in ("h", "when", "mask"))


def weight():
    """Cells of the whole flake for each cell of the twelfth (those on a mirror line count half)."""
    a, b = np.mgrid[0:N + 1, 0:N + 1]; return np.where((b == 0) | (a == b), 6, 12)[IN]


if __name__ == "__main__":
    ids, h, when, mask = load(); n = len(ids); full = when[:, -1] > 0; print(n, "flakes;", full.sum(), "reached full size")
    for k, s in enumerate(SIZES):
        ok = when[:, k] > 0; u, c = np.unique(h[ok, k], return_counts=True); pairs = int((c * (c - 1) // 2).sum()); print(f"tip {s:4d} cells = {2 * s * .005:.2f} mm across: {ok.sum()} flakes, {len(u)} shapes, {100 * c[c > 1].sum() / ok.sum():.2f}% have a twin, {pairs} pairs, biggest group {c.max()}")
    m = mask[full]; i_ = ids[full]; bits = np.zeros((len(m), (m.shape[1] + 7) // 8 * 8), np.uint8); bits[:, :m.shape[1]] = m; B = bits.view(np.uint64); pop = np.bitwise_count(B).sum(1).astype(np.int64); o = np.argsort(pop, kind="stable"); t = time.time(); best, who = nearest(B[o], pop[o].astype(np.float64), o); print(round(time.time() - t, 1), "s"); r = np.argsort(-best)[:12]; print("closest:", [(int(i_[o][x]), int(i_[o][who[x]]), round(float(best[x]), 4)) for x in r]); print("typical best match:", np.percentile(best[best > 0], [5, 50, 95]).round(3), (best == 0).mean())
    np.savez(R / "out/twins.npz", a=i_[o][r], b=i_[o][who[r]], best=best[r])
