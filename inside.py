"""Twins by outline: are they the same inside? Regrows twins and compares them cell by cell: how thick the ice is, and the step
each cell froze.   inside.py [how many groups]  (the biggest groups of full-size twins, first two of each)  |  inside.py a b"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from flake import grow
from cloud import path, weather
from many import N, FULL
from twins import load


def ice(seed, steps=40000):
    """The same flake as in many.py: when each cell froze, how much ice is in it, and the steps it took."""
    T, c, tips, n = grow(weather(*path(seed, steps, 14 * steps / 30000)), N, 1, 120, FULL); return T, c, n


def compare(a, b):
    Ta, ca, na = ice(a); Tb, cb, nb = ice(b); on = (Ta > 0) | (Tb > 0)
    return dict(outline=bool(np.array_equal(Ta > 0, Tb > 0)), thick=float(np.mean(np.abs(ca - cb)[on] > .12)),
                froze=float(np.mean(Ta[on] != Tb[on])), steps=(int(na), int(nb)), same=bool(np.array_equal(Ta, Tb) and np.array_equal(ca, cb)))


def show(a, b, r):
    print(f"{a:6d} {b:6d}  same outline: {r['outline']}  thickness differs (by more than .12) in {r['thick']:.0%} of cells, "
          f"froze at a different step in {r['froze']:.0%}  steps {r['steps'][0]:,} and {r['steps'][1]:,}  same inside and out: {r['same']}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3: a, b = int(sys.argv[1]), int(sys.argv[2]); show(a, b, compare(a, b)); sys.exit()
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    ids, h, when, mask = load(); full = when[:, -1] > 0; u, inv, c = np.unique(h[full, -1], return_inverse=True, return_counts=True)
    for g in np.argsort(-c, kind="stable")[:k]:
        if c[g] < 2: break
        a, b = (int(x) for x in ids[full][inv == g][:2]); show(a, b, compare(a, b))
