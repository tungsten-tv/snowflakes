"""After the run: the twins at full size (what they look like) and the closest pair with arms.   last.py"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from many import SIZES, OUT, N, IN, FULL
from twins import nearest, load, weight

ids, h, when, mask = load(); full = when[:, -1] > 0; W = weight(); n = int(IN.sum())
a, b = np.mgrid[0:N + 1, 0:N + 1]; HEX = ((a + b) <= FULL)[IN]                                                  # the full hexagon the arms reach
m = np.unpackbits(mask[full], axis=1, count=n).astype(bool); fill = (m * W).sum(1) / (HEX * W).sum(); i_ = ids[full]
u, inv, c = np.unique(h[full, -1], return_inverse=True, return_counts=True); tw = c[inv] > 1
print(full.sum(), "at full size;", tw.sum(), "have an exact twin; groups:", (c > 1).sum(), "biggest", c.max())
print("how full the hexagon is: twins", np.percentile(fill[tw], [5, 50, 95]).round(3) if tw.any() else None, "| all", np.percentile(fill, [5, 50, 95]).round(3))
G = [i_[inv == k] for k in np.argsort(-c)[:8] if c[k] > 1]; print("biggest groups:", [list(map(int, g[:6])) for g in G])
arm = fill < .55; bits = np.zeros((arm.sum(), (mask.shape[1] + 7) // 8 * 8), np.uint8); bits[:, :mask.shape[1]] = mask[full][arm]; B = bits.view(np.uint64); pop = np.bitwise_count(B).sum(1).astype(np.int64); o = np.argsort(pop, kind="stable"); t = time.time()
best, who = nearest(B[o], pop[o].astype(np.float64), o, .9); print(round(time.time() - t), "s"); r = np.argsort(-best)[:10]; I = i_[arm][o]
print("closest with arms:", [(int(I[x]), int(I[who[x]]), round(float(best[x]), 4)) for x in r])
np.savez(R / "out/last_pick.npz", groups=np.array([g[:2] for g in G[:3]]), armed=np.array([[I[x], I[who[x]]] for x in r]), best=best[r], twin_fill=fill[tw])
