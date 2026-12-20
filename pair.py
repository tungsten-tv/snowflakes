"""Two flakes with the same weather up to half size; then the air changes for one.   pair.py <out.png> a:b ... (show) | save a b"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from flake import grow
from cloud import path, weather
N, TIP, STEPS, TURNS = 330, 300, 60000, 22


def two(a, b, half=.45):
    """Flake a; and flake a that meets b's air after its tip has come `half` of the way."""
    da, ca = path(a, STEPS, TURNS); T, c, tips, n = grow(weather(da, ca), N, 1, 120, TIP); k = int(np.searchsorted(tips, half * TIP)); db, cb = path(b, STEPS, TURNS); x = np.clip((np.arange(STEPS) - k) / 250, 0, 1); x = x * x * (3 - 2 * x); U, e, tipb, m = grow(weather(da * (1 - x) + db * x, ca * (1 - x) + cb * x), N, 1, 120, TIP)
    return dict(T=T, c=c, tips=tips, U=U, e=e, tipb=tipb, k=k, N=N, damp=da, damp2=da * (1 - x) + db * x)


if __name__ == "__main__":
    if sys.argv[1] == "save": a, b = int(sys.argv[2]), int(sys.argv[3]); np.savez(R / "out/pair.npz", **two(a, b)); sys.exit()
    from paint import ice, film; from PIL import Image; I = []
    for q in sys.argv[2:]:
        a, b = map(int, q.split(":")); p = two(a, b); I.append(np.vstack([film(ice(p["T"], p["c"], 300, N)[0]), film(ice(p["U"], p["e"], 300, N)[0]), film(ice(p["T"], p["c"], 300, N, upto=p["k"])[0])])); print(q, p["tips"][-1], p["tipb"][-1], p["k"], len(p["tips"]), len(p["tipb"]))
    Image.fromarray((np.hstack(I) * 255).astype(np.uint8)).save(sys.argv[1])
