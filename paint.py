"""A fast picture of a flake from above, lit like the ice in the video: flat ice dark, every slope bright, warm from one side and cool from the other."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(R))
import numpy as np
from flake import picture
from scipy.ndimage import gaussian_filter, zoom


def smoother(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)


def ice(T, c, n=200, r=240, upto=None, roll=.5, gain=1., up=2, thin=120., flat=.011):
    """(n, n, 3) linear light and (n, n) cover. upto: the age (step) it is shown at."""
    on = (T > 0) if upto is None else (T > 0) & (T <= upto); h = np.clip(c, 0, 3.2); h = .45 + 2.2 * np.clip(h - .35, 0, 2.2) / 2.2
    if upto is not None: h = h * (.25 + .75 * np.clip((upto - T.astype(float)) / thin, 0, 1))
    m = n * up; k = m / (2 * r); H = picture(np.where(on, h, 0), m, r); M = picture(on.astype(float), m, r); fine = gaussian_filter(H, max(.7, .9 * k)); wide = gaussian_filter(H, max(1.6 * up, 5 * k))
    gy, gx = np.gradient(fine); b = smoother((np.hypot(gx, gy) * k * 2.1 - .10) / .75); gy, gx = np.gradient(wide); s = np.hypot(gx, gy) + 1e-9; w = smoother(((gx * np.cos(roll) - gy * np.sin(roll)) / s * np.clip(s * k * 22, 0, 1) + .5))[..., None]
    col = (1 - w) * np.array([1, .27, .035]) + w * np.array([.16, .42, 1]); L = b[..., None] * col * 1.7 + np.array([.35, .62, 1.3]) * flat; L = L * M[..., None] * gain; q = lambda X: X.reshape(n, up, n, up, -1).mean((1, 3)); return q(L), q(M[..., None])[..., 0]


def film(L):
    """Linear light to the screen: a soft shoulder that lets bright colours go pale, like the video's colour grade."""
    L = np.maximum(L, 0); lum = L.max(-1, keepdims=True); d = 1 - np.exp(-.7 * np.maximum(lum - .5, 0)); L = L * (1 - .5 * d) + lum * .5 * d; return np.clip(1 - np.exp(-2.2 * L), 0, 1) ** (1 / 2.2)


if __name__ == "__main__":
    from flake import grow; from cloud import path, weather; from PIL import Image; from concurrent.futures import ThreadPoolExecutor as E
    a, b, cols, n = (int(x) for x in sys.argv[2:6]); go = lambda s: film(ice(*grow(weather(*path(s, 40000, 14 * 4 / 3)), 260, 1, 120, 230)[:2], n)[0])
    with E(3) as p: I = list(p.map(go, range(a, b)))
    I += [np.zeros((n, n, 3))] * (-len(I) % cols); Image.fromarray((np.vstack([np.hstack(I[i:i + cols]) for i in range(0, len(I), cols)]) * 255).astype(np.uint8)).save(sys.argv[1])
