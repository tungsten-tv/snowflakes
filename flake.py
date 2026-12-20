"""Snow crystal growth: the two-dimensional model of Gravner & Griffeath (Physica D, 2008), steps i to iv (no noise), on one twelfth of the flake;
the mirror images give the rest, exactly. Cells are about 5 micrometres. Weather: the vapour rho and the attachment rules change as the flake falls."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def fold(a, b):
    for _ in range(6):
        if b < 0: a, b = a + b, -b
        if a < b: a, b = b, a
        if a >= b >= 0: break
    return a, b


@njit(cache=True, fastmath=True)
def grow(W, N, every, pad, tip_max):
    """W (steps, 7): rho, beta, alpha, theta, kappa, mu, gamma at each step. Returns when each cell froze (in units of `every` steps, 0 = never),
    the ice in it, how far the tip is at each unit, and the steps used. Cells are [a + 1, b + 1], a >= b >= 0, a + b the distance."""
    S = N + 4; d = np.full((S, S), W[0, 0], np.float32); q = d.copy(); A = np.zeros((S, S), np.uint8); n = np.zeros((S, S), np.uint8); bm = np.zeros((S, S), np.float32); c = np.zeros((S, S), np.float32); T = np.zeros((S, S), np.uint16); edge = np.zeros((S, S), np.uint8)
    BA = np.empty(40 * N, np.int32); BB = np.empty(40 * N, np.int32); nb = 0; DA = np.array([1, -1, 0, 0, 1, -1]); DB = np.array([0, 0, 1, -1, -1, 1]); new = np.empty((4 * N, 2), np.int32); tips = np.zeros(len(W) // every + 2, np.int32); tip = 0
    A[1, 1] = 1; c[1, 1] = 1; T[1, 1] = 1; d[1, 1] = 0; new[0, 0] = 0; new[0, 1] = 0; nn = 1; ro = W[0, 0]; t = 0
    for t in range(len(W)):
        if t > 0:
            ro2, be, al, th, ka, mu, ga = W[t]; M = min(N, tip + pad); f = ro2 / ro; ro = ro2
            for a in range(0, M + 1):                                       # mirror cells, then diffusion
                if a + 2 <= M: d[a + 1, a + 3] = d[a + 3, a + 1]
                d[a + 1, a + 2] = d[a + 2, a + 1]
            d[1, 2] = d[2, 1]
            for a in range(1, M + 2): d[a + 1, 0] = d[a, 2]
            for a in range(0, M + 1):
                hi = min(a, M - a)
                for b in range(0, hi + 1): q[a + 1, b + 1] = (d[a + 1, b + 1] * (1 + n[a + 1, b + 1]) + d[a + 2, b + 1] + d[a, b + 1] + d[a + 1, b + 2] + d[a + 1, b] + d[a + 2, b] + d[a, b + 2]) / 7 * f
            for a in range(0, M + 1):
                hi = min(a, M - a)
                for b in range(0, hi + 1): d[a + 1, b + 1] = 0. if A[a + 1, b + 1] else q[a + 1, b + 1]
                if a >= M - a: d[a + 1, M - a + 1] = ro; d[a + 1, M - a + 2] = ro; d[a + 2, M - a + 1] = ro
            nn = 0
            for i in range(nb):
                a, b = BA[i], BB[i]; x = d[a + 1, b + 1]; bm[a + 1, b + 1] += (1 - ka) * x; c[a + 1, b + 1] += ka * x; d[a + 1, b + 1] = 0.
            for i in range(nb):
                a, b = BA[i], BB[i]; k = n[a + 1, b + 1]; m = bm[a + 1, b + 1]; go = False
                if k <= 2: go = m >= be
                elif k == 3:
                    if m >= 1: go = True
                    elif m >= al:
                        s = 0.
                        for j in range(6): u, v = fold(a + DA[j], b + DB[j]); s += d[u + 1, v + 1]
                        go = s < th
                else: go = True
                if go: new[nn, 0] = a; new[nn, 1] = b; nn += 1
            for j in range(nn):
                a, b = new[j]; A[a + 1, b + 1] = 1; c[a + 1, b + 1] += bm[a + 1, b + 1]; bm[a + 1, b + 1] = 0.; T[a + 1, b + 1] = t // every + 1; tip = max(tip, a + b)
            k = 0
            for i in range(nb):
                a, b = BA[i], BB[i]
                if not A[a + 1, b + 1]: m = bm[a + 1, b + 1]; x = c[a + 1, b + 1]; bm[a + 1, b + 1] = (1 - mu) * m; c[a + 1, b + 1] = (1 - ga) * x; d[a + 1, b + 1] = mu * m + ga * x; BA[k] = a; BB[k] = b; k += 1
            nb = k
        for j in range(nn):
            for i in range(6):
                a, b = fold(new[j, 0] + DA[i], new[j, 1] + DB[i])
                if a + b > N or A[a + 1, b + 1]: continue
                s = 0
                for l in range(6): u, v = fold(a + DA[l], b + DB[l]); s += A[u + 1, v + 1]
                n[a + 1, b + 1] = s
                if not edge[a + 1, b + 1]: edge[a + 1, b + 1] = 1; BA[nb] = a; BB[nb] = b; nb += 1
        if t % every == 0: tips[t // every] = tip
        if tip >= tip_max: break
    return T[1:N + 2, 1:N + 2], c[1:N + 2, 1:N + 2], tips[:t // every + 1], t


def whole(X, n=700, r=None):
    """The wedge as a square picture, n across, r cells from the middle to the edge; an arm points up."""
    N = len(X) - 1; r = r or N; y, x = np.mgrid[0:n, 0:n]; x = (x + .5 - n / 2) / (n / 2) * r; y = (y + .5 - n / 2) / (n / 2) * r; th = np.arctan2(x, y); R = np.hypot(x, y); s = np.pi / 3; th = np.abs((th + s / 2) % s - s / 2); px, py = R * np.cos(th), R * np.sin(th)          # 0 to 30 degrees off an arm
    b = py / np.sin(np.pi / 3); a = px - b / 2; return X, a, b


def picture(X, n=700, r=None):
    X, a, b = whole(X, n, r); N = len(X) - 1; i = np.clip(np.floor(a + 1 / 3 + 1e-6 + b * 0).astype(int), 0, N); A_, B_ = a, b                                     # nearest hexagon by cube rounding
    q, s, z = np.round(A_), np.round(B_), np.round(-A_ - B_); dq, ds, dz = abs(q - A_), abs(s - B_), abs(z + A_ + B_); q = np.where((dq > ds) & (dq > dz), -s - z, q); s = np.where(~((dq > ds) & (dq > dz)) & (ds > dz), -q - z, s); q, s = np.maximum(q, s), np.minimum(q, s); q, s = np.where(s < 0, q + s, q), abs(s); bad = q + s > N; q, s = np.clip(q, 0, N).astype(int), np.clip(s, 0, N).astype(int); out = X[q, s].astype(float); out[bad] = 0; return out
