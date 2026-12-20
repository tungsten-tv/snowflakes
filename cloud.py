"""Each flake's own weather: the path of a flake through a cloud as two slowly wandering numbers, how damp the air is and how cold.
damp sets the vapour; cold moves the attachment rules between two published sets (Gravner & Griffeath's appendix): broad plates and feathery arms."""
import numpy as np
PLATE, FEATHER = np.array([1.30, .30, .100, .0001, .10, .0001]), np.array([1.60, .21, .0205, .07, .015, .00005])          # beta, alpha, theta, kappa, mu, gamma (their figures 15 and 2)


def wander(g, n, knots, spread=1.):
    """A smooth random path, 0 to 1, with about `knots` turns."""
    k = int(knots) + 4; y = g.uniform(0, 1, k); y = np.clip(.5 + spread * (y - .5), 0, 1); x = np.linspace(0, knots, n) + 1 + g.uniform(0, .999); i = x.astype(int); u = (x - i)[:, None]; i = np.clip(i, 1, k - 3); p = np.stack([y[i - 1], y[i], y[i + 1], y[i + 2]], 1); u2, u3 = u * u, u * u * u
    B = np.concatenate([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3], 1) / 6; y = (p * B).sum(1); return np.clip((y - .5) * 1.5 + .5, 0, 1)          # (the smoothing narrows it: widened back)


def weather(damp, cold):
    """(steps,) each -> the model's seven numbers at every step."""
    ro = .40 + .26 * damp; w = cold[:, None]; P = np.exp((1 - w) * np.log(PLATE) + w * np.log(FEATHER)); return np.c_[ro, P]


def path(seed, steps=30000, turns=14): g = np.random.default_rng(seed); return wander(g, steps, turns), wander(g, steps, turns)
