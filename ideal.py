"""The fastest lap physically possible on a track: the yardstick for the absolute score. No opponent is involved.

Input is the server's own track geometry and car physics (/api/params, race/setup.py). The racing line is a smooth
offset from the centre line, optimised for lap time; the car always uses all of its grip. The result depends only on
the track and on tyre grip, so it is solved once per race and stored. Needs numba and scipy.
"""
import json
import sys

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from ideal_lap import GRIPS

# today's best legal car: engine plus full battery power, setup levels weight 10, downforce 8, rubbered-in track (+5%)
MASS = 799.0
MU, G, ROLL, PM = 1.75 * 1.05, 9.81, 0.15, (760e3 + 150e3) / MASS
KD, KR = 0.00265 * 1.036 * 800 / MASS, 0.00098 * 1.03 * 800 / MASS
ACC, BRK, TL, BL, DD, DL = 13.0, 55.0, 0.97, 0.93, 0.20, 0.45     # drive, brake, traction, brake limits, DRS drag and downforce cut
ROAD, KERB, WIDTH = 7.5, 0.92, 8.5                                # white line; grip on the kerb; one wheel must stay on the road


@njit(cache=True, fastmath=True)
def lap(a, C, N, tf, vb):
    """Quasi-steady lap time on the line with offsets a; vb receives the speed at each point."""
    n = len(a)
    X = C[:, 0] + N[:, 0] * a; Y = C[:, 1] + N[:, 1] * a
    ds, k, mu, vl = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    i0, over = 0, 0.0
    for i in range(n):
        p, q = i - 1, i + 1 if i + 1 < n else 0
        ax, ay, bx, by = X[i] - X[p], Y[i] - Y[p], X[q] - X[i], Y[q] - Y[i]
        la, lb = np.sqrt(ax * ax + ay * ay), np.sqrt(bx * bx + by * by)
        k[i] = abs(2 * (ax * by - ay * bx) / (la * lb * np.sqrt((ax + bx) ** 2 + (ay + by) ** 2)))
        ds[i] = lb
        e = abs(a[i])
        mu[i] = MU * tf * (1 - (1 - KERB) * min(1.0, max(0.0, (e - ROAD + 0.2) / 0.4)))
        if e > WIDTH:
            over += (e - WIDTH) ** 2
        den = k[i] - mu[i] * KD
        vl[i] = min(150.0, np.sqrt(mu[i] * G / den)) if den > 1e-9 else 150.0
        if vl[i] < vl[i0]:
            i0 = i
    v = vl[i0]
    for c in range(n + 1):
        i = (i0 + c) % n
        v = min(v, vl[i]); vb[i] = v
        v2 = v * v; lat = v2 * k[i]
        drs = 1.0 if v > 40 and lat < 0.75 * mu[i] * (G + KD * 0.55 * v2) else 0.0
        gr = mu[i] * (G + KD * (1 - DL * drs) * v2)
        acc = min(PM / max(v, 1.0), ACC, TL * gr, np.sqrt(max(gr * gr - lat * lat, 0.0)))
        v = np.sqrt(max(v2 + 2 * (acc - KR * (1 - DD * drs) * v2 - ROLL) * ds[i], 1.0))
    v = vb[i0]
    for c in range(n + 1):
        i = (i0 - c) % n
        v = min(v, vb[i]); vb[i] = v
        j = i - 1 if i else n - 1
        v2 = v * v; lat = v2 * k[j]; gr = mu[j] * (G + KD * v2)
        v = np.sqrt(v2 + 2 * (min(BL * gr, BRK, np.sqrt(max(gr * gr - lat * lat, 0.0))) + KR * v2 + ROLL) * ds[j])
    t = 0.0
    for i in range(n):
        t += ds[i] / max(0.5 * (vb[i] + vb[i + 1 if i + 1 < n else 0]), 1.0)
    return t + 0.05 * over


@njit(cache=True, fastmath=True)
def grad(x, B, C, N, tf, e):
    a = B @ x
    vb = np.empty(len(a)); g = np.empty(len(x))
    for j in range(len(x)):
        g[j] = (lap(a + e * B[:, j], C, N, tf, vb) - lap(a - e * B[:, j], C, N, tf, vb)) / (2 * e)
    return lap(a, C, N, tf, vb), g


def solve(track, tf=GRIPS[0], knots=(60.0, 36.0, 24.0, 16.0), rounds=2):
    """Best line found, coarse to fine: offsets at every track point, with the geometry they refer to."""
    C = np.array(track["centerline"], float)
    if np.hypot(*(C[0] - C[-1])) < 0.5:
        C = C[:-1]
    d = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    d /= np.hypot(d[:, 0], d[:, 1])[:, None]
    N, n = np.stack([-d[:, 1], d[:, 0]], 1), len(C)
    L = float(np.hypot(*(np.roll(C, -1, 0) - C).T).sum())
    a = np.zeros(n)
    for kn in knots:
        m = max(8, int(round(L / kn)))
        for r in range(rounds):                       # the second round shifts the knots by half a step
            x = np.linspace(0, n, m + 1) + (n / m / 2) * r
            B = np.stack([CubicSpline(x, np.r_[e, e[0]], bc_type="periodic")((np.arange(n) - x[0]) % n + x[0]) for e in np.eye(m)], 1)
            x0 = np.linalg.lstsq(B, a, rcond=None)[0]
            f = minimize(lambda z: grad(z, B, C, N, tf, 0.01), x0, jac=True, method="L-BFGS-B",
                         bounds=[(-WIDTH, WIDTH)] * m, options=dict(maxiter=150, maxcor=30))
            a = B @ f.x
    return a, C, N


def lap_times(track):
    """Ideal lap time at each grip in GRIPS (same line)."""
    a, C, N = solve(track)
    return [round(float(lap(a, C, N, g, np.empty(len(a)))), 3) for g in GRIPS]


if __name__ == "__main__":        # ideal.py <track.json> <out.json>
    json.dump(lap_times(json.load(open(sys.argv[1]))), open(sys.argv[2], "w"))
