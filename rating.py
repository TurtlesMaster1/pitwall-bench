"""Benchmark ratings: one learned strength per model (team code version), fitted jointly over every race in F1, F2 and F3.

Each race is read as a set of duels between teams that raced each other. Divisions share one scale because teams move
between them; comparing lap or race times across divisions was tried and predicted results worse (backtest.py). For a pair of teams the outcome is the share of car-vs-car duels
won (0..1), and P(a beats b) = sigmoid(strength_a - strength_b). Strengths are the MAP fit of all duels at once with
two priors: a team's first version ~ N(0, SIGMA0), and each later version ~ N(previous version, TAU). So a score
already accounts for who was on the grid, and a new version starts from its team's record and moves with its races.

TEMPER, SIGMA0 and TAU were picked by walk-forward prediction of race results (backtest.py), not by hand.
Shown score = 100 x the mean chance of beating each team on the current grid.
"""
import numpy as np

TEMPER, SIGMA0, TAU = 0.2, 1.5, 1.0
ACTIVE_RACES = 32      # a team is on the current grid if it entered one of the last 32 races (two days)
Z90 = 1.645
SKILLS = ("result", "quali", "race_pace", "engagement", "clean")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def finishes(rows):
    out = {}
    for r in rows:
        out.setdefault(r["owner"], []).append(-(r["pos"] if r.get("classified") and r.get("pos") else 50))
    return out


def observations(m, k):
    """{owner: [value per car, higher is better]} for one race and one skill."""
    own = m["owners"]
    if k == "quali":
        out = {o: [-rec["quali_t"]] for o, rec in own.items() if "quali_t" in rec}
    elif k == "engagement":
        out = {o: [rec["engagement"]] for o, rec in own.items() if rec.get("passes_made", 0) + rec.get("passes_lost", 0) > 0}
    else:
        out = {o: [round(rec[k], 3)] for o, rec in own.items() if k in rec}
    return out


def pairs(ob):
    ts, out = sorted(ob), []
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            w = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in ob[a] for y in ob[b])
            out.append((a, b, w / (len(ob[a]) * len(ob[b]))))
    return out


def duels(m, groups, k):
    """[(owner a, owner b, share of car-vs-car duels a won)] for one race weekend; groups: {division: result rows}."""
    if k != "result":
        return pairs(observations(m, k))
    out = [d for rows in groups.values() for d in pairs(finishes(rows))]
    # missed the F1 grid in the shared qualifying (before divisions): behind every team that made it
    return out + [(a, b, 1.0) for a in finishes(groups.get("F1") or []) for b in m.get("dnq", ())]


def aggregate(rows, n):
    """Repeated pairings collapse to (a, b, wins, meetings): the only thing the fit needs."""
    if not rows:
        z = np.zeros(0)
        return z.astype(int), z.astype(int), z, z
    a, b, w = (np.array(c) for c in zip(*rows))
    a, b = a.astype(int), b.astype(int)
    sw = a > b
    key = np.where(sw, b, a) * n + np.where(sw, a, b)
    u, inv = np.unique(key, return_inverse=True)
    return u // n, u % n, np.bincount(inv, np.where(sw, 1 - w, w)), np.bincount(inv).astype(float)


def prior_precision(prev, sigma0=SIGMA0, tau=TAU):
    n = len(prev)
    H = np.zeros((n, n))
    for i, j in enumerate(prev):
        if j is None:
            H[i, i] += 1 / sigma0 ** 2
        else:
            q = 1 / tau ** 2
            H[i, i] += q; H[j, j] += q; H[i, j] -= q; H[j, i] -= q
    return H


def fit(agg, H0, temper=TEMPER, th=None):
    """Newton's method on the (concave) log posterior. Returns strengths and the posterior precision."""
    a, b, w, n = agg
    N = len(H0)
    di = np.arange(N)
    th = np.zeros(N) if th is None else th.copy()

    def precision(t):
        p = sig(t[a] - t[b])
        h = temper * n * p * (1 - p)
        H = H0.copy()
        H[a, b] -= h; H[b, a] -= h
        H[di, di] += np.bincount(a, h, N) + np.bincount(b, h, N)
        return p, H
    for _ in range(60):
        p, H = precision(th)
        d = temper * (w - n * p)
        step = np.linalg.solve(H, np.bincount(a, d, N) - np.bincount(b, d, N) - H0 @ th)
        m = np.abs(step).max()
        th = th + step * min(1.0, 3 / m if m > 0 else 1.0)
        if m < 1e-5:
            break
    return th, precision(th)[1]


def rate(races, version_of, extra=()):
    """races: [(metrics, {division: result rows})] oldest first (bench.with_divisions); version_of(owner, metrics) -> int;
    extra: [(owner, ver)] deployed but not raced yet. Returns (nodes, grid owners, {skill: {node: (score, lo, hi, strength)}}, h2h)."""
    nodes = {(o, version_of(o, m)) for m, _ in races for o in m["owners"]} | set(extra)
    nodes = sorted(nodes)
    ix = {k: i for i, k in enumerate(nodes)}
    prev = [ix[nodes[i - 1]] if i and nodes[i - 1][0] == nodes[i][0] else None for i in range(len(nodes))]
    H0 = prior_precision(prev)
    raced = {}                          # owner -> newest version that has raced
    for m, _ in races:
        for o in m["owners"]:
            raced[o] = max(raced.get(o, -1), version_of(o, m))
    grid = sorted({o for m, _ in races[-ACTIVE_RACES:] for o in m["owners"]})
    ref = np.array([ix[(o, raced[o])] for o in grid], int)
    scores = {}
    for k in SKILLS:
        rows = [(ix[(a, version_of(a, m))], ix[(b, version_of(b, m))], w) for m, rr in races for a, b, w in duels(m, rr, k)]
        th, H = fit(aggregate(rows, len(nodes)), H0)
        C = np.linalg.inv(H)
        seen = {nodes[i][0] for r in rows for i in r[:2]}      # teams with any data for this skill
        out = {}
        for i, node in enumerate(nodes):
            if node[0] not in seen:
                out[node] = (None, None, None, None)
                continue
            r = ref[[grid[j] != node[0] for j in range(len(grid))]]     # nobody is compared with their own team
            if not len(r):
                continue
            sd = max(C[i, i] - 2 * C[i, r].mean() + C[np.ix_(r, r)].mean(), 0) ** 0.5
            s = [100 * float(sig(th[i] + z * sd - th[r]).mean()) for z in (0, -Z90, Z90)]
            out[node] = (round(s[0], 1), round(s[1], 1), round(s[2], 1), round(float(th[i] - th[ref].mean()), 3))
        scores[k] = out
    # head to head between teams on the grid over the last 100 races: [races met, share won by the row team]
    h2h = {}
    for m, rr in races[-100:]:
        for a, b, w in duels(m, rr, "result"):
            if a in grid and b in grid:
                e = h2h.setdefault(a + "|" + b, [0, 0.0]); e[0] += 1; e[1] += w
    return nodes, grid, scores, {k: [n, round(w / n, 3)] for k, (n, w) in h2h.items()}
