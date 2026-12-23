"""How NOISE and TAU in absolute.py were picked, and whether the score really ignores the opponents.

  python backtest_absolute.py <data dir>      (needs history.json or ref.json for the races)

Every result from a team's sixth race on is predicted from its earlier races only.
"""
import json, os, sys
import numpy as np
import absolute, bench

DATA = bench.DATA = sys.argv[1]
rel, refs, seq = bench.load_reloads(), bench.load_json(os.path.join(bench.HERE, "history.json"), {}), {}
for rid in sorted(os.listdir(DATA)):
    p = os.path.join(DATA, rid)
    m, ref = bench.load_json(os.path.join(p, "bench_race.json"), {}), bench.load_json(os.path.join(p, "ref.json"), None) or refs.get(rid)
    if m.get("w") is None or not ref or not ref.get("ideal"):
        continue
    for o, ys in absolute.race_scores(bench.load_json(os.path.join(p, "results.json"), {}), ref).items():
        seq.setdefault(o, []).append((sum(1 for w in rel.get(o, []) if w < m["w"]), sum(ys) / len(ys)))


def test(noise, tau):
    ll, err = [], []
    for s in seq.values():
        mu, var, last = absolute.START, absolute.FIRST ** 2, None
        for i, (v, y) in enumerate(s):
            var += tau ** 2 if last is not None and v != last else 0
            if i >= 5:
                sv = var + noise ** 2
                ll.append(0.5 * np.log(sv) + 0.5 * (y - mu) ** 2 / sv); err.append(abs(y - mu))
            k = var / (var + noise ** 2)
            mu, var, last = mu + k * (y - mu), var * (1 - k), v
    return np.mean(ll), np.mean(err), len(err)


print("%d teams" % len(seq))
for ll, err, n, noise, tau in sorted(test(a, b) + (a, b) for a in (6, 7, 8, 9, 10, 11, 13) for b in (0.5, 1, 2, 3, 4, 5, 6, 8, 10))[:6]:
    print("noise %4.1f  tau %4.1f  log loss %.4f  mean error %.2f points  (%d results)" % (noise, tau, ll, err, n))
print("teams that never changed their code, by third of their races (median)")
for o, s in sorted(seq.items(), key=lambda x: -len(x[1])):
    if len(s) >= 90 and len({v for v, _ in s}) == 1:
        y = [a for _, a in s]; n = len(y) // 3
        print("  %-16s %s  (%d races)" % (o, "  ".join("%.1f" % np.median(y[i * n:(i + 1) * n]) for i in range(3)), len(y)))
