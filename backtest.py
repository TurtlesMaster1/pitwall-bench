"""Walk-forward test of the rating model: predict each race from earlier races only.

  py -3 backtest.py <data dir> [first race to predict] [races per refit]

Compares the rating fitted on F1, F2 and F3 with the same rating fitted on F1 alone, and with Benchmark v3 (F1 only).
<data dir>/<race>/results.json must hold the full /api/results answer for F2 and F3 to count.

Reported per pair of teams in a race: log loss (lower is better) and how often the favourite finished ahead.
v3's index is not a probability, so it gets the scale that suits it best in hindsight (an advantage v4 doesn't get).
"""
import json, os, sys
import numpy as np
import bench, rating

DATA = sys.argv[1]
START, STEP = (int(x) for x in (sys.argv[2:4] + ["120", "2"][len(sys.argv[2:4]):]))
bench.DATA = DATA
rel = bench.load_reloads()
races = []
for rid in sorted(os.listdir(DATA)):
    p = os.path.join(DATA, rid)
    if os.path.exists(os.path.join(p, "done.flag")) and os.path.exists(os.path.join(p, "bench_race.json")):
        m = json.load(open(os.path.join(p, "bench_race.json")))
        if m.get("w") is not None:
            races.append((m, json.load(open(os.path.join(p, "results.json")))))
version = lambda o, m: sum(1 for w in rel.get(o, []) if w < m["w"])
full = [bench.with_divisions(m, res) for m, res in races]
races = [(m, (res.get("results") or {}).get("rows") or []) for m, res in races]      # what v3 saw
nodes = sorted({(o, version(o, m)) for m, _ in full for o in m["owners"]})
ix = {k: i for i, k in enumerate(nodes)}
prev = [ix[nodes[i - 1]] if i and nodes[i - 1][0] == nodes[i][0] else None for i in range(len(nodes))]
node = lambda ds, m: [(ix[(a, version(a, m))], ix[(b, version(b, m))], w) for a, b, w in ds]
D = [node(rating.duels(m, g, "result"), m) for m, g in full]                                 # every division
F1 = [node(rating.duels(m, {d: r for d, r in g.items() if d == "F1"}, "result"), m) for m, g in full]
BY = {d: [node(rating.pairs(rating.finishes(g.get(d, []))), m) for m, g in full] for d in ("F1", "F2", "F3")}


def v3_index(upto, PR=5, K=("result", "quali", "race_pace", "engagement", "clean")):
    """Benchmark v3 exactly as it was: per-benchmark means, 5 prior races of the previous version, mean of five."""
    md, ent = {}, []
    for m, rows in races[:upto]:
        for o, rec in m["owners"].items():
            ps = [p for p in rec.get("pos", []) if p]
            r = dict(rec, result=max(100.0 * (len(rows) - p) / max(1, len(rows) - 1) for p in ps) if ps else 0.0)
            e = md.setdefault((o, version(o, m)), {"n": 0, "pm": 0, "pl": 0, **{k: [] for k in K}})
            e["n"] += 1; e["pm"] += r.get("passes_made", 0); e["pl"] += r.get("passes_lost", 0)
            if "engagement" in r:
                ent.append(r.get("passes_made", 0) + r.get("passes_lost", 0))
            for k in K:
                if k in r:
                    e[k].append(r[k])
    field = {k: float(np.mean([x for e in md.values() for x in e[k]] or [0])) for k in K}
    field["engagement"] = 50.0
    A, idx, carry = PR * np.mean(ent) / 2, {}, {}
    for key in sorted(md):
        e, pri = md[key], carry.get(key[0], field)
        s = {k: PR * pri[k] / (e["n"] + PR) if not e[k] else (sum(e[k]) + PR * pri[k]) / (len(e[k]) + PR) for k in K}
        if e["engagement"]:
            s["engagement"] = 100 * (e["pm"] + 2 * A * pri["engagement"] / 100) / (e["pm"] + e["pl"] + 2 * A)
        carry[key[0]] = {k: s[k] if e[k] else pri[k] for k in K}
        idx[key] = sum(s.values()) / len(K)
    out, last = np.full(len(nodes), sum(field.values()) / len(K)), {}
    for i, k in enumerate(nodes):
        if k in idx:
            last[k[0]] = idx[k]
        out[i] = last.get(k[0], out[i])
    return out


def evaluate(pred, D, scale=1.0):
    ll, acc = [], []
    for r, th in pred.items():
        if D[r]:
            a, b, w = (np.array(c) for c in zip(*D[r]))
            p = np.clip(rating.sig(scale * (th[a] - th[b])), 1e-6, 1 - 1e-6)
            ll.append(-(w * np.log(p) + (1 - w) * np.log(1 - p)).mean())
            acc += [((p > .5) == (w > .5))[w != .5].mean()] if (w != .5).any() else []
    return float(np.mean(ll)), float(np.mean(acc))


H0, t1, t2, new, only, v3 = rating.prior_precision(prev), None, None, {}, {}, {}
agg = lambda X, n: rating.aggregate([d for r in X[:n] for d in r], len(nodes))
for ri in range(START, len(races), STEP):
    t1, _ = rating.fit(agg(D, ri), H0, th=t1)
    t2, _ = rating.fit(agg(F1, ri), H0, th=t2)
    old = v3_index(ri)
    for r in range(ri, min(ri + STEP, len(races))):
        new[r], only[r], v3[r] = t1, t2, old
line = lambda name, x: print("  %-24s log loss %.4f  favourite ahead %.1f%%" % (name, x[0], 100 * x[1]))
for d in ("F1", "F2", "F3"):
    n = sum(1 for r in new if BY[d][r])
    if n:
        print("%s: %d races predicted" % (d, n))
        line("rated on all divisions", evaluate(new, BY[d]))
        line("rated on F1 alone", evaluate(only, BY[d]))
b = min((evaluate(v3, F1, s) + (s,)) for s in (.02, .04, .06, .08, .1, .12, .15, .2, .25, .3))
print("F1 including teams that failed to qualify")
line("rated on all divisions", evaluate(new, F1)); line("rated on F1 alone", evaluate(only, F1)); line("v3 (best scale %.2f)" % b[2], b)
P = np.concatenate([rating.sig(new[r][[d[0] for d in D[r]]] - new[r][[d[1] for d in D[r]]]) for r in new if D[r]])
W = np.concatenate([[d[2] for d in D[r]] for r in new if D[r]])
print("calibration, all divisions")
for lo in np.arange(0, 1, .1):
    q = (P >= lo) & (P < lo + .1)
    print("  predicted %3.0f%%  happened %3.0f%%  (%d pairs)" % (100 * P[q].mean(), 100 * W[q].mean(), q.sum()))
