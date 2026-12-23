"""PITWALL benchmark: Artificial-Analysis-style scores per "model" (= one owner's code version).

A new model starts every time the owner deploys code (server "reload" event, logged by recorder.py into
data/reloads.jsonl). Races before deploy tracking began are pooled into "v0".

Driving Index (v4) = chance of finishing ahead of a team on the current grid, from a rating fitted over all races.
The four skill scores use the same fit on other outcomes and explain the index; they are not averaged into it:
  quali        faster qualifying lap                   race_pace    faster best race lap
  engagement   larger share of wheel-to-wheel passes   clean        fewer incidents per lap
F1, F2 and F3 are rated together. F2 and F3 publish results and qualifying but no replays, so racecraft and clean
racing come from F1 races only.
  absolute     share of the physical limit over a whole race; uses no opponent at all (absolute.py)
See rating.py for the model and backtest.py for how it was tested.
Per-race metrics are cached in data/<race>/bench_race.json.
"""
import gzip, json, math, os, re, sys, time

import absolute
import rating

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "bench.json")
METRIC_VER = 3
BENCH_VERSION = 4.2  # v1 per-race averages; v2 shrinkage; v3 + race result, prior = previous version; v4 learned, opponent-adjusted ratings (22 Dec 2026); v4.1 + F2 and F3; v4.2 + absolute score
BENCH = [("quali", "Qualifying"), ("race_pace", "Race pace"), ("engagement", "Racecraft"), ("clean", "Clean racing")]

QUALI_RE = re.compile(r"^QUALI (\S+): (?:(\d+):)?(\d+(?:\.\d+)?)$")
CONTACT_RE = re.compile(r"^Contact: (\S+) × (\S+)")
WALL_RE = re.compile(r"^(\S+) hit the wall")
TOW_RE = re.compile(r"^(\S+) stuck")
PEN_RE = re.compile(r"^(\S+): ")


def owner_of(car):
    return car.split("#")[0]


def race_metrics(d):
    rid = os.path.basename(d)
    ev = json.load(open(os.path.join(d, "events.json")))["events"]
    res = json.load(open(os.path.join(d, "results.json")))["results"]
    rows = res.get("rows") or []
    t0w = ev[0]["w"] if ev else None
    start_w = next((e["w"] for e in ev if e["kind"] == "start"), None)
    owners = {}

    def o(name):
        return owners.setdefault(owner_of(name), {})

    # qualifying: best lap per team (only #1 cars set times)
    q = {}
    for e in ev:
        if e["kind"] == "quali":
            m = QUALI_RE.match(e["text"])
            if m:
                t = float(m.group(3)) + 60 * int(m.group(2) or 0)
                ow = owner_of(m.group(1))
                q[ow] = min(q.get(ow, 1e9), t)
    if q:
        pole = min(q.values())
        for ow, t in q.items():
            o(ow)["quali"] = 100.0 * pole / t
            o(ow)["quali_t"] = round(t, 3)
    # race pace + laps driven
    fastest = (res.get("fastest") or {}).get("time")
    laps = {}
    best = {}
    for r in rows:
        ow = r["owner"]
        laps[ow] = laps.get(ow, 0) + (r.get("laps") or 0)
        if r.get("best"):
            best[ow] = min(best.get(ow, 1e9), r["best"])
        rec = o(ow)
        rec.setdefault("pos", []).append(r.get("pos") if r.get("classified") else None)
    if fastest:
        for ow, b in best.items():
            o(ow)["race_pace"] = 100.0 * fastest / b
    # clean racing: race-phase incidents per 10 laps
    inc = {}
    if start_w is not None:
        for e in ev:
            if e["w"] < start_w:
                continue
            names = []
            if e["kind"] == "crash":
                m = CONTACT_RE.match(e["text"])
                names = [m.group(1), m.group(2)] if m else ([WALL_RE.match(e["text"]).group(1)] if WALL_RE.match(e["text"]) else [])
            elif e["kind"] == "tow":
                m = TOW_RE.match(e["text"]); names = [m.group(1)] if m else []
            elif e["kind"] == "penalty":
                m = PEN_RE.match(e["text"]); names = [m.group(1)] if m else []
            for n in names:
                inc[owner_of(n)] = inc.get(owner_of(n), 0) + 1
    for ow, lp in laps.items():
        if lp >= 3:
            per10 = 10.0 * inc.get(ow, 0) / lp
            o(ow)["clean"] = 100.0 * math.exp(-per10 / 2.5)
            o(ow)["incidents"] = inc.get(ow, 0)
    # engagement: passes from replay positions
    made, lost = passes(d, res)
    for ow in set(made) | set(lost):
        if ow in laps:
            o(ow)["passes_made"] = made.get(ow, 0)
            o(ow)["passes_lost"] = lost.get(ow, 0)
            o(ow)["engagement"] = 100.0 * (made.get(ow, 0) + 1) / (made.get(ow, 0) + lost.get(ow, 0) + 2)
    for ow in laps:
        rec = o(ow)
        if "engagement" not in rec:
            rec["engagement"] = 50.0; rec["passes_made"] = rec["passes_lost"] = 0
    return {"v": METRIC_VER, "race_id": rid, "w": t0w, "name": res.get("name"), "type": res.get("type"), "owners": owners}


def passes(d, res):
    """A pass = two cars both on track, within 40 m, swapping race position (same pair seen <=10 s earlier)."""
    L = (res.get("length_km") or 5.0) * 1000.0
    idx = json.load(open(os.path.join(d, "replay_index.json")))
    cars, made, lost, last = {}, {}, {}, {}
    for c in sorted(idx.get("chunks", []), key=lambda c: c["i"]):
        p = os.path.join(d, "replay_%d.json.gz" % c["i"])
        if not os.path.exists(p):
            continue
        n = 0
        with gzip.open(p, "rt") as f:
            for line in f:
                fr = json.loads(line)
                if "cars" in fr:
                    cars.update({int(k): v for k, v in fr["cars"].items()})
                    continue
                if fr.get("ph") != "race":
                    continue
                n += 1
                if n % 10:      # 1 Hz
                    continue
                t = fr["t"]
                on = [(r[0], r[5], r[8]) for r in fr["c"] if r[9] == "track" and r[8]]
                for i in range(len(on)):
                    a, sa, pa = on[i]
                    for j in range(i + 1, len(on)):
                        b, sb, pb = on[j]
                        ds = abs(sa - sb) % L
                        if min(ds, L - ds) > 40:
                            continue
                        key = (a, b) if a < b else (b, a)
                        ahead = a if pa < pb else b
                        prev = last.get(key)
                        if prev and prev[0] != ahead and t - prev[1] <= 10:
                            behind = b if ahead == a else a
                            oa, ob = cars.get(ahead, {}).get("owner"), cars.get(behind, {}).get("owner")
                            if oa and ob and oa != ob:
                                made[oa] = made.get(oa, 0) + 1
                                lost[ob] = lost.get(ob, 0) + 1
                        last[key] = (ahead, t)
    return made, lost


def load_json(p, default):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def with_divisions(m, res):
    """(metrics, {division: rows}) for one race weekend, from the F1 metrics and the full /api/results answer.
    Adds F2 and F3 teams to the metrics. "B" is Race B, the race for teams that missed the F1 grid before divisions."""
    rows = lambda k: (res.get(k) or {}).get("rows") or []
    b = rows("race_b")
    era = (res.get("race_b") or {}).get("division") == "F2" or bool(rows("f3"))
    groups = {d: r for d, r in (("F1", rows("results")), ("F2" if era else "B", b), ("F3", rows("f3"))) if r}
    own = {o: dict(rec) for o, rec in m["owners"].items()}
    m = dict(m, owners=own)
    f1 = {r["owner"] for r in groups.get("F1", [])}
    m["dnq"] = [] if era else sorted(({o for o, rec in own.items() if "quali_t" in rec} | {r["owner"] for r in b}) - f1)
    if era:
        for k in ("race_b_quali", "f3_quali"):
            for car, t in ((res.get(k) or {}).get("times") or {}).items():
                if t:
                    rec = own.setdefault(owner_of(car), {})
                    rec["quali_t"] = round(min(rec.get("quali_t", 1e9), t), 3)
    best = {}
    for d, rr in groups.items():
        for o in {r["owner"] for r in rr}:
            own.setdefault(o, {}).update(div=d, pos=[r.get("pos") if r.get("classified") else None for r in rr if r["owner"] == o])
        for r in rr:
            if r.get("best"):
                best[r["owner"]] = min(best.get(r["owner"], 1e9), r["best"])
    # every division drives the same track at the same time, so gaps are to the fastest car of the weekend
    pole = min((rec["quali_t"] for rec in own.values() if "quali_t" in rec), default=None)
    for o, rec in own.items():
        if "quali_t" in rec:
            rec["quali"] = 100.0 * pole / rec["quali_t"]
        if o in best:
            rec["race_pace"] = 100.0 * min(best.values()) / best[o]
    return m, groups


def load_reloads():
    p = os.path.join(DATA, "reloads.jsonl")
    out = {}
    if os.path.exists(p):
        seen = set()
        for line in open(p, encoding="utf-8"):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e["id"] in seen or not e.get("w") or "queued during the session" in e.get("text", ""):
                continue
            seen.add(e["id"])
            out.setdefault(e["owner"], []).append(e["w"])
    for v in out.values():
        v.sort()
    return out


def build(verbose=False):
    races = []
    for rid in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, rid)
        if not os.path.exists(os.path.join(d, "done.flag")):
            continue
        cp = os.path.join(d, "bench_race.json")
        m = None
        if os.path.exists(cp):
            try:
                m = json.load(open(cp))
                if m.get("v") != METRIC_VER:
                    m = None
            except ValueError:
                m = None
        if m is None:
            t = time.time()
            try:
                m = race_metrics(d)
            except Exception as e:
                print("skip", rid, repr(e), file=sys.stderr)
                continue
            json.dump(m, open(cp, "w"))
            if verbose:
                print("metrics", rid, "%.1fs" % (time.time() - t), file=sys.stderr)
        races.append(m)
    reloads = load_reloads()
    track_from = None
    p = os.path.join(DATA, "reloads_since.txt")
    if os.path.exists(p):
        track_from = float(open(p).read().strip() or 0) or None
    weekends = []
    for m in races:
        if m.get("w") is None:
            continue
        try:
            res = json.load(open(os.path.join(DATA, m["race_id"], "results.json")))
        except (OSError, ValueError):
            res = {}
        weekends.append(with_divisions(m, res))
    races = [m for m, _ in weekends]

    def version_of(ow, m):
        return sum(1 for w in reloads.get(ow, []) if w < m["w"])

    # what each model actually did, in plain units (the scores come from rating.py)
    models, entered, division = {}, set(), {}
    for m, groups in weekends:
        for ow, rec in m["owners"].items():
            ver = version_of(ow, m)
            entered.add(ow)
            md = models.setdefault((ow, ver), {"races": [], "fin": [], "q": [], "p": [], "pm": 0, "pl": 0, "inc": 0, "laps": 0, "div": []})
            md["races"].append(m["race_id"])
            division[ow] = rec.get("div") or division.get(ow)
            md["div"].append(rec.get("div"))
            ps = [p for p in rec.get("pos", []) if p]
            md["fin"].append(min(ps) if ps else (0 if rec.get("pos") else None))      # 0 = no car classified, None = did not qualify
            if "quali" in rec:
                md["q"].append(100.0 * (100.0 / rec["quali"] - 1))                      # % off the weekend's fastest qualifying lap
            if "race_pace" in rec:
                md["p"].append(100.0 * (100.0 / rec["race_pace"] - 1))                  # % off the weekend's fastest race lap
            md["pm"] += rec.get("passes_made", 0); md["pl"] += rec.get("passes_lost", 0); md["inc"] += rec.get("incidents", 0)
            md["laps"] += sum(r.get("laps") or 0 for r in groups.get("F1", []) if r["owner"] == ow)   # incidents are only known for F1
    # absolute score: each team's own races against a perfect lap; needs the race's ideal lap and weather
    refs, seq = load_json(os.path.join(HERE, "history.json"), {}), {}
    for m, _ in weekends:
        ref = load_json(os.path.join(DATA, m["race_id"], "ref.json"), None) or refs.get(m["race_id"])
        if not ref or not ref.get("ideal"):
            continue
        for ow, ys in absolute.race_scores(load_json(os.path.join(DATA, m["race_id"], "results.json"), {}), ref).items():
            seq.setdefault(ow, []).append((version_of(ow, m), sum(ys) / len(ys)))
    limit = {(ow, v): x for ow, s in seq.items() for v, x in absolute.rate(s).items()}
    newest = {ow: max(v for o, v in models if o == ow) for ow in entered}
    pending = [(ow, len(ws)) for ow, ws in reloads.items() if ow in newest and len(ws) > newest[ow]]
    nodes, grid, scores, h2h = rating.rate(weekends, version_of, pending)
    latest = dict(newest, **dict(pending))
    scores["absolute"] = {n: limit.get(n, (None, None, None)) for n in nodes}
    shown = [("absolute", "Absolute score")] + BENCH
    mean = lambda v, d=2: round(sum(v) / len(v), d) if v else None
    out, before, before_abs = [], {}, {}
    for ow, ver in nodes:       # sorted by team, then version
        md = models.get((ow, ver)) or {"races": [], "fin": [], "q": [], "p": [], "pm": 0, "pl": 0, "inc": 0, "laps": 0, "div": []}
        s, lo, hi, strength = scores["result"].get((ow, ver)) or (None,) * 4
        if s is None:
            continue
        ws, fin = reloads.get(ow, []), md["fin"]
        cl = [p for p in fin if p]
        rec = {"id": "%s/v%d" % (ow, ver), "owner": ow, "ver": ver, "since": ws[ver - 1] if ver else None,
               "latest": ver == latest[ow], "active": ow in grid, "div": division.get(ow), "n_races": len(md["races"]),
               "first": md["races"][0] if md["races"] else None, "last": md["races"][-1] if md["races"] else None,
               "index": s, "lo": lo, "hi": hi, "strength": strength,
               "delta": round(s - before[ow][1], 1) if ow in before and md["races"] else None,
               "prior_from": "v%d" % before[ow][0] if ow in before else None,
               "scores": {k: scores[k][(ow, ver)][0] for k, _ in shown},
               "ci": {k: scores[k][(ow, ver)][1:3] for k, _ in shown},
               "abs_delta": round(scores["absolute"][(ow, ver)][0] - before_abs[ow], 1) if ow in before_abs and scores["absolute"][(ow, ver)][0] is not None else None,
               "stats": {"wins": sum(1 for p in cl if p == 1), "podiums": sum(1 for p in cl if p <= 3), "best": min(cl) if cl else None,
                         "avg_finish": mean(cl, 1), "dnq": sum(1 for p, x in zip(fin, md["div"]) if p is None or x == "B"), "dnf": sum(1 for p in fin if p == 0),
                         "quali_gap": mean(md["q"]), "pace_gap": mean(md["p"]),
                         "inc10": round(10.0 * md["inc"] / md["laps"], 2) if md["laps"] else None},
               "passes_made": md["pm"], "passes_lost": md["pl"], "incidents": md["inc"], "finishes": fin[-20:], "finish_divs": md["div"][-20:],
               "by_div": {d: [md["div"].count(d), sum(1 for p, x in zip(fin, md["div"]) if x == d and p == 1)] for d in sorted({x for x in md["div"] if x})}}
        if not md["races"]:
            rec["pending"] = True
        else:
            before[ow] = (ver, s)
            if scores["absolute"][(ow, ver)][0] is not None:
                before_abs[ow] = scores["absolute"][(ow, ver)][0]
        out.append(rec)
    out.sort(key=lambda r: -r["index"])
    # car colours per team, newest race first (replay header carries name/owner/color for every car)
    colors = {}
    for m in reversed(races):
        p = os.path.join(DATA, m["race_id"], "replay_0.json.gz")
        try:
            with gzip.open(p, "rt") as f:
                hdr = json.loads(f.readline())
            for c in (hdr.get("cars") or {}).values():
                if c.get("owner") and c.get("color") and c.get("num", 1) == 1:
                    colors.setdefault(c["owner"], c["color"])
        except (OSError, ValueError):
            pass
        if all(r["owner"] in colors for r in out):
            break
    res = {"bench_version": BENCH_VERSION, "generated": time.time(), "tracking_since": track_from, "colors": colors,
           "benchmarks": [{"key": k, "name": n} for k, n in shown], "grid": grid, "active_races": rating.ACTIVE_RACES, "h2h": h2h,
           "races": [{"id": m["race_id"], "name": m.get("name"), "type": m.get("type")} for m in races],
           "models": out}
    tmp = OUT + ".tmp"
    json.dump(res, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, OUT)
    return res


if __name__ == "__main__":
    r = build(verbose=True)
    for m in r["models"]:
        if m["latest"]:
            print("%-16s v%-3d %5.1f [%5.1f %5.1f] races %3d %s %s" % (m["owner"], m["ver"], m["index"], m["lo"], m["hi"], m["n_races"],
                  "grid" if m["active"] else "    ", " ".join("%s=%s" % (k, m["scores"][k]) for k, _ in BENCH)))
