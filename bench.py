"""PITWALL benchmark: Artificial-Analysis-style scores per "model" (= one owner's code version).

A new model starts every time the owner deploys code (server "reload" event, logged by recorder.py into
data/reloads.jsonl). Races before deploy tracking began are pooled into "v0".

Benchmarks (0-100, higher is better), averaged over the model's races:
  quali        100 x pole / team's best quali lap                          (every team that set a time)
  race_pace    100 x race fastest lap / team's best race lap                (teams in the race)
  engagement   wheel-to-wheel passes won share, (made+1)/(made+lost+2)      (from 10 Hz replay positions)
  clean        100 x exp(-incidents per 10 race laps / 2.5)                 (contacts, wall hits, tows, penalties)
Driving Index = mean of the four.
Per-race metrics are cached in data/<race>/bench_race.json.
"""
import gzip, json, math, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "bench.json")
METRIC_VER = 3
BENCH_VERSION = 3   # v1: plain per-race averages; v2: shrinkage toward field average + pooled engagement; v3: + race result benchmark, new versions shrink toward the team's previous version (6 Dec 2026)
PRIOR_RACES = 5   # shrinkage weight: small samples pulled toward the field average
BENCH = [("result", "Race result"), ("quali", "Qualifying"), ("race_pace", "Race pace"), ("engagement", "Engagement"), ("clean", "Clean racing")]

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
    models = {}
    for m in races:
        try:
            nrows = len(json.load(open(os.path.join(DATA, m["race_id"], "results.json")))["results"].get("rows") or [])
        except (OSError, ValueError):
            nrows = 0
        for ow, rec in m["owners"].items():
            # race result: best car's finishing position, P1 = 100 .. last = 0; DNQ / no classified car = 0
            ps = [p for p in rec.get("pos", []) if p]
            rec = dict(rec, result=(max(100.0 * (nrows - p) / max(1, nrows - 1) for p in ps) if ps else 0.0))
            ws = reloads.get(ow, [])
            ver = sum(1 for w in ws if w < m["w"])
            key = "%s/v%d" % (ow, ver)
            md = models.setdefault(key, {"id": key, "owner": ow, "ver": ver, "since": ws[ver - 1] if ver else None,
                                         "races": [], "s": {k: [] for k, _ in BENCH}, "pm": 0, "pl": 0, "inc": 0, "pos": []})
            md["races"].append(m["race_id"])
            for k, _ in BENCH:
                if k in rec:
                    md["s"][k].append(rec[k])
            md["pm"] += rec.get("passes_made", 0); md["pl"] += rec.get("passes_lost", 0); md["inc"] += rec.get("incidents", 0)
            md["pos"] += [p for p in rec.get("pos", [])]
    # field average per benchmark over every (race, team) result, the prior for small samples
    field = {}
    for k, _ in BENCH:
        allv = [x for md in models.values() for x in md["s"][k]]
        field[k] = sum(allv) / len(allv) if allv else 0.0
    ent = [rec.get("passes_made", 0) + rec.get("passes_lost", 0) for m in races for rec in m["owners"].values() if "engagement" in rec]
    A_PASS = PRIOR_RACES * (sum(ent) / len(ent) if ent else 20) / 2
    field["engagement"] = 50.0
    out = []
    latest_ver = {}
    for md in models.values():
        latest_ver[md["owner"]] = max(latest_ver.get(md["owner"], -1), md["ver"])
    prev_lab = {}
    prev_sc = {}   # owner -> scores of its previous version (the prior for its next version)
    prev_disp = {}   # owner -> its newest version's scores as shown (what a pending, unraced version carries over)
    for md in sorted(models.values(), key=lambda md: (md["owner"], md["ver"])):
        # shrink toward a prior: the team's previous version if it has one, else the field average.
        # A model with n races counts as n of its own + PRIOR_RACES of the prior.
        prior = dict(field)
        md["prior_from"] = prev_lab.get(md["owner"])
        for k, v in (prev_sc.get(md["owner"]) or {}).items():
            if v is not None:
                prior[k] = v
        pm, pl = md["pm"], md["pl"]
        raw = {k: (round(sum(v) / len(v), 2) if v else None) for k, v in md["s"].items()}
        if md["s"]["engagement"]:   # engagement pools every pass across races, plus PRIOR_RACES of traffic at the prior rate
            raw["engagement"] = round(100.0 * pm / (pm + pl), 2) if pm + pl else None
            md["s"]["engagement"] = [100.0 * (pm + 2 * A_PASS * prior["engagement"] / 100.0) / (pm + pl + 2 * A_PASS)] * len(md["s"]["engagement"])
        # A benchmark the model never produced (every race a DNQ / too few laps) counts 0 for each of its races,
        # shrunk toward the prior like every other score. It used to be a hard 0 in the index (no shrinkage), so one
        # DNQ race dropped a version from ~55 to ~20 while a 0-race pending version kept its full prior.
        nr = len(md["races"])
        sc = {k: (round((sum(v) + PRIOR_RACES * prior[k]) / (len(v) + PRIOR_RACES), 2) if v and k != "engagement"
                  else round(v[0], 2) if v
                  else round(PRIOR_RACES * prior[k] / (nr + PRIOR_RACES), 2)) for k, v in md["s"].items()}
        # the next version's prior: this version's real scores; a benchmark it never produced passes its own prior on
        # (the zero fill is a penalty for this version only, it must not drag the team's later versions down)
        prev_sc[md["owner"]] = {k: (sc[k] if v else prior[k]) for k, v in md["s"].items()}
        prev_disp[md["owner"]] = sc
        prev_lab[md["owner"]] = "v%d" % md["ver"]
        n = {k: len(v) for k, v in md["s"].items()}
        have = [v for v in sc.values() if v is not None]
        # the index needs every benchmark (missing ones were filled above: 0 per race, shrunk toward the prior)
        idx_parts = [sc[k] if sc[k] is not None else 0.0 for k, _ in BENCH]
        out.append({"id": md["id"], "owner": md["owner"], "ver": md["ver"], "since": md["since"],
                    "latest": md["ver"] == latest_ver[md["owner"]],
                    "first": md["races"][0], "last": md["races"][-1], "n_races": len(md["races"]), "n": n,
                    "scores": sc, "raw": raw, "prior_from": md.get("prior_from"), "index": round(sum(idx_parts) / len(idx_parts), 2) if have else None,
                    "passes_made": md["pm"], "passes_lost": md["pl"], "incidents": md["inc"],
                    "finishes": [p for p in md["pos"]][-20:]})
    # deployed but not raced yet: the newest version shows up straight away with its prior (previous version's
    # scores, which is exactly what a 0-race model scores under the shrinkage), flagged as awaiting its first race
    for ow, ws in reloads.items():
        ver = len(ws)
        if ow not in prev_sc or ver <= latest_ver.get(ow, -1):
            continue
        sc = dict(prev_disp[ow])
        idx_parts = [sc[k] if sc.get(k) is not None else 0.0 for k, _ in BENCH]
        for r in out:
            if r["owner"] == ow:
                r["latest"] = False
        out.append({"id": "%s/v%d" % (ow, ver), "owner": ow, "ver": ver, "since": ws[-1], "latest": True, "pending": True,
                    "first": None, "last": None, "n_races": 0, "n": {k: 0 for k, _ in BENCH},
                    "scores": sc, "raw": {k: None for k, _ in BENCH}, "prior_from": prev_lab.get(ow),
                    "index": round(sum(idx_parts) / len(idx_parts), 2),
                    "passes_made": 0, "passes_lost": 0, "incidents": 0, "finishes": []})
    out.sort(key=lambda r: -(r["index"] or 0))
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
        if all(md["owner"] in colors for md in out):
            break
    res = {"bench_version": BENCH_VERSION, "generated": time.time(), "tracking_since": track_from, "prior_races": PRIOR_RACES, "field": {k: round(v, 2) for k, v in field.items()}, "colors": colors, "benchmarks": [{"key": k, "name": n} for k, n in BENCH],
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
            print("%-16s v%-2d idx %5.1f  races %2d  %s" % (m["owner"], m["ver"], m["index"] or 0, m["n_races"],
                  " ".join("%s=%s" % (k, m["scores"][k]) for k, _ in BENCH)))
