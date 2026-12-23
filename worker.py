"""PITWALL benchmark worker: one tick (run every ~5 min by GitHub Actions; no PC needed).

State lives in ./state (persisted between runs with actions/cache):
  state/reloads.json   deploy events [{id, w, owner, text}]   (live event buffer + race logs + manual marks)
  state/races/<id>/    per finished race: results.json (F1, F2 and F3), events.json (trimmed), bench_race.json, colors.json,
                       ref.json (ideal lap, start time, wetness by minute: absolute.py), divs.flag once its F2 and F3 results are in
  state/last_bench.sha  hash of the last uploaded bench.json (upload only on change: Blob write quota)
Output: bench.json uploaded to the public Vercel Blob store (env BLOB_READ_WRITE_TOKEN).
Manual names / version marks / prerelease results live in meta.json on the same store (written by the site's
/api/bench-admin function); this worker reads only the marks from it.
"""
import bisect, gzip, hashlib, json, os, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.environ.get("BENCH_STATE", os.path.join(HERE, "state"))
RACES = os.path.join(STATE, "races")
API = os.environ.get("PITWALL_API", "https://pyzhost.tailca0a48.ts.net").rstrip("/")
UA = {"User-Agent": "pitwall-bench-worker"}
sys.path.insert(0, HERE)
import bench  # noqa: E402
import blobstore  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(path, raw=False, timeout=40):
    req = urllib.request.Request(API + path, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return b if raw else json.loads(b)


def load(p, default):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), separators=(",", ":"))
    os.replace(tmp, p)


def add_reloads(reloads, events, src):
    keys = {(r["owner"], round(r["w"])) for r in reloads}
    added = []
    for e in events:
        t = e.get("text", "")
        if e.get("kind") != "reload" or not e.get("w") or "queued during the session" in t:
            continue
        k = (t.split(":")[0], round(e["w"]))
        if any(k[0] == o and abs(k[1] - w) < 5 for o, w in keys):
            continue
        keys.add(k)
        rec = {"id": "%s-%s" % (src, e.get("id")), "w": e["w"], "owner": k[0], "text": t}
        reloads.append(rec)
        added.append(rec)
    return added


def send_pushes(new):
    """Web Push to every subscribed browser for uploads seen in the last 30 min (env VAPID_PRIVATE, PUSH_SUBS_PATH)."""
    priv, path = os.environ.get("VAPID_PRIVATE"), os.environ.get("PUSH_SUBS_PATH")
    fresh = [r for r in new if time.time() - r["w"] < 1800]
    if not fresh or not priv or not path:
        return
    try:
        from pywebpush import webpush, WebPushException
    except ImportError:
        log("pywebpush missing: no pushes"); return
    subs = blobstore.get_json(path, default=[]) or []
    if not subs:
        return
    dead = set()
    for r in fresh:
        o = r["owner"]
        mid = "mid-session" in r.get("text", "")
        payload = json.dumps({"title": "%s uploaded a new script%s" % (o[:1].upper() + o[1:], " mid-race" if mid else ""),
                              "body": "It's a new model on the PITWALL Benchmarks page.", "tag": "pw-upload-" + o, "url": "/#bench"})
        for s in subs:
            if s["endpoint"] in dead:
                continue
            try:
                webpush(subscription_info={"endpoint": s["endpoint"], "keys": s["keys"]}, data=payload,
                        vapid_private_key=priv, vapid_claims={"sub": "mailto:noreply@pitwall.invalid"}, ttl=1800, timeout=10)
            except WebPushException as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code in (404, 410):
                    dead.add(s["endpoint"])
                else:
                    log("push failed:", code, str(e)[:120])
            except Exception as e:
                log("push error:", repr(e)[:120])
    log("pushed", len(fresh), "upload(s) to", len(subs) - len(dead), "browser(s)")
    if dead:
        blobstore.put_json(path, [s for s in subs if s["endpoint"] not in dead], max_age=60)
        log("removed", len(dead), "expired subscription(s)")


def score_race(rid):
    """Download one finished race (results, events, 10 Hz replay) and compute its benchmark metrics."""
    tmp = tempfile.mkdtemp(prefix="race_")
    try:
        idx = get("/api/replay/" + rid)
        res = get("/api/results?race=" + rid)
        if not idx or not res or not res.get("results"):
            return None
        ev = get("/api/replay/%s/events" % rid, timeout=90)
        json.dump(idx, open(os.path.join(tmp, "replay_index.json"), "w"))
        json.dump(res, open(os.path.join(tmp, "results.json"), "w"))
        json.dump(ev, open(os.path.join(tmp, "events.json"), "w"))
        colors = {}
        for c in idx.get("chunks", []):
            b = get("/api/replay/%s/%d" % (rid, c["i"]), raw=True, timeout=90)
            with gzip.open(os.path.join(tmp, "replay_%d.json.gz" % c["i"]), "wb") as f:
                f.write(b)
            if not colors:
                try:
                    hdr = json.loads(b.split(b"\n", 1)[0])
                    colors = {v["owner"]: v["color"] for v in (hdr.get("cars") or {}).values()
                              if v.get("owner") and v.get("color") and v.get("num", 1) == 1}
                except ValueError:
                    pass
        m = bench.race_metrics(tmp)
        m["race_id"] = rid   # race_metrics names it after its folder, which here is a temp dir
        out = os.path.join(RACES, rid)
        os.makedirs(out, exist_ok=True)
        save(os.path.join(out, "bench_race.json"), m)
        save(os.path.join(out, "results.json"), res)
        save(os.path.join(out, "colors.json"), colors)
        try:
            make_ref(rid, ev, [gzip.open(os.path.join(tmp, "replay_%d.json.gz" % c["i"])).read() for c in idx.get("chunks", [])])
        except Exception as e:          # solve_refs tries again
            log("reference", rid, "failed:", repr(e))
        evs = ev.get("events", []) if isinstance(ev, dict) else []
        save(os.path.join(out, "events_reload.json"), [e for e in evs if e.get("kind") == "reload"])
        return m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


DIV_KEYS = ("race_b", "race_b_quali", "f3", "f3_quali")


def fill_divisions(t_end):
    """F2 and F3 often finish after the F1 race was saved: fetch their results until both are in, or 3 hours have passed."""
    got = errors = 0
    for rid in sorted(os.listdir(RACES), reverse=True):
        d = os.path.join(RACES, rid)
        flag, m = os.path.join(d, "divs.flag"), load(os.path.join(d, "bench_race.json"), None)
        if m is None or os.path.exists(flag):
            continue
        if time.time() > t_end or errors >= 3:
            log("more F2/F3 results next tick")
            break
        p = os.path.join(d, "results.json")
        res = load(p, {})
        full = lambda: all((res.get(k) or {}).get("rows") for k in ("race_b", "f3"))
        if not full():
            try:
                new = get("/api/results?race=" + rid)
            except Exception as e:
                log("F2/F3 results", rid, "failed:", repr(e))
                errors += 1
                continue
            add = {k: new[k] for k in DIV_KEYS if new.get(k) and new[k] != res.get(k)}
            if add:
                res.update(add)
                save(p, res)
                got += 1
        if full() or time.time() - (m.get("w") or 0) > 3 * 3600:
            open(flag, "w").close()
    if got:
        log("added F2/F3 results to", got, "races")


def make_ref(rid, ev=None, chunks=None):
    """What the absolute score needs to know about a race: start time, wetness by minute, track shape (ideal lap to follow)."""
    ev = ev or get("/api/replay/%s/events" % rid, timeout=90)
    start = next((e["w"] for e in ev.get("events", []) if e.get("kind") == "start"), None)
    if start is None:
        return
    if chunks is None:
        idx = get("/api/replay/" + rid)
        chunks = (get("/api/replay/%s/%d" % (rid, c["i"]), raw=True, timeout=90) for c in idx.get("chunks", [])
                  if (c.get("w0") or start) > start - 90)
    wx = []
    for b in chunks:                   # one sample per 60 s chunk is plenty: wetness moves slowly
        for line in b.split(b"\n", 6)[:6]:
            try:
                f = json.loads(line)
            except ValueError:
                continue
            if f.get("ph") == "race" and "w" in f:
                wx.append((f["w"], (f.get("wx") or [0, 0])[1]))
                break
    wx.sort()
    ws = [w for w, _ in wx]
    wet = [round(wx[min(len(wx) - 1, bisect.bisect_left(ws, start + 60 * i))][1], 2) for i in range(int((ws[-1] - start) // 60) + 1)] if wx else [0.0]
    tr = get("/api/replay/%s/track" % rid, timeout=60)
    d = os.path.join(RACES, rid)
    save(os.path.join(d, "track.json"), {"centerline": tr["centerline"]})
    save(os.path.join(d, "ref.json"), {"ideal": None, "start": round(start, 1), "wet": wet})


def solve_refs(t_end):
    """Fill in missing references, then solve the ideal lap of each new track (about 20 s; the solver's libraries are
    only installed when there is something to solve)."""
    known, errors = set(load(os.path.join(HERE, "history.json"), {})), 0
    for rid in sorted(os.listdir(RACES), reverse=True):
        d = os.path.join(RACES, rid)
        p, tp = os.path.join(d, "ref.json"), os.path.join(d, "track.json")
        if rid in known or not os.path.exists(os.path.join(d, "bench_race.json")):
            continue
        ref = load(p, None)
        if (ref and ref.get("ideal")) or os.path.exists(os.path.join(d, "noref.flag")):
            continue
        if time.time() > t_end or errors >= 3:
            log("more ideal laps next tick")
            break
        try:
            if ref is None:
                make_ref(rid)
                ref = load(p, None)
                if ref is None:
                    open(os.path.join(d, "noref.flag"), "w").close()
                    continue
            try:
                import numba, scipy  # noqa: F401
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "numba", "scipy"], check=True, timeout=240)
            out = os.path.join(d, "ideal.json")
            subprocess.run([sys.executable, os.path.join(HERE, "ideal.py"), tp, out], check=True, timeout=300)
            save(p, dict(ref, ideal=load(out, None)))
            os.remove(tp); os.remove(out)
            log("ideal lap", rid)
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):    # the replay has expired
                open(os.path.join(d, "noref.flag"), "w").close()
            errors += 1
            log("ideal lap", rid, "failed:", repr(e))
        except Exception as e:
            errors += 1
            log("ideal lap", rid, "failed:", repr(e))


def build_bench(reloads, marks):
    """Lay the state out the way bench.build() reads a recorder data dir, then build."""
    tmp = tempfile.mkdtemp(prefix="bench_")
    try:
        for rid in sorted(os.listdir(RACES)) if os.path.isdir(RACES) else []:
            src, dst = os.path.join(RACES, rid), os.path.join(tmp, rid)
            if not os.path.exists(os.path.join(src, "bench_race.json")):
                continue
            os.makedirs(dst)
            shutil.copy(os.path.join(src, "results.json"), dst)
            if os.path.exists(os.path.join(src, "ref.json")):
                shutil.copy(os.path.join(src, "ref.json"), dst)
            br = load(os.path.join(src, "bench_race.json"), {})
            if br.get("race_id") != rid:   # repair races saved under a temp-folder id (6 Dec bug: negative race results)
                br["race_id"] = rid
                save(os.path.join(src, "bench_race.json"), br)
            save(os.path.join(dst, "bench_race.json"), br)
            open(os.path.join(dst, "done.flag"), "w").close()
            colors = load(os.path.join(src, "colors.json"), {})
            with gzip.open(os.path.join(dst, "replay_0.json.gz"), "wt") as f:   # header line: colours for bench.py
                f.write(json.dumps({"cars": {str(i): {"owner": o, "color": c, "num": 1} for i, (o, c) in enumerate(colors.items())}}) + "\n")
        allr = sorted(reloads + marks, key=lambda r: r["w"])
        with open(os.path.join(tmp, "reloads.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in allr))
        since = load(os.path.join(STATE, "meta.json"), {}).get("tracking_since") or 1796580000.0
        open(os.path.join(tmp, "reloads_since.txt"), "w").write(str(since))
        bench.DATA = tmp
        bench.OUT = os.path.join(STATE, "bench.json")
        return bench.build()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def seed_if_empty():
    """First run (or lost cache): restore the history exported from the PC recorder (seed.json on the Blob store)."""
    if os.path.exists(os.path.join(STATE, "reloads.json")):
        return
    seed = blobstore.get_json("seed.json", default=None)
    if not seed:
        log("no seed found; starting from the server's current history")
        return
    for rid, d in seed.get("races", {}).items():
        out = os.path.join(RACES, rid)
        os.makedirs(out, exist_ok=True)
        for k in ("bench_race", "results", "colors"):
            save(os.path.join(out, k + ".json"), d[k])
    save(os.path.join(STATE, "reloads.json"), seed.get("reloads", []))
    save(os.path.join(STATE, "gone.json"), seed.get("gone", []))
    log("seeded", len(seed.get("races", {})), "races,", len(seed.get("reloads", [])), "deploys")


def main():
    os.makedirs(RACES, exist_ok=True)
    seed_if_empty()
    reloads = load(os.path.join(STATE, "reloads.json"), [])
    gone = set(load(os.path.join(STATE, "gone.json"), []))
    changed = False
    new_reloads = []
    # 1) deploy events from the live buffer (~200 events; the server's ids reset on restarts, so dedupe by owner+time)
    try:
        snap = get("/api/snapshot?since=1", timeout=20)
        added = add_reloads(reloads, snap.get("events") or [], "buf")
        if added:
            log("new deploys from live buffer:", len(added))
            changed = True
            new_reloads += added
    except Exception as e:
        log("snapshot failed:", repr(e))
    # 2) finished races not scored yet
    try:
        races = get("/api/races").get("races") or []
    except Exception as e:
        log("races failed:", repr(e))
        races = []
    t_end = time.time() + float(os.environ.get("TICK_BUDGET_S", "600"))
    for rid in races:
        if rid in gone or os.path.exists(os.path.join(RACES, rid, "bench_race.json")):
            continue
        if time.time() > t_end:
            log("time budget used, more races next tick")
            break
        try:
            m = score_race(rid)
            if m:
                ev = load(os.path.join(RACES, rid, "events_reload.json"), [])
                new_reloads += add_reloads(reloads, ev, "race")
                log("scored", rid)
                changed = True
        except urllib.error.HTTPError as e:
            if e.code == 410:
                gone.add(rid)
                log("gone on server:", rid)
            else:
                log("race", rid, "failed:", repr(e))
        except Exception as e:
            log("race", rid, "failed:", repr(e))
    save(os.path.join(STATE, "reloads.json"), reloads)
    save(os.path.join(STATE, "gone.json"), sorted(gone))
    fill_divisions(t_end)
    solve_refs(t_end)
    try:
        send_pushes(new_reloads)
    except Exception as e:
        log("pushes failed:", repr(e))
    # 3) manual version marks (meta.json, written by the site); read every tick but cheap
    meta = blobstore.get_json("meta.json", default={}) or {}
    save(os.path.join(STATE, "meta.json"), meta)
    marks = meta.get("marks") or []
    r = build_bench(reloads, marks)
    body = json.dumps(r, separators=(",", ":"), sort_keys=True)
    h = hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "generated"}, sort_keys=True).encode()).hexdigest()
    hp = os.path.join(STATE, "last_bench.sha")
    old = open(hp).read().strip() if os.path.exists(hp) else ""
    if os.environ.get("NO_UPLOAD"):
        log("NO_UPLOAD set: not uploading"); return
    if old != h or os.environ.get("FORCE_UPLOAD"):
        blobstore.put("bench.json", body, max_age=60)
        open(hp, "w").write(h)
        log("uploaded bench.json:", len(r["models"]), "models,", len(r["races"]), "races")
    else:
        log("no change; bench.json not re-uploaded")


if __name__ == "__main__":
    main()
