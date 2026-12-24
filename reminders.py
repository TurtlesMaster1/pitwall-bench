"""Push reminders about 5 minutes before qualifying and before lights out (topics "quali" and "lights").

A run starts every ~5 min. It waits for the reminders that are due soon and re-reads the schedule while it waits, because the start
times move: races run back to back, so the next qualifying is only fixed once the results are up (about 6 min before it), and
lights out is an estimate (within ~30 s) until the grid has formed. F1, F2 and F3 qualify and start together: one reminder for all.
state/reminders.json lists what was sent, so nobody is reminded twice.
"""
import json, os, time

import push
from worker import STATE, get, load, log, save

LEAD = 300        # remind this many seconds before the start
WATCH = 600       # stay for a reminder due within this time (longer than the 5 min between runs: now and then one is skipped)
RUN_MAX = 780     # then leave the rest to the next run
POLL = 20
TOO_LATE = 60     # no reminder this close to the start
SENT = os.path.join(STATE, "reminders.json")


def upcoming(sched):
    """[(kind, start time, whether that time is good enough to send on, race)]"""
    out = []
    for r in sched.get("races") or []:
        if r.get("state") == "next" and r.get("quali_at"):
            out.append(("quali", r["quali_at"], sched.get("phase") not in ("quali", "grid", "race"), r))
        elif r.get("state") == "live" and r.get("phase") in ("quali", "grid") and r.get("start_at"):
            out.append(("lights", r["start_at"], True, r))
    return out


def held():
    """When qualifying starts at the latest while it waits for the F2 and F3 results, else None."""
    try:
        return ((get("/api/snapshot", timeout=15).get("race") or {}).get("next") or {}).get("hold_until")
    except Exception as e:
        log("snapshot failed:", repr(e))
        return None


def message(kind, race, left, hold=None):
    m = max(1, round(left / 60))
    at = "in about %d minute%s" % (m, "" if m == 1 else "s")
    track = race.get("name") or "%s track" % str(race.get("type") or "next").capitalize()
    if kind == "lights":
        title, body = "Lights out " + at, "%s: F1, F2 and F3 are about to race." % track
    else:
        title = "Qualifying soon, after F2 and F3 finish" if hold else "Qualifying " + at
        body = "%s. Setup changes close when it starts." % track
    return {"title": title, "body": body, "tag": "pw-session", "url": "/#live", "icon": "/icon-192.png"}


def main():
    sent, t0 = load(SENT, []), time.time()
    while True:
        wait = None
        try:
            sched = get("/api/schedule", timeout=15)
        except Exception as e:
            log("schedule failed:", repr(e))
            sched, wait = {}, 0
        for kind, at, known, race in upcoming(sched):
            key, left = race["race_id"] + " " + kind, at - sched["now"]
            if key in sent:
                continue
            if left > LEAD or not known:
                wait = min(left - LEAD, WATCH + 1 if wait is None else wait)
                continue
            hold = held() if kind == "quali" else None
            if left >= TOO_LATE or hold:
                push.send(kind, [message(kind, race, left, hold)], ttl=int(max(left, TOO_LATE)), log=log)
                log("reminded:", key, "%d s before" % left)
            else:
                log("too late for", key)
            sent = (sent + [key])[-20:]
            save(SENT, sent)
            if os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                    f.write("changed=true\n")
        if wait is None or wait > WATCH or time.time() - t0 > RUN_MAX:
            break
        time.sleep(min(POLL, wait) if wait > 0 else POLL)
    log("nothing more due soon")


if __name__ == "__main__":
    main()
