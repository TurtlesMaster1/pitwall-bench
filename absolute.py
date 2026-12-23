"""Absolute score: how close a team gets to the physical limit. No opponent enters the calculation.

One car, one race: 100 x laps driven / laps a perfect car would have done in the same time, on the same track, in the
same weather (ideal.py). 100 would be a perfect lap every lap with no pit stops. Tyre wear, stops, mistakes, crashes
and penalties all cost points; a car that retires keeps losing them until its race ends.

A version's score is the expected result of its next race: a filter over the team's own races only, where a new version
starts from the previous one. NOISE, TAU, FIRST are in points; backtest_absolute.py picked them.
"""
import numpy as np

import ideal_lap

NOISE, TAU, FIRST, START = 10.0, 6.0, 20.0, 55.0
Z90 = 1.645


def perfect_laps(ref, seconds):
    """Laps a perfect car completes in the first `seconds` of the race. ref: {ideal: lap times by grip, wet: one value a minute}."""
    wet = ref["wet"] or [0.0]
    whole, laps = int(seconds // 60), 0.0
    for i in range(whole + 1):
        dt = 60.0 if i < whole else seconds - 60.0 * whole
        laps += dt / float(ideal_lap.lap_at(ref["ideal"], wet[min(i, len(wet) - 1)]))
    return laps


def race_scores(res, ref):
    """{owner: [score per car]} for every division of one race weekend; res: the full /api/results answer."""
    out, div = {}, {k: res.get(k) or {} for k in ("results", "race_b", "f3")}
    for d in div.values():
        rows = d.get("rows") or []
        if max([r.get("laps") or 0 for r in rows] + [0]) < 0.5 * (d.get("laps") or 50):
            continue                            # cut short for everyone (server trouble in F3's first days): says nothing
        times = [r["time"] for r in rows if r.get("time")]
        # how long this race lasted, for cars without a finishing time
        end = d["at"] - ref["start"] if d.get("at") and ref.get("start") else 0
        if not 600 < end < 7200:
            end = max(times or [0])              # no end time and no finisher: how long it lasted is unknown, so no score
        for r in rows:
            t = (r.get("time") or max([end] + times)) + (r.get("penalty") or 0)
            if t < 600:
                continue
            laps = r.get("laps") or 0
            if not r.get("time"):
                laps = max(laps, (r.get("progress") or 0) - 1)
            out.setdefault(r["owner"], []).append(100.0 * laps / perfect_laps(ref, t))
    return out


def rate(seq, noise=NOISE, tau=TAU, first=FIRST, start=START):
    """seq: [(version, score)] of one team, oldest first. Returns {version: (score, low, high)}."""
    mu, var, last, out = start, first ** 2, None, {}
    for ver, y in seq:
        if last is not None and ver != last:
            var += tau ** 2
        k = var / (var + noise ** 2)
        mu, var, last = mu + k * (y - mu), var * (1 - k), ver
        sd = var ** 0.5
        out[ver] = tuple(round(min(100.0, max(0.0, mu + z * sd)), 1) for z in (0, -Z90, Z90))
    return out
