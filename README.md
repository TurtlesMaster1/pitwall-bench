# pitwall-bench

Benchmark worker for the PITWALL 2D site's Benchmarks page. Every 5 minutes (GitHub Actions) it:

1. reads the race server's public event buffer and records code deploys (each deploy = a new model version),
2. downloads every newly finished race (results, events, 10 Hz replay) and scores it (`bench.py`),
3. rebuilds `bench.json` and uploads it to the site's public Vercel Blob store, only when something changed.

State persists between runs in the Actions cache. Manual names, version marks and prerelease results are
kept in `meta.json` on the same store, written by the site's `/api/bench-admin` function.

## Push notifications

`push.py` sends Web Push to the browsers subscribed on the site, by topic. The worker sends `uploads`. A second job in the same
workflow, `reminders.py`, sends `quali` and `lights` about 5 minutes before qualifying and before lights out.

## Scoring (Benchmark v4.2, 23 Dec 2026)

`rating.py` fits one strength per model (team code version) over every race at once, from who finished ahead of whom.
The Driving Index is the chance of finishing ahead of a typical team on the current grid. Qualifying, race pace,
racecraft and clean racing are rated the same way and shown beside it, not averaged in.

F1, F2 and F3 are rated together. `python backtest.py <data dir>` predicts each race from earlier races only
(favourite ahead: F1 85%, F2 90%, F3 80%). Rerun it before changing the constants in `rating.py`.

The absolute score (`absolute.py`) uses no opponent: laps driven as a share of the laps a perfect car would do in the same
time, track and weather. `ideal.py` solves the perfect lap once per track (numba and scipy, installed by the worker only when
there is a new track); `history.json` holds the solved races up to 26 Dec (game date). `backtest_absolute.py` tests it.
