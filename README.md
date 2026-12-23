# pitwall-bench

Benchmark worker for the PITWALL 2D site's Benchmarks page. Every 5 minutes (GitHub Actions) it:

1. reads the race server's public event buffer and records code deploys (each deploy = a new model version),
2. downloads every newly finished race (results, events, 10 Hz replay) and scores it (`bench.py`),
3. rebuilds `bench.json` and uploads it to the site's public Vercel Blob store, only when something changed.

State persists between runs in the Actions cache. Manual names, version marks and prerelease results are
kept in `meta.json` on the same store, written by the site's `/api/bench-admin` function.

## Scoring (Benchmark v4, 22 Dec 2026)

`rating.py` fits one strength per model (team code version) over every race at once, from who finished ahead of whom.
The Driving Index is the chance of finishing ahead of a typical team on the current grid. Qualifying, race pace,
racecraft and clean racing are rated the same way and shown beside it, not averaged in.

`py -3 backtest.py <recorder data dir>` predicts each race from earlier races only and compares with v3
(246 races: log loss 0.295 vs 0.351, favourite ahead 89.7% vs 87.5%). Rerun it before changing the constants in `rating.py`.
