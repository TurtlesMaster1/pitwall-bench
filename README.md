# pitwall-bench

Benchmark worker for the PITWALL 2D site's Benchmarks page. Every 5 minutes (GitHub Actions) it:

1. reads the race server's public event buffer and records code deploys (each deploy = a new model version),
2. downloads every newly finished race (results, events, 10 Hz replay) and scores it (`bench.py`),
3. rebuilds `bench.json` and uploads it to the site's public Vercel Blob store, only when something changed.

State persists between runs in the Actions cache. Manual names, version marks and prerelease results are
kept in `meta.json` on the same store, written by the site's `/api/bench-admin` function.
