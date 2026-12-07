#!/usr/bin/env bash
# One-time setup of the cloud benchmark worker (TurtlesMaster1/pitwall-bench). Run from Claude Code with:
#   ! bash C:/Users/NX/pitwall-bench/publish.sh
set -euo pipefail
cd "$(dirname "$0")"

# 1) commit the worker (code only: no keys, no data; state/ is gitignored)
git add -A
git -c user.name=TurtlesMaster1 -c user.email=TurtlesMaster1@users.noreply.github.com commit -q -m "PITWALL benchmark worker (GitHub Actions, every 5 min)

Records code deploys from the race server's event buffer, scores finished
races, and uploads bench.json to the 2D site's Vercel Blob store.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || echo "(nothing new to commit)"

# 2) public repo (public = unlimited free Actions minutes) and push
gh repo view TurtlesMaster1/pitwall-bench >/dev/null 2>&1 || \
  gh repo create TurtlesMaster1/pitwall-bench --public --source . --description "Benchmark worker for the PITWALL 2D site"
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/TurtlesMaster1/pitwall-bench.git
git push -u origin HEAD:main

# 3) the Blob store token as an encrypted Actions secret (read from the site's .env.local, never printed)
grep '^BLOB_READ_WRITE_TOKEN=' /c/Users/NX/pitwall_2d/static/.env.local | cut -d= -f2- | tr -d '"' | \
  gh secret set BLOB_READ_WRITE_TOKEN --repo TurtlesMaster1/pitwall-bench

# 4) first run now (afterwards it runs every 5 minutes by itself)
gh workflow run bench-tick --repo TurtlesMaster1/pitwall-bench --ref main
echo "Done. Watch it: gh run list --repo TurtlesMaster1/pitwall-bench"
