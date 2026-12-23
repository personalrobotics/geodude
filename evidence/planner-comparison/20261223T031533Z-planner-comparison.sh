#!/usr/bin/env bash
# The planner comparison (ssrobot#261), on ssrobot 0.1.3 (ssrobot#338), on Linux, twice, from a clean worktree at the commit.
set -euo pipefail
TS=20261223T031533Z
COMMIT=efe131d
export PATH=$HOME/.local/bin:$PATH
export OPENBLAS_CORETYPE=Haswell
unset VIRTUAL_ENV
OUT=$HOME/code/geodude/runs/$TS-planner-comparison
WT=$HOME/code/geodude-ssompl-$TS
echo "command: $0"; echo "started: $(date -u +%FT%TZ)"; echo "host: $(hostname) $(uname -srm)"; echo "load: $(cat /proc/loadavg)"
cd $HOME/code/geodude
git fetch -q origin ssrobot-0.1.3
git worktree add --detach "$WT" "$COMMIT"
cd "$WT"
echo "commit: $(git rev-parse HEAD)"; echo "dirty: $(git status --porcelain | wc -l) paths"
uv sync --locked --extra ssompl --python 3.13 --python-preference only-managed
uv run python -c "import sys, importlib.metadata as m; print(sys.version); [print(d, m.version(d)) for d in ('ssrobot','ssompl','ompl','sscbirrt','mujoco','numpy','ssgrasping')]"
echo "dirty after sync: $(git status --porcelain | wc -l) paths"
mkdir -p "$OUT"
for pass in 1 2; do
  echo "== pass $pass $(date -u +%FT%TZ)"
  uv run python scripts/planner_comparison.py run --planner sscbirrt --out "$OUT/$pass/sscbirrt"
  uv run python scripts/planner_comparison.py run --planner ssompl --out "$OUT/$pass/ssompl"
  uv run python scripts/planner_comparison.py compare "$OUT/$pass/sscbirrt" "$OUT/$pass/ssompl" --out "$OUT/$pass/comparison"
done
echo "== repeat"
diff -r "$OUT/1/comparison" "$OUT/2/comparison" && echo "comparisons byte-identical"
for p in sscbirrt ssompl; do for f in trace.jsonl result.json run.json bundle/bundle.json; do
  cmp -s "$OUT/1/$p/$f" "$OUT/2/$p/$f" && echo "$p $f identical" || echo "$p $f DIFFERS"
done; done
sha256sum "$OUT"/1/comparison/*
echo "finished: $(date -u +%FT%TZ)"
