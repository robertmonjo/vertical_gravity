#!/bin/bash
# Sensitivity of s/r_m-HMG with r_g = r to the upper bound of r_m (paper, App. B, Hyperconical modified gravity).
# Copies the package to DIR (default ../vgrav_rm_bound), raises the bound (scripts/rm_bound_sensitivity.py),
# refits the model to the reconstructions and the ensembles in the copy, and writes the comparison.
# Usage: WORKERS=24 bash scripts/run_rm_bound_sensitivity.sh [DIR]     (about 1 h with 24 workers)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
COPY=${1:-$ROOT/../vgrav_rm_bound}
WORKERS=${WORKERS:-1}
PY=${PYTHON:-python}
mkdir -p "$COPY"
rsync -a --delete --exclude .git --exclude outputs/vicinity_cache "$ROOT/" "$COPY/"
"$PY" "$ROOT/scripts/rm_bound_sensitivity.py" raise --copy "$COPY"
(cd "$COPY" && "$PY" scripts/fit_reconstructions.py --workers "$WORKERS" --models hmg_s_rg \
  && "$PY" scripts/fit_ensembles.py --workers "$WORKERS" --models hmg_s_rg)
"$PY" "$ROOT/scripts/rm_bound_sensitivity.py" compare --copy "$COPY" > "$ROOT/outputs/rm_bound_sensitivity.txt"
cat "$ROOT/outputs/rm_bound_sensitivity.txt"
