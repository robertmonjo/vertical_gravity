#!/usr/bin/env bash
# Baryonic inputs from the published mass models (about 20 min):
#   outputs/baryons/reconstructions.csv                       circular speed of each reconstruction
#   outputs/baryons/ensemble<n>/band.csv                      weighted band of the first n reconstructions
#   outputs/baryons/ensemble<n>/mc100_baryonic_*.csv          its Monte Carlo realisations
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/baryonic_reconstructions.py
for n in 1 2 3 4; do
  python scripts/baryon_band.py --n $n
done
for n in 1 2 3 4; do
  python scripts/baryonic_realisations.py --n $n > outputs/baryons/ensemble$n/realisations.log 2>&1 &
done
wait
