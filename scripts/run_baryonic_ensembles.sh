#!/usr/bin/env bash
# Baryonic inputs from the published mass models (about 20 min):
#   outputs/baryons/reconstructions.csv                       circular speed of each reconstruction
#   outputs/baryons/ensemble<n>/band.csv                      weighted band of the first n reconstructions
#   outputs/baryons/ensemble<n>/mc100_baryonic_*.csv          its Monte Carlo realisations
#   outputs/baryons/<label>/                                  the same for LW, B2 and MM alone
#                                                             (MI alone is ensemble 1)
set -euo pipefail
cd "$(dirname "$0")/.."

ENSEMBLES="1 2 3 4 LW B2 MM"
python scripts/baryonic_reconstructions.py
for e in $ENSEMBLES; do
  python scripts/baryon_band.py --ensemble $e
done
for e in $ENSEMBLES; do
  dir=$([[ $e =~ ^[0-9]+$ ]] && echo ensemble$e || echo $e)
  python scripts/baryonic_realisations.py --ensemble $e > outputs/baryons/$dir/realisations.log 2>&1 &
done
wait
