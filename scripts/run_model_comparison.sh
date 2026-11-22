#!/usr/bin/env bash
# Model comparison from the baryonic inputs of run_baryonic_ensembles.sh (about 25 h on 32 cores,
# 20 h of them for refracted gravity with free parameters on the ensembles of Table 2):
#   outputs/reconstructions/fits.csv              one fit per reconstruction (fit_reconstructions.py)
#   outputs/ensembles/<variant>/ensemble<n>/      fits to the Monte Carlo realisations (fit_ensembles.py)
#   outputs/ensembles/<variant>/<label>/          the same for LW, B2 and MM alone
#   tables/                                       rows of the two BIC tables of the paper
#   outputs/marginal_bic.txt                      Delta BIC marginalised over the baryons
#   figs/                                         Figs. 1 and 2
# Usage: WORKERS=24 bash scripts/run_model_comparison.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKERS=${WORKERS:-24}

mkdir -p outputs/reconstructions outputs/ensembles tables figs
python scripts/fit_reconstructions.py --workers "$WORKERS" > outputs/reconstructions/run.log 2>&1
python scripts/fit_ensembles.py --workers "$WORKERS" --ensembles 1,2,3,4,LW,B2,MM > outputs/ensembles/run.log 2>&1
python scripts/fit_ensembles.py --workers "$WORKERS" --ensembles 1,LW,B2,MM,4 --models reg_free --variants all > outputs/ensembles/run_reg_free.log 2>&1
python scripts/bic_tables.py --rows-dir tables > tables/bic_tables.tex
python scripts/marginal_bic.py > outputs/marginal_bic.txt
python scripts/results_summary.py > outputs/results_summary.txt
python scripts/fig1.py
python scripts/fig2.py
