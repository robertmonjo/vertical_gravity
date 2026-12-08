#!/usr/bin/env bash
# Model comparison from the baryonic inputs of run_baryonic_ensembles.sh (most of the time goes to
# refracted gravity with free parameters on the ensembles of every radial vector):
#   outputs/reconstructions/fits.csv              one fit per reconstruction (fit_reconstructions.py)
#   outputs/ensembles/<variant>/ensemble1/, <label>/, ensemble4/   fits to the Monte Carlo realisations of MI,
#                                                 LW, B2, MM and the four (fit_ensembles.py)
#   tables/                                       rows of the BIC tables of the paper (Tables 2, C1-C7)
#   outputs/marginal_bic_<variant>.txt            Delta BIC marginalised over the baryons
#   outputs/chi2_by_term.txt                      radial and vertical chi2 of the best model of each reconstruction
#   outputs/*.txt                                 statistics quoted in the text (results_summary.py, data_summary.py,
#                                                 analytic_scales.py) and the diagnostics of App. B
#   figs/                                         Figs. 1 and 2
# Usage: WORKERS=24 bash scripts/run_model_comparison.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKERS=${WORKERS:-24}

mkdir -p outputs/reconstructions outputs/ensembles tables figs
python scripts/fit_reconstructions.py --workers "$WORKERS" > outputs/reconstructions/run.log 2>&1
python scripts/fit_ensembles.py --workers "$WORKERS" > outputs/ensembles/run.log 2>&1
python scripts/fit_ensembles.py --workers "$WORKERS" --ensembles 1,LW,B2,MM,4 --models reg_free > outputs/ensembles/run_reg_free.log 2>&1
python scripts/bic_tables.py --rows-dir tables > tables/bic_tables.tex
for v in no_eilers no_wang overlap_correlated wang_only bird_jeans fig2_all; do
  python scripts/bic_tables.py --variant $v --rows-dir tables > tables/bic_tables_$v.tex
done
for v in all no_eilers no_wang overlap_correlated wang_only bird_jeans fig2_all; do
  python scripts/marginal_bic.py --variant $v > outputs/marginal_bic_$v.txt
done
python scripts/data_summary.py > outputs/data_summary.txt
python scripts/results_summary.py > outputs/results_summary.txt
python scripts/analytic_scales.py > outputs/analytic_scales.txt
python scripts/fit_reconstructions.py --chi2-by-term > outputs/chi2_by_term.txt
python scripts/hmg_vicinity_profile.py --workers "$WORKERS" > outputs/hmg_vicinity_profile.txt
python scripts/fr_pointwise_field.py --workers "$WORKERS" > outputs/fr_pointwise_field.txt
python scripts/numerical_accuracy.py > outputs/numerical_accuracy.txt
python scripts/refracted_gravity_field.py > outputs/refracted_gravity_field.txt
python scripts/fig1.py
python scripts/fig2.py
