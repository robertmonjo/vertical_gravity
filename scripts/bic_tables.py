"""LaTeX rows of the two BIC tables of the paper.

Reconstructions (outputs/reconstructions/fits.csv): k, then chi2_nu and Delta BIC with
respect to the best model of each reconstruction (MI, LW, B2, MM), and Delta BIC^marg over
these four fits (MI+LW+B2+MM, equal weights); then, for each reconstruction, Delta BIC^marg
over the realisations of the ensemble of that reconstruction alone (ensemble 1 for MI,
outputs/ensembles/<variant>/<label>/ for LW, B2, MM) and over those of the ensemble of the
four (ensemble 4), each with k (gravity parameters only, the disc being fixed), the median
chi2_nu over the realisations, and "--" for a model not fitted to an ensemble.

Ensembles (outputs/ensembles/<variant>/ensemble<n>/fits.csv): k, then for each ensemble
the median Delta BIC with respect to the best model of each realisation with its 16th and
84th percentiles and, in brackets, the number of realisations in which the model has the
lowest BIC; then, for each ensemble, Delta BIC^marg (vgrav.marginal).

Usage
-----
  python scripts/bic_tables.py [--variant all] [--rows-dir tables] > tables/bic_tables.tex
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.marginal import marginal_bic  # noqa: E402
from vgrav.registry import MODELS, RECONSTRUCTIONS, TABLE_ENSEMBLES, TABLE_RECONSTRUCTIONS  # noqa: E402
from vgrav.results import (ENSEMBLES, ensemble_bic, ensemble_chi2_nu, ensemble_models, ensemble_reconstructions,  # noqa: E402
                           reconstruction_fits)


def fmt(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.1f}"


def bic_cell(d: float) -> str:
    return r"\textbf{0}" if d == 0 else fmt(d)


def relative(marg: dict[str, float]) -> dict[str, float]:
    best = min(marg.values())
    return {m: v - best for m, v in marg.items()}


def ensemble_marginal(variant: str) -> dict[str, dict[str, tuple[float, float]]]:
    """(Delta BIC^marg, median chi2_nu) of each model fitted to the ensemble of each
    reconstruction alone and to that of all of them (key "all")."""
    names = {label: 1 if ensemble_reconstructions(1) == [config] else label for config, label in RECONSTRUCTIONS.values()}
    names["all"] = len(RECONSTRUCTIONS)
    out = {}
    for key, n in names.items():
        models = [m for m in TABLE_RECONSTRUCTIONS if m in ensemble_models(variant, n)]
        marg = relative({m: marginal_bic(b)[0] for m, b in ensemble_bic(variant, n, models).items()})
        out[key] = {m: (marg[m], ensemble_chi2_nu(variant, n, m)) for m in models}
    return out


def table_reconstructions(variant: str) -> list[str]:
    rows = reconstruction_fits(variant)
    labels = [lab for _, lab in RECONSTRUCTIONS.values()]
    marg = ensemble_marginal(variant)
    combined = relative({m: marginal_bic(np.array([float(next(r["BIC"] for r in rows if r["reconstruction"] == c
                                                                and r["model"] == m)) for c in labels]))[0]
                         for m in TABLE_RECONSTRUCTIONS})
    best = {c: min(float(r["BIC"]) for r in rows if r["reconstruction"] == c and r["model"] in TABLE_RECONSTRUCTIONS)
            for c in labels}
    out = []
    for model in TABLE_RECONSTRUCTIONS:
        cells = []
        for c in labels:
            hit = next(r for r in rows if r["reconstruction"] == c and r["model"] == model)
            d = float(hit["BIC"]) - best[c]
            cells.append(f"{float(hit['chi2_nu']):.2f} & " + (r"\textbf{0}" if d == 0 else fmt(d)))
        cells.append(bic_cell(combined[model]))
        cells_m = [str(MODELS[model]["k"])] + ["-- & --" if model not in marg[c] else
                                               f"{marg[c][model][1]:.2f} & " + bic_cell(marg[c][model][0])
                                               for c in labels + ["all"]]
        out.append(f"{MODELS[model]['label']} & {MODELS[model]['k'] + 2} & " + " & ".join(cells + [" "] + cells_m) + r" \\")
        if model == "baryonic":
            out.append(r"\hline")
    s = {c: json.loads(next(r for r in rows if r["reconstruction"] == c and r["model"] == "hmg_s")["parameters"])["s"]
         for c in labels}
    print(f"% reconstructions, variant {variant}: chi2_nu & Delta BIC for " + ", ".join(labels)
          + ", Delta BIC^marg over the four; then Delta BIC^marg over the ensemble of each and of the four")
    print("\n".join(out))
    print("% s-HMG best-fitting s: " + ", ".join(f"{c} {v:.2f}" for c, v in s.items()))
    return out


def table_ensembles(variant: str) -> list[str]:
    data = []
    for n in ENSEMBLES:
        bic = ensemble_bic(variant, n, TABLE_ENSEMBLES)
        stack = np.vstack([bic[m] for m in TABLE_ENSEMBLES])
        marg = {m: marginal_bic(bic[m])[0] for m in TABLE_ENSEMBLES}
        best = min(marg.values())
        data.append((bic, stack.min(axis=0), np.argmin(stack, axis=0), {m: v - best for m, v in marg.items()}))
    out = []
    for model in TABLE_ENSEMBLES:
        cells, cells_m = [], []
        for bic, low, arg, marg in data:
            p16, p50, p84 = np.percentile(bic[model] - low, [16, 50, 84])
            wins = int(np.sum(arg == TABLE_ENSEMBLES.index(model)))
            cell = r"\textbf{0}" if p84 == 0 else f"${fmt(p50)}^{{+{fmt(p84 - p50)}}}_{{-{fmt(p50 - p16)}}}$"
            cells.append(cell + (rf"\ ({wins})" if wins else ""))
            cells_m.append(r"\textbf{0}" if marg[model] == 0 else fmt(marg[model]))
        out.append(f"{MODELS[model]['label']} & {MODELS[model]['k']} & " + " & ".join(cells + [" "] + cells_m) + r" \\")
        if model == "baryonic":
            out.append(r"\hline")
    print(f"% ensembles, variant {variant}: median Delta BIC (p16, p84) and wins, then Delta BIC^marg, for ensembles 1-4")
    print("\n".join(out))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="all")
    parser.add_argument("--rows-dir", default=None, help="also write <dir>/bic_reconstruction_rows.tex and "
                                                         "<dir>/bic_mc100_rows.tex, read by the manuscript")
    args = parser.parse_args()
    rows_a = table_reconstructions(args.variant)
    print()
    rows_b = table_ensembles(args.variant)
    if args.rows_dir:
        d = Path(args.rows_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "bic_reconstruction_rows.tex").write_text("\n".join(rows_a) + "\n", encoding="utf-8")
        (d / "bic_mc100_rows.tex").write_text("\n".join(rows_b) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
