"""LaTeX rows of the two BIC tables of the paper.

Reconstructions: first, with the disc fixed, k (gravity parameters only) and, for the
ensemble of each reconstruction alone (ensemble 1 for MI, outputs/ensembles/<variant>/<label>/
for LW, B2, MM) and for that of the four (ensemble 4), the median chi2_nu over the
realisations and Delta BIC^marg, with "--" for a model not fitted to an ensemble; then, with
the disc fitted (outputs/reconstructions/fits.csv), k (with the two disc factors), chi2_nu
and Delta BIC with respect to the best model of each reconstruction (MI, LW, B2, MM), and
Delta BIC^marg over these four fits (equal weights).

Ensembles (Table C1): k, then, for the ensembles of Table 2, the median Delta BIC with
respect to the best model of each realisation with its 16th and 84th percentiles and, in
brackets, the number of realisations in which the model has the lowest BIC.

The last column of Table C1 gives Delta BIC^marg of the ensemble of the four
reconstructions with the 16th-84th percentiles of its bootstrap over the realisations
(vgrav.marginal.delta_marginal_bootstrap).

The anisotropic and isotropic versions of the HMG models follow heading rows
(vgrav.registry.TABLE_GROUPS).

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

from vgrav.marginal import delta_marginal_bootstrap, marginal_bic  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.registry import HMG, MODELS, RECONSTRUCTIONS, TABLE_GROUPS, TABLE_RECONSTRUCTIONS  # noqa: E402
from vgrav.results import (ensemble_bic, ensemble_chi2_nu, ensemble_models, ensemble_reconstructions,  # noqa: E402
                           reconstruction_fits)


def fmt(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.1f}"


def bic_cell(d: float) -> str:
    return r"\textbf{0}" if d == 0 else fmt(d)


def relative(marg: dict[str, float]) -> dict[str, float]:
    best = min(marg.values())
    return {m: v - best for m, v in marg.items()}


def with_heading(model: str, row: str) -> list[str]:
    """The row of a model, preceded by the heading row of the group it opens (TABLE_GROUPS), spanning
    all the columns of the row."""
    if model not in TABLE_GROUPS:
        return [row]
    return [rf"\multicolumn{{{row.count('&') + 1}}}{{l}}{{\textit{{{TABLE_GROUPS[model]}}}}} \\", row]


def table_ensembles_names() -> dict[str, object]:
    """Ensembles of Table 2 and Table C1: each reconstruction alone (ensemble 1 for MI) and the four (key "all")."""
    names = {label: 1 if ensemble_reconstructions(1) == [config] else label for config, label in RECONSTRUCTIONS.values()}
    names["all"] = len(RECONSTRUCTIONS)
    return names


def interval_cell(d: float, lo: float, hi: float) -> str:
    """Delta BIC with its bootstrap interval; bold zero when the model is best in every resample."""
    if d == 0 and hi == 0:
        return r"\textbf{0}"
    centre = r"\mathbf{0}" if d == 0 else fmt(d)
    return f"${centre}^{{+{fmt(max(hi - d, 0.0))}}}_{{-{fmt(max(d - lo, 0.0))}}}$"


def ensemble_marginal(variant: str) -> dict[str, dict[str, tuple[tuple[float, float, float], float]]]:
    """((Delta BIC^marg, bootstrap 16th and 84th percentiles), median chi2_nu) of each model
    fitted to the ensembles of table_ensembles_names."""
    out = {}
    for key, n in table_ensembles_names().items():
        models = [m for m in TABLE_RECONSTRUCTIONS if m in ensemble_models(variant, n)]
        marg = delta_marginal_bootstrap(ensemble_bic(variant, n, models))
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
            cells.append(f"{float(hit['chi2_nu']):.1f} & " + (r"\textbf{0}" if d == 0 else fmt(d)))
        cells.append(bic_cell(combined[model]))
        cells_m = ["-- & --" if model not in marg[c] else f"{marg[c][model][1]:.1f} & " + bic_cell(marg[c][model][0][0])
                   for c in labels + ["all"]]
        out += with_heading(model, f"{MODELS[model]['label']} & {MODELS[model]['k']} & " + " & ".join(cells_m)
                            + " &   & " + f"{MODELS[model]['k'] + 2} & " + " & ".join(cells) + r" \\")
        if model == "baryonic":
            out.append(r"\hline")
    print(f"% reconstructions, variant {variant}: disc fixed, chi2_nu & Delta BIC^marg over the ensemble of each of "
          + ", ".join(labels) + " and of the four; then disc fitted, chi2_nu & Delta BIC for each, Delta BIC^marg over the four")
    print("\n".join(out))
    for model in HMG:
        pars = {c: json.loads(next(r for r in rows if r["reconstruction"] == c and r["model"] == model)["parameters"])
                for c in labels}
        print(f"% {model} best-fitting vicinity scales (disc fitted): " + ", ".join(
            f"{c} s {p['s']:.2f}" + (f" r_m {p['r_m']:.0f} kpc" if "r_m" in p else "") for c, p in pars.items()))
    return out


def table_ensembles(variant: str) -> list[str]:
    """Table C1: for the ensembles of Table 2, the median Delta BIC with respect to the best
    model of each realisation, its 16th-84th percentiles and the number of realisations in
    which the model has the lowest BIC; then Delta BIC^marg of the ensemble of the four
    reconstructions with its bootstrap interval."""
    all_marg = ensemble_marginal(variant)["all"]
    data = {}
    for key, n in table_ensembles_names().items():
        models = [m for m in TABLE_RECONSTRUCTIONS if m in ensemble_models(variant, n)]
        bic = ensemble_bic(variant, n, models)
        stack = np.vstack([bic[m] for m in models])
        low = stack.min(axis=0)
        wins = {m: int(np.sum(np.argmin(stack, axis=0) == i)) for i, m in enumerate(models)}
        p_lo, p_hi = value("reporting.interval_percentiles")
        pct = {m: np.percentile(bic[m] - low, [p_lo, 50, p_hi]) for m in models}
        # best model of the ensemble: lowest median, then most realisations with the lowest BIC
        best = min(models, key=lambda m: (pct[m][1], -wins[m]))
        data[key] = (pct, wins, best)
    out = []
    for model in TABLE_RECONSTRUCTIONS:
        cells = []
        for pct, wins, best in data.values():
            if model not in pct:
                cells.append("--")
                continue
            p16, p50, p84 = pct[model]
            centre = (r"\mathbf{" + fmt(p50) + "}") if model == best else fmt(p50)
            cell = r"\textbf{0}" if p84 == 0 else f"${centre}^{{+{fmt(p84 - p50)}}}_{{-{fmt(p50 - p16)}}}$"
            cells.append(cell + (rf"\ ({wins[model]})" if wins[model] else ""))
        cells += [" ", interval_cell(*all_marg[model][0]) if model in all_marg else "--"]
        out += with_heading(model, f"{MODELS[model]['label']} & {MODELS[model]['k']} & " + " & ".join(cells) + r" \\")
        if model == "baryonic":
            out.append(r"\hline")
    print(f"% ensembles, variant {variant}: median Delta BIC (p16, p84) and wins for " + ", ".join(table_ensembles_names())
          + "; Delta BIC^marg of all with its bootstrap interval")
    print("\n".join(out))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="all")
    parser.add_argument("--rows-dir", default=None,
                        help="also write the rows read by the manuscript: <dir>/bic_reconstruction_rows.tex and "
                             "<dir>/bic_mc100_rows.tex for the main radial vector (Table 2, Table C1), "
                             "<dir>/bic_reconstruction_rows_<variant>.tex for another (sensitivity tables)")
    args = parser.parse_args()
    rows_a = table_reconstructions(args.variant)
    print()
    rows_b = table_ensembles(args.variant)
    if args.rows_dir:
        d = Path(args.rows_dir)
        d.mkdir(parents=True, exist_ok=True)
        if args.variant == "all":
            (d / "bic_reconstruction_rows.tex").write_text("\n".join(rows_a) + "\n", encoding="utf-8")
            (d / "bic_mc100_rows.tex").write_text("\n".join(rows_b) + "\n", encoding="utf-8")
        else:
            (d / f"bic_reconstruction_rows_{args.variant}.tex").write_text("\n".join(rows_a) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
