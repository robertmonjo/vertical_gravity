"""Statistics quoted in the text of the paper (Results, appendices and abstract), from the fits.

Usage
-----
  python scripts/results_summary.py > outputs/results_summary.txt
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.marginal import delta_marginal_bootstrap  # noqa: E402
from vgrav.observations import RADIAL_VARIANTS  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.registry import HMG, HMG_ANISOTROPIC, HMG_ISOTROPIC, RECONSTRUCTIONS, TABLE_RECONSTRUCTIONS  # noqa: E402
from vgrav.vicinity import FITTED_RM  # noqa: E402
from vgrav.results import (ENSEMBLES, OUTPUTS, ensemble_bic, ensemble_dir, ensemble_models, ensemble_rows,  # noqa: E402
                           reconstruction_fits)

LABELS = [lab for _, lab in RECONSTRUCTIONS.values()]
SOLVED_FIXED = ("qumond_simple", "qumond_standard", "qumond_mls", "veg_verlinde", "veg_verlinde_free",
                "fr_bounded", "reg_dms", "stvg_universal")
DISFAVOURED = ("qumond_simple", "qumond_standard", "qumond_mls", "veg_verlinde", "fr_bounded", "reg_dms",
               "stvg_universal")   # models disfavoured on the full data vector in the paper (Sect. Results)


def rng(values, fmt=".1f"):
    v = [float(x) for x in values]
    return f"{min(v):{fmt}}--{max(v):{fmt}}"


def reconstructions(variant: str) -> None:
    rows = reconstruction_fits(variant)
    get = {(r["reconstruction"], r["model"]): r for r in rows}
    best = {c: min(float(get[(c, m)]["BIC"]) for m in TABLE_RECONSTRUCTIONS) for c in LABELS}
    delta = {(c, m): float(get[(c, m)]["BIC"]) - best[c] for c in LABELS for m in TABLE_RECONSTRUCTIONS}
    print(f"\n== one fit per reconstruction, variant {variant}")
    for c in LABELS:
        order = sorted(TABLE_RECONSTRUCTIONS, key=lambda m: delta[(c, m)])
        print(f"  {c}: " + ", ".join(f"{m} {delta[(c, m)]:.1f}" for m in order[:6]))
    for m in ("baryonic", "fr_bounded", "reg_dms", "stvg_universal", "veg_verlinde", "veg_verlinde_free"):
        print(f"  {m:<20} Delta BIC {rng([delta[(c, m)] for c in LABELS])}")
    print(f"  VEG (both forms)     Delta BIC {rng([delta[(c, m)] for c in LABELS for m in ('veg_verlinde', 'veg_verlinde_free')])}")
    reg = [json.loads(get[(c, 'reg_free')]['parameters']) for c in LABELS]
    print("  reg_free parameters: " + ", ".join(f"{k} {rng([p[k] for p in reg], '.2f')}" for k in reg[0]))
    for c in LABELS:
        stvg = float(get[(c, "stvg_free")]["BIC"])
        p = json.loads(get[(c, "stvg_free")]["parameters"])
        print(f"  stvg_free {c}: BIC - best table model {stvg - best[c]:.1f}; alpha {p['alpha']:.2f}, mu {p['mu']:.3f}")
    for c in LABELS:
        for m in ("fr_bounded", "fr_unbounded"):
            if (c, m) in get:
                print(f"  {m} {c}: {get[(c, m)]['parameters']}")
    unbounded = [json.loads(get[(c, "fr_unbounded")]["parameters"])["delta_sc"] for c in LABELS if (c, "fr_unbounded") in get]
    if unbounded:
        print(f"  fr_unbounded delta_sc {rng(unbounded, '.2f')}; coupling beta = (delta_sc / 2)^(1/2) "
              f"{rng([np.sqrt(d / 2.0) for d in unbounded], '.2f')}")
    rho0 = value("local_densities.rho_thin")[0]
    print("  local thin-disc density of each reconstruction over the measured mean, rho_thin / (zeta_thin rho_thin,obs): "
          + ", ".join(f"{c} {float(get[(c, 'baryonic')]['rho_thin']) / float(get[(c, 'baryonic')]['z_thin']) / rho0:.2f}"
                      for c in LABELS))
    preferred = {c: min(TABLE_RECONSTRUCTIONS, key=lambda m: delta[(c, m)]) for c in LABELS}
    print("  zeta_thin of the preferred model: "
          + ", ".join(f"{c} ({preferred[c]}) {float(get[(c, preferred[c])]['z_thin']):.2f}" for c in LABELS))
    for m in HMG:
        pars = {c: json.loads(get[(c, m)]["parameters"]) for c in LABELS}
        print(f"  {m}: " + ", ".join(f"{c} s {p['s']:.2f} (1/s {1.0 / p['s']:.2f})" + (f", r_m {p['r_m']:.0f} kpc" if "r_m" in p else "")
                                     for c, p in pars.items()))
    print("  fits with a disc density at a bound of its range: " + (", ".join(
        f"{c} {m} ({side}, Delta BIC {delta[(c, m)]:.1f})" for c in LABELS for m in TABLE_RECONSTRUCTIONS
        for side in disc_at_bounds(get[(c, m)])) or "none"))
    print(f"  lowest Delta BIC among {', '.join(DISFAVOURED)}: {min(delta[(c, m)] for c in LABELS for m in DISFAVOURED):.1f}")


def disc_at_bounds(row) -> list[str]:
    """Bounds of the disc densities reached by a fit with free disc factors (scripts/fit_reconstructions.py,
    disc_bounds): measured local densities -+ likelihood.disc_factor_bound_sigmas standard deviations, with
    the thick-disc factor not below likelihood.thick_disc_factor_floor."""
    n = value("likelihood.disc_factor_bound_sigmas")
    (mt, st), (mk, sk) = value("local_densities.rho_thin"), value("local_densities.rho_thick")
    rt, rk, zk = float(row["rho_thin"]), float(row["rho_thick"]), float(row["z_thick"])
    hits = []
    if np.isclose(rt, mt + n * st):
        hits.append("thin-disc upper bound")
    if np.isclose(rt, mt - n * st):
        hits.append("thin-disc lower bound")
    if np.isclose(rk, mk + n * sk):
        hits.append("thick-disc upper bound")
    if np.isclose(zk, value("likelihood.thick_disc_factor_floor")) or (
            mk - n * sk > 0 and np.isclose(rk, mk - n * sk)):
        hits.append("thick-disc lower bound")
    return hits


def ensembles(variant: str) -> None:
    print(f"\n== ensembles, variant {variant}")
    for n in ENSEMBLES:
        models = [m for m in TABLE_RECONSTRUCTIONS if m in ensemble_models(variant, n)]   # with reg_free if fitted
        bic = ensemble_bic(variant, n, models)
        stack = np.vstack([bic[m] for m in models])
        low, arg = stack.min(axis=0), np.argmin(stack, axis=0)
        marg = delta_marginal_bootstrap(bic)
        wins = {m: int(np.sum(arg == models.index(m))) for m in models}
        med = {m: float(np.median(bic[m] - low)) for m in models}
        hmg_a = sum(wins.get(m, 0) for m in HMG_ANISOTROPIC)
        hmg_i = sum(wins.get(m, 0) for m in HMG_ISOTROPIC)
        print(f"  ensemble {n}: wins " + ", ".join(f"{m} {w}" for m, w in wins.items() if w)
              + f"; HMG models {hmg_a + hmg_i} (anisotropic {hmg_a}, isotropic {hmg_i})"
              + ("" if "reg_free" in models else "; reg_free not fitted"))
        print("    median Delta BIC: " + ", ".join(f"{m} {med[m]:.1f}" for m in models))
        print("    Delta BIC marg [bootstrap p16, p84]: "
              + ", ".join(f"{m} {d:.1f} [{lo:.1f}, {hi:.1f}]" for m, (d, lo, hi) in marg.items()))
        print(f"    lowest median among {', '.join(SOLVED_FIXED)}: {min(med[m] for m in SOLVED_FIXED):.1f}")
        print(f"    lowest Delta BIC marg among {', '.join(DISFAVOURED)}: {min(marg[m][0] for m in DISFAVOURED):.1f}")


def hmg_ensembles(variant: str) -> None:
    """Median s and r_m of s/r_m-HMG (anisotropic and isotropic) over the realisations of each ensemble, and the
    median rotation curve of the ensemble of the four reconstructions at the radii of
    reporting.hmg_rotation_curve_radii."""
    for model in FITTED_RM:
        print(f"\n== {model} on the ensembles, variant {variant}")
        for n in ENSEMBLES:
            pars = [json.loads(r["parameters"]) for r in ensemble_rows(variant, n) if r["model"] == model]
            s, r_m = np.median([p["s"] for p in pars]), np.median([p["r_m"] for p in pars])
            print(f"  ensemble {n}: median s {s:.2f} (s^-3 {s ** -3:.1f}), median r_m {r_m:.1f} kpc")
        path = OUTPUTS / "ensembles" / variant / ensemble_dir(ENSEMBLES[-1]) / f"model_{model}_radial.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        r = np.array([float(x[0]) for x in rows[1:]])
        median = np.median(np.array([[float(v) for v in x[1:]] for x in rows[1:]]), axis=1)
        r1, r2, r3 = value("reporting.hmg_rotation_curve_radii")
        inside = (r >= r2) & (r <= r3)
        print(f"  median rotation curve of ensemble {ENSEMBLES[-1]}: {np.interp(r1, r, median):.0f} km/s at {r1:g} kpc, "
              f"{median[inside].min():.0f}--{median[inside].max():.0f} km/s between {r2:g} and {r3:g} kpc")


def main() -> None:
    for v in RADIAL_VARIANTS:
        reconstructions(v)
    for v in RADIAL_VARIANTS:
        ensembles(v)
    hmg_ensembles("all")


if __name__ == "__main__":
    main()
