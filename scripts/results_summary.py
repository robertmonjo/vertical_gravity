"""Statistics quoted in the text of the paper (Results, appendices and abstract), from the fits.

Usage
-----
  python scripts/results_summary.py > outputs/results_summary.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.marginal import delta_marginal_bootstrap  # noqa: E402
from vgrav.observations import RADIAL_VARIANTS  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.registry import RECONSTRUCTIONS, TABLE_RECONSTRUCTIONS  # noqa: E402
from vgrav.results import ENSEMBLES, ensemble_bic, ensemble_models, reconstruction_fits  # noqa: E402

LABELS = [lab for _, lab in RECONSTRUCTIONS.values()]
SOLVED_FIXED = ("qumond_simple", "qumond_standard", "qumond_mls", "veg_verlinde", "veg_verlinde_free",
                "fr_bounded", "reg_dms", "stvg_universal")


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
    rho0 = value("local_densities.rho_thin")[0]
    print("  c_sun = rho_thin / (z_thin rho_thin,obs): " + ", ".join(
        f"{c} {float(get[(c, 'baryonic')]['rho_thin']) / float(get[(c, 'baryonic')]['z_thin']) / rho0:.2f}" for c in LABELS))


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
        hmg = sum(wins[m] for m in ("hmg_s", "hmg_s_rg", "hmg_s_rm") if m in wins)
        print(f"  ensemble {n}: wins " + ", ".join(f"{m} {w}" for m, w in wins.items() if w)
              + f"; HMG models {hmg}" + ("" if "reg_free" in models else "; reg_free not fitted"))
        print("    median Delta BIC: " + ", ".join(f"{m} {med[m]:.1f}" for m in models))
        print("    Delta BIC marg [bootstrap p16, p84]: "
              + ", ".join(f"{m} {d:.1f} [{lo:.1f}, {hi:.1f}]" for m, (d, lo, hi) in marg.items()))
        print(f"    lowest median among {', '.join(SOLVED_FIXED)}: {min(med[m] for m in SOLVED_FIXED):.1f}")


def main() -> None:
    for v in RADIAL_VARIANTS:
        reconstructions(v)
    for v in RADIAL_VARIANTS:
        ensembles(v)


if __name__ == "__main__":
    main()
