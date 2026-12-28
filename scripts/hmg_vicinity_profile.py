"""Vicinity of the vertical field of s/r_m-HMG over the realisations of one ensemble (disc fixed,
full radial vector), at the fits of outputs/ensembles/all/<ensemble>/fits.csv (paper, Sect. Discussion).

Prints
  the median over the realisations of the increase of -2 ln L when r_m is fixed at each radius of
  diagnostics.hmg_profile_rm and s is fitted;
  the vicinity ratio xi_vert^2 = 1/x^2 and cos(gamma_s)/gamma_s at the vertical integration nodes
  at the fitted parameters: percentiles (diagnostics.percentiles) over the realisations of their
  medians over the nodes, and their extremes over all nodes and realisations;
  the vicinity ratio of the rotation curve in the disc plane, xi_s^2 = s^-3, and its cos(gamma_s)/gamma_s
  (medians over the realisations).

Method. Each realisation is rebuilt as in scripts/fit_ensembles.py (vgrav.realisations). At fixed
r_m, -2 ln L of s/r_m-HMG with the curl-free part of its correction is evaluated on the grid of
log10 s of vgrav.vicinity.start_grid and minimised with Nelder-Mead (optimisers.hmg_rm_curl_free)
from the best node; the increase is the minimum minus -2 ln L of the fit. x is that of
vgrav.vicinity.x_vicinity with the sphere means computed at the nodes (vgrav.vicinity.sphere_means).
The ensemble is diagnostics.hmg_profile_ensemble. Settings of the diagnostics are read from
data/parameters.json (section diagnostics).

Output: outputs/hmg_vicinity_profile.csv (one row per realisation).

Usage
-----
  python scripts/hmg_vicinity_profile.py --workers 4 > outputs/hmg_vicinity_profile.txt   (about 20 min with 4 workers; 4 min with the sphere means stored in outputs/vicinity_cache/)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav import vicinity  # noqa: E402
from vgrav.likelihood import minus_two_ln_l  # noqa: E402
from vgrav.models import hmg_angular_q_from_x  # noqa: E402
from vgrav.observations import radial_variant_arrays, vertical_arrays  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.realisations import (analysis_grid, curl_free_prediction, fitted, load_ensemble,  # noqa: E402
                                vicinity_inputs)
from vgrav.solver import axisymmetric_operator  # noqa: E402

OUT = ROOT / "outputs" / "hmg_vicinity_profile.csv"
STATE: dict = {}



def profile_draw(i: int) -> dict:
    ens, vertical, radial = STATE["ensemble"], STATE["vertical"], STATE["radial"]
    if "poisson" not in STATE:   # factorised once per process
        STATE["poisson"] = axisymmetric_operator(ens.grid)
    operator = STATE["poisson"]
    inputs = vicinity_inputs(ens, i, operator, vertical)

    def m2(log10_s, log10_r_m):
        with np.errstate(all="ignore"):
            pred = curl_free_prediction(ens, i, inputs, operator, STATE["coarse_interp"], vertical, log10_s, log10_r_m)
            t = minus_two_ln_l(pred[0], ens.r_grid, pred[1], radial, vertical)[0]
        return t if np.isfinite(t) else 1e12

    params, m2_fit = STATE["fits"][i + 1]
    log_s, _ = vicinity.start_grid()
    s_bounds = vicinity.bounds()[0]
    increase = []
    for r_m in STATE["profile_rm"]:
        lg = math.log10(r_m)
        values = [m2(a, lg) for a in log_s]
        x0 = [log_s[int(np.argmin(values))]]
        res = minimize(lambda p: m2(p[0], lg), x0, method="Nelder-Mead", bounds=[s_bounds],
                       options={**value("optimisers.hmg_rm_curl_free"), "initial_simplex": vicinity.simplex(x0)})
        increase.append(min(float(res.fun), min(values)) - m2_fit)
    x = vicinity.x_vicinity(inputs.v2, inputs.radius, vicinity.density_at(inputs.log_means, math.log10(params["r_m"])),
                            params["s"])
    xi2 = 1.0 / np.maximum(x, 1e-12) ** 2
    q = hmg_angular_q_from_x(x)
    return {"draw": i + 1, "s": params["s"], "r_m": params["r_m"], "m2lnL_fit": m2_fit, "increase": increase,
            "xi2": (float(np.median(xi2)), float(xi2.min()), float(xi2.max())),
            "q": (float(np.median(q)), float(q.min()), float(q.max()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    t0 = time.time()
    name = value("diagnostics.hmg_profile_ensemble")
    fits = fitted(name, "hmg_s_rm")
    grid = analysis_grid()
    STATE.update(ensemble=load_ensemble(name, grid, max(fits)), fits=fits, vertical=vertical_arrays(),
                 radial=radial_variant_arrays("all"), coarse_interp=vicinity.coarse_to_grid(grid),
                 profile_rm=[float(r) for r in value("diagnostics.hmg_profile_rm")])
    draws = range(len(STATE["ensemble"]))
    pool = get_context("fork").Pool(args.workers) if args.workers > 1 else None
    rows = sorted((pool.imap_unordered if pool else map)(profile_draw, draws), key=lambda d: d["draw"])
    if pool:
        pool.close()

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["draw", "s", "r_m_kpc", "m2lnL_fit"]
                   + [f"increase_m2lnL_rm_{r:g}_kpc" for r in STATE["profile_rm"]]
                   + ["xi2_vert_median", "xi2_vert_min", "xi2_vert_max", "q_vert_median", "q_vert_min", "q_vert_max",
                      "xi2_s_plane"])
        for d in rows:
            w.writerow([d["draw"], f"{d['s']:.6f}", f"{d['r_m']:.4f}", f"{d['m2lnL_fit']:.4f}"]
                       + [f"{v:.3f}" for v in d["increase"]] + [f"{v:.4f}" for v in d["xi2"] + d["q"]]
                       + [f"{d['s'] ** -3:.4f}"])

    p_lo, p_hi = value("reporting.interval_percentiles")
    increase = np.array([d["increase"] for d in rows])
    xi2 = np.array([d["xi2"] for d in rows])
    q = np.array([d["q"] for d in rows])
    s = np.array([d["s"] for d in rows])
    print(f"s/r_m-HMG, ensemble {name}, disc fixed, full radial vector: {len(rows)} realisations")
    for r_m, v in zip(STATE["profile_rm"], np.median(increase, axis=0)):
        print(f"increase of -2 ln L with r_m fixed at {r_m:g} kpc and s fitted (median over the realisations): {v:.1f}")
    for label, arr, fmt in (("vicinity ratio xi_vert^2", xi2, ".2f"), ("cos(gamma_s)/gamma_s", q, ".3f")):
        lo, hi = np.percentile(arr[:, 0], [p_lo, p_hi])
        print(f"{label} at the vertical integration nodes at the fitted parameters: percentiles {p_lo}-{p_hi} "
              f"of the medians over the nodes {lo:{fmt}}-{hi:{fmt}}; minimum {arr[:, 1].min():{fmt}}, "
              f"maximum {arr[:, 2].max():{fmt}} over all nodes")
    print(f"vicinity ratio of the rotation curve in the disc plane xi_s^2 = s^-3 (median over the realisations): "
          f"{np.median(s ** -3):.2f}")
    print(f"cos(gamma_s)/gamma_s in the disc plane, xi_s^2 = s^-3 (median over the realisations): "
          f"{np.median(hmg_angular_q_from_x(s ** 1.5)):.3f}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
