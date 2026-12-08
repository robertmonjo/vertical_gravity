"""Weighted band of the circular speed of the baryons for one ensemble.

Ensemble n combines the first n reconstructions of reconstructions.order (MI, LW, B2,
MM; outputs/baryons/reconstructions.csv); an ensemble named by the label of one
reconstruction (LW, B2, MM) contains that reconstruction alone. At each radius the reconstructions are
weighted by w_i(R) proportional to 1/chi2_local,i(R), the chi2 of reconstruction i
against the 152 model-independent points (published uncertainties, no systematic term)
with a Gaussian kernel of width weight_kernel_sigma_lnR in ln R; for a single reconstruction, w = 1.
Each reconstruction carries a fractional uncertainty that rises from its inner to its
outer value (reconstructions.fractional_sigma, _ramp). The band has
  centre      sum_i w_i v_i
  p16, p84    centre -+ sqrt(within + between), within = sum_i w_i sigma_i^2,
              between = sum_i w_i (v_i - centre)^2
  p5, p95     envelope of v_i -+ Phi^-1(0.95) sigma_i over the reconstructions
and is written to outputs/baryons/ensemble<n>/band.csv with the weights and the
curve of each reconstruction (outputs/baryons/<label>/band.csv for a single
reconstruction).

Usage
-----
  python scripts/baryon_band.py --ensemble 4 > outputs/baryons/ensemble4/band_weights.txt
  python scripts/baryon_band.py --ensemble LW
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import catalog_points  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.results import ensemble_dir, ensemble_reconstructions  # noqa: E402

CURVES = ROOT / "outputs" / "baryons" / "reconstructions.csv"


def smoothstep(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def fractional_sigma(name, radius):
    inner, outer = value("reconstructions.fractional_sigma")[name]
    r0, r1 = value("reconstructions.fractional_sigma_ramp")
    return inner + (outer - inner) * smoothstep((np.asarray(radius) - r0) / (r1 - r0))


def kernel_weights(names, r_band, centers):
    """w_i(R) proportional to 1/chi2_local,i(R) with a Gaussian kernel in ln R."""
    r_obs, v_obs, sigma_obs = catalog_points()
    sigma_log = value("reconstructions.weight_kernel_sigma_lnR")
    res2 = {f: ((PchipInterpolator(r_band, centers[f])(r_obs) - v_obs) / sigma_obs) ** 2 for f in names}
    log_r_obs = np.log(r_obs)
    weights = {f: np.empty(len(r_band)) for f in names}
    for i, log_r in enumerate(np.log(r_band)):
        K = np.exp(-0.5 * ((log_r_obs - log_r) / sigma_log) ** 2)
        k_sum = max(K.sum(), 1e-15)
        inv = {f: 1.0 / max(float(np.dot(K, res2[f]) / k_sum), 1e-6) for f in names}
        total = sum(inv.values())
        for f in names:
            weights[f][i] = inv[f] / total
    return weights


def band(names, r, centers, weights):
    w = np.vstack([weights[f] for f in names])
    v = np.vstack([centers[f] for f in names])
    center = np.sum(w * v, axis=0)
    z95 = norm.ppf(value("reporting.band_percentiles")[-1] / 100.0)   # outer percentiles of each reconstruction
    within, between, lows, highs = np.zeros(len(r)), np.zeros(len(r)), [], []
    for k, f in enumerate(names):
        sigma = fractional_sigma(f, r) * centers[f]
        within += w[k] * sigma ** 2
        between += w[k] * (centers[f] - center) ** 2
        lows.append(np.maximum(centers[f] - z95 * sigma, 0.0))
        highs.append(centers[f] + z95 * sigma)
    total = np.sqrt(within + between)
    return center, np.min(np.vstack(lows), axis=0), np.maximum(center - total, 0.0), center + total, \
        np.max(np.vstack(highs), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble", required=True, help="number of reconstructions (1-4) or label of one reconstruction")
    args = parser.parse_args()
    order = value("reconstructions.order")
    names = ensemble_reconstructions(args.ensemble)
    with open(CURVES, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    r = np.array([float(x["R_kpc"]) for x in rows])
    centers = {f: np.array([float(x[f"center_{f}"]) for x in rows]) for f in order}
    weights = {names[0]: np.ones(len(r))} if len(names) == 1 else kernel_weights(names, r, centers)
    center, p5, p16, p84, p95 = band(names, r, centers, weights)
    out = ROOT / "outputs" / "baryons" / ensemble_dir(args.ensemble) / "band.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["R_kpc", "p5", "p16", "center", "p84", "p95"] + [f"weight_{f}" for f in order]
                   + [f"center_{f}" for f in order])
        for i in range(len(r)):
            row = [r[i], p5[i], p16[i], center[i], p84[i], p95[i]]
            row += [weights[f][i] if f in weights else 0.0 for f in order] + [centers[f][i] for f in order]
            w.writerow([f"{float(x):.9g}" for x in row])
    print(f"Written {out.relative_to(ROOT).as_posix()} ({' + '.join(value('reconstructions.labels')[f] for f in names)})")
    if len(names) > 1:
        r_obs = catalog_points()[0]
        labels = value("reconstructions.labels")
        for text, inside in ((f"between the innermost and outermost radial points ({r_obs.min():.2f}-{r_obs.max():.2f} kpc)",
                              (r >= r_obs.min()) & (r <= r_obs.max())),
                             (f"beyond the outermost radial point ({r_obs.max():.2f} kpc)", r > r_obs.max())):
            means = ", ".join(f"{labels[f]} {np.mean(weights[f][inside]):.2f}" for f in names)
            print(f"mean weight over the radii of the band {text}: {means}")


if __name__ == "__main__":
    main()
