"""Monte Carlo realisations of the baryons of one ensemble.

For each of the realisations of the circular speed drawn from outputs/baryons/
ensemble<n>/band.csv or outputs/baryons/<label>/band.csv (vgrav.baryonic.build_mc100_draws), the Imig-based density is
calibrated to it and its Newtonian potential is solved on the axisymmetric grid. Written
to the same directory:

  mc100_baryonic_radial.csv     R_kpc, b1 ... b100: circular speed in the plane
  mc100_baryonic_vertical.csv   R_kpc, z_kpc, b1 ... b100: Phi(R, z) - Phi(R, 0) at the
                                44 vertical points

and printed: the deviation of the circular speed of the calibrated density from that of the
realisation at the knot radii of the realisations (monte_carlo.knot_radii) within the grid.

Usage
-----
  python scripts/baryonic_realisations.py --ensemble 4 > outputs/baryons/ensemble4/calibration.txt     (about 4 min)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav._constants import G  # noqa: E402
from vgrav.baryonic import build_mc100_draws, calibrate_imig_draw, imig_precompute  # noqa: E402
from vgrav.observations import catalog_points, vertical_arrays  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.results import ensemble_dir  # noqa: E402
from vgrav.solver import blend_outer, make_grid, phi_difference, radial_speed  # noqa: E402


def output_radii() -> np.ndarray:
    lo, hi, n = value("monte_carlo.output_radii")
    return np.unique(np.concatenate([np.logspace(np.log10(lo), np.log10(hi), int(n)), catalog_points()[0]]))


def write(path: Path, coords: np.ndarray, header: list[str], curves: list[np.ndarray]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header + [f"b{j + 1}" for j in range(len(curves))])
        for i, c in enumerate(coords):
            w.writerow([f"{x:.6g}" for x in np.atleast_1d(c)] + [f"{curve[i]:.6g}" for curve in curves])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ensemble", required=True, help="number of reconstructions (1-4) or label of one reconstruction")
    parser.add_argument("--n-draws", type=int, default=None, help="first N realisations only (testing)")
    args = parser.parse_args()
    out = ROOT / "outputs" / "baryons" / ensemble_dir(args.ensemble)
    rv, zv = vertical_arrays()[:2]
    r_line, draws = build_mc100_draws(out / "band.csv")
    draws = draws[:args.n_draws] if args.n_draws else draws
    radii = output_radii()
    g = value("grid.cylindrical")
    grid = make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])
    precomp = imig_precompute(grid)
    knots = np.asarray(value("monte_carlo.knot_radii"), dtype=float)
    knots = knots[knots <= g["R_max"]]
    radial, vertical, deviation = [], [], []
    for i, (_, target, _) in enumerate(draws, 1):
        _, mass, phi, _ = calibrate_imig_draw(precomp, target, r_line)
        vc = radial_speed(grid, phi, radii)
        v_knots = radial_speed(grid, phi, knots)
        deviation.append(np.abs(v_knots / np.interp(np.log(knots), np.log(r_line), target) - 1.0))
        radial.append(blend_outer(radii, vc, np.sqrt(G * mass / np.maximum(radii, 1e-9)), *value("grid.newtonian_blend")))
        vertical.append(phi_difference(grid, phi, rv, zv))
        if i % 20 == 0:
            print(f"  {i}/{len(draws)}", file=sys.stderr, flush=True)
    write(out / "mc100_baryonic_radial.csv", radii, ["R_kpc"], radial)
    write(out / "mc100_baryonic_vertical.csv", np.column_stack([rv, zv]), ["R_kpc", "z_kpc"], vertical)
    print(f"Written {out.relative_to(ROOT).as_posix()}")
    dev = 100.0 * np.array(deviation)
    print("|v_c of the calibrated density / v_c of the realisation - 1| in per cent at the knot radii "
          "(median and 84th percentile over the realisations):")
    for k, r in enumerate(knots):
        print(f"  R = {r:g} kpc: median {np.median(dev[:, k]):.2f}, p84 {np.percentile(dev[:, k], value('reporting.interval_percentiles')[1]):.2f}")


if __name__ == "__main__":
    main()
