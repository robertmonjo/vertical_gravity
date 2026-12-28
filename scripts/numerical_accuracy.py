"""Accuracy of the curl-free part of the HMG correction on the realisation
diagnostics.reference_realisation (paper, App. B, Hyperconical modified gravity).

Prints
  1. the relative error of the sphere means interpolated from the coarse nodes to the grid
     (vgrav.vicinity.sphere_means_coarse, density_on_grid), against the sphere means computed at the
     vertical integration nodes (vgrav.vicinity.sphere_means), for each r_m of
     diagnostics.accuracy_rm, and its largest value for r_m >= diagnostics.accuracy_rm_min;
  2. for a correction that depends on r alone, the largest difference at the vertical data between
     Phi_z from the curl-free part of the correction (vgrav.vicinity.curl_free_potential) and from
     its integral along z at fixed R (vgrav.vicinity.vertical_potential), absolute and as a fraction
     of the largest correction.

Method. The realisation is rebuilt as in scripts/fit_ensembles.py (vgrav.realisations). The central
correction is that of the rotation curve of s-HMG, a_s(r) = (c/t0) cos(gamma_s)/gamma_s with x from
the circular speed v_N(r) of the realisation (vgrav.models.epsilon_from_s) and s of the s-HMG fit
to the realisation; x is interpolated in r to the grid and to the vertical integration nodes. Settings
of the diagnostics are read from data/parameters.json (section diagnostics).

Usage
-----
  python scripts/numerical_accuracy.py > outputs/numerical_accuracy.txt   (about 1 min)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav import vicinity  # noqa: E402
from vgrav._constants import C_KMS  # noqa: E402
from vgrav.models import epsilon_from_s, hmg_angular_q_from_x  # noqa: E402
from vgrav.observations import vertical_arrays  # noqa: E402
from vgrav.parameters import t0, value  # noqa: E402
from vgrav.realisations import analysis_grid, coarse_sphere_means, fitted, load_ensemble  # noqa: E402
from vgrav.solver import axisymmetric_operator, interp2  # noqa: E402




def main():
    t_start = time.time()
    ref = value("diagnostics.reference_realisation")
    name, i = ref["ensemble"], int(ref["draw"]) - 1
    grid = analysis_grid()
    ens = load_ensemble(name, grid, i + 1)
    rho = ens.density(i)
    rv, zv = vertical_arrays()[:2]
    nodes = vicinity.fine_nodes(rv, zv)
    _, fr, fz = nodes
    print(f"ensemble {name}, realisation {i + 1}")

    # 1. sphere means interpolated from the coarse nodes
    coarse = coarse_sphere_means(ens, i, rho)
    interp = vicinity.coarse_to_grid(grid)
    log_exact = np.log(np.maximum(vicinity.sphere_means(grid, [rho], fr, fz)[0], 1e-30))
    rm_min = float(value("diagnostics.accuracy_rm_min"))
    worst = 0.0
    for r_m in value("diagnostics.accuracy_rm"):
        lg = math.log10(r_m)
        approx = interp2(grid, vicinity.density_on_grid(coarse, lg, interp, grid.shape), fr, fz)
        rel = np.abs(approx / vicinity.density_at(log_exact, lg) - 1.0)
        if r_m >= rm_min:
            worst = max(worst, float(rel.max()))
        print(f"sphere means interpolated from the coarse nodes, r_m = {r_m:g} kpc: relative error at the "
              f"vertical integration nodes, median {100 * np.median(rel):.2f} per cent, largest {100 * rel.max():.2f} per cent")
    print(f"largest relative error for r_m >= {rm_min:g} kpc: {100 * worst:.2f} per cent")

    # 2. Phi_z of a central correction: curl-free part and integral along z
    s = fitted(name, "hmg_s")[i + 1][0]["s"]
    r_line, v2_line = ens.r_grid, ens.v_n[i] ** 2
    x_line = np.sqrt(2.0 * v2_line) / (epsilon_from_s(v2_line, r_line, s) * r_line / t0())
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    a_s = C_KMS / t0() * hmg_angular_q_from_x(np.interp(np.hypot(rr, zz), r_line, x_line))
    psi = vicinity.curl_free_potential(grid, axisymmetric_operator(grid), a_s)
    phi_n = ens.phi_n[i]
    curl_free = vicinity.curl_free_vertical(phi_n, psi, grid, rv, zv)
    along_z = vicinity.vertical_potential(phi_n, np.interp(np.hypot(fr, fz), r_line, x_line), nodes, rv, zv)
    diff = np.max(np.abs(curl_free - along_z))
    correction = np.max(along_z - phi_n)
    print(f"central correction of s-HMG, s = {s:.4f}: largest |Phi_z(curl-free part) - Phi_z(integral along z)| "
          f"at the vertical data {diff:.2f} km^2 s^-2; largest correction {correction:.1f} km^2 s^-2; "
          f"ratio {100 * diff / correction:.3f} per cent")
    print(f"Done in {(time.time() - t_start) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
