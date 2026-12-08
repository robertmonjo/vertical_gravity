"""Refracted gravity with the DiskMass parameters (models.refracted_dms) on the realisations of the
ensemble of diagnostics.reference_realisation (paper, App. B, Refracted gravity).

Prints
  1. for the realisation diagnostics.reference_realisation, the largest change of v_c at the radii of
     each radial data vector of diagnostics.refracted_radial_variants and of Phi_z at the vertical data
     when the outer grid of grid.refracted_outer_grid is replaced by each (step, extent) of
     diagnostics.refracted_outer_grids;
  2. the permittivity eps(rho) at each radius of diagnostics.refracted_permittivity_radii and height
     of diagnostics.refracted_permittivity_heights: value for that realisation and percentiles
     (diagnostics.percentiles) over the realisations of the ensemble;
  3. the radius beyond which the mid-plane density is below rho_c, for that realisation and as
     percentiles over the realisations.

Method. The densities are the calibrated densities of the realisations (vgrav.realisations), as in the
fits of scripts/fit_ensembles.py. The field equation is solved with
vgrav.models.predict_refracted_gravity, which reads its outer grid from grid.refracted_outer_grid;
the other outer grids are passed to it by replacing that entry within outer_grid(). eps(rho) is
vgrav.models.refracted_gravity_permittivity, interpolated bilinearly on the grid; the mid-plane
radius is the largest R at which rho(R, 0) >= rho_c, interpolated linearly in ln rho. Settings of
the diagnostics are read from data/parameters.json (section diagnostics).

Usage
-----
  python scripts/refracted_gravity_field.py > outputs/refracted_gravity_field.txt   (about 2 min, 3 GB of memory)
"""
from __future__ import annotations

import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav import models  # noqa: E402
from vgrav._constants import KPC_CM, MSUN_G  # noqa: E402
from vgrav.observations import radial_variant_arrays, vertical_arrays  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.realisations import analysis_grid, load_ensemble  # noqa: E402
from vgrav.solver import interp2  # noqa: E402




@contextmanager
def outer_grid(step: float, extent: float):
    """Within this context, vgrav.models reads grid.refracted_outer_grid as (step, extent)."""
    def lookup(key):
        return {"extent": extent, "step": step} if key == "grid.refracted_outer_grid" else value(key)

    models.value = lookup
    try:
        yield
    finally:
        models.value = value


def midplane_crossing(grid, rho: np.ndarray, rho_c: float) -> float:
    """Largest R at which rho(R, 0) >= rho_c, interpolated linearly in ln rho."""
    plane = np.maximum(interp2(grid, rho, grid.R, np.zeros_like(grid.R)), 1e-300)
    above = np.where(plane >= rho_c)[0]
    if not len(above):
        return float("nan")
    k = int(above[-1])
    if k == len(grid.R) - 1:
        return float(grid.R[-1])
    w = (math.log(plane[k]) - math.log(rho_c)) / (math.log(plane[k]) - math.log(plane[k + 1]))
    return float(grid.R[k] + w * (grid.R[k + 1] - grid.R[k]))


def main():
    t_start = time.time()
    ref = value("diagnostics.reference_realisation")
    name, i_ref = ref["ensemble"], int(ref["draw"]) - 1
    dms = value("models.refracted_dms")
    eps0, q, log10_rho_c = dms["eps0"], dms["Q"], dms["log10_rho_c"]
    grid = analysis_grid()
    ens = load_ensemble(name, grid)
    rv, zv = vertical_arrays()[:2]
    print(f"refracted gravity, eps0 = {eps0}, Q = {q}, log10(rho_c / g cm^-3) = {log10_rho_c}; ensemble {name}, "
          f"{len(ens)} realisations; reference realisation {i_ref + 1}")

    # 1. outer grid
    rho = ens.density(i_ref)
    base_grid = value("grid.refracted_outer_grid")
    t = time.time()
    vc_base, phi_base = models.predict_refracted_gravity(grid, rho, ens.r_grid, rv, zv, eps0, q, log10_rho_c)
    print(f"outer grid step {base_grid['step']:g} kpc, extent {base_grid['extent']:g} kpc: solved in {time.time() - t:.0f} s",
          file=sys.stderr)
    radii = {v: radial_variant_arrays(v)[0] for v in value("diagnostics.refracted_radial_variants")}
    for step, extent in value("diagnostics.refracted_outer_grids"):
        t = time.time()
        with outer_grid(step, extent):
            vc, phi = models.predict_refracted_gravity(grid, rho, ens.r_grid, rv, zv, eps0, q, log10_rho_c)
        parts = []
        for variant, rr in radii.items():
            a, b = np.interp(rr, ens.r_grid, vc_base), np.interp(rr, ens.r_grid, vc)
            parts.append(f"v_c at the {len(rr)} radii of '{variant}' ({rr.min():.1f}-{rr.max():.1f} kpc): largest change "
                         f"{np.max(np.abs(b - a)):.4f} km s^-1 ({100 * np.max(np.abs(b / a - 1)):.4f} per cent)")
        parts.append(f"Phi_z at the vertical data: largest change {np.max(np.abs(phi - phi_base)):.4f} km^2 s^-2 "
                     f"({100 * np.max(np.abs(phi / phi_base - 1)):.4f} per cent)")
        print(f"outer grid step {step:g} kpc, extent {extent:g} kpc, solved in {time.time() - t:.0f} s", file=sys.stderr)
        print(f"outer grid step {step:g} kpc, extent {extent:g} kpc: " + "; ".join(parts))

    # 2. permittivity at the heights of the data
    p_lo, p_hi = value("reporting.interval_percentiles")
    rad = np.asarray(value("diagnostics.refracted_permittivity_radii"), dtype=float)
    hgt = np.asarray(value("diagnostics.refracted_permittivity_heights"), dtype=float)
    pts_r, pts_z = np.repeat(rad, len(hgt)), np.tile(hgt, len(rad))
    rho_c = 10.0 ** log10_rho_c / (MSUN_G / KPC_CM ** 3)
    eps_pts, crossing = [], []
    for i in range(len(ens)):
        rho_i = ens.density(i)
        eps = models.refracted_gravity_permittivity(rho_i, eps0, q, log10_rho_c)
        eps_pts.append(interp2(grid, eps, pts_r, pts_z))
        crossing.append(midplane_crossing(grid, rho_i, rho_c))
    eps_pts, crossing = np.array(eps_pts), np.array(crossing)
    for k, (r0, z0) in enumerate(zip(pts_r, pts_z)):
        lo, hi = np.percentile(eps_pts[:, k], [p_lo, p_hi])
        print(f"permittivity at R = {r0:g} kpc, |z| = {z0:g} kpc: {eps_pts[i_ref, k]:.3f} (reference realisation); "
              f"percentiles {p_lo}-{p_hi} over the realisations {lo:.3f}-{hi:.3f}")

    # 3. mid-plane density and rho_c
    lo, hi = np.percentile(crossing, [p_lo, p_hi])
    print(f"rho_c = {rho_c / 1e9:.3e} Msun pc^-3; mid-plane density below rho_c beyond R = {crossing[i_ref]:.1f} kpc "
          f"(reference realisation); percentiles {p_lo}-{p_hi} over the realisations {lo:.1f}-{hi:.1f} kpc")
    print(f"Done in {(time.time() - t_start) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
