"""Sensitivity of the Newtonian circular speed of the MI reconstruction to the radii of the blend of the
McGaugh surface densities into the Imig-based density (paper, App. A, Baryonic systematics).

Prints
  1. the McGaugh stellar surface density at the inner radius of the blend (mcgaugh_imig.mcgaugh_blend);
  2. for each pair of radii of diagnostics.blend_variants, the largest change of the circular speed within
     the outermost radial data point and at any radius of the radial grid, and the change of the
     baryonic mass.

Method. The MI density is rebuilt as in scripts/baryonic_reconstructions.py (vgrav.reconstructions.mcgaugh_imig)
with the blend radii replaced in turn, and its circular speed is computed on the radial grid
(vgrav.reconstructions.radial_grid).

Usage
-----
  python scripts/blend_sensitivity.py > outputs/blend_sensitivity.txt   (seconds)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vgrav import observations as OBS  # noqa: E402
from vgrav import reconstructions as REC  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.solver import make_grid  # noqa: E402

KEY = "mcgaugh_imig.mcgaugh_blend"


def mi_curve(grid, radii, blend):
    def patched(key):
        return list(blend) if key == KEY else value(key)
    REC.value = patched
    try:
        return REC.circular_speed(grid, REC.mcgaugh_imig(grid), radii)
    finally:
        REC.value = value


def main() -> None:
    g = value("grid.cylindrical")
    grid = make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])
    radii = REC.radial_grid()
    r_data = float(OBS.radial_variant_arrays("all")[0].max())
    base_blend = tuple(value(KEY))
    table = np.loadtxt(REC.DATA_DIR / "MW2018modelWSD.dat", comments="#")
    for name, col in (("bulge", 7), ("stellar disc", 8)):
        sigma = np.interp(base_blend[0], table[:, 0], table[:, col])
        print(f"McGaugh {name} surface density at {base_blend[0]:g} kpc: {sigma:.4f} Msun pc^-2")
    m0, v0 = mi_curve(grid, radii, base_blend)
    inside = radii <= r_data
    print(f"blend {base_blend[0]:g}-{base_blend[1]:g} kpc (adopted): baryonic mass {m0:.4e} Msun")
    for blend in value("diagnostics.blend_variants"):
        m, v = mi_curve(grid, radii, blend)
        dv = np.abs(v - v0)
        print(f"blend {blend[0]:g}-{blend[1]:g} kpc: max |dv_c| {dv[inside].max():.2f} km/s within {r_data:.2f} kpc "
              f"(outermost radial point), {dv.max():.2f} km/s at R = {radii[np.argmax(dv)]:.1f} kpc (any radius); "
              f"dM/M {m / m0 - 1:+.4f}")


if __name__ == "__main__":
    main()
