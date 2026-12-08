"""Newtonian circular speed of each published baryonic reconstruction of the Milky Way.

Solves the Poisson equation for the five densities of vgrav.reconstructions on the
axisymmetric grid and writes their circular speeds in the Galactic plane, one column
per reconstruction, to outputs/baryons/reconstructions.csv, and the baryonic mass of each density on
the grid (R <= R_max, |z| <= z_max of grid.cylindrical; M_b^con of Table 1) to
outputs/baryons/reconstruction_masses.csv (about 4 min).

Usage
-----
  python scripts/baryonic_reconstructions.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.parameters import value  # noqa: E402
from vgrav.reconstructions import DENSITY, NAMES, circular_speed, radial_grid  # noqa: E402
from vgrav.solver import make_grid  # noqa: E402

OUT = ROOT / "outputs" / "baryons" / "reconstructions.csv"
OUT_MASS = ROOT / "outputs" / "baryons" / "reconstruction_masses.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    g = value("grid.cylindrical")
    grid = make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])
    radii = radial_grid()
    curves, masses = {}, {}
    for name in NAMES:
        masses[name], curves[name] = circular_speed(grid, DENSITY[name](grid), radii)
        print(f"  {name:<22} baryonic mass {masses[name]:.4e} Msun", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["R_kpc"] + [f"center_{n}" for n in NAMES])
        for i, r in enumerate(radii):
            w.writerow([f"{r:.9g}"] + [f"{curves[n][i]:.9g}" for n in NAMES])
    with open(OUT_MASS, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["reconstruction", "mass_Msun", "R_max_kpc", "z_max_kpc"])
        for n in NAMES:
            w.writerow([n, f"{masses[n]:.6e}", g["R_max"], g["z_max"]])
    print(f"Written {OUT.relative_to(ROOT).as_posix()} and {OUT_MASS.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
