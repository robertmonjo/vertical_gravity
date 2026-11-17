"""Fig. 1: the baryonic template (Imig et al. 2025 stars with the gas and bulge of Wang et al.
2026) on the axisymmetric grid, face-on with the spiral arms of Reid et al. (2019) and in the
meridional plane (about 1 min).

Usage
-----
  python scripts/fig1.py          # figs/fig1_baryonic_density_spiral_tracers.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.baryonic import bulge_density, gas_density, imig_stellar_density  # noqa: E402
from vgrav.figures import plot_fig1  # noqa: E402
from vgrav.parameters import value  # noqa: E402
from vgrav.solver import make_grid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dpi", type=int, default=260)
    args = parser.parse_args()
    g = value("grid.cylindrical")
    grid = make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    rho = imig_stellar_density(grid) + gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ)
    out = ROOT / "figs" / "fig1_baryonic_density_spiral_tracers.png"
    out.parent.mkdir(exist_ok=True)
    plot_fig1(grid, rho, out, dpi=args.dpi)
    print(f"Written {out}")


if __name__ == "__main__":
    main()
