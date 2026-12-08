"""Pointwise field of f(R) gravity and its vertical potential, at the fits of the realisations
of outputs/ensembles/all/<ensemble>/fits.csv (paper, App. B, Vertical potential of the algebraic
prescriptions).

Prints, for the first diagnostics.fr_pointwise_draws realisations of each ensemble of
diagnostics.fr_pointwise_ensembles (disc fixed, full radial vector):
  the largest |integral of the extra field around the closed paths| at the radii of the vertical data;
  the range of the change of -2 ln L when the vertical potential of the fit, nu(R) Phi_N,z with nu
  in the mid-plane, is replaced by that of the pointwise field, (a) integrated along z at fixed R
  and (b) from its conservative part.

Method. The extra field of the pointwise prescription is a = (nu(|g_N|/a0) - 1) g_N, with g_N the
Newtonian field of the realisation and nu of vgrav.models.nu_fr at the fitted delta_sc and x_c.
It is evaluated on the nodes of each rectangle of diagnostics.fr_pointwise_regions
(spacing diagnostics.fr_pointwise_step). Closed paths: squares of diagnostics.fr_loop. Conservative
part: chi minimising the integral of |a - grad chi|^2 R dR dz over the rectangle (finite volumes,
n.(a - grad chi) = 0 on its edges); its vertical potential is -(chi(R, z) - chi(R, 0)). The rotation
curve is that of the fit. Settings of the diagnostics are read from data/parameters.json (section diagnostics).

Output: outputs/fr_pointwise_field.csv (one row per ensemble, realisation and rectangle).

Usage
-----
  python scripts/fr_pointwise_field.py --workers 2 > outputs/fr_pointwise_field.txt   (about 2 min with 2 workers)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.likelihood import minus_two_ln_l  # noqa: E402
from vgrav.models import nu_fr  # noqa: E402
from vgrav.observations import radial_variant_arrays, vertical_arrays  # noqa: E402
from vgrav.parameters import a0, value  # noqa: E402
from vgrav.realisations import analysis_grid, fitted, load_ensemble, newtonian_potential  # noqa: E402
from vgrav.solver import axisymmetric_operator, gradients, interp2  # noqa: E402

OUT = ROOT / "outputs" / "fr_pointwise_field.csv"
STATE: dict = {}



def conservative_part(r_nodes, z_nodes, a_r, a_z):
    """chi on the nodes minimising int |a - grad chi|^2 R dR dz (finite volumes, natural boundary)."""
    nr, nz = a_r.shape
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    b = np.zeros(nr * nz)
    hr, hz = r_nodes[1] - r_nodes[0], z_nodes[1] - z_nodes[0]
    for i in range(nr - 1):          # faces normal to R
        rf = 0.5 * (r_nodes[i] + r_nodes[i + 1])
        w = np.full(nz, rf * hz / hr)
        p, q = idx[i, :], idx[i + 1, :]
        flux = rf * hz * 0.5 * (a_r[i, :] + a_r[i + 1, :])
        rows += [p, q, p, q]
        cols += [p, q, q, p]
        vals += [-w, -w, w, w]
        b[p] += flux
        b[q] -= flux
    for j in range(nz - 1):          # faces normal to z
        w = r_nodes * hr / hz
        p, q = idx[:, j], idx[:, j + 1]
        flux = r_nodes * hr * 0.5 * (a_z[:, j] + a_z[:, j + 1])
        rows += [p, q, p, q]
        cols += [p, q, q, p]
        vals += [-w, -w, w, w]
        b[p] += flux
        b[q] -= flux
    mat = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr * nz, nr * nz))
    mat = mat + sp.csr_matrix(([1.0], ([0], [0])), shape=mat.shape)   # fixes the free constant of chi
    return spsolve(mat.tocsc(), b).reshape(nr, nz)


def vertical_path(z_nodes, a_z):
    """-int_0^z a_z dz' along every column of nodes."""
    steps = 0.5 * (a_z[:, 1:] + a_z[:, :-1]) * np.diff(z_nodes)
    return -np.concatenate([np.zeros((a_z.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)


def loop_integrals(r_nodes, z_nodes, a_r, a_z, radii):
    """Integral of a around (R, 0) -> (R, h) -> (R + h, h) -> (R + h, 0) -> (R, 0), h = fr_loop side."""
    loop = value("diagnostics.fr_loop")
    h, n = float(loop["side"]), int(loop["nodes"])
    f_r = RegularGridInterpolator((r_nodes, z_nodes), a_r)
    f_z = RegularGridInterpolator((r_nodes, z_nodes), a_z)
    zs = np.linspace(0.0, h, n)

    def trapezoid(y, x):
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))

    out = []
    for r0 in radii:
        rs = np.linspace(r0, r0 + h, n)
        out.append(trapezoid(f_z(np.column_stack([np.full(n, r0), zs])), zs)
                   + trapezoid(f_r(np.column_stack([rs, np.full(n, h)])), rs)
                   - trapezoid(f_z(np.column_stack([np.full(n, r0 + h), zs])), zs)
                   - trapezoid(f_r(np.column_stack([rs, np.zeros(n)])), rs))
    return np.array(out)


def pointwise_draw(task):
    name, i = task
    ens = STATE["ensembles"][name]
    grid = ens.grid
    if "poisson" not in STATE:   # factorised once per process
        STATE["poisson"] = axisymmetric_operator(grid)
    rv, zv = STATE["vertical"][:2]
    r = ens.r_grid
    d_r, d_z = gradients(grid, newtonian_potential(grid, ens.density(i), STATE["poisson"]))
    v_n, vc_p, phi_n = ens.v_n[i], ens.vc_poisson[i], ens.phi_n[i]
    params, m2_fit = STATE["fits"][name][i + 1]
    delta, x_c = params["delta_sc"], params["x_c"]

    def m2(vc, phi):
        return float(minus_two_ln_l(vc, r, phi, STATE["radial"], STATE["vertical"])[0])

    vc = np.sqrt(np.maximum(nu_fr(v_n ** 2 / np.maximum(r, 1e-8) / a0(), delta, x_c) * v_n ** 2, 0.0))
    nu_plane = nu_fr(vc_p ** 2 / np.maximum(r, 1e-8) / a0(), delta, x_c)
    m2_mid_plane = m2(vc, np.interp(rv, r, nu_plane) * phi_n)
    step = float(value("diagnostics.fr_pointwise_step"))
    rows = []
    for region, (r_lo, r_hi, z_lo, z_hi) in value("diagnostics.fr_pointwise_regions").items():
        r_nodes, z_nodes = np.arange(r_lo, r_hi + 1e-9, step), np.arange(z_lo, z_hi + 1e-9, step)
        rr, zz = np.meshgrid(r_nodes, z_nodes, indexing="ij")
        g_r, g_z = -interp2(grid, d_r, rr.ravel(), zz.ravel()), -interp2(grid, d_z, rr.ravel(), zz.ravel())
        extra = nu_fr(np.hypot(g_r, g_z) / a0(), delta, x_c) - 1.0
        a_r, a_z = (extra * g_r).reshape(rr.shape), (extra * g_z).reshape(rr.shape)
        chi = conservative_part(r_nodes, z_nodes, a_r, a_z)

        def at_data(f):
            return RegularGridInterpolator((r_nodes, z_nodes), f)(np.column_stack([rv, zv]))

        m2_path = m2(vc, phi_n + at_data(vertical_path(z_nodes, a_z)))
        m2_projection = m2(vc, phi_n + at_data(-(chi - chi[:, :1])))
        loops = loop_integrals(r_nodes, z_nodes, a_r, a_z, np.unique(rv))
        rows.append([name, i + 1, region, m2_fit, m2_mid_plane, m2_path, m2_projection, float(np.max(np.abs(loops)))])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    t0 = time.time()
    names = value("diagnostics.fr_pointwise_ensembles")
    n_draws = int(value("diagnostics.fr_pointwise_draws"))
    grid = analysis_grid()
    STATE.update(ensembles={n: load_ensemble(n, grid, n_draws) for n in names},
                 fits={n: fitted(n, "fr_bounded") for n in names},
                 vertical=vertical_arrays(), radial=radial_variant_arrays("all"))
    tasks = [(n, i) for n in names for i in range(n_draws)]
    pool = get_context("fork").Pool(args.workers) if args.workers > 1 else None
    rows = [r for rs in (pool.imap if pool else map)(pointwise_draw, tasks) for r in rs]
    if pool:
        pool.close()

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["ensemble", "draw", "region", "m2lnL_fit", "m2lnL_mid_plane_nu", "m2lnL_pointwise_path",
                    "m2lnL_pointwise_conservative", "max_abs_loop_kms2"])
        for r in rows:
            w.writerow(r[:3] + [f"{v:.3f}" for v in r[3:]])

    table = np.array([r[3:] for r in rows], dtype=float)
    d_path, d_proj = table[:, 2] - table[:, 1], table[:, 3] - table[:, 1]
    print(f"f(R) gravity, ensembles {', '.join(map(str, names))}, first {n_draws} realisations of each, "
          f"disc fixed, full radial vector")
    print(f"largest |-2 ln L with nu in the mid-plane - -2 ln L of the fit|: {np.max(np.abs(table[:, 1] - table[:, 0])):.3f}")
    for name in names:
        sel = np.array([r[0] == name for r in rows])
        print(f"ensemble {name}: largest |integral around the closed paths| {table[sel, 4].max():.3f} km^2 s^-2; "
              f"change of -2 ln L, pointwise field integrated along z {d_path[sel].min():+.2f} to {d_path[sel].max():+.2f}, "
              f"its conservative part {d_proj[sel].min():+.2f} to {d_proj[sel].max():+.2f}")
    both = np.concatenate([d_path, d_proj])
    print(f"all: largest |integral around the closed paths| {table[:, 4].max():.3f} km^2 s^-2; "
          f"change of -2 ln L with the pointwise field {both.min():+.2f} to {both.max():+.2f}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
