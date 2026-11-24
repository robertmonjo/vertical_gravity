"""s/ell-HMG: rotation curve of s-HMG and a vertical field whose vicinity is the sphere of
radius ell centred on each point (paper, App. B, Hyperconical modified gravity).

    eps^2(R, z) = rho_ell(R, z) / (s^3 rho_vac) + 1/6,      rho_vac = 3 / (8 pi G t0^2),
    rho_ell(R, z) = M_b(sphere of radius ell centred on (R, z)) / (4 pi ell^3 / 3).

For a uniform sphere, with rho_ell replaced by the mean density within r, eps^2 is that of
s-HMG (vgrav.models.epsilon_from_s). The extra vertical force (c/t0) q(x) z/r, with
x = sqrt(2 v^2) / (eps r / t0) and v^2 = r |grad Phi_N(R, z)|, is integrated from z = 0 on
vertical nodes of each radius of the vertical data (quadrature.hmg_ell_vicinity); g_N comes
from the Poisson solution of the baryonic density on the grid of the analysis. The sphere
mean is exact on the grid: each ring (R', z') contributes its mass times the fraction of its
circumference inside the sphere.

The same functions give s-HMG with the same vertical integration (vertical_potential with
x_published), which reproduces vgrav.models.hmg_vertical.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from vgrav._constants import C_KMS, G
from vgrav.models import epsilon_from_s, hmg_angular_q_from_x
from vgrav.parameters import t0, value
from vgrav.solver import gradients, interp2, monopole_boundary


def log_ell_nodes() -> np.ndarray:
    lo, hi = value("models.hmg_ell_bounds")
    return np.linspace(math.log10(lo), math.log10(hi), int(value("quadrature.hmg_ell_vicinity")["ell_nodes"]))


def rho_vac() -> float:
    """Background density of HMG, 3 / (8 pi G t0^2) [Msun kpc^-3]."""
    return 3.0 / (8.0 * math.pi * G * t0() ** 2)


def fine_nodes(rv: np.ndarray, zv: np.ndarray):
    """(radii, R, z) of the vertical integration: nodes from z = 0 to the highest point of each radius."""
    n = int(value("quadrature.hmg_ell_vicinity")["vertical_nodes"])
    radii = np.unique(rv)
    fr = np.concatenate([np.full(n, r0) for r0 in radii])
    fz = np.concatenate([np.linspace(0.0, zv[rv == r0].max(), n) for r0 in radii])
    return radii, fr, fz


def newtonian_field(grid, rho: np.ndarray, operator, fr: np.ndarray, fz: np.ndarray):
    """(g_R, g_z) of the Poisson solution of rho at the points (fr, fz)."""
    mass = float(np.sum(rho * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
    phi = operator(4.0 * math.pi * G * rho, monopole_boundary(grid, mass))
    d_r, d_z = gradients(grid, phi)
    return interp2(grid, d_r, fr, fz), interp2(grid, d_z, fr, fz)


def sphere_means(grid, rhos, r_pts: np.ndarray, z_pts: np.ndarray) -> np.ndarray:
    """Mean density of each density of rhos within the spheres of radius 10**log_ell_nodes()
    centred on (r_pts, z_pts): array (len(rhos), number of radii, number of points)."""
    log_ell = log_ell_nodes()
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    total = np.sum(rhos, axis=0)
    keep = total > total.max() * float(value("quadrature.hmg_ell_vicinity")["cell_floor"])
    rc, zc = rr[keep], zz[keep]
    weight = 2.0 * math.pi * rr * grid.dR * grid.dz
    mass = np.array([(r * weight)[keep] for r in rhos])
    out = np.empty((len(rhos), len(log_ell), len(r_pts)))
    for j, (r0, z0) in enumerate(zip(np.asarray(r_pts, float), np.asarray(z_pts, float))):
        dz2 = (zc - z0) ** 2
        base = rc ** 2 + max(r0, 1e-6) ** 2
        den = 2.0 * np.maximum(rc, 1e-9) * max(r0, 1e-6)
        for k, ell in enumerate(10.0 ** log_ell):
            a2 = ell * ell - dz2
            frac = np.where(a2 > 0, np.arccos(np.clip((base - a2) / den, -1.0, 1.0)) / math.pi, 0.0)
            out[:, k, j] = mass @ frac / (4.0 / 3.0 * math.pi * ell ** 3)
    return out


def density_at(log_table: np.ndarray, log10_ell: float) -> np.ndarray:
    """Interpolation of a table of ln densities (len(log_ell_nodes()), n), linear in log10 ell."""
    nodes = log_ell_nodes()
    lg = float(np.clip(log10_ell, nodes[0], nodes[-1]))
    j = int(np.clip(np.searchsorted(nodes, lg) - 1, 0, len(nodes) - 2))
    w = (lg - nodes[j]) / (nodes[j + 1] - nodes[j])
    return np.exp((1 - w) * log_table[j] + w * log_table[j + 1])


def x_vicinity(v2: np.ndarray, radius: np.ndarray, rho_v: np.ndarray, s: float) -> np.ndarray:
    eps2 = rho_v / (s ** 3 * rho_vac()) + 1.0 / 6.0
    return np.sqrt(2.0 * np.maximum(v2, 1e-12)) / (np.sqrt(eps2) * np.maximum(radius, 1e-12) / t0())


def x_published(v2: np.ndarray, radius: np.ndarray, s: float) -> np.ndarray:
    return np.sqrt(2.0 * v2) / (epsilon_from_s(v2, radius, s) * radius / t0())


def vertical_potential(phi_n: np.ndarray, x: np.ndarray, nodes, rv: np.ndarray, zv: np.ndarray) -> np.ndarray:
    """Phi_N at the data points plus the integral over z of (c/t0) q(x) z/r on the vertical nodes."""
    radii, fr, fz = nodes
    n = len(fz) // len(radii)
    extra = C_KMS / t0() * hmg_angular_q_from_x(x) * fz / np.maximum(np.hypot(fr, fz), 1e-12)
    out = np.array(phi_n, dtype=float)
    for k, r0 in enumerate(radii):
        z, e = fz[k * n:(k + 1) * n], extra[k * n:(k + 1) * n]
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(z))])
        idx = np.where(rv == r0)[0]
        out[idx] += np.interp(zv[idx], z, cumulative)
    return out


def start_grid() -> tuple[np.ndarray, np.ndarray]:
    """Grid of (log10 s, log10 ell) from which the fits start."""
    step = float(value("optimisers.hmg_ell_start_grid")["step_dex"])
    s_lo, s_hi = (math.log10(v) for v in value("models.hmg_s_bounds"))
    l_lo, l_hi = (math.log10(v) for v in value("models.hmg_ell_bounds"))
    return np.arange(s_lo, s_hi + 1e-9, step), np.arange(l_lo, l_hi + 1e-9, step)


def bounds() -> list[tuple[float, float]]:
    """Bounds of (log10 s, log10 ell)."""
    return [tuple(math.log10(v) for v in value("models.hmg_s_bounds")),
            tuple(math.log10(v) for v in value("models.hmg_ell_bounds"))]


def fit(objective, extra_starts=None, extra_bounds=None):
    """Minimum of objective(p), p = [*extra, log10 s, log10 ell]: for every extra start, the best
    point of the start grid in (log10 s, log10 ell), then Nelder-Mead over all coordinates."""
    log_s, log_l = start_grid()
    grid_pts = [[a, b] for a in log_s for b in log_l]
    extra_starts = extra_starts if extra_starts is not None else [[]]
    full_bounds = list(extra_bounds or []) + bounds()
    best = None
    for e in extra_starts:
        values = np.array([objective(list(e) + g) for g in grid_pts])
        x0 = np.array(list(e) + grid_pts[int(np.argmin(values))], dtype=float)
        res = minimize(objective, x0, method="Nelder-Mead", bounds=full_bounds, options=value("optimisers.Nelder-Mead"))
        x, f = (res.x, float(res.fun)) if res.fun <= values.min() else (x0, float(values.min()))
        if best is None or f < best[1]:
            best = (x, f)
    return best


def to_params(p) -> dict:
    """Named parameters of the last two fitted coordinates (log10 s, log10 ell)."""
    return {"s": 10.0 ** p[-2], "ell": 10.0 ** p[-1]}
