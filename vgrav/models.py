"""Gravity models; units are kpc, km/s and Msun throughout.

Each model gives the circular speed v_c(R) in the plane and the vertical potential
difference Phi(R, z) - Phi(R, 0) at the points of the vertical data, from the baryonic
(Newtonian) quantities:

  QUMOND           Poisson equation with the phantom density (predict_qumond)
  STVG             weak-field limit of Moffat & Rahvar (2013) solved on the grid (stvg_grid_kernel)
  refracted        nabla.[eps(rho) nabla phi] = 4 pi G rho (Cesare et al. 2020), nested grids
                   (predict_refracted_gravity)
  f(R)             nu = 1 + delta_sc exp(-x / x_c), x = g_N / a0 (nu_fr)
  VEG              apparent dark matter of Verlinde (2016, Eq. 7.40), added as a spherical halo
  CDM              NFW and Einasto haloes parametrised by the local dark-matter density
  HMG              s-HMG: radial and vertical fields of hmg_radial and hmg_vertical;
                   sr_h-HMG: hmg_rh_radial and hmg_rh_vertical;
                   s/r_h-HMG: hmg_radial and hmg_rh_vertical

Numbers that are not universal constants are read from data/parameters.json.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from vgrav._constants import C_KMS, G, GEV_CM3_TO_MSUN_KPC3, KPC_CM, MSUN_G
from vgrav.parameters import a0, r_sun, t0, value


# ── MOND interpolation functions ──────────────────────────────────────────────

def nu_mond(x: np.ndarray, kind: str) -> np.ndarray:
    """QUMOND nu(x), x = |g_N| / a0: 'simple', 'standard' or 'mls' (McGaugh, Lelli & Schombert 2016)."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    if kind == "simple":
        return 0.5 + np.sqrt(0.25 + 1.0 / x)
    if kind == "standard":
        return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (x * x)))
    if kind == "mls":
        return 1.0 / (1.0 - np.exp(-np.sqrt(x)))
    raise ValueError(f"unknown interpolation function {kind!r}")


# ── HMG ───────────────────────────────────────────────────────────────────────
# Projective angles of a uniform background (pi/3) and of the centre (pi/2) are part of
# the definition of the model (Monjo 2023).

def hmg_angular_q_from_x(x: np.ndarray) -> np.ndarray:
    """cos(gamma)/gamma of the projective angle gamma for the speed ratio x."""
    phi_u, phi_cen = math.pi / 3.0, math.pi / 2.0
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    delta = np.abs(x * x - 1.0) / (x * x + 1.0)
    s2 = math.sin(phi_u) ** 2 + (math.sin(phi_cen) ** 2 - math.sin(phi_u) ** 2) * delta
    gamma = np.arcsin(np.sqrt(np.clip(s2, 0.0, 1.0)))
    return np.cos(gamma) / gamma


def epsilon_from_s(v2_n: np.ndarray, radius: np.ndarray, s: float) -> np.ndarray:
    """Vicinity ratio: eps^2 = 2 v_N^2 / (s^3 v_H^2) + 1/6, v_H = r / t0."""
    v_h = np.asarray(radius, dtype=float) / t0()
    return np.sqrt(2.0 * np.asarray(v2_n, dtype=float) / (s ** 3 * v_h * v_h) + 1.0 / 6.0)


def hmg_radial(v2_n: np.ndarray, radius: np.ndarray, s: float) -> np.ndarray:
    """s-HMG circular speed: v_c^2 = sqrt(1 + a_s / g_N) v_N^2, a_s = (2c/t0) cos(gamma)/gamma."""
    v2_n = np.asarray(v2_n, dtype=float)
    radius = np.asarray(radius, dtype=float)
    g_n = np.maximum(v2_n / np.maximum(radius, 1e-12), 1e-12)
    v_h = radius / t0()
    x = np.sqrt(2.0 * np.maximum(v2_n, 1e-12)) / (epsilon_from_s(v2_n, radius, s) * v_h)
    extra = 2.0 * C_KMS / t0() * hmg_angular_q_from_x(x)
    return np.sqrt(np.maximum(np.sqrt(1.0 + extra / g_n) * v2_n, 0.0))


def integrate_delta_force(delta_k: np.ndarray, rv: np.ndarray, zv: np.ndarray) -> np.ndarray:
    """Integral over z, from 0 to each point, of an extra vertical force (trapezoidal rule)."""
    out = np.zeros_like(delta_k)
    for radius in sorted(set(rv)):
        idx = np.where(np.abs(rv - radius) < 1e-8)[0]
        order = idx[np.argsort(zv[idx])]
        z, dk = zv[order], delta_k[order]
        starts_at_zero = len(z) and z[0] <= 1e-12
        z0, dk0 = (z, dk) if starts_at_zero else (np.r_[0.0, z], np.r_[0.0, dk])
        cumulative = np.zeros_like(z0)
        for i in range(1, len(z0)):
            cumulative[i] = cumulative[i - 1] + 0.5 * (dk0[i] + dk0[i - 1]) * (z0[i] - z0[i - 1])
        out[order] = cumulative if starts_at_zero else cumulative[1:]
    return out


def hmg_vertical(rv, zv, v2_n_vert, phi_n, s: float) -> np.ndarray:
    """s-HMG vertical potential: spatial projection of the HMG correction a_s(r) z / r."""
    from vgrav.likelihood import vertical_force_from_phi

    rv, zv = np.asarray(rv, dtype=float), np.asarray(zv, dtype=float)
    r = np.sqrt(rv * rv + zv * zv)
    k_z_n = vertical_force_from_phi(phi_n, rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(rv, 1e-9), 1e-12)
    v2_space = np.maximum(r * np.sqrt(g_r_n * g_r_n + k_z_n * k_z_n), 1e-12)
    x_z = np.sqrt(2.0 * v2_space) / (epsilon_from_s(v2_space, r, s) * (r / t0()))
    extra_space = C_KMS / t0() * hmg_angular_q_from_x(x_z)
    return phi_n + integrate_delta_force(extra_space * zv / np.maximum(r, 1e-12), rv, zv)


def _hmg_gamma0(q: np.ndarray) -> np.ndarray:
    """gamma/cos(gamma) with gamma = arcsin(sqrt(3/4 + q/4))."""
    q = np.clip(np.asarray(q, dtype=float), 0.0, 1.0 - 1e-9)
    phi = np.arcsin(np.sqrt(np.clip(0.75 + 0.25 * q, 0.0, 1.0)))
    return phi / np.maximum(np.cos(phi), 1e-12)


def _hmg_eps_sq(v2_n_at_rsc: np.ndarray, rsc: np.ndarray) -> np.ndarray:
    rsc = np.maximum(np.asarray(rsc, dtype=float), 1e-9)
    return 1.0 / 6.0 + 2.0 * np.asarray(v2_n_at_rsc, dtype=float) * t0() ** 2 / rsc ** 2


def _clipped_radius(r: np.ndarray, r_h: float) -> np.ndarray:
    """r_c(r): r clipped to [hmg_rc_min, r_h]."""
    return np.clip(r, value("models.hmg_rc_min"), float(r_h))


def hmg_rh_radial(v2_n_rad, radius, v2_n_func: Callable, s: float, r_h: float) -> np.ndarray:
    """sr_h-HMG circular speed: g = sqrt(g_N^2 + 2 g_N (c/t0) / gamma0(q)), vicinity at s r_c(r)."""
    radius = np.asarray(radius, dtype=float)
    v2_n_rad = np.asarray(v2_n_rad, dtype=float)
    rsc = s * _clipped_radius(radius, r_h)
    eps_sq = _hmg_eps_sq(v2_n_func(rsc), rsc)
    g_n = np.maximum(v2_n_rad / np.maximum(radius, 1e-9), 1e-12)
    ve2 = 2.0 * v2_n_rad
    vh2 = (radius / t0()) ** 2
    q = np.abs(ve2 - vh2 * eps_sq) / np.maximum(vh2 * eps_sq + ve2, 1e-12)
    g_model = np.sqrt(np.maximum(g_n ** 2 + 2.0 * g_n * C_KMS / t0() / _hmg_gamma0(q), 0.0))
    return np.sqrt(np.maximum(g_model * radius, 0.0))


def hmg_rh_vertical(rv, zv, v2_n_vert, phi_n, v2_n_func: Callable, s: float, r_h: float) -> np.ndarray:
    """Vertical potential of sr_h- and s/r_h-HMG: the extra field (g_model - g_N) z / r integrated over z."""
    from vgrav.likelihood import vertical_force_from_phi

    rv, zv = np.asarray(rv, dtype=float), np.asarray(zv, dtype=float)
    r3d = np.sqrt(rv * rv + zv * zv)
    rsc = s * _clipped_radius(r3d, r_h)
    eps_sq = _hmg_eps_sq(v2_n_func(rsc), rsc)
    k_z_n = vertical_force_from_phi(phi_n, rv, zv)
    g_r_n = np.maximum(v2_n_vert / np.maximum(rv, 1e-9), 1e-12)
    g_n_3d = np.sqrt(g_r_n ** 2 + k_z_n ** 2)
    ve2 = 2.0 * g_n_3d * np.maximum(r3d, 1e-9)
    vh2 = (r3d / t0()) ** 2
    q = np.abs(ve2 - vh2 * eps_sq) / np.maximum(vh2 * eps_sq + ve2, 1e-12)
    g_3d_model = np.sqrt(np.maximum(g_n_3d ** 2 + 2.0 * g_n_3d * C_KMS / t0() / _hmg_gamma0(q), 0.0))
    delta_k = (g_3d_model - g_n_3d) * zv / np.maximum(r3d, 1e-12)
    return phi_n + integrate_delta_force(delta_k, rv, zv)


# ── f(R) gravity ──────────────────────────────────────────────────────────────

def nu_fr(x: np.ndarray, delta: float, xc: float) -> np.ndarray:
    """nu(x) = 1 + delta_sc exp(-x / x_c), x = |g_N| / a0."""
    return 1.0 + delta * np.exp(-np.asarray(x, dtype=float) / xc)


# ── CDM haloes ────────────────────────────────────────────────────────────────

def nfw_density_from_local(log10_rho_sun_gev: float, log10_rs: float) -> tuple[float, float]:
    """NFW (rho_s, r_s) from the local dark-matter density [GeV cm^-3] and the scale radius [kpc]."""
    rs = 10.0 ** log10_rs
    x = r_sun() / rs
    return 10.0 ** log10_rho_sun_gev * GEV_CM3_TO_MSUN_KPC3 * x * (1.0 + x) ** 2, rs


def nfw_mass(r: np.ndarray, rho_s: float, rs: float) -> np.ndarray:
    x = np.maximum(np.asarray(r, dtype=float) / rs, 1e-10)
    return 4.0 * math.pi * rho_s * rs ** 3 * (np.log1p(x) - x / (1.0 + x))


def einasto_density_from_local(log10_rho_sun_gev: float, log10_rs: float, alpha: float) -> tuple[float, float, float]:
    rs = 10.0 ** log10_rs
    rho_sun = 10.0 ** log10_rho_sun_gev * GEV_CM3_TO_MSUN_KPC3
    return rho_sun / math.exp(-(2.0 / alpha) * ((r_sun() / rs) ** alpha - 1.0)), rs, alpha


def einasto_mass(r_eval: np.ndarray, rho_s: float, rs: float, alpha: float) -> np.ndarray:
    """Enclosed mass by trapezoidal integration (quadrature.einasto_mass)."""
    q = value("quadrature.einasto_mass")
    rmax = max(float(np.max(r_eval)) * q["margin"], q["r_min_extent"])
    r = np.linspace(0.0, rmax, int(q["points"]))
    rr = np.maximum(r, 1e-8)
    rho = rho_s * np.exp(-(2.0 / alpha) * ((rr / rs) ** alpha - 1.0))
    shell = 4.0 * math.pi * rr * rr * rho
    cum = np.zeros_like(r)
    cum[1:] = np.cumsum(0.5 * (shell[:-1] + shell[1:]) * np.diff(r))
    return np.interp(r_eval, r, cum)


def spherical_vc_and_phi(Rrot, Rv, zv, mass_func: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Circular speed on Rrot and Phi(R, z) - Phi(R, 0) at (Rv, zv) of a spherical mass M(<r)."""
    vc = np.sqrt(np.maximum(G * mass_func(np.asarray(Rrot, dtype=float)) / np.maximum(Rrot, 1e-8), 0.0))
    n_phi = int(value("quadrature.spherical_potential")["points"])
    phi = []
    for R, z in zip(Rv, zv):
        r0, r1 = abs(float(R)), math.hypot(float(R), float(z))
        if r1 <= r0:
            phi.append(0.0)
            continue
        rr = np.linspace(r0, r1, n_phi)
        phi.append(float(np.trapezoid(G * mass_func(rr) / np.maximum(rr, 1e-8) ** 2, rr)))
    return vc, np.array(phi)


# ── STVG solved on the grid ───────────────────────────────────────────────────

def stvg_grid_kernel(cyl_grid, rho, mu: float, Rrot, Rv, zv, phi_n_grid=None, yukawa_solve=None):
    """STVG correction per unit alpha from the density of the Newtonian potential.

    In the weak-field limit of STVG (Moffat & Rahvar 2013) a point mass m has
        Phi = -G m [1 + alpha - alpha exp(-mu r)] / r = (1 + alpha) Phi_N - alpha Phi_Y,
    where nabla^2 Phi_N = 4 pi G rho and (nabla^2 - mu^2) Phi_Y = 4 pi G rho. Hence
    Phi_STVG = Phi_N + alpha D with D = Phi_N - Phi_Y, and v_c^2 = v_N^2 + alpha R dD/dR.
    Both potentials are solved on the same grid.

    Returns R dD/dR at z = 0 on Rrot (beyond the grid, the value for the enclosed mass,
    G M [1 - exp(-mu R)(1 + mu R)] / R) and D(R, z) - D(R, 0) at (Rv, zv).
    """
    from vgrav.solver import (axisymmetric_operator, blend_outer, gradients, interp2, monopole_boundary,
                              phi_difference, yukawa_boundary)

    rho = np.asarray(rho, dtype=float)
    mass = float(np.sum(rho * 2.0 * math.pi * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
    src = 4.0 * math.pi * G * rho
    if phi_n_grid is None:
        phi_n_grid = axisymmetric_operator(cyl_grid)(src, monopole_boundary(cyl_grid, mass))
    if yukawa_solve is None:
        yukawa_solve = axisymmetric_operator(cyl_grid, mu=mu)
    d = phi_n_grid - yukawa_solve(src, yukawa_boundary(cyl_grid, mass, mu))
    d_r, _ = gradients(cyl_grid, d)
    Rrot = np.asarray(Rrot, dtype=float)
    inside = np.minimum(Rrot, cyl_grid.R[-1])
    dv2_in = Rrot * interp2(cyl_grid, d_r, inside, np.zeros_like(inside))
    r_safe = np.maximum(Rrot, 1e-8)
    dv2_out = G * mass * (1.0 - np.exp(-mu * r_safe) * (1.0 + mu * r_safe)) / r_safe
    return blend_outer(Rrot, dv2_in, dv2_out, *value("grid.newtonian_blend")), phi_difference(cyl_grid, d, Rv, zv)


# ── Refracted gravity ─────────────────────────────────────────────────────────

def refracted_gravity_permittivity(rho, eps0: float, Q: float, log10_rho_c: float) -> np.ndarray:
    """eps(rho) = eps0 + (1 - eps0) {tanh[ln (rho/rho_c)^Q] + 1} / 2 (Cesare et al. 2020, Eq. 5),
    rho_c in g cm^-3. tanh(Q ln x) is evaluated as (x^2Q - 1)/(x^2Q + 1), finite at rho = 0."""
    x = np.maximum(np.asarray(rho, dtype=float), 0.0) * (MSUN_G / KPC_CM ** 3) / 10.0 ** log10_rho_c
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        log_x2q = 2.0 * Q * np.log(np.where(x > 0.0, x, 1.0))
        t = np.where(x > 0.0, np.tanh(0.5 * np.clip(log_x2q, -700.0, 700.0)), -1.0)
    return eps0 + (1.0 - eps0) * 0.5 * (t + 1.0)


def predict_refracted_gravity(cyl_grid, rho, Rrot, Rv, zv, eps0: float, Q: float, log10_rho_c: float):
    """Solve nabla.[eps(rho) nabla phi] = 4 pi G rho on two nested grids.

    The outer grid (data/parameters.json, grid.refracted_outer_grid) carries the far
    field of an isolated system, phi = -G M / (eps0 r): outside the matter eps = eps0 and
    phi is harmonic. Its density is the mass of the inner grid binned into its cells and
    its eps is that of the inner grid where they overlap (eps0 elsewhere). The outer
    solution gives the boundary values of the inner grid, on which the equation is solved
    at full resolution. v_c comes from the inner grid, then from the outer grid, then from
    the far field, blended over the radii of grid.refracted_blend_*.

    Returns v_c on Rrot [km/s] and phi(R, z) - phi(R, 0) at (Rv, zv) [(km/s)^2].
    """
    from scipy.interpolate import RegularGridInterpolator
    from vgrav.solver import CylGrid, axisymmetric_operator, blend_outer, gradients, interp2, phi_difference

    outer_extent = value("grid.refracted_outer_grid")["extent"]
    outer_step = value("grid.refracted_outer_grid")["step"]
    rho = np.asarray(rho, dtype=float)
    mass = float(np.sum(rho * 2.0 * math.pi * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz))
    eps = refracted_gravity_permittivity(rho, eps0, Q, log10_rho_c)

    def far_field(r):
        r = np.maximum(r, 1e-6)
        return -G * mass / (eps0 * r), G * mass / (eps0 * r)

    n_r = int(round(outer_extent / outer_step))
    outer = CylGrid(R=np.linspace(0.0, outer_extent, n_r + 1), z=np.linspace(-outer_extent, outer_extent, 2 * n_r + 1))
    r_edges = np.concatenate(([0.0], outer.R[:-1] + 0.5 * outer_step, [outer_extent + 0.5 * outer_step]))
    z_edges = np.concatenate(([outer.z[0] - 0.5 * outer_step], outer.z[:-1] + 0.5 * outer_step,
                              [outer.z[-1] + 0.5 * outer_step]))
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")
    m_cells = (rho * 2.0 * math.pi * RR * cyl_grid.dR * cyl_grid.dz).ravel()
    m_outer, _, _ = np.histogram2d(RR.ravel(), ZZ.ravel(), bins=[r_edges, z_edges], weights=m_cells)
    vol = (math.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2))[:, None] * np.diff(z_edges)[None, :]
    eps_interp = RegularGridInterpolator((cyl_grid.R, cyl_grid.z), eps, bounds_error=False, fill_value=eps0)
    ORR, OZZ = np.meshgrid(outer.R, outer.z, indexing="ij")
    eps_outer = eps_interp(np.column_stack([ORR.ravel(), OZZ.ravel()])).reshape(ORR.shape)
    phi_bound_outer, _ = far_field(np.sqrt(ORR ** 2 + OZZ ** 2))
    rho_outer = m_outer / vol
    phi_outer = axisymmetric_operator(outer, eps=eps_outer)(4.0 * math.pi * G * rho_outer, phi_bound_outer)

    phi_interp = RegularGridInterpolator((outer.R, outer.z), phi_outer)
    bvals = phi_interp(np.column_stack([RR.ravel(), ZZ.ravel()])).reshape(RR.shape)
    phi = axisymmetric_operator(cyl_grid, eps=eps)(4.0 * math.pi * G * rho, bvals)

    Rrot = np.asarray(Rrot, dtype=float)
    d_r, _ = gradients(cyl_grid, phi)
    inside = np.minimum(Rrot, cyl_grid.R[-1])
    v2_in = Rrot * interp2(cyl_grid, d_r, inside, np.zeros_like(inside))
    d_r_out, _ = gradients(outer, phi_outer)
    f_lo, f_hi = value("grid.refracted_blend_far")
    v2_mid_out = Rrot * np.interp(np.minimum(Rrot, f_hi * outer_extent), outer.R, d_r_out[:, n_r])
    _, v2_far = far_field(Rrot)
    v2_outer = blend_outer(Rrot, v2_mid_out, v2_far, f_lo * outer_extent, f_hi * outer_extent)
    v2 = blend_outer(Rrot, v2_in, v2_outer, *value("grid.refracted_blend_inner"))
    return np.sqrt(np.maximum(v2, 0.0)), phi_difference(cyl_grid, phi, Rv, zv)


# ── QUMOND solved on the grid ─────────────────────────────────────────────────

def _mond_monopole_boundary(cyl_grid, mass: float, kind: str) -> np.ndarray:
    """Boundary potential of the QUMOND field of the enclosed mass, integrated in r."""
    RR, ZZ = np.meshgrid(cyl_grid.R, cyl_grid.z, indexing="ij")
    r_eval = np.maximum(np.sqrt(RR * RR + ZZ * ZZ), 1e-5)
    q = value("quadrature.qumond_boundary")
    r_grid = np.geomspace(1e-5, float(np.max(r_eval)) * q["margin"], int(q["points"]))
    g_n = G * mass / np.maximum(r_grid * r_grid, 1e-12)
    g_mond = nu_mond(g_n / a0(), kind) * g_n
    primitive = np.zeros_like(r_grid)
    primitive[1:] = np.cumsum(0.5 * (g_mond[:-1] + g_mond[1:]) * np.diff(r_grid))
    return np.interp(r_eval, r_grid, primitive)


def predict_qumond(cyl_grid, rho, boundary_n, Rrot, Rv, zv, kind: str, poisson=None):
    """QUMOND: Newtonian potential, phantom density div[(nu - 1) grad Phi_N], second Poisson solve.

    poisson: factorised operator of vgrav.solver.axisymmetric_operator(cyl_grid), same
    discretisation as solve_axisymmetric (used if None). Beyond the radii grid.qumond_blend
    the circular speed tends linearly to the spherical QUMOND speed of the enclosed mass.
    Returns v_c on Rrot and Phi(R, z) - Phi(R, 0) at (Rv, zv).
    """
    from vgrav.solver import cylindrical_divergence, gradients, interp2, solve_axisymmetric

    def solve_axisymmetric_(grid, rhs, boundary):
        return poisson(rhs, boundary) if poisson is not None else solve_axisymmetric(grid, rhs, boundary)

    phi_n = solve_axisymmetric_(cyl_grid, 4.0 * math.pi * G * rho, boundary_n)
    dR, dz = gradients(cyl_grid, phi_n)
    nu = nu_mond(np.sqrt(dR ** 2 + dz ** 2) / a0(), kind)
    phantom_div = cylindrical_divergence(cyl_grid, (nu - 1.0) * dR, (nu - 1.0) * dz)
    mass = float(np.sum(rho * (2.0 * math.pi * cyl_grid.R[:, None] * cyl_grid.dR * cyl_grid.dz)))
    phi_q = solve_axisymmetric_(cyl_grid, 4.0 * math.pi * G * rho + phantom_div,
                                _mond_monopole_boundary(cyl_grid, mass, kind))
    dphiq_dR, _ = gradients(cyl_grid, phi_q)
    Rrot, Rv, zv = (np.asarray(a, dtype=float) for a in (Rrot, Rv, zv))
    vc_inner = np.sqrt(np.maximum(Rrot * interp2(cyl_grid, dphiq_dR, Rrot, np.zeros_like(Rrot)), 0.0))
    g_n = G * mass / np.maximum(Rrot * Rrot, 1e-30)
    vc_outer = np.sqrt(np.maximum(Rrot * nu_mond(g_n / a0(), kind) * g_n, 0.0))
    r_start, r_end = value("grid.qumond_blend")
    vc = vc_inner.copy()
    mid = (Rrot > r_start) & (Rrot < r_end)
    t = (Rrot[mid] - r_start) / (r_end - r_start)
    vc[mid] = (1.0 - t) * vc_inner[mid] + t * vc_outer[mid]
    vc[Rrot >= r_end] = vc_outer[Rrot >= r_end]
    return vc, interp2(cyl_grid, phi_q, Rv, zv) - interp2(cyl_grid, phi_q, Rv, np.zeros_like(Rv))
