"""Vertical field of the HMG models with the vicinity centred on each point (paper, App. B,
Hyperconical modified gravity): the sphere of radius r_m centred on (R, z). In s/r_m-HMG, r_m is a
fitted constant; in s-HMG, r_m = r; in s/r_m-HMG with r_g = r, r_m = r / s (TIED_RM). The rotation curve
of the three models is that of vgrav.models.hmg_radial.

    eps^2(R, z) = rho_rm(R, z) / (s^3 rho_vac) + 1/6,      rho_vac = 3 / (8 pi G t0^2),
    rho_rm(R, z) = M_b(sphere of radius r_m centred on (R, z)) / (4 pi r_m^3 / 3).

For a uniform sphere, with rho_rm replaced by the mean density within r, eps^2 is that of
s-HMG (vgrav.models.epsilon_from_s). The spatial correction is a_s = (c/t0) q(x), with
x = sqrt(2 v^2) / (eps r / t0) and v^2 = r |grad Phi_N(R, z)|. Each model has two versions, which
differ in the radial correction added to the Newtonian field in the vertical field (correction_grid):
  anisotropic  a_s, the correction of the space-like component a_N + a_s of the centrifugal
               acceleration (a_N = |grad Phi_N|), whose Lorentzian norm with the time-like component
               a_s, a_C = sqrt(a_N (a_N + 2 a_s)), gives the rotation curve;
  isotropic    a_C - a_N (circular_excess), the same function of a_N and a_s as the correction of
               the rotation curve (ISOTROPIC).
The models take the curl-free part of the correction (curl_free_potential). The fits of s/r_m-HMG
start from the extra vertical force, the correction times z/r, integrated from z = 0 on vertical
nodes of each radius of the vertical data (vertical_potential, quadrature.hmg_rm_vicinity). g_N
comes from the Poisson solution of the baryonic density on the grid of the analysis. For r_m of at
least quadrature.hmg_rm_sphere_quadrature.rm_max, the sphere mean sums over the grid: each ring
(R', z') contributes its mass times the fraction of its circumference inside the sphere. Smaller
spheres span few grid rings, and their means are computed by quadrature over finer rings with the
density interpolated bilinearly from the grid (sphere_quadrature).

s-HMG and s/r_m-HMG with r_g = r use the same vertical field with r_m tied to the Galactocentric
radius r of each point (TIED_RM).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from vgrav._constants import C_KMS, G
from vgrav.models import hmg_angular_q_from_x
from vgrav.parameters import t0, value
from vgrav.solver import gradients, interp2, monopole_boundary

# isotropic version of each HMG model, with the vicinity of the anisotropic model it is paired with
ISOTROPIC = {"hmg_s_iso": "hmg_s", "hmg_s_rg_iso": "hmg_s_rg", "hmg_s_rm_iso": "hmg_s_rm"}
# models whose sphere radius r_m is a fitted constant (fit, refine)
FITTED_RM = ("hmg_s_rm", "hmg_s_rm_iso")


def circular_excess(a_n: np.ndarray, a_s: np.ndarray) -> np.ndarray:
    """a_C - a_N, with a_C = sqrt(a_N (a_N + 2 a_s)), written as 2 a_N a_s / (a_C + a_N) to avoid the
    cancellation of the difference."""
    den = np.sqrt(a_n * (a_n + 2.0 * a_s)) + a_n
    return np.where(den > 0, 2.0 * a_n * a_s / np.maximum(den, 1e-300), 0.0)


def log_rm_nodes() -> np.ndarray:
    lo, hi = value("models.hmg_rm_bounds")
    return np.linspace(math.log10(lo), math.log10(hi), int(value("quadrature.hmg_rm_vicinity")["rm_nodes"]))


def rho_vac() -> float:
    """Background density of HMG, 3 / (8 pi G t0^2) [Msun kpc^-3]."""
    return 3.0 / (8.0 * math.pi * G * t0() ** 2)


def fine_nodes(rv: np.ndarray, zv: np.ndarray):
    """(radii, R, z) of the vertical integration: nodes from z = 0 to the highest point of each radius."""
    n = int(value("quadrature.hmg_rm_vicinity")["vertical_nodes"])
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


def dense_cells(rhos) -> np.ndarray:
    """Grid cells whose total density exceeds quadrature.hmg_rm_vicinity.cell_floor times the densest;
    the other cells carry no mass in the sphere means."""
    total = np.sum(rhos, axis=0)
    return total > total.max() * float(value("quadrature.hmg_rm_vicinity")["cell_floor"])


def quadrature_radii() -> np.ndarray:
    """Nodes of log_rm_nodes() whose sphere means are computed by sphere_quadrature."""
    return 10.0 ** log_rm_nodes() < float(value("quadrature.hmg_rm_sphere_quadrature")["rm_max"])


def sphere_quadrature(grid, rhos, r_pts: np.ndarray, z_pts: np.ndarray, radii, chunk: int = 128) -> np.ndarray:
    """Mean density of each density of rhos (dense_cells only) within the spheres of the given radii
    centred on (r_pts, z_pts): array (len(rhos), len(radii), len(r_pts)). Each sphere is covered by
    cells x cells rings in (R, z) (quadrature.hmg_rm_sphere_quadrature) with the density interpolated
    bilinearly from the grid; the mean is the ratio of their mass to their volume inside the sphere."""
    cells = int(value("quadrature.hmg_rm_sphere_quadrature")["cells"])
    keep = dense_cells(rhos)
    rhos = np.array([np.where(keep, r, 0.0) for r in rhos])
    r_pts, z_pts = np.asarray(r_pts, dtype=float), np.asarray(z_pts, dtype=float)
    n_r, n_z = len(grid.R), len(grid.z)
    u = (np.arange(cells) + 0.5) / cells * 2.0 - 1.0
    out = np.empty((len(rhos), len(radii), len(r_pts)))
    for k, r_m in enumerate(radii):
        du = u * r_m
        for a in range(0, len(r_pts), chunk):
            rc, zc = r_pts[a:a + chunk, None, None], z_pts[a:a + chunk, None, None]
            rr, zz = rc + du[None, :, None], zc + du[None, None, :]
            a2 = r_m * r_m - (zz - zc) ** 2
            r0, rp = np.maximum(rc, 1e-6), np.maximum(rr, 1e-9)
            frac = np.where((a2 > 0) & (rr > 0),
                            np.arccos(np.clip((rp ** 2 + r0 ** 2 - a2) / (2.0 * rp * r0), -1.0, 1.0)) / math.pi, 0.0)
            ring = frac * rp
            fi = np.clip((rr - grid.R[0]) / grid.dR, 0.0, n_r - 1.000001)
            fj = np.clip((zz - grid.z[0]) / grid.dz, 0.0, n_z - 1.000001)
            i, j = fi.astype(int), fj.astype(int)
            wr, wz = fi - i, fj - j
            i, j, wr, wz = np.broadcast_arrays(i, j, wr, wz)
            rho = ((1.0 - wr) * (1.0 - wz) * rhos[:, i, j] + wr * (1.0 - wz) * rhos[:, i + 1, j]
                   + (1.0 - wr) * wz * rhos[:, i, j + 1] + wr * wz * rhos[:, i + 1, j + 1])
            out[:, k, a:a + chunk] = np.sum(rho * ring, axis=(2, 3)) / np.maximum(np.sum(ring, axis=(1, 2)), 1e-300)
    return out


def sphere_means(grid, rhos, r_pts: np.ndarray, z_pts: np.ndarray) -> np.ndarray:
    """Mean density of each density of rhos within the spheres of radius 10**log_rm_nodes()
    centred on (r_pts, z_pts): array (len(rhos), number of radii, number of points)."""
    log_rm = log_rm_nodes()
    quad = quadrature_radii()
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    keep = dense_cells(rhos)
    rc, zc = rr[keep], zz[keep]
    weight = 2.0 * math.pi * rr * grid.dR * grid.dz
    mass = np.array([(r * weight)[keep] for r in rhos])
    out = np.empty((len(rhos), len(log_rm), len(r_pts)))
    out[:, quad] = sphere_quadrature(grid, rhos, r_pts, z_pts, 10.0 ** log_rm[quad])
    for j, (r0, z0) in enumerate(zip(np.asarray(r_pts, float), np.asarray(z_pts, float))):
        dz2 = (zc - z0) ** 2
        base = rc ** 2 + max(r0, 1e-6) ** 2
        den = 2.0 * np.maximum(rc, 1e-9) * max(r0, 1e-6)
        for k, r_m in enumerate(10.0 ** log_rm):
            if quad[k]:
                continue
            a2 = r_m * r_m - dz2
            frac = np.where(a2 > 0, np.arccos(np.clip((base - a2) / den, -1.0, 1.0)) / math.pi, 0.0)
            out[:, k, j] = mass @ frac / (4.0 / 3.0 * math.pi * r_m ** 3)
    return out


def density_at(log_table: np.ndarray, log10_r_m: float) -> np.ndarray:
    """Interpolation of a table of ln densities (len(log_rm_nodes()), n), linear in log10 r_m."""
    nodes = log_rm_nodes()
    lg = float(np.clip(log10_r_m, nodes[0], nodes[-1]))
    j = int(np.clip(np.searchsorted(nodes, lg) - 1, 0, len(nodes) - 2))
    w = (lg - nodes[j]) / (nodes[j + 1] - nodes[j])
    return np.exp((1 - w) * log_table[j] + w * log_table[j + 1])


def x_vicinity(v2: np.ndarray, radius: np.ndarray, rho_v: np.ndarray, s: float) -> np.ndarray:
    eps2 = rho_v / (s ** 3 * rho_vac()) + 1.0 / 6.0
    return np.sqrt(2.0 * np.maximum(v2, 1e-12)) / (np.sqrt(eps2) * np.maximum(radius, 1e-12) / t0())


def vertical_potential(phi_n: np.ndarray, x: np.ndarray, nodes, rv: np.ndarray, zv: np.ndarray,
                       a_n: np.ndarray | None = None) -> np.ndarray:
    """Phi_N at the data points plus the integral over z of the correction times z/r on the vertical nodes:
    a_s = (c/t0) q(x) or, given a_n = |grad Phi_N| at the nodes, a_C - a_N (isotropic models)."""
    radii, fr, fz = nodes
    n = len(fz) // len(radii)
    correction = C_KMS / t0() * hmg_angular_q_from_x(x)
    if a_n is not None:
        correction = circular_excess(np.asarray(a_n, dtype=float), correction)
    extra = correction * fz / np.maximum(np.hypot(fr, fz), 1e-12)
    out = np.array(phi_n, dtype=float)
    for k, r0 in enumerate(radii):
        z, e = fz[k * n:(k + 1) * n], extra[k * n:(k + 1) * n]
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(z))])
        idx = np.where(rv == r0)[0]
        out[idx] += np.interp(zv[idx], z, cumulative)
    return out


def start_grid() -> tuple[np.ndarray, np.ndarray]:
    """Grid of (log10 s, log10 r_m) from which the fits of s/r_m-HMG start."""
    step = float(value("optimisers.hmg_rm_start_grid")["step_dex"])
    s_lo, s_hi = (math.log10(v) for v in value("models.hmg_s_bounds"))
    l_lo, l_hi = (math.log10(v) for v in value("models.hmg_rm_bounds"))
    return np.arange(s_lo, s_hi + 1e-9, step), np.arange(l_lo, l_hi + 1e-9, step)


def bounds() -> list[tuple[float, float]]:
    """Bounds of (log10 s, log10 r_m)."""
    return [tuple(math.log10(v) for v in value("models.hmg_s_bounds")),
            tuple(math.log10(v) for v in value("models.hmg_rm_bounds"))]


def simplex(x) -> np.ndarray:
    """Initial Nelder-Mead simplex: x and x + step along each coordinate (optimisers.hmg_rm_simplex),
    so that a coordinate equal to zero is not given a vanishing step."""
    x = np.asarray(x, dtype=float)
    step = float(value("optimisers.hmg_rm_simplex")["step"])
    return np.vstack([x] + [x + step * e for e in np.eye(len(x))])


def fit(objective, extra_starts=None, extra_bounds=None, with_starts=False):
    """Minimum of objective(p), p = [*extra, log10 s, log10 r_m]: for every extra start, the best
    point of the start grid in (log10 s, log10 r_m), then Nelder-Mead over all coordinates.
    With with_starts, also the best grid point of every interval of log10 r_m of width
    optimisers.hmg_rm_start_grid.basin_dex, with the extra coordinates of the minimum."""
    log_s, log_l = start_grid()
    grid_pts = [[a, b] for a in log_s for b in log_l]
    extra_starts = extra_starts if extra_starts is not None else [[]]
    full_bounds = list(extra_bounds or []) + bounds()
    best, best_values = None, None
    for e in extra_starts:
        values = np.array([objective(list(e) + g) for g in grid_pts])
        x0 = np.array(list(e) + grid_pts[int(np.argmin(values))], dtype=float)
        res = minimize(objective, x0, method="Nelder-Mead", bounds=full_bounds,
                       options={**value("optimisers.Nelder-Mead"), "initial_simplex": simplex(x0)})
        x, f = (res.x, float(res.fun)) if res.fun <= values.min() else (x0, float(values.min()))
        if best is None or f < best[1]:
            best, best_values = (x, f), values
    if not with_starts:
        return best
    width = float(value("optimisers.hmg_rm_start_grid")["basin_dex"])
    l_lo = bounds()[1][0]
    basin = np.array([int(np.floor((g[1] - l_lo) / width + 1e-9)) for g in grid_pts])
    extra = list(best[0][:-2])
    starts = []
    for b in np.unique(basin):
        idx = np.where(basin == b)[0]
        starts.append(np.array(extra + grid_pts[int(idx[np.argmin(best_values[idx])])], dtype=float))
    return best[0], best[1], starts


def refine(objective, x0, starts=(), extra_bounds=None):
    """Nelder-Mead (optimisers.hmg_rm_curl_free) from x0 and from the point of starts with the lowest
    objective: (x, objective value) of the lower of the two minima."""
    opts = value("optimisers.hmg_rm_curl_free")
    full_bounds = list(extra_bounds or []) + bounds()
    candidates = [np.asarray(x0, dtype=float)]
    if len(starts):
        f_starts = [objective(s) for s in starts]
        s_best = np.asarray(starts[int(np.argmin(f_starts))], dtype=float)
        if not np.allclose(s_best, candidates[0]):
            candidates.append(s_best)
    best = None
    for c in candidates:
        res = minimize(objective, c, method="Nelder-Mead", bounds=full_bounds, options={**opts, "initial_simplex": simplex(c)})
        f0 = objective(c)
        x, f = (res.x, float(res.fun)) if res.fun <= f0 else (c, float(f0))
        if best is None or f < best[1]:
            best = (x, f)
    return best


def to_params(p) -> dict:
    """Named parameters of the last two fitted coordinates (log10 s, log10 r_m) of s/r_m-HMG."""
    return {"s": 10.0 ** p[-2], "r_m": 10.0 ** p[-1]}


# ── Sphere radius tied to the Galactocentric radius r = sqrt(R^2 + z^2) ─────────────────
# With s = r_g / r_m, the vertical field of s/r_m-HMG takes the mass within r_m of the point,
# diluted over the radius r_g. Two one-parameter models fix one of the two radii to r:
#     hmg_s      s-HMG,               r_m = r
#     hmg_s_rg   s/r_m-HMG, r_g = r   r_m = r / s
# and their isotropic versions (ISOTROPIC) tie it in the same way.
# For every realisation (disc fixed) or reconstruction (disc fitted), s is fitted separately in
# s < 1 and s > 1 (tied_branches) and the lower of the two minima is kept.
TIED_RM = {"hmg_s": lambda s, r: r, "hmg_s_rg": lambda s, r: r / s}
TIED_RM |= {iso: TIED_RM[aniso] for iso, aniso in ISOTROPIC.items() if aniso in TIED_RM}


def tied_density(table, model: str, s: float, interp, shape) -> np.ndarray:
    """As density_on_grid, with r_m(R, z) = TIED_RM[model](s, r) at every node of the coarse grid."""
    nodes = log_rm_nodes()
    r_nodes, z_nodes = coarse_grid()
    r = np.hypot(r_nodes[:, None], z_nodes[None, :])
    lg = np.clip(np.log10(np.maximum(TIED_RM[model](s, r), 1e-12)), nodes[0], nodes[-1])
    k = np.clip(np.searchsorted(nodes, lg) - 1, 0, len(nodes) - 2)
    w = (lg - nodes[k]) / (nodes[k + 1] - nodes[k])
    ii, jj = np.indices(r.shape)
    log_t = (1 - w) * np.log(np.maximum(table[k, ii, jj], 1e-30)) + w * np.log(np.maximum(table[k + 1, ii, jj], 1e-30))
    return (interp @ np.exp(log_t).ravel()).reshape(shape)


def tied_branches() -> list[tuple[float, float]]:
    """Intervals of log10 s fitted separately: s < 1 and s > 1, within models.hmg_s_bounds."""
    s_lo, s_hi = (math.log10(v) for v in value("models.hmg_s_bounds"))
    return [(s_lo, 0.0), (0.0, s_hi)]


def tied_grid(lo: float, hi: float) -> np.ndarray:
    """Nodes of log10 s in [lo, hi] (optimisers.hmg_s_tied.step_dex)."""
    return np.arange(lo, hi + 1e-9, float(value("optimisers.hmg_s_tied")["step_dex"]))


def fit_tied(objective) -> tuple[float, float]:
    """(log10 s, objective) at the minimum of objective(log10 s): in each branch, the best node of
    tied_grid, then bounded Brent between its neighbours (optimisers.hmg_s_tied.xatol)."""
    best = None
    for lo, hi in tied_branches():
        xs = tied_grid(lo, hi)
        vals = [objective(x) for x in xs]
        j = int(np.argmin(vals))
        res = minimize_scalar(objective, bounds=(xs[max(j - 1, 0)], xs[min(j + 1, len(xs) - 1)]), method="bounded",
                              options={"xatol": float(value("optimisers.hmg_s_tied")["xatol"])})
        x, f = (float(res.x), float(res.fun)) if res.fun <= vals[j] else (float(xs[j]), float(vals[j]))
        if best is None or f < best[1]:
            best = (x, f)
    return best


# ── Curl-free part of the spatial correction (as in QUMOND) ─────────────────────────────
# The spatial correction -a_s r_hat of s/r_m-HMG depends on (R, z) and not only on r, so it is
# not the gradient of a potential. Its curl-free part defines the vertical field:
#     Phi_HMG = Phi_N + Psi,   nabla^2 Psi = div(a_s r_hat),
# as QUMOND takes the curl-free part of nu g_N (Milgrom 2010). On the boundary of the grid, Psi is
# the potential of the spherical part of the correction, Psi_b(r) = int_0^r <a_s>(r') dr', with
# <a_s> the mean of a_s over the sphere of radius r; a_s need not vanish at the boundary. For
# a_s = a_s(r), dPsi/dr = a_s everywhere and Psi is the potential Psi_s of s-HMG. The isotropic
# models take a_C - a_N in place of a_s (correction_grid).

def coarse_grid():
    """Nodes (R, |z|) on which the sphere means are computed (quadrature.hmg_rm_curl_free)."""
    c = value("quadrature.hmg_rm_curl_free")
    r_max = float(value("grid.cylindrical")["R_max"])
    z_max = float(value("grid.cylindrical")["z_max"])
    r_nodes = np.arange(0.0, r_max + 1e-9, c["R_step"])
    edges = [0.0] + list(c["z_breaks"]) + [z_max]
    z_nodes = np.unique(np.concatenate([np.arange(lo, hi + 1e-9, st) for lo, hi, st in zip(edges[:-1], edges[1:], c["z_steps"])]))
    return r_nodes, z_nodes


def sphere_means_coarse(grid, rhos) -> np.ndarray:
    """Mean density of each density of rhos within the spheres of radius 10**log_rm_nodes() centred on
    the nodes of coarse_grid(): array (len(rhos), number of radii, number of R nodes, number of z nodes).
    Exact ring fractions over the cells that can intersect each sphere; sphere_quadrature for the radii
    of quadrature_radii()."""
    log_rm = log_rm_nodes()
    quad = quadrature_radii()
    r_nodes, z_nodes = coarse_grid()
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    keep = dense_cells(rhos)
    rc, zc = rr[keep], zz[keep]
    weight = 2.0 * math.pi * rr * grid.dR * grid.dz
    mass = np.array([(r * weight)[keep] for r in rhos])
    out = np.zeros((len(rhos), len(log_rm), len(r_nodes), len(z_nodes)))
    rn, zn = np.meshgrid(r_nodes, z_nodes, indexing="ij")
    out[:, quad] = sphere_quadrature(grid, rhos, rn.ravel(), zn.ravel(), 10.0 ** log_rm[quad]).reshape(
        len(rhos), int(quad.sum()), len(r_nodes), len(z_nodes))
    rm_values = 10.0 ** log_rm
    for i, r0 in enumerate(r_nodes):
        near_r = np.abs(rc - r0)
        for j, z0 in enumerate(z_nodes):
            dz = np.abs(zc - z0)
            order = np.argsort(np.maximum(near_r, dz))
            reach = np.maximum(near_r, dz)[order]
            ends = np.searchsorted(reach, rm_values)
            rs_o, dz_o, m_o = rc[order], dz[order], mass[:, order]
            for k, r_m in enumerate(rm_values):
                n = ends[k]
                if quad[k] or n == 0:
                    continue
                a2 = r_m * r_m - dz_o[:n] ** 2
                den = 2.0 * np.maximum(rs_o[:n], 1e-9) * max(r0, 1e-6)
                frac = np.arccos(np.clip((rs_o[:n] ** 2 + max(r0, 1e-6) ** 2 - a2) / den, -1.0, 1.0)) / math.pi
                out[:, k, i, j] = m_o[:, :n] @ frac / (4.0 / 3.0 * math.pi * r_m ** 3)
    return out


def coarse_to_grid(grid):
    """Sparse matrix that interpolates bilinearly from coarse_grid() to the nodes (R, |z|) of grid."""
    from scipy.sparse import csr_matrix
    r_nodes, z_nodes = coarse_grid()
    rr, zz = np.meshgrid(grid.R, np.abs(grid.z), indexing="ij")
    rq, zq = rr.ravel(), zz.ravel()
    i = np.clip(np.searchsorted(r_nodes, rq) - 1, 0, len(r_nodes) - 2)
    j = np.clip(np.searchsorted(z_nodes, zq) - 1, 0, len(z_nodes) - 2)
    u = np.clip((rq - r_nodes[i]) / (r_nodes[i + 1] - r_nodes[i]), 0.0, 1.0)
    w = np.clip((zq - z_nodes[j]) / (z_nodes[j + 1] - z_nodes[j]), 0.0, 1.0)
    nz = len(z_nodes)
    rows = np.repeat(np.arange(rq.size), 4)
    cols = np.stack([i * nz + j, (i + 1) * nz + j, i * nz + j + 1, (i + 1) * nz + j + 1], axis=1).ravel()
    vals = np.stack([(1 - u) * (1 - w), u * (1 - w), (1 - u) * w, u * w], axis=1).ravel()
    return csr_matrix((vals, (rows, cols)), shape=(rq.size, len(r_nodes) * nz))


def density_on_grid(table, log10_r_m: float, interp, shape) -> np.ndarray:
    """Sphere mean at radius 10**log10_r_m on the grid from a coarse table (number of radii, nR_c, nz_c),
    interpolated linearly in log10 r_m and ln density, then bilinearly in (R, |z|)."""
    nodes = log_rm_nodes()
    lg = float(np.clip(log10_r_m, nodes[0], nodes[-1]))
    k = int(np.clip(np.searchsorted(nodes, lg) - 1, 0, len(nodes) - 2))
    w = (lg - nodes[k]) / (nodes[k + 1] - nodes[k])
    log_t = (1 - w) * np.log(np.maximum(table[k], 1e-30)) + w * np.log(np.maximum(table[k + 1], 1e-30))
    return (interp @ np.exp(log_t).ravel()).reshape(shape)


def curl_free_potential(grid, operator, correction: np.ndarray) -> np.ndarray:
    """Psi on the grid: nabla^2 Psi = div(correction r_hat), with Psi on the boundary equal to the
    potential of the spherical part of correction r_hat (correction_grid)."""
    from vgrav.solver import cylindrical_divergence
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    r = np.hypot(rr, zz)
    inv = np.where(r > 0, 1.0 / np.maximum(r, 1e-12), 0.0)
    source = cylindrical_divergence(grid, correction * rr * inv, correction * zz * inv)
    weight = (2.0 * math.pi * rr * grid.dR * grid.dz).ravel()
    edges = np.linspace(0.0, float(r.max()) + 1e-9, int(value("quadrature.hmg_rm_curl_free")["shells"]) + 1)
    shell = np.clip(np.searchsorted(edges, r.ravel()) - 1, 0, len(edges) - 2)
    w_sum = np.bincount(shell, weights=weight, minlength=len(edges) - 1)
    a_mean = np.bincount(shell, weights=weight * correction.ravel(), minlength=len(edges) - 1) / np.maximum(w_sum, 1e-300)
    filled = w_sum > 0
    centres = 0.5 * (edges[1:] + edges[:-1])
    r_prof = np.concatenate([[0.0], centres[filled]])
    a_prof = np.concatenate([[a_mean[filled][0]], a_mean[filled]])
    psi_prof = np.concatenate([[0.0], np.cumsum(0.5 * (a_prof[1:] + a_prof[:-1]) * np.diff(r_prof))])
    boundary = np.interp(r, r_prof, psi_prof)
    return operator(source, boundary)


def curl_free_vertical(phi_n: np.ndarray, psi: np.ndarray, grid, rv: np.ndarray, zv: np.ndarray) -> np.ndarray:
    """Phi_N at the data points plus Psi(R, z) - Psi(R, 0)."""
    from vgrav.solver import phi_difference
    return np.asarray(phi_n, dtype=float) + phi_difference(grid, psi, rv, zv)


def a_s_grid(v2: np.ndarray, radius: np.ndarray, rho_v: np.ndarray, s: float) -> np.ndarray:
    """a_s = (c/t0) cos(gamma)/gamma of s/r_m-HMG on the grid."""
    return C_KMS / t0() * hmg_angular_q_from_x(x_vicinity(v2, radius, rho_v, s))


def correction_grid(v2: np.ndarray, radius: np.ndarray, rho_v: np.ndarray, s: float,
                    isotropic: bool = False) -> np.ndarray:
    """Radial correction of the vertical field on the grid: a_s (anisotropic models) or a_C - a_N with
    a_N = v2 / radius (isotropic models)."""
    a_s = a_s_grid(v2, radius, rho_v, s)
    return circular_excess(v2 / np.maximum(radius, 1e-12), a_s) if isotropic else a_s
