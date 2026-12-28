"""Model comparison with one fit per baryonic reconstruction (MI, LW, B2, MM).

For each reconstruction, the Imig-based baryonic density is calibrated so that its
Newtonian circular speed is that of the reconstruction (outputs/baryons/
reconstructions.csv). Every gravity model is then fitted to each radial data vector by
minimising

    -2 ln L = [likelihood of the kinematic data, vgrav.likelihood]
            + ((rho_thin - rho_thin,obs) / sigma_thin)^2 + ((rho_thick - rho_thick,obs) / sigma_thick)^2,

with the thin- and thick-disc factors z_thin, z_thick free for every model. The factors
multiply the density column at each radius by z_thin f_thin(R) + z_thick f_thick(R) +
(1 - f_thin - f_thick), with f the fractions of the surface density in the thin and thick discs
of Wang et al. (2026) (vgrav.baryonic.disc_scale). The local densities of the model are
rho_d = z_d c_sun rho_d,template, with c_sun the calibration correction at the Sun and
rho_d,template the mid-plane stellar density of the template at the Sun split between the
thin and thick discs in the ratio of the mid-plane densities of those discs.
BIC = -2 ln L_max + k ln N, where k counts the gravity parameters and the two disc
factors, and N the kinematic points plus the two local densities.

Models solved on the grid with no free gravity parameter (QUMOND, refracted gravity with
the DiskMass parameters) are fitted by a grid search over the disc factors; s-HMG and s/r_m-HMG
with r_g = r (sphere radius of the vertical field tied to r, vgrav.vicinity.TIED_RM) by Nelder-Mead
over the disc factors and log10 s in each branch of s (vgrav.vicinity.tied_branches), from the best
node of a profile in log10 s with the disc factors minimised at each node and from the disc starts
below at that s; s/r_m-HMG by
vgrav.vicinity.fit over the disc factors, log10 s and log10 r_m with the vertical integral at fixed
R, refined with the curl-free part of its spatial correction (vgrav.vicinity.curl_free_potential),
with the Newtonian field and the sphere means combined linearly from those of the three parts of the
density; the isotropic versions of the three HMG models (vgrav.vicinity.ISOTROPIC) are fitted in the
same way; STVG uses
kernels linear in the density (vgrav.models.stvg_grid_kernel), so that its fits cost
only linear combinations; alpha and mu free: mu is profiled on a logarithmic grid.
The other fits start from the disc factors of the priors, from those displaced by one prior width,
and from the best points of the coarse disc grid of the grid search at the starting gravity
parameters (disc_grid_starts); refracted gravity with free parameters also starts from the fit with
the DiskMass parameters, the nested model, whose disc factors come from the grid search, and, for the
radial variants other than the full vector, from the fit to the full vector; its Nelder-Mead search is
restarted from its own result while -2 ln L keeps falling (optimisers.refracted_free_restarts).

Usage
-----
  python scripts/fit_reconstructions.py --workers 24      (about 7.5 h with 24 workers)
  python scripts/fit_reconstructions.py --summary         (table from outputs/reconstructions/fits.csv)
  python scripts/fit_reconstructions.py --chi2-by-term > outputs/chi2_by_term.txt
      (radial and vertical chi2 of the best model of each reconstruction, with the systematic
       budget and with statistical errors only; about 5 min)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav._constants import G  # noqa: E402
from vgrav.baryonic import (calibrate_imig_draw, control_radii, disc_fractions, disc_scale,  # noqa: E402
                            imig_precompute, stellar_density)
from vgrav.fitting import interior_starts, minimise  # noqa: E402
from vgrav.likelihood import minus_two_ln_l  # noqa: E402
from vgrav import likelihood, observations, vicinity  # noqa: E402
from vgrav.models import (einasto_density_from_local, einasto_mass, hmg_radial,  # noqa: E402
                          nfw_density_from_local, nfw_mass, nu_fr,
                          predict_qumond, predict_refracted_gravity, spherical_vc_and_phi, stvg_grid_kernel)
from vgrav.observations import RADIAL_VARIANTS, radial_variant_arrays, vertical_arrays  # noqa: E402
from vgrav.parameters import a0, r_sun, value  # noqa: E402
from vgrav.registry import FITTING_METHOD, MODELS, RECONSTRUCTIONS, TABLE_RECONSTRUCTIONS, gravity_space  # noqa: E402
from vgrav.results import reconstruction_fits  # noqa: E402
from vgrav.solver import (axisymmetric_operator, blend_outer, gradients, make_grid, monopole_boundary,  # noqa: E402
                          phi_difference, radial_speed)

CURVES = ROOT / "outputs" / "baryons" / "reconstructions.csv"
OUT_CSV = ROOT / "outputs" / "reconstructions" / "fits.csv"
FIELDS = ["variant", "reconstruction", "model", "k", "N", "m2lnL", "chi2", "chi2_nu", "BIC",
          "z_thin", "z_thick", "rho_thin", "rho_thick", "parameters"]
N_LOCAL_DENSITIES = 2
QUMOND = {"qumond_simple": "simple", "qumond_standard": "standard", "qumond_mls": "mls"}
OPTIONS = {method: value(f"optimisers.{method}") for method in ("L-BFGS-B", "Nelder-Mead")}
STATE: dict = {}


# ── state: data, calibrated densities and priors ──────────────────────────────

def analysis_grid():
    g = value("grid.cylindrical")
    return make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])


def build_basis(name, grid, precomp, rv, zv):
    """Imig-based density calibrated to the circular speed of one reconstruction."""
    with open(CURVES, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    r_line = np.array([float(r["R_kpc"]) for r in rows])
    target = np.array([float(r[f"center_{name}"]) for r in rows])
    rho, mass, phi, weights = calibrate_imig_draw(precomp, target, r_line)
    vc_n = blend_outer(r_line, radial_speed(grid, phi, r_line), np.sqrt(G * mass / np.maximum(r_line, 1e-9)),
                       *value("grid.newtonian_blend"))
    return dict(r_line=r_line, vc_n=vc_n, phi_n=phi_difference(grid, phi, rv, zv), rho_3d=rho, weights=weights)


def build_state(configs):
    t0 = time.time()
    rv, zv, phi_obs, sig_phi, sig_z = vertical_arrays()
    grid = analysis_grid()
    precomp = imig_precompute(grid)
    lo, hi = value("calibration.correction_bounds")
    i_sun = int(np.argmin(np.abs(control_radii() - r_sun())))
    tt, tk = template_local_densities(grid, precomp)
    STATE["template_local"] = (tt, tk)
    bases, prior = {}, {}
    for c in configs:
        bases[c] = build_basis(RECONSTRUCTIONS[c][0], grid, precomp, rv, zv)
        c_sun = float(np.clip(bases[c]["weights"][i_sun], lo, hi))
        # disc factors at which the local densities of the model equal the measured ones
        prior[c] = (value("local_densities.rho_thin")[0] / (c_sun * tt),
                    value("local_densities.rho_thick")[0] / (c_sun * tk), c_sun)
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    r_cells = np.sqrt(RR ** 2 + ZZ ** 2).ravel()
    order = np.argsort(r_cells)
    f_thin, f_thick = disc_fractions(RR.ravel())
    lo_r, hi_r, n_r = value("grid.spherical_mass_grid")
    spherical = {c: dict(w=(bases[c]["rho_3d"] * 2.0 * math.pi * RR * grid.dR * grid.dz).ravel(),
                         f_thin=f_thin, f_thick=f_thick, order=order, r_sorted=r_cells[order],
                         r_edges=np.geomspace(lo_r, hi_r, int(n_r))) for c in configs}
    radial = {v: radial_variant_arrays(v) for v in RADIAL_VARIANTS}
    r_max = {"radial": float(radial["all"][0].max()), "vertical": float(np.hypot(rv, zv).max())}
    STATE.update(vertical=(rv, zv, phi_obs, sig_phi, sig_z), radial=radial, r_max=r_max,
                 grid=grid, bases=bases, prior=prior, spherical=spherical, vicinity_nodes=vicinity.fine_nodes(rv, zv))
    STATE["coarse_interp"] = vicinity.coarse_to_grid(grid)
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    STATE["r_grid_nodes"] = np.maximum(np.hypot(rr, zz), 1e-6)
    STATE["vicinity_parts"] = {c: vicinity_parts(c) for c in configs}
    print(f"State built in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    print("c_sun " + ", ".join(f"{RECONSTRUCTIONS[c][1]} {prior[c][2]:.3f}" for c in configs)
          + f"; template local densities {tt:.4f}, {tk:.5f} Msun pc^-3", flush=True)


def template_local_densities(grid, precomp):
    """Mid-plane stellar density of the template at the Sun [Msun pc^-3], split between the thin and
    thick discs in the ratio of the mid-plane densities of the discs of Wang et al. (2026)."""
    j0 = int(np.argmin(np.abs(grid.z)))
    rho = float(np.interp(r_sun(), grid.R, precomp.stellar[:, j0])) / 1e9
    one, zero = np.array([r_sun()]), np.array([0.0])
    thin = float(stellar_density(one, zero, thin=True)[0])
    thick = float(stellar_density(one, zero, thin=False)[0])
    return rho * thin / (thin + thick), rho * thick / (thin + thick)


def local_densities(zt, zk, c_sun):
    tt, tk = STATE["template_local"]
    return zt * c_sun * tt, zk * c_sun * tk


def prior_term(zt, zk, c_sun):
    (mt, st), (mk, sk) = value("local_densities.rho_thin"), value("local_densities.rho_thick")
    rt, rk = local_densities(zt, zk, c_sun)
    return ((rt - mt) / st) ** 2 + ((rk - mk) / sk) ** 2


def disc_point(config, i, j):
    """Disc factors displaced by i and j standard deviations of the local densities."""
    zt0, zk0, _ = STATE["prior"][config]
    (mt, st), (mk, sk) = value("local_densities.rho_thin"), value("local_densities.rho_thick")
    floor = value("likelihood.thick_disc_factor_floor")
    return zt0 * (1 + i * st / mt), max(zk0 * (1 + j * sk / mk), floor)


def disc_bounds(config):
    n = value("likelihood.disc_factor_bound_sigmas")
    lo_t, lo_k = disc_point(config, -n, -n)
    hi_t, hi_k = disc_point(config, n, n)
    return [(lo_t, hi_t), (lo_k, hi_k)]


def disc_starts(config):
    return [disc_point(config, i, i) for i in (0, 1, -1)]


def disc_grid_starts(config, objective_disc):
    """Disc factors of the likelihood.disc_grid_refine_starts lowest points of objective_disc(z_thin,
    z_thick) on the coarse grid of the grid search (likelihood.disc_grid_coarse, in prior widths)."""
    coarse = value("likelihood.disc_grid_coarse")
    points = list(dict.fromkeys(disc_point(config, i, j) for i in coarse for j in coarse))
    values = np.array([objective_disc(zt, zk) for zt, zk in points])
    return [points[k] for k in np.argsort(values)[:int(value("likelihood.disc_grid_refine_starts"))]]


# ── predictions ───────────────────────────────────────────────────────────────

def scaled_inputs(config, zt, zk):
    b, rv = STATE["bases"][config], STATE["vertical"][0]
    r_line, vc_n = b["r_line"], b["vc_n"]
    sc_r = disc_scale(*disc_fractions(r_line), zt, zk)
    sc_v = disc_scale(*disc_fractions(rv), zt, zk)
    return (r_line, np.maximum(sc_r, 0.0) * vc_n ** 2, np.maximum(sc_v, 0.0) * np.interp(rv, r_line, vc_n) ** 2,
            sc_v * b["phi_n"])


def verlinde_mass(config, zt, zk, a0_value):
    """Apparent dark matter of Verlinde (2016, Eq. 7.40): M_D^2 = a0 r^2 / (6 G) d(M_b r)/dr."""
    sph = STATE["spherical"][config]
    m_cells = sph["w"] * np.maximum(disc_scale(sph["f_thin"], sph["f_thick"], zt, zk), 0.0)
    m_enc = np.interp(sph["r_edges"], sph["r_sorted"], np.cumsum(m_cells[sph["order"]]))
    d_mr = np.gradient(m_enc * sph["r_edges"], sph["r_edges"])
    m_d = np.sqrt(np.maximum(a0_value * sph["r_edges"] ** 2 / (6.0 * G) * d_mr, 0.0))
    return lambda r: np.interp(r, sph["r_edges"], m_d)


def predict(model, config, theta, zt, zk):
    """v_c on r_line and Phi(R, z) - Phi(R, 0) at the vertical points."""
    r_line, v2_rad, _, phi_sc = scaled_inputs(config, zt, zk)
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    vc_sc = np.sqrt(v2_rad)
    params = gravity_space(model, STATE["r_max"])[1](theta)
    if model == "baryonic":
        return vc_sc, phi_sc
    if model in ("fr_bounded", "fr_unbounded"):
        nu = nu_fr(v2_rad / np.maximum(r_line, 1e-8) / a0(), params["delta_sc"], params["x_c"])
        return np.sqrt(nu) * vc_sc, np.interp(rv, r_line, nu, left=nu[0], right=nu[-1]) * phi_sc
    if model in ("veg_verlinde", "veg_verlinde_free"):
        vc_h, phi_h = spherical_vc_and_phi(r_line, rv, zv, verlinde_mass(config, zt, zk, params["a0"]))
        return np.sqrt(v2_rad + vc_h ** 2), phi_sc + phi_h
    if model == "cdm_nfw":
        rho_s, rs = nfw_density_from_local(params["log10_rho_sun_GeV"], params["log10_r_s"])
        vc_h, phi_h = spherical_vc_and_phi(r_line, rv, zv, lambda r: nfw_mass(r, rho_s, rs))
        return np.sqrt(v2_rad + vc_h ** 2), phi_sc + phi_h
    if model == "cdm_einasto":
        rho_s, rs, al = einasto_density_from_local(params["log10_rho_sun_GeV"], params["log10_r_s"], params["alpha"])
        vc_h, phi_h = spherical_vc_and_phi(r_line, rv, zv, lambda r: einasto_mass(r, rho_s, rs, al))
        return np.sqrt(v2_rad + vc_h ** 2), phi_sc + phi_h
    raise ValueError(f"no prediction for {model!r}")


# ── s/r_m-HMG ─────────────────────────────────────────────────────────────────

def vicinity_parts(config):
    """rho = rho_0 + z_thin rho_thin + z_thick rho_thick (vgrav.baryonic.disc_scale): Newtonian field at
    the vertical nodes and sphere means of the three parts."""
    grid = STATE["grid"]
    rho3d = STATE["bases"][config]["rho_3d"]
    f_thin, f_thick = disc_fractions(grid.R)
    parts = [(1.0 - f_thin - f_thick)[:, None] * rho3d, f_thin[:, None] * rho3d, f_thick[:, None] * rho3d]
    _, fr, fz = STATE["vicinity_nodes"]
    poisson = axisymmetric_operator(grid)
    field = [vicinity.newtonian_field(grid, part, poisson, fr, fz) for part in parts]
    grads = []
    for part in parts:
        mass = float(np.sum(part * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
        grads.append(gradients(grid, poisson(4.0 * math.pi * G * part, monopole_boundary(grid, mass))))
    return dict(g_r=np.array([a for a, _ in field]), g_z=np.array([b for _, b in field]),
                means=vicinity.sphere_means(grid, parts, fr, fz),
                grid_dr=np.array([a for a, _ in grads]), grid_dz=np.array([b for _, b in grads]),
                coarse=vicinity.sphere_means_coarse(grid, parts))


def predict_vicinity(config, p, isotropic=False):
    """s/r_m-HMG for p = (z_thin, z_thick, log10 s, log10 r_m), with the vertical integral at fixed R."""
    parts = STATE["vicinity_parts"][config]
    nodes = STATE["vicinity_nodes"]
    _, fr, fz = nodes
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    r_line, v2_rad, _, phi_sc = scaled_inputs(config, p[0], p[1])
    w = np.array([1.0, p[0], p[1]])
    radius = np.hypot(fr, fz)
    v2 = np.maximum(radius * np.hypot(w @ parts["g_r"], w @ parts["g_z"]), 1e-12)
    table = np.log(np.maximum(np.tensordot(w, parts["means"], axes=1), 1e-30))
    s = 10.0 ** p[2]
    x = vicinity.x_vicinity(v2, radius, vicinity.density_at(table, p[3]), s)
    return hmg_radial(v2_rad, r_line, s), vicinity.vertical_potential(phi_sc, x, nodes, rv, zv,
                                                                       v2 / radius if isotropic else None)


def predict_curl_free(config, p, isotropic=False):
    """s/r_m-HMG with the curl-free part of its spatial correction, for p = (z_thin, z_thick, log10 s, log10 r_m)."""
    grid = STATE["grid"]
    parts = STATE["vicinity_parts"][config]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    r_line, v2_rad, _, phi_sc = scaled_inputs(config, p[0], p[1])
    w = np.array([1.0, p[0], p[1]])
    d_r, d_z = np.tensordot(w, parts["grid_dr"], axes=1), np.tensordot(w, parts["grid_dz"], axes=1)
    v2_grid = np.maximum(STATE["r_grid_nodes"] * np.hypot(d_r, d_z), 1e-12)
    coarse = np.tensordot(w, parts["coarse"], axes=1)
    s = 10.0 ** p[2]
    rho_l = vicinity.density_on_grid(coarse, p[3], STATE["coarse_interp"], grid.shape)
    if "poisson" not in STATE:
        STATE["poisson"] = axisymmetric_operator(grid)
    psi = vicinity.curl_free_potential(grid, STATE["poisson"],
                                       vicinity.correction_grid(v2_grid, STATE["r_grid_nodes"], rho_l, s, isotropic))
    return hmg_radial(v2_rad, r_line, s), vicinity.curl_free_vertical(phi_sc, psi, grid, rv, zv)


def predict_tied(config, model, p):
    """s-HMG or s/r_m-HMG with r_g = r for p = (z_thin, z_thick, log10 s): as predict_curl_free with
    the sphere radius tied to r."""
    grid = STATE["grid"]
    parts = STATE["vicinity_parts"][config]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    r_line, v2_rad, _, phi_sc = scaled_inputs(config, p[0], p[1])
    w = np.array([1.0, p[0], p[1]])
    d_r, d_z = np.tensordot(w, parts["grid_dr"], axes=1), np.tensordot(w, parts["grid_dz"], axes=1)
    v2_grid = np.maximum(STATE["r_grid_nodes"] * np.hypot(d_r, d_z), 1e-12)
    coarse = np.tensordot(w, parts["coarse"], axes=1)
    s = 10.0 ** p[2]
    rho_l = vicinity.tied_density(coarse, model, s, STATE["coarse_interp"], grid.shape)
    if "poisson" not in STATE:
        STATE["poisson"] = axisymmetric_operator(grid)
    psi = vicinity.curl_free_potential(grid, STATE["poisson"], vicinity.correction_grid(
        v2_grid, STATE["r_grid_nodes"], rho_l, s, model in vicinity.ISOTROPIC))
    return hmg_radial(v2_rad, r_line, s), vicinity.curl_free_vertical(phi_sc, psi, grid, rv, zv)


def fit_tied(task):
    """s-HMG or s/r_m-HMG with r_g = r with the disc factors free: in each branch of s, a profile over a grid
    of log10 s with the disc factors minimised at each node (optimisers.hmg_s_tied_profile), then
    Nelder-Mead (optimisers.hmg_s_tied_disc) over (z_thin, z_thick, log10 s) from the best profile node and
    its disc factors, and from the disc starts and the disc grid starts at that s; the lower of the branch
    minima."""
    config, variant, model = task
    c_sun = STATE["prior"][config][2]

    def objective(p):
        with np.errstate(all="ignore"):
            vc, phi = predict_tied(config, model, p)
            t = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
        return t if np.isfinite(t) else 1e12

    prof = dict(value("optimisers.hmg_s_tied_profile"))
    step = prof.pop("step_dex")
    best = None
    for lo, hi in vicinity.tied_branches():
        xs = np.arange(lo, hi + 1e-9, step)
        nodes = [minimise(lambda d, x=x: objective([*d, x]), disc_starts(config)[:1], disc_bounds(config),
                          method="Nelder-Mead", options=prof) for x in xs]
        j = int(np.argmin([n.fun for n in nodes]))
        s0 = xs[j]
        starts = [tuple(nodes[j].x)] + disc_starts(config) + disc_grid_starts(config, lambda zt, zk: objective([zt, zk, s0]))
        res = minimise(objective, [np.r_[d, s0] for d in starts], disc_bounds(config) + [(lo, hi)],
                       method="Nelder-Mead", options=value("optimisers.hmg_s_tied_disc"))
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    vc, phi = predict_tied(config, model, x)
    m2, chi2 = score(config, variant, vc, phi)
    return [row(variant, config, model, m2 + prior_term(x[0], x[1], c_sun), chi2, x[0], x[1],
                gravity_space(model)[1](x[2:]))]


def fit_vicinity(task):
    """s/r_m-HMG (either version) with the disc factors free: vgrav.vicinity.fit from each disc start."""
    config, variant, model = task
    isotropic = model in vicinity.ISOTROPIC
    c_sun = STATE["prior"][config][2]

    def objective(p):
        with np.errstate(all="ignore"):
            vc, phi = predict_vicinity(config, p, isotropic)
            t = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
        return t if np.isfinite(t) else 1e12

    x_prior = vicinity.fit(objective, extra_starts=disc_starts(config)[:1], extra_bounds=disc_bounds(config))[0]
    grid = disc_grid_starts(config, lambda zt, zk: objective([zt, zk, *x_prior[2:]]))
    x0, _, starts = vicinity.fit(objective, extra_starts=disc_starts(config) + grid, extra_bounds=disc_bounds(config),
                                 with_starts=True)

    def objective_curl_free(p):
        with np.errstate(all="ignore"):
            vc, phi = predict_curl_free(config, p, isotropic)
            t = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
        return t if np.isfinite(t) else 1e12

    x, _ = vicinity.refine(objective_curl_free, x0, starts, extra_bounds=disc_bounds(config))
    vc, phi = predict_curl_free(config, x, isotropic)
    m2, chi2 = score(config, variant, vc, phi)
    return [row(variant, config, model, m2 + prior_term(x[0], x[1], c_sun), chi2, x[0], x[1],
                vicinity.to_params(x))]


def scaled_density(config, zt, zk):
    return disc_scale(*disc_fractions(STATE["grid"].R), zt, zk)[:, None] * STATE["bases"][config]["rho_3d"]


def solved_prediction(config, model, zt, zk, reg=None):
    grid = STATE["grid"]
    rho = scaled_density(config, zt, zk)
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    r_line = STATE["bases"][config]["r_line"]
    if model in QUMOND:
        mass = float(np.sum(rho * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
        return predict_qumond(grid, rho, monopole_boundary(grid, mass), r_line, rv, zv, QUMOND[model])
    reg = reg if reg is not None else value("models.refracted_dms")
    return predict_refracted_gravity(grid, rho, r_line, rv, zv, reg["eps0"], reg["Q"], reg["log10_rho_c"])


# ── rows ──────────────────────────────────────────────────────────────────────

def score(config, variant, vc, phi):
    return minus_two_ln_l(vc, STATE["bases"][config]["r_line"], phi, STATE["radial"][variant], STATE["vertical"])


def row(variant, config, model, m2lnl, chi2, zt, zk, params):
    k = MODELS[model]["k"] + 2
    n = len(STATE["radial"][variant][0]) + len(STATE["vertical"][0])
    rt, rk = local_densities(zt, zk, STATE["prior"][config][2])
    return dict(variant=variant, reconstruction=RECONSTRUCTIONS[config][1], model=model, k=k, N=n + N_LOCAL_DENSITIES,
                m2lnL=f"{m2lnl:.4f}", chi2=f"{chi2:.4f}", chi2_nu=f"{chi2 / (n - k):.4f}",
                BIC=f"{m2lnl + k * math.log(n + N_LOCAL_DENSITIES):.4f}", z_thin=f"{zt:.4f}", z_thick=f"{zk:.4f}",
                rho_thin=f"{rt:.5f}", rho_thick=f"{rk:.6f}",
                parameters=json.dumps({key: round(float(v), 6) for key, v in params.items()}))


# ── fits ──────────────────────────────────────────────────────────────────────

def fit_algebraic(task):
    """Models whose prediction is algebraic in the baryonic quantities (L-BFGS-B)."""
    config, model = task
    c_sun = STATE["prior"][config][2]
    bounds_g, to_params = gravity_space(model, STATE["r_max"])
    bounds = disc_bounds(config) + bounds_g
    g_starts = interior_starts(bounds_g) if bounds_g else [np.array([])]
    rows = []
    for variant in RADIAL_VARIANTS:
        def objective(p):
            with np.errstate(all="ignore"):
                vc, phi = predict(model, config, p[2:], p[0], p[1])
                total = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
            return total if np.isfinite(total) else 1e12

        grid = disc_grid_starts(config, lambda zt, zk: objective(np.r_[zt, zk, g_starts[0]]))
        starts = [np.r_[d, g] for d in disc_starts(config) + grid for g in g_starts]
        method = FITTING_METHOD.get(model, "L-BFGS-B")
        best = minimise(objective, starts, bounds, method=method, options=OPTIONS[method])
        vc, phi = predict(model, config, best.x[2:], best.x[0], best.x[1])
        m2, chi2 = score(config, variant, vc, phi)
        rows.append(row(variant, config, model, m2 + prior_term(best.x[0], best.x[1], c_sun), chi2,
                        best.x[0], best.x[1], to_params(best.x[2:])))
    return rows


def fit_grid_search(task):
    """QUMOND and refracted gravity with the DiskMass parameters: no free gravity parameter;
    the disc factors are searched on a grid over their full range (likelihood.disc_grid_coarse,
    in prior widths) and, for each radial variant, refined from each of its best grid points
    (likelihood.disc_grid_refine_starts) until the refined point stays where it is, always
    within likelihood.disc_factor_bound_sigmas. Each variant chooses only among the grid and
    the points of its own refinements, so that its result does not depend on the other
    variants (the solutions are cached and shared)."""
    config, model = task
    c_sun = STATE["prior"][config][2]
    cache = {}
    bound = value("likelihood.disc_factor_bound_sigmas")

    def evaluate(i, j):
        if (i, j) not in cache:
            zt, zk = disc_point(config, i, j)
            cache[(i, j)] = (zt, zk) + tuple(solved_prediction(config, model, zt, zk))

    def total(entry, v):
        zt, zk, vc, phi = entry
        m2, chi2 = score(config, v, vc, phi)
        return m2 + prior_term(zt, zk, c_sun), chi2

    coarse = [(i, j) for i in value("likelihood.disc_grid_coarse") for j in value("likelihood.disc_grid_coarse")]
    for key in coarse:
        evaluate(*key)
    fine = value("likelihood.disc_grid_fine")
    rows = []
    params = {} if model in QUMOND else dict(value("models.refracted_dms"))
    n_starts = int(value("likelihood.disc_grid_refine_starts"))
    for v in RADIAL_VARIANTS:
        visited = set(coarse)
        for start in sorted(coarse, key=lambda key: total(cache[key], v)[0])[:n_starts]:
            point, path = start, {start}
            while True:
                for di in fine:
                    for dj in fine:
                        key = (point[0] + di, point[1] + dj)
                        if abs(key[0]) <= bound and abs(key[1]) <= bound:
                            evaluate(*key)
                            path.add(key)
                new = min(path, key=lambda key: total(cache[key], v)[0])
                if new == point:
                    break
                point = new
            visited |= path
        best = min(visited, key=lambda key: total(cache[key], v)[0])
        (t, chi2), (zt, zk) = total(cache[best], v), cache[best][:2]
        rows.append(row(v, config, model, t, chi2, zt, zk, params))
    return rows


def fit_reg_free(task):
    """Refracted gravity with eps0, Q and log10 rho_c free within the priors of Cesare et al.
    (2020); Nelder-Mead from their DiskMass fit, from the starting point of their MCMC chains,
    from the centre of the priors and from the given extra start points, restarted from its own
    result while -2 ln L falls by more than optimisers.refracted_free_restarts.min_gain."""
    config, variant, dms_disc, extra_starts = task
    c_sun = STATE["prior"][config][2]
    b = value("models.refracted_bounds")
    bounds = disc_bounds(config) + [tuple(b["eps0"]), tuple(b["Q"]), tuple(b["log10_rho_c"])]
    names = ("eps0", "Q", "log10_rho_c")

    def objective(p):
        with np.errstate(all="ignore"):
            vc, phi = solved_prediction(config, "reg_free", p[0], p[1], dict(zip(names, p[2:])))
            t = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
        return t if np.isfinite(t) else 1e12

    zt0, zk0, _ = STATE["prior"][config]
    dms = value("models.refracted_dms")
    mcmc = value("models.refracted_mcmc_start")
    starts = [[zt0, zk0] + [dms[n] for n in names], [zt0, zk0] + [mcmc[n] for n in names],
              [zt0, zk0] + list(interior_starts(bounds[2:])[0])]
    if dms_disc is not None:
        starts.append(list(dms_disc) + [dms[n] for n in names])
    starts += [list(x) for x in extra_starts]
    best = minimise(objective, starts, bounds, method="Nelder-Mead",
                    options=value("optimisers.refracted_free"))
    restarts = value("optimisers.refracted_free_restarts")
    for _ in range(int(restarts["passes"])):
        res = minimise(objective, [best.x], bounds, method="Nelder-Mead", options=value("optimisers.refracted_free"))
        if res.fun > best.fun - restarts["min_gain"]:
            break
        best = res
    vc, phi = solved_prediction(config, "reg_free", best.x[0], best.x[1], dict(zip(names, best.x[2:])))
    m2, chi2 = score(config, variant, vc, phi)
    return [row(variant, config, "reg_free", m2 + prior_term(best.x[0], best.x[1], c_sun), chi2,
                best.x[0], best.x[1], dict(zip(names, best.x[2:])))]


# ── STVG ──────────────────────────────────────────────────────────────────────

def stvg_mu_grid():
    lo, hi, n = value("models.stvg_free_mu_grid")
    return np.unique(np.append(np.geomspace(lo, hi, int(n)), value("models.stvg_universal")["mu"]))


def stvg_kernel(task):
    """Kernels of the full density and of its thin- and thick-disc parts for one mu."""
    config, mu = task
    grid, rv, zv = STATE["grid"], STATE["vertical"][0], STATE["vertical"][1]
    poisson, yukawa = axisymmetric_operator(grid), axisymmetric_operator(grid, mu=float(mu))
    f_thin, f_thick = disc_fractions(grid.R)
    rho = STATE["bases"][config]["rho_3d"]
    out = {}
    for part, r in (("all", rho), ("thin", f_thin[:, None] * rho), ("thick", f_thick[:, None] * rho)):
        mass = float(np.sum(r * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
        phi_n = poisson(4.0 * math.pi * G * r, monopole_boundary(grid, mass))
        out[part] = stvg_grid_kernel(grid, r, float(mu), STATE["bases"][config]["r_line"], rv, zv,
                                     phi_n_grid=phi_n, yukawa_solve=yukawa)
    return task, out


def stvg_predict(config, ker, zt, zk, alpha):
    """The kernel is linear in the density: rho(zt, zk) = [1 + f_thin (zt - 1) + f_thick (zk - 1)] rho_3d."""
    _, v2_rad, _, phi_sc = scaled_inputs(config, zt, zk)
    dv2 = ker["all"][0] + (zt - 1.0) * ker["thin"][0] + (zk - 1.0) * ker["thick"][0]
    dphi = ker["all"][1] + (zt - 1.0) * ker["thin"][1] + (zk - 1.0) * ker["thick"][1]
    return np.sqrt(np.maximum(v2_rad + alpha * dv2, 0.0)), phi_sc + alpha * dphi


def fit_stvg(config, variant, kernels):
    c_sun = STATE["prior"][config][2]
    uni = value("models.stvg_universal")
    rows = []

    def objective_for(ker, alpha_of):
        def objective(p):
            vc, phi = stvg_predict(config, ker, p[0], p[1], alpha_of(p))
            t = score(config, variant, vc, phi)[0] + prior_term(p[0], p[1], c_sun)
            return t if np.isfinite(t) else 1e12
        return objective

    opts = OPTIONS["L-BFGS-B"]
    ker = kernels[(config, uni["mu"])]
    objective_uni = objective_for(ker, lambda p: uni["alpha"])
    grid = disc_grid_starts(config, lambda zt, zk: objective_uni([zt, zk]))
    best = minimise(objective_uni, disc_starts(config) + grid, disc_bounds(config), options=opts)
    vc, phi = stvg_predict(config, ker, best.x[0], best.x[1], uni["alpha"])
    m2, chi2 = score(config, variant, vc, phi)
    rows.append(row(variant, config, "stvg_universal", m2 + prior_term(best.x[0], best.x[1], c_sun), chi2,
                    best.x[0], best.x[1], uni))
    a_lo, a_hi = value("models.stvg_free_alpha_bounds")
    a_bounds = [(math.log(a_lo), math.log(a_hi))]
    zt0, zk0, _ = STATE["prior"][config]
    best_free = None
    for mu in stvg_mu_grid():
        ker = kernels[(config, mu)]
        res = minimise(objective_for(ker, lambda p: math.exp(p[2])),
                       [[zt0, zk0, g[0]] for g in interior_starts(a_bounds)]
                       + [[zt, zk, math.log(uni["alpha"])] for zt, zk in grid], disc_bounds(config) + a_bounds,
                       options=opts)
        if best_free is None or res.fun < best_free[0].fun:
            best_free = (res, mu)
    res, mu = best_free
    vc, phi = stvg_predict(config, kernels[(config, mu)], res.x[0], res.x[1], math.exp(res.x[2]))
    m2, chi2 = score(config, variant, vc, phi)
    rows.append(row(variant, config, "stvg_free", m2 + prior_term(res.x[0], res.x[1], c_sun), chi2,
                    res.x[0], res.x[1], {"alpha": math.exp(res.x[2]), "mu": float(mu)}))
    return rows


# ── driver ────────────────────────────────────────────────────────────────────

def write_rows(rows, header):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "a" if not header else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if header:
            w.writeheader()
        w.writerows(rows)


def summary():
    with open(OUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for variant in RADIAL_VARIANTS:
        sub = [r for r in rows if r["variant"] == variant]
        labels = [lab for _, lab in RECONSTRUCTIONS.values() if any(r["reconstruction"] == lab for r in sub)]
        if not labels:
            continue
        best = {c: min(float(r["BIC"]) for r in sub if r["reconstruction"] == c) for c in labels}
        print(f"\n=== {variant}: chi2_nu and Delta BIC per reconstruction ===")
        print(f"{'model':<20}{'k':>3} " + "".join(f"{c + ' chi2nu':>11}{'dBIC':>8}" for c in labels))
        for m in [m for m in MODELS if any(r["model"] == m for r in sub)]:
            cells = ""
            for c in labels:
                hit = next((r for r in sub if r["model"] == m and r["reconstruction"] == c), None)
                cells += f"{'':>19}" if hit is None else f"{float(hit['chi2_nu']):11.2f}{float(hit['BIC']) - best[c]:8.1f}"
            print(f"{m:<20}{MODELS[m]['k'] + 2:>3} {cells}")


def run(pool_map, configs, models):
    """Fit the given models; rows of other models already in fits.csv are kept."""
    t0 = time.time()
    algebraic = [m for m in ("baryonic", "veg_verlinde", "veg_verlinde_free", "fr_bounded", "fr_unbounded", "cdm_nfw",
                             "cdm_einasto") if m in models]
    rows = []
    for out in pool_map(fit_algebraic, [(c, m) for c in configs for m in algebraic]):
        rows += out
        print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} {out[0]['model']}", flush=True)
    solved = [m for m in (*QUMOND, "reg_dms") if m in models]
    for out in pool_map(fit_grid_search, [(c, m) for c in configs for m in solved]):
        rows += out
        print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} {out[0]['model']}", flush=True)
    if {"stvg_universal", "stvg_free"} & set(models):
        kernels = dict(pool_map(stvg_kernel, [(c, mu) for c in configs for mu in stvg_mu_grid()]))
        for c in configs:
            for v in RADIAL_VARIANTS:
                rows += [r for r in fit_stvg(c, v, kernels) if r["model"] in models]
        print(f"  [{time.time() - t0:7.0f} s] STVG", flush=True)
    tied = [m for m in vicinity.TIED_RM if m in models]
    for out in pool_map(fit_tied, [(c, v, m) for c in configs for v in RADIAL_VARIANTS for m in tied]):
        rows += out
        print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} {out[0]['model']} {out[0]['variant']}", flush=True)
    fitted_rm = [m for m in vicinity.FITTED_RM if m in models]
    for out in pool_map(fit_vicinity, [(c, v, m) for c in configs for v in RADIAL_VARIANTS for m in fitted_rm]):
        rows += out
        print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} {out[0]['model']} {out[0]['variant']}",
              flush=True)
    if "reg_free" in models:
        dms_rows = [r for r in rows if r["model"] == "reg_dms"]
        if not dms_rows and OUT_CSV.exists():
            with open(OUT_CSV, newline="", encoding="utf-8") as fh:
                dms_rows = [r for r in csv.DictReader(fh) if r["model"] == "reg_dms"]
        dms_disc = {(r["reconstruction"], r["variant"]): (float(r["z_thin"]), float(r["z_thick"])) for r in dms_rows}
        full, others = RADIAL_VARIANTS[0], RADIAL_VARIANTS[1:]
        full_fit = {}
        for out in pool_map(fit_reg_free, [(c, full, dms_disc.get((RECONSTRUCTIONS[c][1], full)), []) for c in configs]):
            rows += out
            p = json.loads(out[0]["parameters"])
            full_fit[out[0]["reconstruction"]] = [float(out[0]["z_thin"]), float(out[0]["z_thick"]), p["eps0"], p["Q"],
                                                  p["log10_rho_c"]]
            print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} reg_free {full}", flush=True)
        tasks = [(c, v, dms_disc.get((RECONSTRUCTIONS[c][1], v)), [full_fit[RECONSTRUCTIONS[c][1]]])
                 for c in configs for v in others]
        for out in pool_map(fit_reg_free, tasks):
            rows += out
            print(f"  [{time.time() - t0:7.0f} s] {out[0]['reconstruction']} reg_free {out[0]['variant']}", flush=True)
    labels = {RECONSTRUCTIONS[c][1] for c in configs}
    if OUT_CSV.exists() and set(models) != set(MODELS):
        with open(OUT_CSV, newline="", encoding="utf-8") as fh:
            rows += [r for r in csv.DictReader(fh) if r["model"] in MODELS
                     and not (r["model"] in models and r["reconstruction"] in labels)]
    order = {m: i for i, m in enumerate(MODELS)}
    rows.sort(key=lambda r: (RADIAL_VARIANTS.index(r["variant"]), r["reconstruction"], order[r["model"]]))
    write_rows(rows, header=True)
    print(f"Done in {(time.time() - t0) / 60:.1f} min: {OUT_CSV}")


def statistical_radial():
    """Model-independent rotation-curve points with their published uncertainties and the floor,
    without the systematic term; and the mask of the points outside the Wang et al. curve."""
    rows = [r for r in observations._read(observations.CATALOG)
            if r["kind"] == "direct_rotation" and r["used_in_fit"].lower() == "true"]
    rr = np.array([float(r["R_kpc"]) for r in rows])
    vv = np.array([float(r["vc_kms"]) for r in rows])
    ss = np.maximum(np.array([float(r["sigma_v_kms"]) for r in rows]), value("observations.sigma_v_floor"))
    outside = np.array([not r["dataset"].startswith("Wang2026") for r in rows])
    order = np.argsort(rr)
    return (rr[order], vv[order], ss[order]), outside[order]


def prediction(key, model, zt, zk, par):
    if model in vicinity.FITTED_RM:
        return predict_curl_free(key, [zt, zk, math.log10(par["s"]), math.log10(par["r_m"])],
                                 model in vicinity.ISOTROPIC)
    if model in vicinity.TIED_RM:
        return predict_tied(key, model, [zt, zk, math.log10(par["s"])])
    return predict(model, key, list(par.values()), zt, zk)


def chi2_by_term() -> None:
    """Radial and vertical terms of chi2 for the preferred model of each reconstruction (disc fitted,
    full radial vector) with the systematic uncertainties of the analysis and with the statistical
    uncertainties alone, and the statistical uncertainties of the radial points outside the Wang et al.
    (2026) curve as a fraction of v_c (paper, Sect. Physical interpretation, "Statistic scale")."""
    keys = {lab: key for key, (_, lab) in RECONSTRUCTIONS.items()}
    build_state(list(keys.values()))
    radial_stat, outside = statistical_radial()
    rv, zv, phi_obs, sig_phi_sys, sig_z = STATE["vertical"]
    sig_phi_stat = np.sqrt(np.maximum(
        sig_phi_sys ** 2 - (value("observations.phi_systematic_fraction") * phi_obs) ** 2, 0.0))
    n_rot, n_vert = len(STATE["radial"]["all"][0]), len(rv)

    frac = 100.0 * radial_stat[2][outside] / radial_stat[1][outside]
    p16, p84 = np.percentile(frac, value("reporting.interval_percentiles"))
    print(f"statistical uncertainty of the {outside.sum()} radial points outside the Wang et al. curve, "
          f"with the floor, in per cent of v_c: 16th-84th percentiles {p16:.2f}--{p84:.2f}")

    fits = reconstruction_fits("all")
    for lab, key in keys.items():
        sub = [r for r in fits if r["reconstruction"] == lab and r["model"] in TABLE_RECONSTRUCTIONS]
        best = min(sub, key=lambda r: float(r["BIC"]))
        zt, zk = float(best["z_thin"]), float(best["z_thick"])
        vc, phi = prediction(key, best["model"], zt, zk, json.loads(best["parameters"]))
        r_line = STATE["bases"][key]["r_line"]
        k = MODELS[best["model"]]["k"] + 2
        out = [lab, best["model"]]
        for name, radial, sphi in (("systematic budget", STATE["radial"]["all"], sig_phi_sys),
                                   ("statistical only", radial_stat, sig_phi_stat)):
            c_r = likelihood.radial_terms(vc, r_line, *radial)[0]
            c_z = likelihood.vertical_terms(phi, rv, zv, phi_obs, sphi, sig_z)[0]
            out.append(f"{name}: chi2_rad/N_rot {c_r / n_rot:.2f}, chi2_vert/N_vert {c_z / n_vert:.2f}, "
                       f"chi2_nu {(c_r + c_z) / (n_rot + n_vert - k):.2f}")
        print(" | ".join(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reconstructions", default=",".join(RECONSTRUCTIONS),
                        help="subset of " + ", ".join(RECONSTRUCTIONS))
    parser.add_argument("--models", default=",".join(MODELS), help="subset of the models (default: all)")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--chi2-by-term", action="store_true",
                        help="radial and vertical chi2 of the preferred models (outputs/chi2_by_term.txt)")
    args = parser.parse_args()
    if args.summary:
        summary()
        return
    if args.chi2_by_term:
        chi2_by_term()
        return
    configs = args.reconstructions.split(",")
    build_state(configs)
    if args.workers > 1:
        with get_context("fork").Pool(args.workers) as pool:
            run(pool.imap_unordered, configs, args.models.split(","))
    else:
        run(map, configs, args.models.split(","))
    summary()


if __name__ == "__main__":
    main()
