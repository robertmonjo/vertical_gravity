"""Model comparison over the ensembles of 100 Monte Carlo baryonic realisations (MC100).

Every gravity model is fitted to every realisation of every ensemble and every radial data
vector, with the disc of the realisation fixed, by minimising -2 ln L of the kinematic
data (vgrav.likelihood). BIC = -2 ln L_max + k ln N, with k the gravity parameters and N
the kinematic points.

For each realisation (outputs/baryons/ensemble<n>/, or outputs/baryons/<label>/ for the
ensemble of a single reconstruction):
  v_N      circular speed of the realisation drawn from the band (band.csv); used by the
           models built on the circular speed of the baryons (HMG, f(R), VEG, STVG, and the
           CDM haloes, which are added to it);
           the vertical fields of the HMG models use rho and the gradient of its Poisson potential;
  rho      Imig-based density calibrated to v_N; used by QUMOND, STVG, refracted gravity
           and the mass of VEG;
  Phi_N    Newtonian potential of rho (mc100_baryonic_vertical.csv), to which the vertical
           field of the CDM haloes is added, and its circular speed (mc100_baryonic_radial.csv),
           used by the vertical field of f(R).

Output, for each radial data vector V and ensemble n (<label> for a single reconstruction):
  outputs/ensembles/<V>/ensemble<n>/fits.csv      draw, model, k, N, m2lnL, chi2, BIC, parameters
  outputs/ensembles/all/ensemble<n>/model_<key>_{radial,vertical}.csv   curves of every draw

Usage
-----
  python scripts/fit_ensembles.py --workers 24        (about 1 h on 32 cores)
  python scripts/fit_ensembles.py --workers 24 --ensembles LW,B2,MM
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
from vgrav.baryonic import build_mc100_draws, imig_calibrate_weights, imig_precompute, reconstruct_rho_from_weights  # noqa: E402
from vgrav.fitting import interior_starts, minimise  # noqa: E402
from vgrav.likelihood import minus_two_ln_l  # noqa: E402
from vgrav import vicinity  # noqa: E402
from vgrav.models import (einasto_density_from_local, einasto_mass, hmg_radial,  # noqa: E402
                          nfw_density_from_local, nfw_mass, nu_fr,
                          predict_qumond, predict_refracted_gravity, spherical_vc_and_phi, stvg_grid_kernel)
from vgrav.observations import RADIAL_VARIANTS, radial_variant_arrays, vertical_arrays  # noqa: E402
from vgrav.parameters import a0, a0_verlinde, value  # noqa: E402
from vgrav.registry import FITTING_METHOD, MODELS, gravity_space  # noqa: E402
from vgrav.results import ENSEMBLES, ensemble_dir  # noqa: E402
from vgrav.solver import axisymmetric_operator, gradients, make_grid, monopole_boundary  # noqa: E402

BARYONS = ROOT / "outputs" / "baryons"
OUT = ROOT / "outputs" / "ensembles"
QUMOND = {"qumond_simple": "simple", "qumond_standard": "standard", "qumond_mls": "mls"}
FITTED = ("veg_verlinde_free", "fr_bounded", "cdm_nfw", "cdm_einasto")
# s-HMG and s/r_m-HMG with r_g = r, in their anisotropic and isotropic versions: vertical field of
# s/r_m-HMG with the sphere radius tied to r (vgrav.vicinity.TIED_RM), s fitted by vgrav.vicinity.fit_tied
TIED = tuple(vicinity.TIED_RM)
# s/r_m-HMG, in both versions: vgrav.vicinity.fit with the vertical integral at fixed R (grid of starting
# points, then Nelder-Mead), refined with Nelder-Mead with the curl-free part of its correction
# (vgrav.vicinity.curl_free_potential), which defines the model, from that point and from the best
# start of the other intervals of r_m (vgrav.vicinity.refine)
VICINITY = vicinity.FITTED_RM
FIXED = ("baryonic", *QUMOND, "stvg_universal", "reg_dms", "veg_verlinde")
# refracted gravity with free parameters solves its field equation at every step of the
# minimisation and is fitted only on request (--models reg_free)
DEFAULT_MODELS = FIXED + FITTED + TIED + VICINITY
OPTIONS = {method: value(f"optimisers.{method}") for method in ("L-BFGS-B", "Nelder-Mead")}
STATE: dict = {}


# ── inputs ────────────────────────────────────────────────────────────────────

def read_curves(path: Path):
    """(coordinates, list of curves) of a file with columns R_kpc[, z_kpc], b1, b2, ..."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh)]
    header, rows = rows[0], [r for r in rows[1:] if not r[0].startswith("chi2")]
    draws = [i for i, h in enumerate(header) if h.startswith("b")]
    coords = np.array([[float(r[i]) for i, h in enumerate(header) if not h.startswith("b")] for r in rows])
    return coords, [np.array([float(r[i]) for r in rows]) for i in draws]


def load_ensemble(n: int, n_draws: int | None):
    base = BARYONS / ensemble_dir(n)
    r_coords, vc_poisson = read_curves(base / "mc100_baryonic_radial.csv")
    rz, phi_n = read_curves(base / "mc100_baryonic_vertical.csv")
    r_line, draws = build_mc100_draws(base / "band.csv")
    draws = draws[:n_draws] if n_draws else draws
    r_grid = r_coords[:, 0]
    return dict(r_grid=r_grid, rz=rz, vc_poisson=vc_poisson[:len(draws)], phi_n=phi_n[:len(draws)],
                v_n=[np.interp(r_grid, r_line, v) for _, v, _ in draws],
                weights=[imig_calibrate_weights(STATE["precomp"], v, r_line) for _, v, _ in draws])


def build_state(ensembles, n_draws):
    g = value("grid.cylindrical")
    grid = make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])
    vertical = vertical_arrays()
    radial = {v: radial_variant_arrays(v) for v in RADIAL_VARIANTS}
    r_max = {"radial": float(radial["all"][0].max()), "vertical": float(np.hypot(vertical[0], vertical[1]).max())}
    STATE.update(grid=grid, precomp=imig_precompute(grid), vertical=vertical, radial=radial, r_max=r_max,
                 vicinity_nodes=vicinity.fine_nodes(vertical[0], vertical[1]), coarse_interp=vicinity.coarse_to_grid(grid))
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    STATE["r_grid_nodes"] = np.maximum(np.hypot(rr, zz), 1e-6)
    STATE["ensembles"] = {n: load_ensemble(n, n_draws) for n in ensembles}
    for n, e in STATE["ensembles"].items():
        e["name"] = n


# ── predictions of one realisation ────────────────────────────────────────────

def enclosed_mass(rho):
    grid = STATE["grid"]
    lo, hi, n = value("grid.spherical_mass_grid")
    r_edges = np.geomspace(lo, hi, int(n))
    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    w = (rho * 2.0 * math.pi * RR * grid.dR * grid.dz).ravel()
    r = np.sqrt(RR ** 2 + ZZ ** 2).ravel()
    order = np.argsort(r)
    return r_edges, np.interp(r_edges, r[order], np.cumsum(w[order]))


def verlinde(ens, i, m_enc, a0_value):
    """Apparent dark matter of Verlinde (2016, Eq. 7.40) added to v_N."""
    r_edges, m = m_enc
    m_d = np.sqrt(np.maximum(a0_value * r_edges ** 2 / (6.0 * G) * np.gradient(m * r_edges, r_edges), 0.0))
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    vc_h, phi_h = spherical_vc_and_phi(ens["r_grid"], rv, zv, lambda r: np.interp(r, r_edges, m_d))
    return np.sqrt(ens["v_n"][i] ** 2 + vc_h ** 2), ens["phi_n"][i] + phi_h


def predict(model, ens, i, p):
    """Models with free gravity parameters p (fitted coordinates of vgrav.registry.gravity_space)."""
    r, rv, zv = ens["r_grid"], STATE["vertical"][0], STATE["vertical"][1]
    v_n, vc_p, phi_n = ens["v_n"][i], ens["vc_poisson"][i], ens["phi_n"][i]
    params = gravity_space(model, STATE["r_max"])[1](p)
    if model == "veg_verlinde_free":
        return verlinde(ens, i, ens["m_enc"][i], params["a0"])
    if model == "fr_bounded":
        nu = nu_fr(v_n ** 2 / np.maximum(r, 1e-8) / a0(), params["delta_sc"], params["x_c"])
        nu_z = nu_fr(vc_p ** 2 / np.maximum(r, 1e-8) / a0(), params["delta_sc"], params["x_c"])
        return np.sqrt(np.maximum(nu * v_n ** 2, 0.0)), np.interp(rv, r, nu_z, left=nu_z[0], right=nu_z[-1]) * phi_n
    if model in ("cdm_nfw", "cdm_einasto"):
        if model == "cdm_nfw":
            rho_s, rs = nfw_density_from_local(params["log10_rho_sun_GeV"], params["log10_r_s"])
            mass = lambda x: nfw_mass(x, rho_s, rs)  # noqa: E731
        else:
            rho_s, rs, al = einasto_density_from_local(params["log10_rho_sun_GeV"], params["log10_r_s"], params["alpha"])
            mass = lambda x: einasto_mass(x, rho_s, rs, al)  # noqa: E731
        vc_h, phi_h = spherical_vc_and_phi(r, rv, zv, mass)
        return np.sqrt(np.maximum(v_n ** 2 + vc_h ** 2, 0.0)), phi_n + phi_h
    raise ValueError(f"no prediction for {model!r}")


def vicinity_state(ens, i):
    """Vertical nodes, Newtonian spatial speed v^2 = r |grad Phi_N| at them and ln of the sphere
    means of the density of realisation i (vgrav.vicinity)."""
    grid = STATE["grid"]
    if "poisson" not in STATE:
        STATE["poisson"] = axisymmetric_operator(grid)
    nodes = STATE["vicinity_nodes"]
    _, fr, fz = nodes
    rho = realisation_rho(ens, i)
    g_r, g_z = vicinity.newtonian_field(grid, rho, STATE["poisson"], fr, fz)
    radius = np.hypot(fr, fz)
    v2 = np.maximum(radius * np.hypot(g_r, g_z), 1e-12)
    table = np.log(np.maximum(vicinity.sphere_means(grid, [rho], fr, fz)[0], 1e-30))
    mass = float(np.sum(rho * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
    d_r, d_z = gradients(grid, STATE["poisson"](4.0 * math.pi * G * rho, monopole_boundary(grid, mass)))
    v2_grid = np.maximum(STATE["r_grid_nodes"] * np.hypot(d_r, d_z), 1e-12)
    cache = OUT.parent / "vicinity_cache" / ensemble_dir(ens["name"]) / f"draw_{i + 1:03d}.npz"
    if cache.exists():
        coarse = np.load(cache)["table"]
    else:
        coarse = vicinity.sphere_means_coarse(grid, [rho])[0]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, table=coarse)
    return nodes, radius, v2, table, v2_grid, coarse


def predict_vicinity(ens, i, vstate, p, isotropic=False):
    """s/r_m-HMG for p = (log10 s, log10 r_m), with the vertical integral at fixed R."""
    nodes, radius, v2, table = vstate[:4]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    s = 10.0 ** p[0]
    x = vicinity.x_vicinity(v2, radius, vicinity.density_at(table, p[1]), s)
    return (hmg_radial(ens["v_n"][i] ** 2, ens["r_grid"], s),
            vicinity.vertical_potential(ens["phi_n"][i], x, nodes, rv, zv, v2 / radius if isotropic else None))


def predict_curl_free(ens, i, vstate, p, isotropic=False):
    """s/r_m-HMG with the curl-free part of its correction, for p = (log10 s, log10 r_m)."""
    grid = STATE["grid"]
    v2_grid, coarse = vstate[4], vstate[5]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    s = 10.0 ** p[0]
    rho_l = vicinity.density_on_grid(coarse, p[1], STATE["coarse_interp"], grid.shape)
    psi = vicinity.curl_free_potential(grid, STATE["poisson"],
                                       vicinity.correction_grid(v2_grid, STATE["r_grid_nodes"], rho_l, s, isotropic))
    return hmg_radial(ens["v_n"][i] ** 2, ens["r_grid"], s), vicinity.curl_free_vertical(ens["phi_n"][i], psi, grid, rv, zv)


def predict_tied(model, ens, i, vstate, log10_s):
    """s-HMG or s/r_m-HMG with r_g = r: as predict_curl_free with the sphere radius tied to r."""
    grid = STATE["grid"]
    v2_grid, coarse = vstate[4], vstate[5]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    s = 10.0 ** log10_s
    rho_l = vicinity.tied_density(coarse, model, s, STATE["coarse_interp"], grid.shape)
    psi = vicinity.curl_free_potential(grid, STATE["poisson"], vicinity.correction_grid(
        v2_grid, STATE["r_grid_nodes"], rho_l, s, model in vicinity.ISOTROPIC))
    return hmg_radial(ens["v_n"][i] ** 2, ens["r_grid"], s), vicinity.curl_free_vertical(ens["phi_n"][i], psi, grid, rv, zv)


def realisation_rho(ens, i):
    return reconstruct_rho_from_weights(ens["weights"][i], STATE["precomp"].stellar, STATE["precomp"].fixed, STATE["grid"])


def fixed_predictions(ens, i, models):
    """Models with no free gravity parameter, among those requested."""
    grid = STATE["grid"]
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    if "poisson" not in STATE:   # factorised once per process
        STATE["poisson"] = axisymmetric_operator(grid)
        STATE["yukawa"] = axisymmetric_operator(grid, mu=value("models.stvg_universal")["mu"])
    rho = realisation_rho(ens, i)
    mass = float(np.sum(rho * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
    boundary = monopole_boundary(grid, mass)
    out = {"baryonic": (ens["v_n"][i], ens["phi_n"][i])}
    for key, kind in QUMOND.items():
        if key in models:
            out[key] = predict_qumond(grid, rho, boundary, ens["r_grid"], rv, zv, kind, poisson=STATE["poisson"])
    if "stvg_universal" in models:
        stvg = value("models.stvg_universal")
        phi_grid = STATE["poisson"](4.0 * math.pi * G * rho, boundary)
        dv2, dphi = stvg_grid_kernel(grid, rho, stvg["mu"], ens["r_grid"], rv, zv, phi_n_grid=phi_grid,
                                     yukawa_solve=STATE["yukawa"])
        out["stvg_universal"] = (np.sqrt(np.maximum(ens["v_n"][i] ** 2 + stvg["alpha"] * dv2, 0.0)),
                                 ens["phi_n"][i] + stvg["alpha"] * dphi)
    if "reg_dms" in models:
        reg = value("models.refracted_dms")
        out["reg_dms"] = predict_refracted_gravity(grid, rho, ens["r_grid"], rv, zv, reg["eps0"], reg["Q"],
                                                   reg["log10_rho_c"])
    m_enc = enclosed_mass(rho)
    if "veg_verlinde" in models:
        out["veg_verlinde"] = verlinde(ens, i, m_enc, a0_verlinde())
    return {key: pred for key, pred in out.items() if key in models}, m_enc


def fit_reg_free(ens, i, m2):
    """Refracted gravity with eps0, Q and log10 rho_c free (Nelder-Mead from the starting
    points of the fits per reconstruction): -2 ln L, parameters and prediction."""
    rho = realisation_rho(ens, i)
    rv, zv = STATE["vertical"][0], STATE["vertical"][1]
    b = value("models.refracted_bounds")
    names = ("eps0", "Q", "log10_rho_c")
    bounds = [tuple(b[n]) for n in names]

    def solve(p):
        return predict_refracted_gravity(STATE["grid"], rho, ens["r_grid"], rv, zv, *p)

    def objective(p):
        with np.errstate(all="ignore"):
            t = m2(solve(p))[0]
        return t if np.isfinite(t) else 1e12

    dms, mcmc = value("models.refracted_dms"), value("models.refracted_mcmc_start")
    starts = [np.array([dms[n] for n in names]), np.array([mcmc[n] for n in names]), interior_starts(bounds)[0]]
    x = minimise(objective, starts, bounds, method="Nelder-Mead", options=value("optimisers.refracted_free")).x
    pred = solve(x)
    return pred, dict(zip(names, x))


def fit_draw(task):
    """All models for one realisation and every radial data vector."""
    n, i = task
    ens = STATE["ensembles"][n]
    models = STATE["models"]
    fixed, m_enc = fixed_predictions(ens, i, models)
    vstate = vicinity_state(ens, i) if set(models) & set(VICINITY + TIED) else None
    ens.setdefault("m_enc", {})[i] = m_enc
    results = {v: {} for v in STATE["variants"]}
    curves = {key: pred for key, pred in fixed.items()}
    for variant in STATE["variants"]:
        radial = STATE["radial"][variant]

        def m2(pred):
            return minus_two_ln_l(pred[0], ens["r_grid"], pred[1], radial, STATE["vertical"])

        for key, pred in fixed.items():
            results[variant][key] = m2(pred) + ({},)
        if "reg_free" in models:
            pred, params = fit_reg_free(ens, i, m2)
            results[variant]["reg_free"] = m2(pred) + (params,)
            if variant == "all":
                curves["reg_free"] = pred
        for model in (m for m in FITTED if m in models):
            bounds, to_params = gravity_space(model, STATE["r_max"])

            def objective(p):
                with np.errstate(all="ignore"):
                    t = m2(predict(model, ens, i, p))[0]
                return t if np.isfinite(t) else 1e12

            method = FITTING_METHOD.get(model, "L-BFGS-B")
            x = minimise(objective, interior_starts(bounds), bounds, method=method, options=OPTIONS[method]).x
            pred = predict(model, ens, i, x)
            results[variant][model] = m2(pred) + (to_params(x),)
            if variant == "all":
                curves[model] = pred
        for model in (m for m in TIED if m in models):
            def objective_tied(x):
                with np.errstate(all="ignore"):
                    t = m2(predict_tied(model, ens, i, vstate, x))[0]
                return t if np.isfinite(t) else 1e12

            x, _ = vicinity.fit_tied(objective_tied)
            pred = predict_tied(model, ens, i, vstate, x)
            results[variant][model] = m2(pred) + (gravity_space(model)[1]([x]),)
            if variant == "all":
                curves[model] = pred
        for model in (m for m in VICINITY if m in models):
            isotropic = model in vicinity.ISOTROPIC

            def objective(p):
                with np.errstate(all="ignore"):
                    t = m2(predict_vicinity(ens, i, vstate, p, isotropic))[0]
                return t if np.isfinite(t) else 1e12

            x0, _, starts = vicinity.fit(objective, with_starts=True)

            def objective_curl_free(p):
                with np.errstate(all="ignore"):
                    t = m2(predict_curl_free(ens, i, vstate, p, isotropic))[0]
                return t if np.isfinite(t) else 1e12

            x, _ = vicinity.refine(objective_curl_free, x0, starts)
            pred = predict_curl_free(ens, i, vstate, x, isotropic)
            results[variant][model] = m2(pred) + (vicinity.to_params(x),)
            if variant == "all":
                curves[model] = pred
    return n, i, results, curves


# ── output ────────────────────────────────────────────────────────────────────

def write_fits(n, results):
    """fits.csv of each radial variant; rows of models not refitted in this run are kept."""
    header = ["draw", "model", "k", "N", "m2lnL", "chi2", "BIC", "parameters"]
    for variant in STATE["variants"]:
        n_points = len(STATE["radial"][variant][0]) + len(STATE["vertical"][0])
        out = OUT / variant / ensemble_dir(n)
        out.mkdir(parents=True, exist_ok=True)
        rows = {}
        if (out / "fits.csv").exists():
            with open(out / "fits.csv", newline="", encoding="utf-8") as fh:
                rows = {(int(r["draw"]), r["model"]): [r[h] for h in header] for r in csv.DictReader(fh)
                        if r["model"] not in STATE["models"] and r["model"] in MODELS}
        for i in results:
            for model, (m2lnl, chi2, params) in results[i][variant].items():
                k = MODELS[model]["k"]
                rows[(i + 1, model)] = [i + 1, model, k, n_points, f"{m2lnl:.4f}", f"{chi2:.4f}",
                                        f"{m2lnl + k * math.log(n_points):.4f}",
                                        json.dumps({p: round(float(v), 6) for p, v in params.items()})]
        order = list(MODELS)
        with open(out / "fits.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            for key in sorted(rows, key=lambda dm: (dm[0], order.index(dm[1]))):
                w.writerow(rows[key])


def write_curves(n, curves):
    ens = STATE["ensembles"][n]
    out = OUT / "all" / ensemble_dir(n)
    draws = sorted(curves)
    labels = [f"b{i + 1}" for i in draws]
    for model in curves[draws[0]]:
        with open(out / f"model_{model}_radial.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["R_kpc"] + labels)
            for j, r in enumerate(ens["r_grid"]):
                w.writerow([f"{r:.6g}"] + [f"{curves[i][model][0][j]:.6g}" for i in draws])
        with open(out / f"model_{model}_vertical.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["R_kpc", "z_kpc"] + labels)
            for j, (r, z) in enumerate(ens["rz"]):
                w.writerow([f"{r:.6g}", f"{z:.6g}"] + [f"{curves[i][model][1][j]:.6g}" for i in draws])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ensembles", default=",".join(map(str, ENSEMBLES)),
                        help="numbers of reconstructions (1-4) or labels of single reconstructions")
    parser.add_argument("--n-draws", type=int, default=None, help="first N realisations only (testing)")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="models to fit (default: all but reg_free); the rows of the others are kept")
    parser.add_argument("--variants", default=",".join(RADIAL_VARIANTS), help="radial data vectors")
    args = parser.parse_args()
    ensembles = args.ensembles.split(",")
    STATE["models"] = set(args.models.split(","))
    STATE["variants"] = args.variants.split(",")
    unknown = (STATE["models"] - set(MODELS)) | (set(STATE["variants"]) - set(RADIAL_VARIANTS))
    if unknown:
        raise ValueError(f"unknown models or variants: {sorted(unknown)}")
    t0 = time.time()
    build_state(ensembles, args.n_draws)
    print(f"State ready in {time.time() - t0:.0f} s", flush=True)
    tasks = [(n, i) for n in ensembles for i in range(len(STATE["ensembles"][n]["weights"]))]
    results = {n: {} for n in ensembles}
    curves = {n: {} for n in ensembles}
    pool = get_context("fork").Pool(args.workers) if args.workers > 1 else None
    for k, (n, i, res, cur) in enumerate((pool.imap_unordered if pool else map)(fit_draw, tasks), 1):
        results[n][i], curves[n][i] = res, cur
        if k % 20 == 0 or k == len(tasks):
            print(f"  [{time.time() - t0:7.0f} s] realisations {k}/{len(tasks)}", flush=True)
    if pool:
        pool.close()
    for n in ensembles:
        write_fits(n, results[n])
        write_curves(n, curves[n])
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
