"""Baryonic densities, weighted bands and Monte Carlo realisations.

Densities (Msun kpc^-3):
  stellar_density, gas_density, bulge_density
      stellar discs of Wang et al. (2026) after Lian et al. (2022), gas discs of
      McMillan (2017) and the two-Gaussian bulge of Wang et al. (2026);
  imig_stellar_density
      population-resolved stellar density of Imig et al. (2025).

Calibration: the Imig-based density (stars, gas and bulge) is multiplied by a smooth
radial correction so that its Newtonian circular speed matches a target curve
(imig_precompute, imig_calibrate_weights, calibrate_imig_draw).

Realisations: build_mc100_draws draws the circular speed of the baryons from a
weighted band (scripts/baryon_band.py) with a Gaussian-process copula.

All numbers are read from data/parameters.json.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

from vgrav.parameters import r_sun, value

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMIG_TABLE = DATA_DIR / "mw_density_params.fits"


# ── Parametric densities ──────────────────────────────────────────────────────

def _sech2(x: np.ndarray) -> np.ndarray:
    return 1.0 / np.cosh(x) ** 2


def stellar_density(R: np.ndarray, z: np.ndarray, thin: bool) -> np.ndarray:
    """Thin or thick stellar disc of Wang et al. (2026): broken exponential with a flat
    inner profile, exponential in z with a flaring scale height."""
    disc = value("wang_lian_disc.thin" if thin else "wang_lian_disc.thick")
    rho_sun = disc["rho_sun"] * 1e9
    R0 = r_sun()
    hz = disc["h_z_sun"] * np.exp(disc["A_flare"] * (R - R0))
    sigma_sun = 2.0 * disc["h_z_sun"] * rho_sun
    sigma_b = sigma_sun * math.exp((R0 - disc["R_b"]) / disc["h_outer"])
    sigma = np.where(R <= disc["R_b"], sigma_b, sigma_b * np.exp(-(R - disc["R_b"]) / disc["h_outer"]))
    return sigma / (2.0 * hz) * np.exp(-np.abs(z) / hz)


def gas_density(R: np.ndarray, z: np.ndarray, hi: bool) -> np.ndarray:
    """HI or H2 disc of McMillan (2017)."""
    p = value("gas.HI" if hi else "gas.H2")
    safe_R = np.maximum(R, 1e-4)
    return (p["Sigma0"] * 1e6 / (4.0 * p["z_d"]) * np.exp(-p["R_m"] / safe_R - safe_R / p["R_d"])
            * _sech2(z / (2.0 * p["z_d"])))


def bulge_density(R: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Spherical two-Gaussian bulge of Wang et al. (2026)."""
    r = np.sqrt(R * R + z * z)
    rho = np.zeros_like(r, dtype=float)
    for mass, sigma in value("bulge.gaussians"):
        rho += mass / ((2.0 * math.pi) ** 1.5 * sigma ** 3) * np.exp(-(r * r) / (2.0 * sigma * sigma))
    return rho


def disc_fractions(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractions of the surface density of stars and gas at R in the thin and thick discs
    of Wang et al. (2026); the rest is gas."""
    R = np.asarray(R, dtype=float)
    z0 = np.zeros_like(R)
    sigma = {}
    for name, thin in (("thin", True), ("thick", False)):
        d = value(f"wang_lian_disc.{name}")
        sigma[name] = stellar_density(R, z0, thin=thin) * 2.0 * (d["h_z_sun"] * np.exp(d["A_flare"] * (R - r_sun())))
    s_hi = gas_density(R, z0, hi=True) * 4.0 * value("gas.HI")["z_d"]
    s_h2 = gas_density(R, z0, hi=False) * 4.0 * value("gas.H2")["z_d"]
    total = np.maximum(sigma["thin"] + sigma["thick"] + s_hi + s_h2, 1e-30)
    return sigma["thin"] / total, sigma["thick"] / total


def disc_scale(f_thin: np.ndarray, f_thick: np.ndarray, z_thin: float, z_thick: float) -> np.ndarray:
    """Factor of the density when the thin and thick discs are multiplied by z_thin and z_thick."""
    return z_thin * f_thin + z_thick * f_thick + (1.0 - f_thin - f_thick)


# ── Imig et al. (2025) stellar density ────────────────────────────────────────

def _radial_broken_exp(h_r_in: float, h_r_out: float, r_peak: float, radius: np.ndarray) -> np.ndarray:
    """Broken-exponential radial profile of one population, normalised at the solar radius
    of Imig et al. (2025)."""
    r_norm = value("mcgaugh_imig.imig_R_sun")
    radius = np.abs(np.asarray(radius, dtype=float))
    norm_constant = -h_r_in * (r_peak - r_norm) + h_r_out * (r_peak - r_norm)
    values = np.where(radius <= r_peak,
                      np.exp(-h_r_in * (radius - r_norm) - norm_constant),
                      np.exp(-h_r_out * (radius - r_norm)))
    if r_peak <= r_norm:
        values = values * math.exp(norm_constant)
    return values


def _population_shape(RR: np.ndarray, ZZ: np.ndarray, params: np.ndarray) -> np.ndarray:
    h_r_in, h_r_out, h_z0, r_peak, a_flare = params
    h_z = h_z0 + a_flare * (np.abs(RR) - value("mcgaugh_imig.imig_R_sun"))
    h_z = np.maximum(h_z, value("galaxy.vertical_density_profile_floor_hz"))
    return _radial_broken_exp(h_r_in, h_r_out, r_peak, RR) * np.exp(-np.abs(ZZ) / h_z)


def _outer_taper(radius: np.ndarray) -> np.ndarray:
    """Unity inside the APOGEE domain, cosine to zero at the outer taper radius."""
    r_obs, r_zero = value("mcgaugh_imig.imig_taper")
    radius = np.asarray(radius, dtype=float)
    weight = np.ones_like(radius)
    weight[radius >= r_zero] = 0.0
    mid = (radius > r_obs) & (radius < r_zero)
    t = (radius[mid] - r_obs) / (r_zero - r_obs)
    weight[mid] = 0.5 * (1.0 + np.cos(math.pi * t))
    return weight


def imig_stellar_density(grid) -> np.ndarray:
    """Stellar density of the APOGEE populations of Imig et al. (2025) on a CylGrid, each
    population normalised to its published mass (data/mw_density_params.fits)."""
    from astropy.io import fits

    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    table = fits.getdata(str(IMIG_TABLE))
    valid = np.isfinite(table["LOG_STELLAR_MASS"]) & np.isfinite(table["PARAMS_MED"][:, 0])
    taper = _outer_taper(RR)
    volume = 2.0 * math.pi * RR * grid.dR * grid.dz
    density = np.zeros_like(RR)
    for params, log_mass in zip(table["PARAMS_MED"][valid], table["LOG_STELLAR_MASS"][valid]):
        shape = _population_shape(RR, ZZ, np.asarray(params, dtype=float)) * taper
        norm = float(np.sum(shape * volume))
        if norm > 0.0:
            density += float(10.0 ** log_mass) * shape / norm
    return density


# ── Calibration of the Imig-based density to a target circular speed ─────────

def control_radii() -> np.ndarray:
    return np.array([r_sun() if k == "R_sun" else float(k) for k in value("calibration.control_radii")])


def fit_radii() -> np.ndarray:
    lo, hi, n = value("calibration.fit_radii")
    return np.geomspace(lo, hi, int(n))


@dataclass
class ImigPrecomp:
    """Calibration basis: the potential of each radial slice of the stellar density."""
    grid: object
    stellar: np.ndarray     # Imig et al. (2025) stellar density
    gas: np.ndarray         # HI + H2
    bulge: np.ndarray
    fixed: np.ndarray       # gas + bulge
    phi_basis: list         # potential of hat_k(R) x stellar for each control radius
    phi_fixed: np.ndarray
    v2_basis: np.ndarray    # (n_fit, n_control) v^2 at the fit radii
    v2_fixed: np.ndarray
    A_bottom: np.ndarray    # smoothness and anchor rows of the least-squares system
    b_bottom: np.ndarray


def _hat_weights(radius: np.ndarray) -> list:
    knots = control_radii()
    weights = []
    for index in range(knots.size):
        values = np.zeros_like(knots)
        values[index] = 1.0
        weights.append(np.interp(radius, knots, values))
    return weights


def _interpolation_row(radius: float) -> np.ndarray:
    knots = control_radii()
    return np.array([np.interp(radius, knots, column) for column in np.eye(knots.size)])


def _constraint_rows() -> tuple[np.ndarray, np.ndarray]:
    """Second-difference smoothness, correction = 1 at R_sun and at the anchor radii."""
    n = control_radii().size
    strength = value("calibration.smoothness")
    sig_sun, sig_out = value("calibration.sigma_solar"), value("calibration.sigma_outer")
    smooth = np.zeros((n - 2, n))
    for row in range(n - 2):
        smooth[row, row:row + 3] = strength * np.array([1.0, -2.0, 1.0])
    anchors = [_interpolation_row(r_sun())[None, :] / sig_sun]
    anchors += [_interpolation_row(r)[None, :] / sig_out for r in value("calibration.anchor_radii")]
    b_anchor = [1.0 / sig_sun] + [1.0 / sig_out] * len(value("calibration.anchor_radii"))
    return np.vstack([smooth] + anchors), np.concatenate([np.zeros(n - 2), b_anchor])


def imig_precompute(grid) -> ImigPrecomp:
    """Solve the Newtonian potential of each slice of the calibration basis once."""
    from vgrav.solver import radial_v2, solve_newtonian

    RR, ZZ = np.meshgrid(grid.R, grid.z, indexing="ij")
    stellar = imig_stellar_density(grid)
    gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    bulge = bulge_density(RR, ZZ)
    fixed = gas + bulge
    r_fit = fit_radii()
    _, phi_fixed = solve_newtonian(grid, fixed)
    phi_basis, v2_cols = [], []
    for hat_k in _hat_weights(RR):
        _, phi_k = solve_newtonian(grid, hat_k * stellar)
        phi_basis.append(phi_k)
        v2_cols.append(radial_v2(grid, phi_k, r_fit))
    A_bottom, b_bottom = _constraint_rows()
    return ImigPrecomp(grid=grid, stellar=stellar, gas=gas, bulge=bulge, fixed=fixed,
                       phi_basis=phi_basis, phi_fixed=phi_fixed, v2_basis=np.column_stack(v2_cols),
                       v2_fixed=radial_v2(grid, phi_fixed, r_fit), A_bottom=A_bottom, b_bottom=b_bottom)


def imig_calibrate_weights(precomp: ImigPrecomp, target_v: np.ndarray, target_r: np.ndarray) -> np.ndarray:
    """Correction at the control radii that matches the circular speed target_v(target_r)."""
    from scipy.optimize import lsq_linear

    lo, hi = value("calibration.correction_bounds")
    target_fit = PchipInterpolator(target_r, target_v, extrapolate=True)(fit_radii())
    sigma_v2 = np.maximum(2.0 * target_fit * value("calibration.sigma_target"), 1.0)
    A = np.vstack([precomp.v2_basis / sigma_v2[:, None], precomp.A_bottom])
    b = np.concatenate([(target_fit ** 2 - precomp.v2_fixed) / sigma_v2, precomp.b_bottom])
    n = control_radii().size
    return lsq_linear(A, b, bounds=(np.full(n, lo), np.full(n, hi)), lsmr_tol="auto").x


def reconstruct_rho_from_weights(weights: np.ndarray, stellar: np.ndarray, fixed: np.ndarray, grid) -> np.ndarray:
    """Calibrated density: smooth correction x stellar + gas + bulge."""
    lo, hi = value("calibration.correction_bounds")
    correction = PchipInterpolator(control_radii(), weights, extrapolate=True)(grid.R)
    return np.clip(correction, lo, hi)[:, None] * stellar + fixed


def calibrate_imig_draw(precomp: ImigPrecomp, target_v: np.ndarray, target_r: np.ndarray) -> tuple:
    """Calibrated density, its mass and Newtonian potential, and the correction weights."""
    from vgrav.solver import solve_newtonian

    weights = imig_calibrate_weights(precomp, target_v, target_r)
    rho = reconstruct_rho_from_weights(weights, precomp.stellar, precomp.fixed, precomp.grid)
    mass, phi = solve_newtonian(precomp.grid, rho)
    return rho, mass, phi, weights


# ── Monte Carlo realisations of the circular speed of the baryons ─────────────

def load_baryon_band(path: Path) -> dict[str, np.ndarray]:
    """Weighted band written by scripts/baryon_band.py (R_kpc, p5, p16, center, p84, p95, ...)."""
    data: dict[str, list] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                data.setdefault(k, []).append(float(v))
    return {k: np.array(v) for k, v in data.items()}


def _knot_covariance() -> tuple[np.ndarray, np.ndarray]:
    logr = np.log(np.asarray(value("monte_carlo.knot_radii"), dtype=float))
    dist = logr[:, None] - logr[None, :]
    cov = np.exp(-0.5 * (dist / value("monte_carlo.lnR_correlation_length")) ** 2)
    return logr, cov + 1e-8 * np.eye(logr.size)


def _quantile_map(u_line, q05, q16, q50, q84, q95) -> np.ndarray:
    probs = np.asarray(value("reporting.band_percentiles"), dtype=float) / 100.0
    out = np.empty_like(u_line)
    for j in range(len(u_line)):
        out[j] = np.interp(u_line[j], probs, [q05[j], q16[j], q50[j], q84[j], q95[j]])
    return out


def build_mc100_draws(band_path: Path) -> tuple[np.ndarray, list]:
    """Realisations of the circular speed of the baryons from the band at band_path.

    Each realisation is a quantile curve u(R) of the band: a global level stratified
    over +- global_shift_sigma standard deviations plus a Gaussian-process shape on the
    knot radii, clipped to quantile_clip. Returns the radii and a list of
    (label, v(R), u(R)).
    """
    from scipy.stats import norm

    n_draws = int(value("monte_carlo.n_draws"))
    band = load_baryon_band(band_path)
    r_line = band["R_kpc"]
    q = [band[k] for k in ("p5", "p16", "center", "p84", "p95")]
    knot_logr, cov = _knot_covariance()
    line_logr = np.log(r_line)
    shift = value("monte_carlo.global_shift_sigma")
    u_global = norm.cdf(np.linspace(-shift, shift, n_draws))
    u_lo, u_hi = value("monte_carlo.quantile_clip")
    amplitude = value("monte_carlo.shape_amplitude")
    rng = np.random.default_rng(int(value("monte_carlo.seed")))
    draws = []
    for i in range(n_draws):
        z_raw = rng.multivariate_normal(np.zeros(knot_logr.size), cov)
        u_knots = np.clip(u_global[i] + amplitude * (ndtr(z_raw - z_raw.mean()) - 0.5), u_lo, u_hi)
        u_line = np.clip(PchipInterpolator(knot_logr, u_knots)(line_logr), u_lo, u_hi)
        draws.append((f"draw_{i + 1:02d}", _quantile_map(u_line, *q), u_line))
    return r_line, draws
