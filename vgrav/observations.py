"""Rotation-curve and vertical-potential data.

data/wang2026_rotation_curve.csv        Wang et al. (2026), Fig. 1: R_kpc, vc_kms,
                                        sigma_obs_kms (statistical), sigma_total_kms
                                        (statistical and systematic)
data/wang2026_vertical_potential.csv    Wang et al. (2026): R_kpc, z_kpc, sigma_z_kpc,
                                        Phi_kms2, sigma_Phi_kms2
data/fig2_observational_catalog.csv     all rotation-curve and mass constraints; the
                                        rows kind=direct_rotation, used_in_fit=true are
                                        the 152 model-independent points of the fits
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from vgrav.parameters import value

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATALOG = DATA_DIR / "fig2_observational_catalog.csv"
WANG_DATASET = "Wang2026_rotation_curve"
EILERS_DATASET = "Eilers2019_McGaugh2019_adjusted"
RADIAL_VARIANTS = ("all", "no_eilers", "no_wang", "overlap_correlated", "wang_only", "bird_jeans", "fig2_all")
# large-radius constraints drawn in Fig. 2 and absent from the 152 model-independent points:
# the Wang et al. (2020) compilation, the profiles of Bird et al. (2022) digitised from
# their Fig. 6 (Jeans and tracer-mass estimator) and the enclosed masses of Watkins et al.
# (2019) and Deason et al. (2021), as circular speeds
TRACER_KINDS = ("wang2020_compilation_not_fit", "bird2022_digitized_fig6", "enclosed_mass")
BIRD_JEANS_PREFIX = "Bird2022_digitized_"


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_rotation_curve() -> list[dict]:
    """Wang et al. (2026) rotation curve: R_kpc, vc_kms, sigma_obs_kms, sigma_total_kms."""
    return [{k: float(v) for k, v in row.items()} for row in _read(DATA_DIR / "wang2026_rotation_curve.csv")]


def vertical_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The 44 vertical points sorted by (R, z): rv, zv, Phi, sigma_Phi, sigma_z.

    sigma_Phi includes the systematic fraction of Phi of Wang et al. (2026) in quadrature.
    """
    rows = sorted(({k: float(v) for k, v in r.items()} for r in _read(DATA_DIR / "wang2026_vertical_potential.csv")),
                  key=lambda r: (r["R_kpc"], r["z_kpc"]))
    rv = np.array([r["R_kpc"] for r in rows])
    zv = np.array([r["z_kpc"] for r in rows])
    phi_obs = np.array([r["Phi_kms2"] for r in rows])
    sig_phi = np.array([r["sigma_Phi_kms2"] for r in rows])
    sig_z = np.array([r["sigma_z_kpc"] for r in rows])
    sig_phi = np.sqrt(sig_phi ** 2 + (value("observations.phi_systematic_fraction") * phi_obs) ** 2)
    return rv, zv, phi_obs, sig_phi, sig_z


def wang_systematic_fraction(R: np.ndarray) -> np.ndarray:
    """Fractional systematic error of the Wang et al. (2026) rotation curve at R:
    sqrt(sigma_total^2 - sigma_obs^2) / v_c of their points, interpolated in R (constant
    beyond their range) and limited to the 5-20 per cent they quote."""
    rot = load_rotation_curve()
    r_w = np.array([r["R_kpc"] for r in rot])
    frac = np.array([np.sqrt(max(r["sigma_total_kms"] ** 2 - r["sigma_obs_kms"] ** 2, 0.0)) / r["vc_kms"]
                     for r in rot])
    order = np.argsort(r_w)
    lo, hi = value("observations.vc_systematic_fraction_range")
    return np.clip(np.interp(R, r_w[order], frac[order]), lo, hi)


def catalog_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 152 model-independent points with their published uncertainties (floor
    observations.sigma_v_floor) and no systematic term, in catalogue order."""
    rows = [r for r in _read(CATALOG) if r["kind"] == "direct_rotation" and r["used_in_fit"].lower() == "true"]
    rr = np.array([float(r["R_kpc"]) for r in rows])
    vv = np.array([float(r["vc_kms"]) for r in rows])
    ss = np.maximum(np.array([float(r["sigma_v_kms"]) for r in rows]), value("observations.sigma_v_floor"))
    return rr, vv, ss


def radial_variant_arrays(variant: str = "all") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radial data vector, sorted by R: radii, circular speeds and uncertainties.

    all                 the 152 model-independent points of the catalogue
    no_eilers           without the Eilers/McGaugh curve, which overlaps the Wang curve
    no_wang             without the Wang curve
    overlap_correlated  all points, with the Wang and Eilers uncertainties multiplied by
                        sqrt(2) over their common radii (two fully correlated measurements)
    wang_only           the 34 points of Wang et al. (2026)
    bird_jeans          the 152 points and the 16 Jeans profile points of Bird et al. (2022)
    fig2_all            the 152 points and the 65 large-radius constraints of Fig. 2 (TRACER_KINDS)

    Uncertainties have the floor observations.sigma_v_floor; points outside the Wang
    curve receive the Wang systematic fraction at their radius in quadrature (the Wang
    uncertainties already include it).
    """
    if variant not in RADIAL_VARIANTS:
        raise ValueError(f"unknown radial variant {variant!r}")
    catalog = _read(CATALOG)
    rows = [r for r in catalog if r["kind"] == "direct_rotation" and r["used_in_fit"].lower() == "true"]
    tracers = [r for r in catalog if r["kind"] in TRACER_KINDS]
    if variant == "bird_jeans":
        rows += [r for r in tracers if r["dataset"].startswith(BIRD_JEANS_PREFIX) and "Jeans" in r["dataset"]]
    elif variant == "fig2_all":
        rows += tracers
    elif variant == "no_eilers":
        rows = [r for r in rows if r["dataset"] != EILERS_DATASET]
    elif variant == "no_wang":
        rows = [r for r in rows if r["dataset"] != WANG_DATASET]
    elif variant == "wang_only":
        rows = [r for r in rows if r["dataset"] == WANG_DATASET]
    rr = np.array([float(r["R_kpc"]) for r in rows])
    vv = np.array([float(r["vc_kms"]) for r in rows])
    ss = np.maximum(np.array([float(r["sigma_v_kms"]) for r in rows]), value("observations.sigma_v_floor"))
    dataset = np.array([r["dataset"] for r in rows])
    external = dataset != WANG_DATASET
    ss[external] = np.hypot(ss[external], wang_systematic_fraction(rr[external]) * vv[external])
    if variant == "overlap_correlated":
        in_w, in_e = dataset == WANG_DATASET, dataset == EILERS_DATASET
        lo = max(rr[in_w].min(), rr[in_e].min())
        hi = min(rr[in_w].max(), rr[in_e].max())
        ss[(in_w | in_e) & (rr >= lo) & (rr <= hi)] *= value("observations.overlap_error_inflation")
    order = np.argsort(rr)
    return rr[order], vv[order], ss[order]
