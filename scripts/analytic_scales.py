"""Scales of the gravity models and time-scales quoted in the paper (Introduction, Discussion,
App. B), from data/parameters.json, the universal constants of vgrav/_constants.py, the data
and the outputs of scripts/baryonic_reconstructions.py and scripts/fit_reconstructions.py:

  emergent gravity      a_EG = c H0 / 6 and a_EG / a0 (Verlinde 2016)
  refracted gravity     critical density rho_c of the DiskMass parameters (Cesare et al. 2020)
  HMG                   vicinity ratio xi_s^2 = s^-3, cos(gamma_s)/gamma_s and the MOND scale
                        a_0,s = (2c/t0) cos(gamma_s)/gamma_s of the rotation curve in the disc,
                        for the s of s-HMG fitted with the disc factors free (outputs/reconstructions/
                        fits.csv, full radial vector); the largest v_H^2 / (12 v_N^2) at the radii of
                        the radial data, v_H = r / t0
  time-scales           orbital period at the solar circle and vertical oscillation period
                        2 pi / (4 pi G rho_0)^(1/2) of the local mid-plane baryonic density

Usage
-----
  python scripts/analytic_scales.py > outputs/analytic_scales.txt
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav._constants import C_KMS, G, KPC_CM, KPC_KM, KPC_M, MSUN_G, YEAR_S  # noqa: E402
from vgrav.baryonic import bulge_density, gas_density, stellar_density  # noqa: E402
from vgrav.models import hmg_angular_q_from_x  # noqa: E402
from vgrav.observations import CATALOG, catalog_points, load_rotation_curve  # noqa: E402
from vgrav.parameters import a0, a_eg, r_sun, t0, value  # noqa: E402
from vgrav.registry import RECONSTRUCTIONS  # noqa: E402
from vgrav.results import reconstruction_fits  # noqa: E402

CURVES = ROOT / "outputs" / "baryons" / "reconstructions.csv"
SOLAR_CIRCLE_DATASET = "Reid2019_ParallaxesMW"


def si_acceleration(a_kms2_kpc: float) -> float:
    """(km/s)^2 kpc^-1 to m s^-2."""
    return a_kms2_kpc * 1e6 / KPC_M


def myr(t_kpc_kms: float) -> float:
    """kpc (km/s)^-1 to Myr."""
    return t_kpc_kms * KPC_KM / YEAR_S / 1e6


def disc_plane_scale(s: float) -> tuple[float, float, float]:
    """(xi_s^2, cos(gamma_s)/gamma_s, a_0,s [(km/s)^2 kpc^-1]) in the disc, where xi_s^2 = s^-3
    (App. B, Eq. xi_s with v_H << v_N); x = 1 / xi_s is the speed ratio of vgrav.models.hmg_radial."""
    xi2 = s ** -3
    q = float(hmg_angular_q_from_x(np.array(1.0 / math.sqrt(xi2))))
    return xi2, q, 2.0 * C_KMS / t0() * q


def emergent_gravity() -> None:
    print("== emergent gravity (Verlinde 2016)")
    print(f"  a_EG = c H0 / 6 with H0 = {value('cosmology.H0'):g} km s^-1 Mpc^-1: {a_eg():.1f} km^2 s^-2 kpc^-1 "
          f"= {si_acceleration(a_eg()):.3e} m s^-2")
    print(f"  a_EG / a0, with a0 = {value('mond.a0'):g} m s^-2 the MOND scale of QUMOND: {a_eg() / a0():.3f}")


def refracted_gravity() -> None:
    log10_rho_c = value("models.refracted_dms")["log10_rho_c"]
    rho_c = 10.0 ** log10_rho_c * KPC_CM ** 3 / MSUN_G / 1e9
    print("\n== refracted gravity (Cesare et al. 2020)")
    print(f"  critical density rho_c of the DiskMass parameters, log10(rho_c / g cm^-3) = {log10_rho_c:g}: "
          f"{rho_c:.3e} Msun pc^-3")


def hmg() -> None:
    print("\n== HMG rotation curve in the disc")
    print(f"  t0 = {value('cosmology.t0'):g} Gyr")
    fits = {(r["reconstruction"], r["model"]): r for r in reconstruction_fits("all")}
    for _, label in RECONSTRUCTIONS.values():
        s = float(json.loads(fits[(label, "hmg_s")]["parameters"])["s"])
        xi2, q, a0s = disc_plane_scale(s)
        print(f"  s-HMG fitted with the disc factors free, {label}: s = {s:.3f} (1/s = {1.0 / s:.3f}); "
              f"xi_s^2 = s^-3 = {xi2:.3f}; cos(gamma_s)/gamma_s = {q:.4f}; a_0,s = {si_acceleration(a0s):.3e} m s^-2")
    for s in value("reporting.hmg_s_quoted"):
        xi2, q, a0s = disc_plane_scale(s)
        print(f"  s = {s:g}: xi_s^2 = {xi2:.3f}; cos(gamma_s)/gamma_s = {q:.4f}; a_0,s = {si_acceleration(a0s):.3e} m s^-2")
    r_data = np.sort(catalog_points()[0])
    with open(CURVES, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    radius = np.array([float(r["R_kpc"]) for r in rows])
    for key, label in RECONSTRUCTIONS.values():
        v_n = np.interp(r_data, radius, np.array([float(r[f"center_{key}"]) for r in rows]))
        ratio = (r_data / t0()) ** 2 / (12.0 * v_n ** 2)
        print(f"  largest v_H^2 / (12 v_N^2) at the radii of the {r_data.size} model-independent points "
              f"({r_data.min():.1f}--{r_data.max():.1f} kpc), v_N of {label}: {ratio.max():.2e} at R = {r_data[np.argmax(ratio)]:g} kpc")


def time_scales() -> None:
    print("\n== dynamical time-scales at the Sun")
    rot = load_rotation_curve()
    r_w = np.array([r["R_kpc"] for r in rot])
    v_w = np.array([r["vc_kms"] for r in rot])
    order = np.argsort(r_w)
    v_sun = float(np.interp(r_sun(), r_w[order], v_w[order]))
    print(f"  orbital period 2 pi R_sun / v_c at R_sun = {r_sun():g} kpc, v_c = {v_sun:.1f} km/s of the Wang et al. "
          f"(2026) rotation curve interpolated at R_sun: {myr(2.0 * math.pi * r_sun() / v_sun):.0f} Myr")
    with open(CATALOG, newline="", encoding="utf-8") as fh:
        solar = next(r for r in csv.DictReader(fh) if r["dataset"] == SOLAR_CIRCLE_DATASET)
    r0, v0 = float(solar["R_kpc"]), float(solar["vc_kms"])
    print(f"  orbital period 2 pi R_0 / v_c with the solar-circle point of Reid et al. (2019), R_0 = {r0:g} kpc, "
          f"v_c = {v0:g} km/s: {myr(2.0 * math.pi * r0 / v0):.0f} Myr")
    R, z = np.array([r_sun()]), np.array([0.0])
    parts = {"thin stellar disc": stellar_density(R, z, thin=True), "thick stellar disc": stellar_density(R, z, thin=False),
             "H I": gas_density(R, z, hi=True), "H2": gas_density(R, z, hi=False), "bulge": bulge_density(R, z)}
    rho0 = float(sum(float(p[0]) for p in parts.values()))
    print("  mid-plane baryonic density at R_sun (stellar discs of Wang et al. 2026, gas of McMillan 2017, bulge): "
          + ", ".join(f"{k} {float(p[0]) / 1e9:.4f}" for k, p in parts.items()) + f"; total {rho0 / 1e9:.4f} Msun pc^-3")
    print(f"  vertical oscillation period 2 pi / (4 pi G rho_0)^(1/2) for that total: "
          f"{myr(2.0 * math.pi / math.sqrt(4.0 * math.pi * G * rho0)):.0f} Myr")
    print(f"  age of the Universe t0: {value('cosmology.t0') * 1e3:.0f} Myr")


def main() -> None:
    emergent_gravity()
    refracted_gravity()
    hmg()
    time_scales()


if __name__ == "__main__":
    main()
