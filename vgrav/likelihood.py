"""Likelihood of Wang et al. (2026) for the rotation curve and the vertical potential.

    -2 ln L = sum_i [ (v_mod(R_i) - v_i)^2 / sigma_v,i^2 + ln(2 pi sigma_v,i^2) ]
            + sum_j [ (Phi_mod,j - Phi_j)^2 / sigma_eff,j^2 + ln(2 pi sigma_eff,j^2) ]
            (+ the two local stellar densities, added by the fitting scripts)

with sigma_eff,j^2 = sigma_Phi,j^2 + (K_z,j sigma_z,j)^2 and K_z = dPhi_mod/dz of the
model. The radial log term does not depend on the model; the vertical one does,
through K_z.
"""
from __future__ import annotations

import numpy as np


def vertical_force_from_phi(phi: np.ndarray, rv: np.ndarray, zv: np.ndarray) -> np.ndarray:
    """K_z = dPhi/dz at each vertical point, by second-order differences along z at each R."""
    phi, rv, zv = (np.asarray(a, dtype=float) for a in (phi, rv, zv))
    kz = np.zeros_like(phi)
    for R in np.unique(rv):
        where = np.where(np.abs(rv - R) < 1e-8)[0]
        order = np.argsort(zv[where])
        kz_grp = np.gradient(phi[where][order], zv[where][order])
        kz[where] = kz_grp[np.argsort(order)]
    return kz


def radial_terms(vc_model: np.ndarray, r_model: np.ndarray, rr, vv, ss) -> tuple[float, float]:
    """(chi2, sum ln 2 pi sigma^2) of the radial data for v_c(r_model)."""
    vc_at = np.interp(rr, r_model, vc_model)
    return float(np.sum(((vc_at - vv) / ss) ** 2)), radial_log_term(ss)


def radial_log_term(ss: np.ndarray) -> float:
    return float(np.sum(np.log(2.0 * np.pi * np.asarray(ss, dtype=float) ** 2)))


def vertical_terms(phi_model, rv, zv, phi_obs, sig_phi, sig_z) -> tuple[float, float]:
    """(chi2, sum ln 2 pi sigma_eff^2) of the vertical data for the model Phi at the data points."""
    kz = vertical_force_from_phi(phi_model, rv, zv)
    var = sig_phi ** 2 + (kz * sig_z) ** 2
    return float(np.sum((phi_model - phi_obs) ** 2 / var)), float(np.sum(np.log(2.0 * np.pi * var)))


def minus_two_ln_l(vc_model, r_model, phi_model, radial, vertical) -> tuple[float, float]:
    """(-2 ln L of the kinematic data, chi2) for radial = (rr, vv, ss) and
    vertical = (rv, zv, phi_obs, sig_phi, sig_z)."""
    chi_r, log_r = radial_terms(vc_model, r_model, *radial)
    chi_z, log_z = vertical_terms(phi_model, *vertical)
    return chi_r + log_r + chi_z + log_z, chi_r + chi_z
