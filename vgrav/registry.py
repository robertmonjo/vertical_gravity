"""Gravity models compared in the paper: key, label of the tables and number of free
gravity parameters. The thin- and thick-disc factors add two parameters to every model
when they are fitted (one fit per reconstruction).
"""
from __future__ import annotations

import math

from vgrav import vicinity
from vgrav.parameters import a0_verlinde, value

MODELS: dict[str, dict] = {
    "baryonic":          {"label": "Baryonic Newtonian", "k": 0},
    "qumond_simple":     {"label": "QUMOND Simple", "k": 0},
    "qumond_standard":   {"label": "QUMOND Standard", "k": 0},
    "qumond_mls":        {"label": "QUMOND MLS", "k": 0},
    "veg_verlinde":      {"label": r"VEG ($a_0^{\rm VEG}=cH_0^{\rm VEG}$)", "k": 0},
    "veg_verlinde_free": {"label": r"VEG free $a_0^{\rm VEG}$", "k": 1},
    "fr_bounded":        {"label": r"$f(\mathcal{R})$ ($\delta_{\rm sc}\le1/3$)", "k": 2},
    "fr_unbounded":      {"label": r"$f(\mathcal{R})$-like, $\delta_{\rm sc}$ unbounded", "k": 2},
    "reg_dms":           {"label": "ReG (DiskMass)", "k": 0},
    "reg_free":          {"label": "ReG free", "k": 3},
    "stvg_universal":    {"label": "STVG (universal)", "k": 0},
    "stvg_free":         {"label": "STVG free", "k": 2},
    "cdm_nfw":           {"label": "CDM-NFW", "k": 2},
    "cdm_einasto":       {"label": "CDM-Einasto", "k": 3},
    # anisotropic and isotropic versions of the HMG models (vgrav.vicinity)
    "hmg_s":             {"label": r"$s\text{-}$HMG", "k": 1},
    "hmg_s_rg":          {"label": r"$s/r_m\text{-}$HMG, $r_g=r$", "k": 1},
    "hmg_s_rm":          {"label": r"$s/r_m\text{-}$HMG", "k": 2},
    "hmg_s_iso":         {"label": r"$s\text{-}$HMG", "k": 1},
    "hmg_s_rg_iso":      {"label": r"$s/r_m\text{-}$HMG, $r_g=r$", "k": 1},
    "hmg_s_rm_iso":      {"label": r"$s/r_m\text{-}$HMG", "k": 2},
}
HMG_ANISOTROPIC = ("hmg_s", "hmg_s_rg", "hmg_s_rm")
HMG_ISOTROPIC = tuple(vicinity.ISOTROPIC)
HMG = HMG_ANISOTROPIC + HMG_ISOTROPIC

# rows of the two BIC tables of the paper, in order (STVG free and the unbounded f(R)-like
# prescription are discussed in the text)
TABLE_RECONSTRUCTIONS = ["baryonic", "qumond_simple", "qumond_standard", "qumond_mls", "veg_verlinde",
                         "veg_verlinde_free", "fr_bounded", "reg_dms", "reg_free", "stvg_universal", "cdm_nfw",
                         "cdm_einasto", *HMG]
# heading rows of the BIC tables, before the first model of each group
TABLE_GROUPS = {HMG_ANISOTROPIC[0]: "HMG (This Work), anisotropic", HMG_ISOTROPIC[0]: "HMG (This Work), isotropic"}

RECONSTRUCTIONS = {"mcgaugh_imig": ("McGaugh2018_Imig2025", "MI"), "lian_wang": ("Wang2026_Lian2022", "LW"),
                   "de_salas": ("deSalas2019_B2", "B2"), "mcmillan": ("McMillan2017", "MM")}


def gravity_space(model: str, r_data_max: dict | None = None):
    """(bounds in the fitted coordinates, function to the named parameters).

    s-HMG and s/r_m-HMG with r_g = r are fitted in log10 s by vgrav.vicinity.fit_tied; s/r_m-HMG,
    whose every evaluation integrates the vertical field on fine nodes, by vgrav.vicinity.fit in
    (log10 s, log10 r_m); each in its anisotropic and isotropic versions.
    """
    ln = math.log
    cdm = value("models.cdm_bounds")
    if model in ("baryonic", "veg_verlinde"):
        return [], (lambda p: {}) if model == "baryonic" else (lambda p: {"a0": a0_verlinde()})
    if model == "veg_verlinde_free":
        fac = value("models.verlinde_a0_factor_range")
        return [(ln(a0_verlinde() / fac), ln(a0_verlinde() * fac))], lambda p: {"a0": math.exp(p[0])}
    if model in ("fr_bounded", "fr_unbounded"):
        fr = value("models.fr_bounds" if model == "fr_bounded" else "models.fr_unbounded_bounds")
        return [tuple(fr["log10_delta_sc"]), tuple(fr["log10_x_c"])], lambda p: {"delta_sc": 10.0 ** p[0], "x_c": 10.0 ** p[1]}
    if model == "cdm_nfw":
        return ([tuple(cdm["log10_rho_sun_GeV"]), tuple(cdm["log10_r_s"])],
                lambda p: {"log10_rho_sun_GeV": p[0], "log10_r_s": p[1]})
    if model == "cdm_einasto":
        return ([tuple(cdm["log10_rho_sun_GeV"]), tuple(cdm["log10_r_s"]), tuple(cdm["alpha_einasto"])],
                lambda p: {"log10_rho_sun_GeV": p[0], "log10_r_s": p[1], "alpha": p[2]})
    if model in vicinity.TIED_RM:
        return [tuple(math.log10(x) for x in value("models.hmg_s_bounds"))], lambda p: {"s": 10.0 ** p[-1]}
    if model in vicinity.FITTED_RM:
        return vicinity.bounds(), vicinity.to_params
    raise ValueError(f"no free gravity parameters for {model!r}")


FITTING_METHOD: dict[str, str] = {}
