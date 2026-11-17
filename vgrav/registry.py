"""Gravity models compared in the paper: key, label of the tables and number of free
gravity parameters. The thin- and thick-disc factors add two parameters to every model
when they are fitted (one fit per reconstruction).
"""
from __future__ import annotations

import math

from vgrav.parameters import a0_verlinde, value

MODELS: dict[str, dict] = {
    "baryonic":          {"label": "Baryonic Newtonian", "k": 0},
    "qumond_simple":     {"label": "QUMOND Simple", "k": 0},
    "qumond_standard":   {"label": "QUMOND Standard", "k": 0},
    "qumond_mls":        {"label": "QUMOND MLS", "k": 0},
    "veg_verlinde":      {"label": r"VEG ($a_0=cH_0$)", "k": 0},
    "veg_verlinde_free": {"label": r"VEG free $a_0$", "k": 1},
    "fr_bounded":        {"label": r"$f(\mathcal{R})$ ($\delta_{\rm sc}\le1/3$)", "k": 2},
    "fr_unbounded":      {"label": r"$f(\mathcal{R})$-like, $\delta_{\rm sc}$ unbounded", "k": 2},
    "reg_dms":           {"label": "ReG (DiskMass)", "k": 0},
    "reg_free":          {"label": "ReG free", "k": 3},
    "stvg_universal":    {"label": "STVG (universal)", "k": 0},
    "stvg_free":         {"label": "STVG free", "k": 2},
    "cdm_nfw":           {"label": "CDM-NFW", "k": 2},
    "cdm_einasto":       {"label": "CDM-Einasto", "k": 3},
    "hmg_s":             {"label": r"$s\text{-}$HMG (This Work)", "k": 1},
    "hmg_s_rh":          {"label": r"$sr_\text{h}\text{-}$HMG (This Work)", "k": 2},
    "hmg_s_vertical_rh": {"label": r"$s/r_\text{h}\text{-}$HMG (This Work)", "k": 2},
}

# rows of the two BIC tables of the paper, in order (STVG free and the unbounded f(R)-like
# prescription are discussed in the text)
TABLE_RECONSTRUCTIONS = ["baryonic", "qumond_simple", "qumond_standard", "qumond_mls", "veg_verlinde",
                         "veg_verlinde_free", "fr_bounded", "reg_dms", "reg_free", "stvg_universal", "cdm_nfw",
                         "cdm_einasto", "hmg_s", "hmg_s_rh", "hmg_s_vertical_rh"]
TABLE_ENSEMBLES = [m for m in TABLE_RECONSTRUCTIONS if m != "reg_free"]

RECONSTRUCTIONS = {"mcgaugh_imig": ("McGaugh2018_Imig2025", "MI"), "lian_wang": ("Wang2026_Lian2022", "LW"),
                   "de_salas": ("deSalas2019_B2", "B2"), "mcmillan": ("McMillan2017", "MM")}


def gravity_space(model: str, r_data_max: dict | None = None):
    """(bounds in the fitted coordinates, function to the named parameters).

    r_h ranges from the inner limit of r_c to the largest radius of the data that the model
    clips (r_data_max["radial"] for sr_h-HMG, whose radial and vertical fields are clipped;
    r_data_max["vertical"], the largest r of the vertical points, for s/r_h-HMG): beyond it
    r_c = r at every data point and the prediction does not depend on r_h. HMG models are
    fitted with Nelder-Mead (FITTING_METHOD), since r_c is not differentiable in r_h.
    """
    ln = math.log
    s_lo, s_hi = (ln(x) for x in value("models.hmg_s_bounds"))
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
    if model == "hmg_s":
        return [(s_lo, s_hi)], lambda p: {"s": math.exp(p[0])}
    if model in ("hmg_s_rh", "hmg_s_vertical_rh"):
        r_hi = max(r_data_max["radial"], r_data_max["vertical"]) if model == "hmg_s_rh" else r_data_max["vertical"]
        return ([(s_lo, s_hi), (ln(value("models.hmg_rc_min")), ln(r_hi))],
                lambda p: {"s": math.exp(p[0]), "r_h": math.exp(p[1])})
    raise ValueError(f"no free gravity parameters for {model!r}")


FITTING_METHOD = {"hmg_s": "Nelder-Mead", "hmg_s_rh": "Nelder-Mead", "hmg_s_vertical_rh": "Nelder-Mead"}
