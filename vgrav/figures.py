"""Figures 1 and 2 of the paper."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from vgrav.parameters import r_sun, value

BARYON_COLOR = "#6baed6"

# colour of each model in Fig. 2, in the order of the legend; the line width grows
# linearly along this order from MODEL_WIDTH_RANGE[0] to MODEL_WIDTH_RANGE[1]
MODEL_COLORS: dict[str, str] = {
    "qumond_standard":   "#28cae0",
    "qumond_simple":     "#285ee0",
    "qumond_mls":        "#2800e0",
    "veg_verlinde_free": "#7b28e0",
    "reg_dms":           "#c928e0",
    "fr_bounded":        "#e0288b",
    "stvg_universal":    "#e03028",
    "cdm_nfw":           "#e09c28",
    "cdm_einasto":       "#b8e028",
    "hmg_s_rh":          "#4de028",
    "hmg_s_vertical_rh": "#0b7a3e",
}
MODEL_WIDTH_RANGE = (1.0, 3.3)
# colour, line style and width of each model in Fig. 2
MODEL_STYLES: dict[str, tuple[str, str, float]] = {"baryonic": ("#6baed6", "--", 1.5)} | {
    key: (color, "-", float(width))
    for (key, color), width in zip(MODEL_COLORS.items(), np.linspace(*MODEL_WIDTH_RANGE, len(MODEL_COLORS)))}
# s-HMG of another ensemble, drawn as a thin line
OVERLAY_COLOR = "#1a7a10"

RECONSTRUCTION_STYLES: dict[str, tuple[str, str]] = {
    "McGaugh2018_Imig2025": ("#d62728", "McGaugh/Imig"),
    "Wang2026_Lian2022":    ("#ff7f0e", "Wang/Lian"),
    "McMillan2017":         ("#2ca02c", "McMillan 2017"),
    "deSalas2019_B2":       ("#1f77b4", "de Salas 2019 B2"),
    "Barros2016_MI":        ("#9467bd", "Barros 2016 MI"),
}

# (substring of the dataset name, marker, colour, legend label, model-independent, filled)
DATA_STYLES = [
    ("Feng2026",                     "h", "#f781bf", "Feng et al. 2026 Cepheids", True, False),
    ("McClureDickey2016",            "o", "#009e73", "McClure-Griffiths & Dickey 2016 H I", True, False),
    ("McClureDickey2007",            "o", "#b54f12", "McClure-Griffiths & Dickey 2007 H I", True, False),
    ("Eilers2019_McGaugh2019",       "s", "#1b9e9a", "Eilers/McGaugh 2019 Gaia", True, False),
    ("Watkins2019",                  "v", "#888888", "Watkins 2019 TME", False, True),
    ("Deason2021",                   "*", "#888888", "Deason 2021 DF", False, True),
    ("Wang2020_Deason2012",          "^", "#888888", "Deason 2012 DF", False, True),
    ("Wang2020_",                    "x", "#888888", "Wang 2020 compilation", False, False),
    ("Bird2022_digitized_KG_Jeans",  "o", "#888888", "Bird 2022 KG Jeans", False, False),
    ("Bird2022_digitized_KG_TME",    "o", "#888888", "Bird 2022 KG TME", False, True),
    ("Bird2022_digitized_BHB_Jeans", "s", "#888888", "Bird 2022 BHB Jeans", False, False),
    ("Bird2022_digitized_BHB_TME",   "s", "#888888", "Bird 2022 BHB TME", False, True),
]

ARM_STYLES: dict[str, tuple[str, str]] = {
    "3-kpc": ("#1a78b4", "3-kpc Arm"),
    "Norma": ("#ef3b3a", "Norma Arm"),
    "Scutum-Centaurus": ("#22b98f", "Scutum–Centaurus Arm"),
    "Sagittarius-Carina": ("#ba5aa9", "Sagittarius–Carina Arm"),
    "Local": ("#78c7dd", "Local Arm"),
    "Perseus": ("#f39b45", "Perseus Arm"),
    "Outer": ("#a50f15", "Outer Arm"),
}


def read_curves(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(coordinates, curves[n_points, n_draws]) of a file with columns R_kpc[, z_kpc], b1, b2, ..."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header, rows = rows[0], rows[1:]
    draws = [i for i, h in enumerate(header) if h.startswith("b")]
    coords = np.array([[float(r[i]) for i, h in enumerate(header) if not h.startswith("b")] for r in rows])
    return (coords[:, 0] if coords.shape[1] == 1 else coords), np.array([[float(r[i]) for i in draws] for r in rows])


def _read_observations(path: Path) -> tuple[list[dict], list[dict]]:
    text_keys = {"type", "dataset", "source_paper", "tracer", "method", "in_chi2_fit"}
    radial, vertical = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed = {k: (v if k in text_keys else (float(v) if v.strip() else None)) for k, v in row.items()}
            (radial if row["type"] == "radial" else vertical).append(parsed)
    return radial, vertical


# ── Fig. 1 ────────────────────────────────────────────────────────────────────

def spiral_arm(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Galactocentric (x, y) of a kinked logarithmic arm (Reid et al. 2019), Sun on the +y axis."""
    beta = np.radians(np.linspace(*params["beta"], 1000))
    kink = math.radians(params["beta_kink"])
    psi = np.where(beta < kink, math.radians(params["psi"][0]), math.radians(params["psi"][1]))
    r = params["R_kink"] * np.exp(-(beta - kink) * np.tan(psi))
    return r * np.sin(beta), r * np.cos(beta)


def plot_fig1(grid, rho: np.ndarray, output_path: Path, dpi: int = 260) -> plt.Figure:
    """Fig. 1: face-on surface density of the baryonic template with the spiral arms of Reid
    et al. (2019) (left), and its density in the meridional plane (right). rho in Msun kpc^-3."""
    sigma_pc2 = np.trapezoid(rho, grid.z, axis=1) / 1e6
    rho_pc3 = rho / 1e9
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"wspace": 0.32})
    x = np.linspace(-26.0, 26.0, 460)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    sig_xy = np.interp(np.hypot(xx, yy), grid.R, sigma_pc2, right=0.0)
    im0 = ax0.pcolormesh(x, x, np.maximum(sig_xy, 1e-1), shading="auto", cmap="Greys",
                         norm=LogNorm(vmin=1e-1, vmax=1e3), alpha=0.72)
    for name, params in value("spiral_arms.arms").items():
        color, label = ARM_STYLES[name]
        ax0.plot(*spiral_arm(params), color=color, lw=2.4, alpha=0.9, label=label, zorder=5)
    ax0.scatter([0], [0], marker="*", s=95, color="black", zorder=8, label="Galactic centre")
    ax0.scatter([0], [r_sun()], marker=r"$\odot$", s=160, color="#f4df3a", zorder=9, linewidth=0.0, label="Sun")
    ax0.set_aspect("equal")
    ax0.set_xlim(-26, 26)
    ax0.set_ylim(-26, 26)
    ax0.set_xlabel(r"$x$ [kpc]")
    ax0.set_ylabel(r"$y$ [kpc]")
    ax0.legend(loc="lower left", fontsize=7.5, ncol=2, framealpha=0.85, handlelength=1.6)
    fig.colorbar(im0, ax=ax0, label=r"$\Sigma_b$ [$M_\odot$ pc$^{-2}$]", fraction=0.046, pad=0.02)
    ax0.text(0.03, 0.96, "(a)", transform=ax0.transAxes, va="top")

    upper = grid.z >= 0.0
    rr, zz = grid.R, grid.z[upper]
    im1 = ax1.pcolormesh(rr, zz, np.maximum(rho_pc3[:, upper].T, 1e-7), shading="auto", cmap="Greys",
                         norm=LogNorm(vmin=1e-7, vmax=1e1))
    cs = ax1.contour(rr, zz, np.log10(np.maximum(rho_pc3[:, upper].T, 1e-12)), levels=np.arange(-6, 1),
                     colors="white", linewidths=0.8, linestyles="solid")
    ax1.clabel(cs, fmt=lambda v: rf"$10^{{{int(v)}}}$", fontsize=7)
    ax1.set_xlim(0, 35)
    ax1.set_ylim(0, 8)
    ax1.set_xlabel(r"$R$ [kpc]")
    ax1.set_ylabel(r"$z$ [kpc]")
    fig.colorbar(im1, ax=ax1, label=r"$\rho_b$ [$M_\odot$ pc$^{-3}$]", fraction=0.046, pad=0.02)
    ax1.text(0.03, 0.96, "(b)", transform=ax1.transAxes, va="top")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return fig


# ── Fig. 2 ────────────────────────────────────────────────────────────────────

def plot_fig2(models_dir: Path, overlay_dir: Path, baryons_dir: Path, reconstructions: Path, observations: Path,
              labels: dict[str, str], legend_values: dict[str, float], output_path: Path, dpi: int = 220,
              legend_symbol: str = r"\Delta{\rm BIC}_{\rm marg}") -> plt.Figure:
    """Fig. 2: rotation curve (top) and vertical potential at the nine innermost radii (bottom).

    models_dir    model_<key>_{radial,vertical}.csv of one ensemble; every key of MODEL_STYLES is drawn
    overlay_dir   the same files of another ensemble, from which s-HMG is overlaid
    baryons_dir   mc100_baryonic_{radial,vertical}.csv of the ensemble of models_dir
    labels, legend_values   legend label and value of each model
    """
    smooth = value("figures.fig2_smoothing")
    sm_band = lambda v: gaussian_filter1d(v, sigma=smooth["band"])  # noqa: E731
    sm_model = lambda v: gaussian_filter1d(v, sigma=smooth["models"])  # noqa: E731
    radial_obs, vertical_obs = _read_observations(observations)
    models = {k: (read_curves(models_dir / f"model_{k}_radial.csv"), read_curves(models_dir / f"model_{k}_vertical.csv"))
              for k in MODEL_STYLES}
    overlay = (read_curves(overlay_dir / "model_hmg_s_radial.csv"), read_curves(overlay_dir / "model_hmg_s_vertical.csv"))
    r_bary, v_bary = read_curves(baryons_dir / "mc100_baryonic_radial.csv")
    zv_bary, phi_bary = read_curves(baryons_dir / "mc100_baryonic_vertical.csv")
    with open(reconstructions, newline="", encoding="utf-8") as fh:
        rec_rows = list(csv.DictReader(fh))
    r_rec = np.array([float(r["R_kpc"]) for r in rec_rows])

    plt.rcParams.update({"font.size": 11.0, "axes.labelsize": 12.0, "xtick.labelsize": 10.0,
                         "ytick.labelsize": 10.0, "legend.fontsize": 8.5})
    fig = plt.figure(figsize=(12.8, 12.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.10, 1.0], hspace=0.035, left=0.07, right=0.985,
                          bottom=0.055, top=0.87)
    gs_vert = gs[2].subgridspec(3, 3, hspace=0.32, wspace=0.12)
    ax = fig.add_subplot(gs[0])

    # baryonic band: percentiles of the realisations; curve of each reconstruction
    p5, p16, p84, p95 = (np.percentile(v_bary, q, axis=1) for q in (5, 16, 84, 95))
    ax.fill_between(r_bary, sm_band(p5), sm_band(p95), color=BARYON_COLOR, alpha=0.075, lw=0, zorder=0)
    ax.fill_between(r_bary, sm_band(p16), sm_band(p84), color=BARYON_COLOR, alpha=0.18, lw=0, zorder=0.05)
    for name, (color, _) in RECONSTRUCTION_STYLES.items():
        ax.plot(r_rec, [float(r[f"center_{name}"]) for r in rec_rows], color=color, lw=1.4, ls=":", alpha=0.65,
                zorder=0.08)

    model_handles = []
    for key, ((r, curves), _) in models.items():
        color, ls, lw = MODEL_STYLES[key]
        ax.fill_between(r, sm_model(np.percentile(curves, 16, axis=1)), sm_model(np.percentile(curves, 84, axis=1)),
                        color=color, alpha=0.08, lw=0)
        suffix = "" if key == "baryonic" else f" (${legend_symbol}={legend_values[key]:.1f}$)"
        h, = ax.plot(r, sm_model(np.median(curves, axis=1)), color=color, ls=ls, lw=lw, alpha=0.82, zorder=3,
                     label=labels[key] + suffix)
        if key != "baryonic":
            model_handles.append(h)
    (r_o, c_o), _ = overlay
    ax.fill_between(r_o, sm_model(np.percentile(c_o, 16, axis=1)), sm_model(np.percentile(c_o, 84, axis=1)),
                    color=OVERLAY_COLOR, alpha=0.08, lw=0)
    h, = ax.plot(r_o, sm_model(np.median(c_o, axis=1)), color=OVERLAY_COLOR, lw=1.6, alpha=0.92, zorder=4,
                 label=r"$s$-HMG+Imig (This Work)")
    model_handles.append(h)

    independent, dependent = [], []
    wang = sorted((r for r in radial_obs if r["dataset"] == "Wang2026_rotation_curve"), key=lambda r: r["R_kpc"])
    rw = np.array([r["R_kpc"] for r in wang])
    vw = np.array([r["vc_kms"] for r in wang])
    sw_obs = np.array([r["sigma_obs_kms"] for r in wang])
    independent.append(ax.fill_between(rw, vw - sw_obs, vw + sw_obs, color="#ff9999", alpha=0.32, lw=0,
                                       label="Wang et al. 2026 (obs. err.)"))
    independent.append(ax.errorbar(rw, vw, yerr=[r["sigma_vc_kms"] for r in wang], fmt="o", ms=5.0, color="black",
                                   lw=0.8, label="Wang et al. 2026 RC", zorder=8))
    for key, marker, color, label, model_independent, filled in DATA_STYLES:
        sub = [r for r in radial_obs if key in r["dataset"] and r["vc_kms"] is not None
               and not (key == "Wang2020_" and "Deason2012" in r["dataset"])]
        if not sub:
            continue
        ss = np.array([r["sigma_vc_kms"] or 0.0 for r in sub])
        h = ax.errorbar([r["R_kpc"] for r in sub], [r["vc_kms"] for r in sub], yerr=ss if np.any(ss > 0) else None,
                        fmt=marker, ms=9.0 if marker == "*" else 5.5, mfc=color if filled else "white", mec=color,
                        ecolor=color, alpha=0.72, lw=0.7, label=label, zorder=8)
        (independent if model_independent else dependent).append(h)

    ax.set_xscale("log")
    ax.set_xlim(2.0, 400.0)
    ax.set_ylim(0.0, 300.0)
    ax.set_xlabel(r"$R$ [kpc]")
    ax.set_ylabel(r"$v_c$ [km s$^{-1}$]")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 400])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "400"])
    ax.grid(True, which="major", color="0.88", lw=0.8)

    kw = dict(frameon=False, fontsize=9.0, title_fontsize=10.8, handlelength=1.2, handletextpad=0.3,
              columnspacing=0.6, labelspacing=0.08)
    fig.legend(handles=independent, loc="upper left", bbox_to_anchor=(0.015, 0.995), title="Model-independent obs.", **kw)
    fig.legend(handles=dependent, loc="upper left", bbox_to_anchor=(0.215, 0.995), title="Model-dependent obs.", **kw)
    baryon_handles = [Patch(facecolor=BARYON_COLOR, alpha=0.18, label=r"MC $p_{16}$–$p_{84}$"),
                      Patch(facecolor=BARYON_COLOR, alpha=0.075, label=r"MC $p_5$–$p_{95}$")]
    baryon_handles += [Line2D([], [], color=c, lw=1.4, ls=":", alpha=0.65, label=lab)
                       for c, lab in RECONSTRUCTION_STYLES.values()]
    fig.legend(handles=baryon_handles, loc="upper left", bbox_to_anchor=(0.405, 0.995), title=r"Baryonic ($v_N$)", **kw)
    fig.legend(handles=model_handles, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=2, frameon=False,
               title="Gravity models", fontsize=9.0, title_fontsize=10.8, handlelength=2.0, handletextpad=0.3,
               labelspacing=0.25, columnspacing=0.5)
    fig.add_subplot(gs[1]).axis("off")

    z_dense = np.linspace(0.0, 1.1, 80)

    def dense(z, phi):
        order = np.argsort(z)
        return PchipInterpolator(np.r_[0.0, z[order]], np.r_[0.0, phi[order]], extrapolate=True)(z_dense)

    for idx, R in enumerate(sorted(set(zv_bary[:, 0]))[:9]):
        axp = fig.add_subplot(gs_vert[idx // 3, idx % 3])
        obs = sorted((v for v in vertical_obs if abs(v["R_kpc"] - R) < 0.05), key=lambda v: v["z_kpc"])
        zo = np.array([v["z_kpc"] for v in obs])
        po = np.array([v["Phi_kms2"] for v in obs])
        so = np.array([v["sigma_Phi_kms2"] for v in obs])
        axp.fill_between(zo, po - so, po + so, color="#ff9999", alpha=0.28, lw=0)
        axp.errorbar(zo, po, yerr=so, xerr=[v["sigma_z_kpc"] for v in obs], fmt="o", ms=3.0, color="black",
                     elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=8)
        mask = np.abs(zv_bary[:, 0] - R) < 0.05
        zb = zv_bary[mask, 1]
        axp.fill_between(z_dense, dense(zb, np.percentile(phi_bary[mask], 16, axis=1)),
                         dense(zb, np.percentile(phi_bary[mask], 84, axis=1)), color=BARYON_COLOR, alpha=0.18, lw=0)
        axp.plot(z_dense, dense(zb, np.median(phi_bary[mask], axis=1)), color=BARYON_COLOR, lw=2.8, alpha=0.35)
        for key, (_, (zv, curves)) in models.items():
            if key == "baryonic":
                continue
            color, ls, lw = MODEL_STYLES[key]
            m = np.abs(zv[:, 0] - R) < 0.05
            axp.fill_between(z_dense, dense(zv[m, 1], np.percentile(curves[m], 16, axis=1)),
                             dense(zv[m, 1], np.percentile(curves[m], 84, axis=1)), color=color, alpha=0.08, lw=0)
            axp.plot(z_dense, dense(zv[m, 1], np.median(curves[m], axis=1)), color=color, ls=ls, lw=lw, alpha=0.88)
        zo_, co_ = overlay[1]
        m = np.abs(zo_[:, 0] - R) < 0.05
        axp.plot(z_dense, dense(zo_[m, 1], np.median(co_[m], axis=1)), color=OVERLAY_COLOR, lw=1.6, alpha=0.92)
        axp.set_title(rf"$R={R:.2f}$ kpc", pad=2, fontsize=11.5)
        axp.set_xlim(0, 1.12)
        axp.set_ylim(0, 1450)
        if idx % 3 == 0:
            axp.set_ylabel(r"$\Phi_z$ [km$^2$s$^{-2}$]")
        else:
            axp.tick_params(labelleft=False)
        if idx // 3 == 2:
            axp.set_xlabel(r"$z$ [kpc]")
        else:
            axp.tick_params(labelbottom=False)
        axp.grid(alpha=0.14)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return fig
