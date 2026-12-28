"""Realisations of the baryonic ensembles and the inputs of the models at each one.

The realisations are those of scripts/fit_ensembles.py. For realisation i of an ensemble
(outputs/baryons/<ensemble>/):
  v_N          circular speed drawn from the band (band.csv, vgrav.baryonic.build_mc100_draws);
  rho          Imig-based density calibrated to v_N (vgrav.baryonic);
  Phi_N        Newtonian potential difference of rho at the vertical data (mc100_baryonic_vertical.csv);
  v_c,Poisson  circular speed of rho (mc100_baryonic_radial.csv).
The fits of the models are read from outputs/ensembles/<variant>/<ensemble>/fits.csv, and the
sphere means of s/r_m-HMG on the coarse nodes of vgrav.vicinity from outputs/vicinity_cache/,
where scripts/fit_ensembles.py stores them (they are computed and stored if absent or if they were
computed with other values of the parameters that fix them).
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vgrav import vicinity
from vgrav._constants import G
from vgrav.baryonic import build_mc100_draws, imig_calibrate_weights, imig_precompute, reconstruct_rho_from_weights
from vgrav.models import hmg_radial
from vgrav.parameters import value
from vgrav.results import OUTPUTS, ensemble_dir, ensemble_rows
from vgrav.solver import gradients, interp2, make_grid, monopole_boundary

BARYONS = OUTPUTS / "baryons"
VICINITY_CACHE = OUTPUTS / "vicinity_cache"
# parameters that fix the sphere means on the coarse nodes
SPHERE_MEAN_KEYS = ("grid.cylindrical", "models.hmg_rm_bounds", "quadrature.hmg_rm_vicinity",
                    "quadrature.hmg_rm_sphere_quadrature", "quadrature.hmg_rm_curl_free")


def analysis_grid():
    """Cylindrical grid of the analysis (grid.cylindrical)."""
    g = value("grid.cylindrical")
    return make_grid(r_min=0.0, r_max=g["R_max"], z_max=g["z_max"], nR=g["n_R"], nz=g["n_z"])


def read_curves(path: Path):
    """(coordinates, list of curves) of a file with columns R_kpc[, z_kpc], b1, b2, ..."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header, rows = rows[0], [r for r in rows[1:] if not r[0].startswith("chi2")]
    draws = [i for i, h in enumerate(header) if h.startswith("b")]
    coords = np.array([[float(r[i]) for i, h in enumerate(header) if not h.startswith("b")] for r in rows])
    return coords, [np.array([float(r[i]) for r in rows]) for i in draws]


@dataclass
class Ensemble:
    name: object
    grid: object
    precomp: object
    r_grid: np.ndarray
    v_n: list
    vc_poisson: list
    phi_n: list
    weights: list

    def __len__(self) -> int:
        return len(self.weights)

    def density(self, i: int) -> np.ndarray:
        """Calibrated baryonic density of realisation i on the grid [Msun kpc^-3]."""
        return reconstruct_rho_from_weights(self.weights[i], self.precomp.stellar, self.precomp.fixed, self.grid)


def load_ensemble(name, grid, n_draws: int | None = None) -> Ensemble:
    """The first n_draws realisations (all if None) of an ensemble (vgrav.results.ensemble_dir)."""
    precomp = imig_precompute(grid)
    base = BARYONS / ensemble_dir(name)
    r_coords, vc_poisson = read_curves(base / "mc100_baryonic_radial.csv")
    _, phi_n = read_curves(base / "mc100_baryonic_vertical.csv")
    r_line, draws = build_mc100_draws(base / "band.csv")
    draws = draws[:n_draws] if n_draws else draws
    r_grid = r_coords[:, 0]
    return Ensemble(name=name, grid=grid, precomp=precomp, r_grid=r_grid,
                    v_n=[np.interp(r_grid, r_line, v) for _, v, _ in draws],
                    vc_poisson=vc_poisson[:len(draws)], phi_n=phi_n[:len(draws)],
                    weights=[imig_calibrate_weights(precomp, v, r_line) for _, v, _ in draws])


def fitted(name, model: str, variant: str = "all") -> dict[int, tuple[dict, float]]:
    """{realisation (from 1): (parameters, -2 ln L)} of one model fitted to an ensemble."""
    return {int(r["draw"]): (json.loads(r["parameters"]), float(r["m2lnL"]))
            for r in ensemble_rows(variant, name) if r["model"] == model}


def newtonian_potential(grid, rho: np.ndarray, operator) -> np.ndarray:
    """Poisson potential of rho on the grid with the monopole boundary (operator of
    vgrav.solver.axisymmetric_operator(grid))."""
    mass = float(np.sum(rho * 2.0 * math.pi * grid.R[:, None] * grid.dR * grid.dz))
    return operator(4.0 * math.pi * G * rho, monopole_boundary(grid, mass))


def sphere_mean_settings() -> str:
    """Values of SPHERE_MEAN_KEYS, stored with each table of outputs/vicinity_cache/."""
    return json.dumps({k: value(k) for k in SPHERE_MEAN_KEYS}, sort_keys=True)


def stored_sphere_means(name, i: int, grid, density) -> np.ndarray:
    """Sphere means on the coarse nodes (vgrav.vicinity.sphere_means_coarse) of realisation i of ensemble
    name, whose density is density(); stored in outputs/vicinity_cache/ with sphere_mean_settings(), and
    computed again if the stored table was computed with other settings."""
    cache = VICINITY_CACHE / ensemble_dir(name) / f"draw_{i + 1:03d}.npz"
    settings = sphere_mean_settings()
    if cache.exists():
        with np.load(cache) as stored:
            if "settings" in stored.files and str(stored["settings"]) == settings:
                return stored["table"]
    table = vicinity.sphere_means_coarse(grid, [density()])[0]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, table=table, settings=np.array(settings))
    return table


def coarse_sphere_means(ens: Ensemble, i: int, rho: np.ndarray | None = None) -> np.ndarray:
    """Sphere means of realisation i on the coarse nodes (stored_sphere_means)."""
    return stored_sphere_means(ens.name, i, ens.grid, (lambda: ens.density(i)) if rho is None else (lambda: rho))


@dataclass
class VicinityInputs:
    nodes: tuple              # (radii, R, z) of the vertical integration (vgrav.vicinity.fine_nodes)
    radius: np.ndarray        # r = sqrt(R^2 + z^2) at the nodes
    v2: np.ndarray            # r |grad Phi_N| at the nodes
    log_means: np.ndarray     # ln of the sphere means at the nodes, (len(vicinity.log_rm_nodes()), nodes)
    r_grid_nodes: np.ndarray  # r at the nodes of the grid
    v2_grid: np.ndarray       # r |grad Phi_N| at the nodes of the grid
    coarse: np.ndarray        # sphere means on the coarse nodes (coarse_sphere_means)


def vicinity_inputs(ens: Ensemble, i: int, operator, vertical) -> VicinityInputs:
    """Inputs of the vertical field of the HMG models for realisation i, as in scripts/fit_ensembles.py."""
    grid = ens.grid
    rho = ens.density(i)
    nodes = vicinity.fine_nodes(vertical[0], vertical[1])
    _, fr, fz = nodes
    d_r, d_z = gradients(grid, newtonian_potential(grid, rho, operator))
    radius = np.hypot(fr, fz)
    v2 = np.maximum(radius * np.hypot(interp2(grid, d_r, fr, fz), interp2(grid, d_z, fr, fz)), 1e-12)
    log_means = np.log(np.maximum(vicinity.sphere_means(grid, [rho], fr, fz)[0], 1e-30))
    rr, zz = np.meshgrid(grid.R, grid.z, indexing="ij")
    r_grid_nodes = np.maximum(np.hypot(rr, zz), 1e-6)
    v2_grid = np.maximum(r_grid_nodes * np.hypot(d_r, d_z), 1e-12)
    return VicinityInputs(nodes=nodes, radius=radius, v2=v2, log_means=log_means, r_grid_nodes=r_grid_nodes,
                          v2_grid=v2_grid, coarse=coarse_sphere_means(ens, i, rho))


def curl_free_prediction(ens: Ensemble, i: int, inputs: VicinityInputs, operator, coarse_interp, vertical,
                         log10_s: float, log10_r_m: float, isotropic: bool = False):
    """s/r_m-HMG with the curl-free part of its correction (vgrav.vicinity.curl_free_potential), anisotropic
    or isotropic: v_c on ens.r_grid and Phi_z at the vertical data. coarse_interp:
    vgrav.vicinity.coarse_to_grid(grid)."""
    grid = ens.grid
    s = 10.0 ** log10_s
    rho_m = vicinity.density_on_grid(inputs.coarse, log10_r_m, coarse_interp, grid.shape)
    psi = vicinity.curl_free_potential(grid, operator, vicinity.correction_grid(inputs.v2_grid, inputs.r_grid_nodes,
                                                                                rho_m, s, isotropic))
    return (hmg_radial(ens.v_n[i] ** 2, ens.r_grid, s),
            vicinity.curl_free_vertical(ens.phi_n[i], psi, grid, vertical[0], vertical[1]))
