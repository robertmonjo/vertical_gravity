"""Published baryonic mass models of the Milky Way and their Newtonian circular speed.

Five reconstructions (baryons only; every dark-halo component is excluded):

  McGaugh2018_Imig2025  McGaugh (2018, 2019) projected surface densities of bulge, stellar
                        disc and gas (data/MW2018modelWSD.dat), distributed vertically as
                        the Imig et al. (2025) stars and the gas and bulge of Wang et al.
                        (2026), and blended into that density beyond 25 kpc   (MI)
  Wang2026_Lian2022     stellar discs, gas and bulge of Wang et al. (2026)      (LW)
  deSalas2019_B2        model B2 of de Salas et al. (2019)                      (B2)
  McMillan2017          best-fitting model of McMillan (2017)                   (MM)
  Barros2016_MI         Barros et al. (2016) with the MI bulge (shown in Fig. 2 only)

Parameters are in data/parameters.json.
"""
from __future__ import annotations

import math

import numpy as np

from vgrav._constants import G
from vgrav.baryonic import DATA_DIR, bulge_density, gas_density, imig_stellar_density, stellar_density
from vgrav.parameters import value
from vgrav.solver import blend_outer, radial_speed, solve_newtonian

NAMES = ("McGaugh2018_Imig2025", "Wang2026_Lian2022", "McMillan2017", "deSalas2019_B2", "Barros2016_MI")


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def radial_grid() -> np.ndarray:
    """Radii of the baryonic curves: logarithmic segments of data/parameters.json."""
    segments = [np.geomspace(a, b, int(n)) for a, b, n in value("reconstructions.radial_grid")]
    return np.unique(np.concatenate(segments))


# ── densities [Msun kpc^-3] on a CylGrid ─────────────────────────────────────

def _mesh(grid):
    return np.meshgrid(grid.R, grid.z, indexing="ij")


def _column_normalised(shape: np.ndarray, sigma_target_pc2: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Rescale each column of `shape` so that its surface density is sigma_target."""
    current = np.trapezoid(shape, z, axis=1)
    target = np.asarray(sigma_target_pc2, dtype=float) * 1.0e6
    scale = np.divide(target, current, out=np.zeros_like(target), where=current > 0.0)
    return shape * scale[:, None]


def mcgaugh_imig(grid) -> np.ndarray:
    RR, ZZ = _mesh(grid)
    stellar = imig_stellar_density(grid)
    gas = gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False)
    bulge = bulge_density(RR, ZZ)
    table = np.loadtxt(DATA_DIR / "MW2018modelWSD.dat", comments="#")
    r_mc = table[:, 0]
    r_in, r_out = value("mcgaugh_imig.mcgaugh_blend")
    weight = 1.0 - _smoothstep((grid.R - r_in) / (r_out - r_in))

    def blended(shape, sigma_mc):
        baseline = np.trapezoid(shape, grid.z, axis=1) / 1.0e6
        inner = np.interp(grid.R, r_mc, sigma_mc, left=sigma_mc[0], right=sigma_mc[-1])
        return weight * inner + (1.0 - weight) * baseline

    return (_column_normalised(bulge, blended(bulge, table[:, 7]), grid.z)
            + _column_normalised(stellar, blended(stellar, table[:, 8]), grid.z)
            + _column_normalised(gas, blended(gas, table[:, 9]), grid.z))


def wang_lian(grid) -> np.ndarray:
    RR, ZZ = _mesh(grid)
    return (stellar_density(RR, ZZ, True) + stellar_density(RR, ZZ, False)
            + gas_density(RR, ZZ, True) + gas_density(RR, ZZ, False) + bulge_density(RR, ZZ))


def _sech2(x):
    return 1.0 / np.cosh(np.clip(x, -350.0, 350.0)) ** 2


def mcmillan2017(grid) -> np.ndarray:
    R, z = _mesh(grid)
    rho = np.zeros_like(R)
    for sigma0, rd, zd in value("mcmillan2017.discs"):
        rho += sigma0 * 1.0e6 / (2.0 * zd) * np.exp(-R / rd - np.abs(z) / zd)
    safe_R = np.maximum(R, 1.0e-4)
    for gas in ("gas.HI", "gas.H2"):
        p = value(gas)
        rho += (p["Sigma0"] * 1.0e6 / (4.0 * p["z_d"]) * np.exp(-p["R_m"] / safe_R - safe_R / p["R_d"])
                * _sech2(z / (2.0 * p["z_d"])))
    b = value("mcmillan2017.bulge")
    rp = np.sqrt(R * R + (z / b["q"]) ** 2)
    return rho + b["rho0"] / (1.0 + rp / b["r0"]) ** b["alpha"] * np.exp(-(rp / b["r_cut"]) ** 2)


def _hernquist(R, z, mass, scale):
    r = np.maximum(np.sqrt(R * R + z * z), 0.02)
    return mass * scale / (2.0 * math.pi * r * (r + scale) ** 3)


def desalas2019_b2(grid) -> np.ndarray:
    R, z = _mesh(grid)
    rho = _hernquist(R, z, *value("desalas2019_b2.bulge"))
    for mass, rd, zd in value("desalas2019_b2.discs"):
        rho += mass / (4.0 * math.pi * zd * rd * rd) * np.exp(-R / rd - np.abs(z) / zd)
    hi = value("desalas2019_b2.HI")
    rho0 = hi["M"] / (4.0 * math.pi * hi["z_d"] * hi["R_d"] * (hi["R_t"] + hi["R_d"]) * math.exp(-hi["R_t"] / hi["R_d"]))
    return rho + rho0 * np.exp(-R / hi["R_d"] - np.abs(z) / hi["z_d"])


def barros2016_mi(grid) -> np.ndarray:
    R, z = _mesh(grid)
    R0 = value("barros2016_mi.R0")
    safe_R = np.maximum(R, 0.02)
    rho = _hernquist(R, z, *value("barros2016_mi.bulge"))
    for rd, rch, hz, sigma_sun in value("barros2016_mi.stellar"):
        sigma = sigma_sun * 1.0e6 * np.exp(-(safe_R - R0) / rd - rch * (1.0 / safe_R - 1.0 / R0))
        rho += sigma / (2.0 * hz) * np.exp(-np.abs(z) / hz)
    c_norm, c_width = value("barros2016_mi.gas_vertical")
    for rd, rch, zhalf, sigma_sun, power in value("barros2016_mi.gas"):
        sigma = sigma_sun * 1.0e6 * np.exp(-(safe_R ** power - R0 ** power) / rd ** power
                                           - rch ** 2 * (1.0 / safe_R ** 2 - 1.0 / R0 ** 2))
        rho += sigma / (c_norm * zhalf) * np.exp(-(z / (c_width * zhalf)) ** 2)
    return rho


DENSITY = {"McGaugh2018_Imig2025": mcgaugh_imig, "Wang2026_Lian2022": wang_lian,
           "McMillan2017": mcmillan2017, "deSalas2019_B2": desalas2019_b2, "Barros2016_MI": barros2016_mi}


def circular_speed(grid, rho: np.ndarray, radii: np.ndarray) -> tuple[float, np.ndarray]:
    """Mass and Newtonian circular speed in the plane; beyond the grid, that of the enclosed mass."""
    lo, hi = value("grid.newtonian_blend")
    mass, phi = solve_newtonian(grid, rho)
    inner = radial_speed(grid, phi, np.minimum(radii, hi))
    outer = np.sqrt(G * mass / np.maximum(radii, 1.0e-30))
    return mass, blend_outer(radii, inner, outer, lo, hi)
