"""Parameters of the analysis, read from data/parameters.json.

Every number that is not a universal constant, a unit conversion or part of the
definition of a model is defined in that file together with its unit and source,
and is accessed here by a dotted key, e.g. ``value("models.stvg_universal")["mu"]``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from vgrav._constants import C_KMS, KPC_KM, KPC_M, YEAR_S

PATH = Path(__file__).resolve().parent.parent / "data" / "parameters.json"


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def value(key: str):
    """Value of the entry ``section.name`` of data/parameters.json."""
    node = _table()
    for part in key.split("."):
        node = node[part]
    return node["value"]


# ── derived quantities in kpc and km/s units ─────────────────────────────────

def r_sun() -> float:
    """Galactocentric radius of the Sun [kpc]."""
    return float(value("galaxy.R_sun"))


def a0() -> float:
    """MOND acceleration scale [(km/s)^2 kpc^-1]."""
    return float(value("mond.a0")) * KPC_M / 1e6


def t0() -> float:
    """Age of the Universe [kpc (km/s)^-1]."""
    return float(value("cosmology.t0")) * 1e9 * YEAR_S / KPC_KM


def a_eg() -> float:
    """Emergent-gravity acceleration a_EG = c H0 / 6 [(km/s)^2 kpc^-1] (Verlinde 2016)."""
    return C_KMS * (float(value("cosmology.H0")) / 1000.0) / 6.0


def a0_verlinde() -> float:
    """a0 = c H0 of the apparent dark matter of Verlinde (2016, Eq. 7.40) [(km/s)^2 kpc^-1]."""
    return 6.0 * a_eg()
