"""Readers of the fit results written by scripts/fit_reconstructions.py and scripts/fit_ensembles.py."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from vgrav.parameters import value

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
ENSEMBLES = (1, 2, 3, 4)
# ensembles of a single reconstruction; that of MI is ensemble 1
SINGLE_ENSEMBLES = ("LW", "B2", "MM")


def ensemble_dir(name) -> str:
    """Directory of an ensemble: ensemble<n> for the first n reconstructions, or the label of one reconstruction."""
    return f"ensemble{name}" if str(name).isdigit() else str(name)


def ensemble_reconstructions(name) -> list[str]:
    """Keys of the reconstructions (reconstructions.order) that an ensemble combines."""
    order = value("reconstructions.order")
    if str(name).isdigit():
        if not 1 <= int(name) <= len(order):
            raise ValueError(f"ensemble {name}: between 1 and {len(order)} reconstructions")
        return order[:int(name)]
    keys = [k for k in order if value("reconstructions.labels")[k] == name]
    if not keys:
        raise ValueError(f"no reconstruction labelled {name!r}")
    return keys


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def reconstruction_fits(variant: str) -> list[dict]:
    """Rows of outputs/reconstructions/fits.csv for one radial data vector."""
    return [r for r in _read(OUTPUTS / "reconstructions" / "fits.csv") if r["variant"] == variant]


def ensemble_bic(variant: str, n: int, models) -> dict[str, np.ndarray]:
    """BIC of each model for every realisation of ensemble n, in the order of the realisations."""
    rows = _read(OUTPUTS / "ensembles" / variant / ensemble_dir(n) / "fits.csv")
    table = {(r["model"], int(r["draw"])): float(r["BIC"]) for r in rows}
    draws = sorted({int(r["draw"]) for r in rows})
    return {m: np.array([table[(m, d)] for d in draws]) for m in models}
