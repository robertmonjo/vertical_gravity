"""Readers of the fit results written by scripts/fit_reconstructions.py and scripts/fit_ensembles.py."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from vgrav.parameters import value

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
# ensembles of the paper: each reconstruction alone (that of MI is ensemble 1) and the four together (ensemble 4)
ENSEMBLES = (1, "LW", "B2", "MM", 4)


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


def ensemble_rows(variant: str, n) -> list[dict]:
    """Rows of outputs/ensembles/<variant>/<ensemble>/fits.csv."""
    return _read(OUTPUTS / "ensembles" / variant / ensemble_dir(n) / "fits.csv")


def ensemble_models(variant: str, n) -> list[str]:
    """Models fitted to every realisation of an ensemble."""
    rows = ensemble_rows(variant, n)
    draws = {r["draw"] for r in rows}
    return [m for m in dict.fromkeys(r["model"] for r in rows) if sum(r["model"] == m for r in rows) == len(draws)]


def ensemble_chi2_nu(variant: str, n, model: str) -> float:
    """Median over the realisations of chi2 / (N - k) of one model."""
    rows = [r for r in ensemble_rows(variant, n) if r["model"] == model]
    return float(np.median([float(r["chi2"]) / (int(r["N"]) - int(r["k"])) for r in rows]))


def ensemble_bic(variant: str, n, models) -> dict[str, np.ndarray]:
    """BIC of each model for every realisation of ensemble n, in the order of the realisations."""
    rows = _read(OUTPUTS / "ensembles" / variant / ensemble_dir(n) / "fits.csv")
    table = {(r["model"], int(r["draw"])): float(r["BIC"]) for r in rows}
    draws = sorted({int(r["draw"]) for r in rows})
    return {m: np.array([table[(m, d)] for d in draws]) for m in models}
