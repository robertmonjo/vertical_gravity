"""Readers of the fit results written by scripts/fit_reconstructions.py and scripts/fit_ensembles.py."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
ENSEMBLES = (1, 2, 3, 4)


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def reconstruction_fits(variant: str) -> list[dict]:
    """Rows of outputs/reconstructions/fits.csv for one radial data vector."""
    return [r for r in _read(OUTPUTS / "reconstructions" / "fits.csv") if r["variant"] == variant]


def ensemble_bic(variant: str, n: int, models) -> dict[str, np.ndarray]:
    """BIC of each model for every realisation of ensemble n, in the order of the realisations."""
    rows = _read(OUTPUTS / "ensembles" / variant / f"ensemble{n}" / "fits.csv")
    table = {(r["model"], int(r["draw"])): float(r["BIC"]) for r in rows}
    draws = sorted({int(r["draw"]) for r in rows})
    return {m: np.array([table[(m, d)] for d in draws]) for m in models}
