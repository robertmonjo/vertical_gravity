"""Bounded multi-start minimisation with starting points derived from the bounds only."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize


def interior_starts(bounds: list[tuple[float, float]]) -> list[np.ndarray]:
    """Grid of the points at 1/4, 1/2 and 3/4 of every interval (centre first)."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    grid = [lo + np.array(f) * (hi - lo) for f in itertools.product((0.25, 0.5, 0.75), repeat=len(bounds))]
    return sorted(grid, key=lambda x: float(np.sum(np.abs((x - lo) / (hi - lo) - 0.5))))


def minimise(objective, starts, bounds, method: str = "L-BFGS-B", options: dict | None = None):
    """Best of the minimisations from every start; RuntimeError if none gives a finite value."""
    best = None
    for x0 in starts:
        res = minimize(objective, np.asarray(x0, dtype=float), method=method, bounds=bounds, options=options or {})
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("no start gave a finite objective")
    return best
