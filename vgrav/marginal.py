"""BIC marginalised over the baryonic model.

With the baryonic distribution treated as a nuisance with equal prior weight on N
realisations i, and exp(-BIC_i/2) as the evidence of a model at fixed baryons,

    BIC^marg = -2 ln[ (1/N) sum_i exp(-BIC_i / 2) ].

The effective number of realisations that carry the evidence is exp(H), with H the
entropy of the weights exp(-BIC_i/2) / sum_i exp(-BIC_i/2). The interval of Delta BIC^marg
comes from resampling the realisations with replacement (monte_carlo.bootstrap).
"""
from __future__ import annotations

import math

import numpy as np

from vgrav.parameters import value


def marginal_bic(bics: np.ndarray) -> tuple[float, float]:
    """(BIC^marg, effective number of realisations)."""
    b = np.asarray(bics, dtype=float)
    b0 = float(np.min(b))
    w = np.exp(-0.5 * (b - b0))
    p = w / w.sum()
    n_eff = math.exp(-float(np.sum(p[p > 0] * np.log(p[p > 0]))))
    return b0 - 2.0 * math.log(float(np.mean(w))), n_eff


def delta_marginal_bootstrap(bics: dict[str, np.ndarray]) -> dict[str, tuple[float, float, float]]:
    """(Delta BIC^marg, 16th and 84th percentiles over bootstrap resamples) of each model,
    from the BIC of every model on the same realisations; every resample draws the
    realisations with replacement and takes Delta with respect to its best model."""
    models = list(bics)
    stack = np.vstack([np.asarray(bics[m], dtype=float) for m in models])
    settings = value("monte_carlo.bootstrap")
    rng = np.random.default_rng(int(settings["seed"]))

    def deltas(idx):
        marg = np.array([marginal_bic(row[idx])[0] for row in stack])
        return marg - marg.min()

    base = deltas(np.arange(stack.shape[1]))
    boot = np.array([deltas(rng.integers(0, stack.shape[1], stack.shape[1])) for _ in range(int(settings["n_resamples"]))])
    lo, hi = np.percentile(boot, value("reporting.interval_percentiles"), axis=0)
    return {m: (float(base[k]), float(lo[k]), float(hi[k])) for k, m in enumerate(models)}
