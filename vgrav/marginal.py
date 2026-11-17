"""BIC marginalised over the baryonic model.

With the baryonic distribution treated as a nuisance with equal prior weight on N
realisations i, and exp(-BIC_i/2) as the evidence of a model at fixed baryons,

    BIC^marg = -2 ln[ (1/N) sum_i exp(-BIC_i / 2) ].

The effective number of realisations that carry the evidence is exp(H), with H the
entropy of the weights exp(-BIC_i/2) / sum_i exp(-BIC_i/2).
"""
from __future__ import annotations

import math

import numpy as np


def marginal_bic(bics: np.ndarray) -> tuple[float, float]:
    """(BIC^marg, effective number of realisations)."""
    b = np.asarray(bics, dtype=float)
    b0 = float(np.min(b))
    w = np.exp(-0.5 * (b - b0))
    p = w / w.sum()
    n_eff = math.exp(-float(np.sum(p[p > 0] * np.log(p[p > 0]))))
    return b0 - 2.0 * math.log(float(np.mean(w))), n_eff
