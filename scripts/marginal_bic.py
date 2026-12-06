"""Delta BIC marginalised over the baryonic model (vgrav.marginal).

Realisations are the four reconstructions MI, LW, B2, MM (one fit each,
outputs/reconstructions/fits.csv), with the effective number of reconstructions that
carry the evidence, and the realisations of each ensemble (outputs/ensembles).

Usage
-----
  python scripts/marginal_bic.py [--variant all]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.marginal import marginal_bic  # noqa: E402
from vgrav.registry import RECONSTRUCTIONS, TABLE_RECONSTRUCTIONS  # noqa: E402
from vgrav.results import ENSEMBLES, ensemble_bic, reconstruction_fits  # noqa: E402


def reconstructions(variant: str) -> None:
    rows = reconstruction_fits(variant)
    labels = [lab for _, lab in RECONSTRUCTIONS.values()]
    out = {m: marginal_bic(np.array([float(next(r["BIC"] for r in rows if r["model"] == m and r["reconstruction"] == c))
                                     for c in labels])) for m in TABLE_RECONSTRUCTIONS}
    best = min(v[0] for v in out.values())
    print(f"% one fit per reconstruction, variant {variant}: Delta BIC^marg over {', '.join(labels)} "
          "(effective number of reconstructions)")
    for m, (b, n) in sorted(out.items(), key=lambda kv: kv[1][0]):
        print(f"{m:<20} {b - best:9.1f}   ({n:.2f})")


def fitted(variant: str, n, model: str) -> bool:
    """Whether the model has been fitted to every realisation of ensemble n."""
    try:
        ensemble_bic(variant, n, [model])
    except KeyError:
        return False
    return True


def ensembles(variant: str) -> None:
    """Delta BIC^marg of the models fitted to every realisation of each ensemble (-- otherwise)."""
    res = {}
    for n in ENSEMBLES:
        models = [m for m in TABLE_RECONSTRUCTIONS if fitted(variant, n, m)]
        marg = {m: marginal_bic(b)[0] for m, b in ensemble_bic(variant, n, models).items()}
        best = min(marg.values())
        res[n] = {m: v - best for m, v in marg.items()}
    print(f"% ensembles, variant {variant}: Delta BIC^marg over the realisations of each ensemble")
    print(f"{'model':<20}" + "".join(f"{'ensemble ' + str(n):>12}" for n in res))
    last = res[ENSEMBLES[-1]]
    for m in sorted(TABLE_RECONSTRUCTIONS, key=lambda m: last.get(m, float("inf"))):
        print(f"{m:<20}" + "".join(f"{res[n][m]:12.1f}" if m in res[n] else f"{'--':>12}" for n in res))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="all")
    args = parser.parse_args()
    reconstructions(args.variant)
    print()
    ensembles(args.variant)


if __name__ == "__main__":
    main()
