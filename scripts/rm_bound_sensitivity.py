"""Sensitivity of s/r_m-HMG with r_g = r to the upper bound of r_m (paper, App. B, Hyperconical modified gravity).

In s/r_m-HMG with r_g = r the radius r_m = r/s is clipped to models.hmg_rm_bounds. The test raises the upper
bound by diagnostics.rm_bound_extra_nodes nodes of quadrature.hmg_rm_vicinity with the same logarithmic
spacing, refits the model to the reconstructions and to the Monte Carlo ensembles in a copy of the package,
and compares -2 ln L with that of the fits of this package.

Usage (run by scripts/run_rm_bound_sensitivity.sh)
-----
  python scripts/rm_bound_sensitivity.py raise   --copy DIR   edit DIR/data/parameters.json
  python scripts/rm_bound_sensitivity.py compare --copy DIR   > outputs/rm_bound_sensitivity.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "hmg_s_rg"


def raise_bound(copy: Path) -> None:
    path = copy / "data" / "parameters.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    lo, hi = d["models"]["hmg_rm_bounds"]["value"]
    nodes = d["quadrature"]["hmg_rm_vicinity"]["value"]["rm_nodes"]
    extra = d["diagnostics"]["rm_bound_extra_nodes"]["value"]
    step = (math.log10(hi) - math.log10(lo)) / (nodes - 1)
    d["models"]["hmg_rm_bounds"]["value"] = [lo, round(10 ** (math.log10(hi) + extra * step), 6)]
    d["quadrature"]["hmg_rm_vicinity"]["value"]["rm_nodes"] = nodes + extra
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"r_m bounds {lo:g}-{hi:g} kpc ({nodes} nodes) -> {lo:g}-{d['models']['hmg_rm_bounds']['value'][1]:g} kpc "
          f"({nodes + extra} nodes)")


def _rows(path: Path, key) -> dict:
    with path.open(encoding="utf-8") as f:
        return {key(r): r for r in csv.DictReader(f) if r["model"] == MODEL}


def _s(row) -> str:
    p = json.loads(row["parameters"])
    return ", ".join(f"{k} {v:.3f}" for k, v in p.items() if isinstance(v, (int, float)))


def compare(copy: Path) -> None:
    upper = json.loads((copy / "data" / "parameters.json").read_text(encoding="utf-8"))["models"]["hmg_rm_bounds"]["value"][1]
    print(f"s/r_m-HMG with r_g = r, upper bound of r_m raised to {upper:g} kpc: change of -2 ln L (raised - adopted)")
    key = lambda r: (r["variant"], r["reconstruction"])  # noqa: E731
    a = _rows(ROOT / "outputs" / "reconstructions" / "fits.csv", key)
    b = _rows(copy / "outputs" / "reconstructions" / "fits.csv", key)
    d = {k: float(b[k]["m2lnL"]) - float(a[k]["m2lnL"]) for k in a}
    k = max(d, key=lambda k: abs(d[k]))
    print(f"reconstructions: {len(d)} fits; largest |change| {abs(d[k]):.3f} ({'/'.join(k)})")
    diffs = []
    for fa in sorted((ROOT / "outputs" / "ensembles").glob("*/*/fits.csv")):
        rel = fa.relative_to(ROOT / "outputs" / "ensembles")
        fb = copy / "outputs" / "ensembles" / rel
        ra, rb = _rows(fa, lambda r: r["draw"]), _rows(fb, lambda r: r["draw"])
        for draw in ra:
            diffs.append((float(rb[draw]["m2lnL"]) - float(ra[draw]["m2lnL"]), rel.parent.as_posix(), draw, ra[draw], rb[draw]))
    lo, hi = min(diffs, key=lambda t: t[0]), max(diffs, key=lambda t: t[0])
    print(f"ensembles: {len(diffs)} fits; largest decrease {-lo[0]:.3f} ({lo[1]}, draw {lo[2]}); "
          f"largest increase {hi[0]:.3f} ({hi[1]}, draw {hi[2]}: {_s(hi[3])} -> {_s(hi[4])})")
    print(f"largest |change| over all fits: {max(abs(d[k]), -lo[0], hi[0]):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["raise", "compare"])
    ap.add_argument("--copy", type=Path, required=True, help="copy of the package")
    args = ap.parse_args()
    (raise_bound if args.action == "raise" else compare)(args.copy.resolve())


if __name__ == "__main__":
    main()
