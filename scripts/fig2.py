"""Fig. 2: models fitted to the realisations of ensemble 4 (MI+LW+B2+MM) and s-HMG of ensemble 1 (MI).

Curves are the median and 16th-84th percentiles over the realisations
(outputs/ensembles/all/ensemble{4,1}/model_<key>_*.csv); the shaded baryonic band is
the same interval of the realisations of ensemble 4 (outputs/baryons/ensemble4/). The
legend gives Delta BIC with the BIC of each model marginalised over the realisations
of ensemble 4 (vgrav.marginal); the s-HMG curve of ensemble 1 carries no value, since
its BIC refers to other realisations.

Usage
-----
  python scripts/fig2.py          # figs/fig2_physical_models.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.figures import MODEL_STYLES, plot_fig2  # noqa: E402
from vgrav.marginal import marginal_bic  # noqa: E402
from vgrav.registry import TABLE_ENSEMBLES  # noqa: E402
from vgrav.results import ensemble_bic  # noqa: E402

LABELS = {"baryonic": "Baryonic (Newtonian)", "qumond_standard": "QUMOND standard", "qumond_simple": "QUMOND simple",
          "qumond_mls": "QUMOND MLS", "veg_verlinde_free": r"VEG (Verlinde, free $a_0$)",
          "reg_dms": "ReG (DiskMass)", "fr_bounded": r"$f(\mathcal{R})$ ($\delta_{\rm sc}\leq 1/3$)",
          "stvg_universal": "STVG (universal)", "cdm_nfw": "CDM NFW", "cdm_einasto": "CDM Einasto",
          "hmg_s_rh": r"$sr_{\rm h}$-HMG (This Work)", "hmg_s_vertical_rh": r"$s/r_{\rm h}$-HMG (This Work)"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    marg = {m: marginal_bic(b)[0] for m, b in ensemble_bic("all", 4, TABLE_ENSEMBLES).items()}
    best = min(marg.values())
    values = {m: marg[m] - best for m in MODEL_STYLES}
    for m, v in sorted(values.items(), key=lambda kv: kv[1]):
        print(f"  {m:<20} Delta BIC_marg = {v:8.1f}")
    out = ROOT / "figs" / "fig2_physical_models.png"
    out.parent.mkdir(exist_ok=True)
    ens = ROOT / "outputs" / "ensembles" / "all"
    plot_fig2(models_dir=ens / "ensemble4", overlay_dir=ens / "ensemble1", baryons_dir=ROOT / "outputs" / "baryons" / "ensemble4",
              reconstructions=ROOT / "outputs" / "baryons" / "reconstructions.csv",
              observations=ROOT / "data" / "fig2_observational_data.csv", labels=LABELS, legend_values=values,
              output_path=out, dpi=args.dpi)
    print(f"Written {out}")


if __name__ == "__main__":
    main()
