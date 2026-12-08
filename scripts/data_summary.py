"""Counts and ranges of the kinematic data quoted in the paper (Table 1, Sect. Kinematic data,
Sect. Model-dependent estimates at large radii), from the files of data/.

Radii and heights are printed at the precision of the data files; the paper rounds them.

Usage
-----
  python scripts/data_summary.py > outputs/data_summary.txt
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgrav.observations import (BIRD_JEANS_PREFIX, CATALOG, EILERS_DATASET, RADIAL_VARIANTS,  # noqa: E402
                                TRACER_KINDS, WANG_DATASET, load_rotation_curve, radial_variant_arrays,
                                vertical_arrays, wang_systematic_fraction)

# rotation-curve sources of the fits (catalogue datasets with kind=direct_rotation, used_in_fit=true),
# in the order of Table 1
FIT_SOURCES = (
    ("Wang et al. (2026) rotation curve", (WANG_DATASET,)),
    ("H I terminal velocities of McClure-Griffiths & Dickey (2007, 2016)",
     ("McClureDickey2007_Q4_terminal", "McClureDickey2016_Q1_terminal")),
    ("Gaia/APOGEE giants of Eilers et al. (2019) as compiled by McGaugh (2019)", (EILERS_DATASET,)),
    ("Cepheids of Feng et al. (2026)", ("Feng2026_Cepheids",)),
    ("solar-circle point of Reid et al. (2019)", ("Reid2019_ParallaxesMW",)),
)
# model-dependent estimates at large radii (catalogue kinds of vgrav.observations.TRACER_KINDS), in the order of Table 1
TRACER_SOURCES = (
    ("enclosed-mass estimates of Watkins et al. (2019) and Deason et al. (2021)", "enclosed_mass", "enclosed masses"),
    ("K-giant and BHB profiles of Bird et al. (2022), Jeans and tracer-mass estimator", "bird2022_digitized_fig6",
     "profile points of Bird et al. (2022)"),
    ("historical M(<R) compilation of Wang et al. (2020)", "wang2020_compilation_not_fit", "points of the compilation"),
)
VARIANT_NAMES = {
    "all": "the model-independent points, primary vector",
    "no_eilers": "without the Eilers/McGaugh curve",
    "no_wang": "without the Wang et al. (2026) curve",
    "overlap_correlated": "all points, overlap of the two curves treated as correlated",
    "wang_only": "Wang et al. (2026) curve alone",
    "bird_jeans": "with the Jeans profiles of Bird et al. (2022)",
    "fig2_all": "with all the model-dependent estimates at large radii",
}


def span(values) -> str:
    v = np.asarray(values, dtype=float)
    return f"{v.min():g}--{v.max():g}" if v.min() < v.max() else f"{v.min():g}"


def points(n: int) -> str:
    return f"{n} point" + ("" if n == 1 else "s")


def radii(rows: list[dict]) -> np.ndarray:
    return np.array([float(r["R_kpc"]) for r in rows])


def main() -> None:
    with open(CATALOG, newline="", encoding="utf-8") as fh:
        catalog = list(csv.DictReader(fh))
    fitted = [r for r in catalog if r["kind"] == "direct_rotation" and r["used_in_fit"].lower() == "true"]
    rv, zv, *_ = vertical_arrays()

    print("== Table 1, kinematic data")
    print(f"  vertical potential Phi_z(R, z) of Wang et al. (2026): {rv.size} points, R = {span(rv)} kpc, "
          f"|z| = {span(np.abs(zv))} kpc")
    for label, datasets in FIT_SOURCES:
        rows = [r for r in fitted if r["dataset"] in datasets]
        parts = f" ({' and '.join(str(sum(r['dataset'] == d for r in rows)) for d in datasets)})" if len(datasets) > 1 else ""
        print(f"  {label}: {points(len(rows))}{parts}, R = {span(radii(rows))} kpc")
    for label, kind, _ in TRACER_SOURCES:
        rows = [r for r in catalog if r["kind"] == kind]
        r_kpc = radii(rows)
        r_text = ", ".join(f"{x:g}" for x in sorted(r_kpc)) if len(rows) <= 2 else span(r_kpc)
        print(f"  {label} (comparison only): {points(len(rows))}, R = {r_text} kpc")

    print("\n== radial data vectors")
    wang = [r for r in fitted if r["dataset"] == WANG_DATASET]
    print(f"  model-independent rotation-curve points used in the fits: {len(fitted)}")
    print(f"  of which from the Wang et al. (2026) curve: {len(wang)}; from the other sources: {len(fitted) - len(wang)}")
    print(f"  outermost of the {len(fitted)} model-independent points: R = {radii(fitted).max():g} kpc")
    r_w = radii(wang)
    r_e = radii([r for r in fitted if r["dataset"] == EILERS_DATASET])
    print(f"  overlap of the Wang et al. (2026) and Eilers/McGaugh curves: R = "
          f"{max(r_w.min(), r_e.min()):g}--{min(r_w.max(), r_e.max()):g} kpc")
    tracers = [r for r in catalog if r["kind"] in TRACER_KINDS]
    jeans = [r for r in tracers if r["dataset"].startswith(BIRD_JEANS_PREFIX) and "Jeans" in r["dataset"]]
    print(f"  points of the Jeans profiles of Bird et al. (2022): {len(jeans)}, R = {span(radii(jeans))} kpc")
    parts = [f"{sum(r['kind'] == kind for r in tracers)} {name}" for _, kind, name in TRACER_SOURCES[::-1]]
    print(f"  model-dependent estimates at large radii: {len(tracers)} ({', '.join(parts)}), "
          f"R = {span(radii(tracers))} kpc")
    for v in RADIAL_VARIANTS:
        n_rad = radial_variant_arrays(v)[0].size
        print(f"  radial vector {v}, {VARIANT_NAMES[v]}: {n_rad} points, N = {n_rad + rv.size} with the vertical points")

    print("\n== systematic uncertainty of the radial points")
    rot = load_rotation_curve()
    frac = np.array([np.sqrt(max(r["sigma_total_kms"] ** 2 - r["sigma_obs_kms"] ** 2, 0.0)) / r["vc_kms"] for r in rot])
    print(f"  systematic fraction of v_c of the Wang et al. (2026) points, "
          f"sqrt(sigma_total^2 - sigma_obs^2) / v_c: {100 * frac.min():.1f}--{100 * frac.max():.1f} per cent")
    external = [r for r in fitted if r["dataset"] != WANG_DATASET]
    frac_ext = wang_systematic_fraction(radii(external))
    print(f"  systematic fraction of v_c added to the {len(external)} points outside the Wang et al. (2026) curve: "
          f"{100 * frac_ext.min():.1f}--{100 * frac_ext.max():.1f} per cent")


if __name__ == "__main__":
    main()
