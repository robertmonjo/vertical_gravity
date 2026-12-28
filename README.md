# vgrav: radial–vertical gravity decoupling in the Milky Way

Code and data that reproduce the tables and figures of

> R. Monjo and A. E. Sasi, *Radial–vertical gravity decoupling in the Milky Way: modified gravity and dark matter tests using Gaia DR3* (2026, in preparation).

Archived on Zenodo: https://doi.org/10.5281/zenodo.21048437 (all versions).

The package fits cold dark matter haloes and modified-gravity theories to a common Milky Way data vector, the 152 model-independent rotation-curve points listed below and the 44 vertical-potential measurements of Wang et al. (2026), and ranks them with the Bayesian information criterion (BIC). The baryons are taken from four published mass models of the Milky Way, either one at a time or through ensembles of 100 Monte Carlo realisations of their circular speed.

## Installation

```bash
git clone https://github.com/robertmonjo/vertical_gravity
cd vertical_gravity
pip install -r requirements-lock.txt   # exact environment of the paper (Python 3.12.3)
```

`requirements.txt` lists the same packages without pinned versions (NumPy, SciPy, Matplotlib, Astropy). With the pinned versions the figures are reproduced byte for byte; other versions give the same numbers and figures that differ only at the pixel level. The fits run in parallel with `multiprocessing` and the `fork` start method (Linux or macOS); with `--workers 1` they also run on Windows.

## Reproducing the paper

| Paper item | Command | Output | Time |
|---|---|---|---|
| Table 1, kinematic data: points and ranges of each data set; sizes of the radial data vectors; systematic fraction of the radial points | `python scripts/data_summary.py` | `outputs/data_summary.txt` | seconds |
| Table 1, baryonic mass of each reconstruction | `python scripts/baryonic_reconstructions.py` | `outputs/baryons/reconstruction_masses.csv` | 4 min |
| Mean weights of the reconstructions in the band (Sect. 2.2) | `python scripts/baryon_band.py --ensemble 4` | `outputs/baryons/ensemble4/band_weights.txt` | seconds |
| Agreement of the calibrated density with each realisation (Sect. 2.2) | `python scripts/baryonic_realisations.py --ensemble 4` | `outputs/baryons/ensemble4/calibration.txt` | 4 min |
| Table 2, model comparison per reconstruction: disc fixed (ensemble of each reconstruction alone and of the four) and disc fitted | `python scripts/bic_tables.py --rows-dir tables` | `tables/bic_reconstruction_rows.tex` | seconds |
| Table C1, realisations of the ensembles of Table 2 | the same | `tables/bic_mc100_rows.tex` | seconds |
| Tables C2-C7, the other radial vectors (`bird_jeans`, `fig2_all`, `no_eilers`, `no_wang`, `overlap_correlated`, `wang_only`) | `python scripts/bic_tables.py --variant <v> --rows-dir tables` | `tables/bic_reconstruction_rows_<v>.tex` | seconds |
| Delta BIC marginalised over the baryons | `python scripts/marginal_bic.py --variant <v>` | `outputs/marginal_bic_<v>.txt` | seconds |
| Statistics quoted in the text: Delta BIC ranges, realisation counts, fitted parameters (s, r_m, disc factors, f(R), refracted gravity, STVG), fits at the bounds of the disc densities, medians of s/r_m-HMG over the ensembles | `python scripts/results_summary.py` | `outputs/results_summary.txt` | seconds |
| Analytic scales: a_EG, rho_c of refracted gravity, a_0,s, time-scales at the Sun, v_H^2/(12 v_N^2) | `python scripts/analytic_scales.py` | `outputs/analytic_scales.txt` | seconds |
| Normalisation c_sun of each reconstruction at the Sun relative to the template and local densities of the template (Sect. 2.2, first line); radial and vertical chi2 of the best model of each reconstruction, with the systematic budget and with statistical errors only (Discussion, statistic scale) | `python scripts/fit_reconstructions.py --chi2-by-term` | `outputs/chi2_by_term.txt` | 6 min |
| Profile of s/r_m-HMG (anisotropic) in r_m (0.3-3 kpc), vicinity ratio and cos(gamma_s)/gamma_s at the vertical data, ensemble of the four reconstructions (Discussion) | `python scripts/hmg_vicinity_profile.py --workers 4` | `outputs/hmg_vicinity_profile.txt`, `.csv` | 20 min (4 min with the sphere means stored) |
| Pointwise field of the f(R) prescription: loop integrals and change of -2 ln L (App. B) | `python scripts/fr_pointwise_field.py --workers 2` | `outputs/fr_pointwise_field.txt`, `.csv` | 2 min |
| Accuracy of the sphere means and of the two definitions of Phi_z of s/r_m-HMG (App. B) | `python scripts/numerical_accuracy.py` | `outputs/numerical_accuracy.txt` | 30 s |
| Upper bound of r_m in s/r_m-HMG with r_g = r: change of -2 ln L when it is raised (App. B) | `WORKERS=24 bash scripts/run_rm_bound_sensitivity.sh` (refits in a copy of the package) | `outputs/rm_bound_sensitivity.txt` | 1 h (24 workers) |
| Radii of the McGaugh blend in the MI reconstruction: McGaugh stellar density at its inner radius, change of the circular speed and of the mass (App. A) | `python scripts/blend_sensitivity.py` | `outputs/blend_sensitivity.txt` | seconds |
| Refracted gravity with the DiskMass parameters: outer grid, permittivity at the vertical data, radius where the mid-plane density equals rho_c (App. B) | `python scripts/refracted_gravity_field.py` | `outputs/refracted_gravity_field.txt` | 2 min |
| Fig. 1 | `python scripts/fig1.py` | `figs/fig1_baryonic_density_spiral_tracers.png` | 1 min |
| Fig. 2 | `python scripts/fig2.py` | `figs/fig2_physical_models.png` | seconds |

These commands read the fits bundled in `outputs/`. The whole analysis is rebuilt in two steps:

```bash
bash scripts/run_baryonic_ensembles.sh                   # baryonic inputs, about 15 min
WORKERS=24 bash scripts/run_model_comparison.sh          # all fits, tables and figures, about 5.3 days with 24 workers (4.9 of them for refracted gravity with free parameters)
```

## Method

### Data

The rotation-curve vector contains the points of `data/fig2_observational_catalog.csv` with `kind = direct_rotation` and `used_in_fit = true`: 34 points of Wang et al. (2026), 38 points of Eilers et al. (2019) as rescaled by McGaugh (2019), 34 and 33 H I terminal-velocity points of McClure-Griffiths & Dickey (2007, 2016), 12 Cepheid speeds of Feng et al. (2026) and the solar-circle constraint of Reid et al. (2019). Their uncertainties have a floor (`observations.sigma_v_floor` in `data/parameters.json`). Points outside the Wang et al. curve receive in quadrature the systematic fraction of that curve at their radius, recovered from its total and statistical uncertainties; the vertical points receive 5 per cent of the potential (Wang et al. 2026). Seven radial vectors are compared (`vgrav.observations.radial_variant_arrays`):

| Variant | Points | Content |
|---|---|---|
| `all` | 152 | all model-independent points |
| `no_eilers` | 114 | without Eilers/McGaugh, which overlaps the Wang curve |
| `no_wang` | 118 | without the Wang curve |
| `overlap_correlated` | 152 | Wang and Eilers uncertainties multiplied by sqrt(2) over their common radii |
| `wang_only` | 34 | the Wang curve alone |
| `bird_jeans` | 168 | all model-independent points and the 16 Jeans profile points of Bird et al. (2022), 6 to 73 kpc |
| `fig2_all` | 217 | all model-independent points and the 65 large-radius constraints shown in Fig. 2, up to 300 kpc |

The large-radius constraints of `fig2_all` (catalogue kinds `wang2020_compilation_not_fit`, `bird2022_digitized_fig6` and `enclosed_mass`) are the compilation of Wang et al. (2020), the Jeans and tracer-mass-estimator profiles of Bird et al. (2022) and the enclosed masses of Watkins et al. (2019) and Deason et al. (2021), converted to circular speeds. The remaining rows of the catalogue (the masses within 200 kpc of Bird et al. 2022, and the curve of Eilers et al. 2019 as published, replaced by its rescaled version) are not used.

### Likelihood

    -2 ln L = sum_rad [ (v_mod - v)^2 / sigma_v^2 + ln(2 pi sigma_v^2) ]
            + sum_vert [ (Phi_mod - Phi)^2 / sigma_eff^2 + ln(2 pi sigma_eff^2) ]
            + sum_d ( (rho_d - rho_d,obs) / sigma_d )^2          (when the discs are fitted)

with `sigma_eff^2 = sigma_Phi^2 + (K_z sigma_z)^2` and `K_z` the vertical force of the model (`vgrav.likelihood`). The last term contains the measured local densities of the thin and thick discs (Wang et al. 2026). `BIC = -2 ln L_max + k ln N`, with N the number of data, including the two local densities when the discs are fitted.

### Baryons

1. **Reconstructions** (`scripts/baryonic_reconstructions.py`, `vgrav/reconstructions.py`). The baryonic densities of McGaugh (2016; surface densities of `data/MW2018modelWSD.dat`) with the stars of Imig et al. (2025) (MI), of Wang et al. (2026) with the discs of Lian et al. (2022) (LW), of de Salas et al. (2019, model B2) (B2) and of McMillan (2017) (MM), and that of Barros et al. (2016) for comparison, are solved with the Poisson equation on an axisymmetric grid; their circular speeds are in `outputs/baryons/reconstructions.csv`.
2. **Bands** (`scripts/baryon_band.py`). The ensembles contain each reconstruction alone (MI as `ensemble1`, LW, B2 and MM as `outputs/baryons/<label>/`) and the four together (`ensemble4`). At each radius the reconstructions are weighted by the inverse of their local chi2 against the 152 points, with a Gaussian kernel in ln R; each carries a fractional uncertainty that rises outwards. Output: `band.csv` in the directory of each ensemble.
3. **Realisations** (`scripts/baryonic_realisations.py`). 100 circular-speed curves are drawn from each band with a Gaussian-process copula. For each one, the stellar density of Imig et al. (2025), with the gas and bulge of Wang et al. (2026), is multiplied by a smooth radial correction so that its Newtonian circular speed matches the curve, and its potential is solved on the grid. Output: `mc100_baryonic_{radial,vertical}.csv` in the same directory.

### Two frameworks

* **Monte Carlo ensembles, disc fixed** (`scripts/fit_ensembles.py`). Every model is fitted to every realisation with its disc fixed. Output: `fits.csv` in `outputs/ensembles/<variant>/<ensemble>/` and the curves of every realisation in `outputs/ensembles/all/`. The BIC marginalised over the realisations, with its bootstrap interval (`monte_carlo.bootstrap`), gives the main comparison of the paper. Refracted gravity with free parameters solves its field equation at every step of the minimisation (about 10 core-hours per realisation, for the seven radial vectors together) and is fitted only with `--models reg_free`, to the five ensembles and every radial vector; the rows of the other models are kept.
* **One fit per reconstruction, disc fitted** (`scripts/fit_reconstructions.py`). The Imig-based density is calibrated to the circular speed of each reconstruction, and the thin- and thick-disc factors are fitted with every model. Output: `outputs/reconstructions/fits.csv`.

`vgrav/marginal.py` gives the BIC marginalised over the reconstructions or realisations, `-2 ln[(1/N) sum_i exp(-BIC_i/2)]`, from the BIC of each one.

### Gravity models

| Key | Model | Free gravity parameters |
|---|---|---|
| `baryonic` | Newtonian gravity of the baryons | none |
| `qumond_simple`, `qumond_standard`, `qumond_mls` | QUMOND with the Simple, Standard and McGaugh–Lelli–Schombert interpolation functions, solved with its Poisson equation | none |
| `veg_verlinde` | apparent dark matter of Verlinde (2016, Eq. 7.40) with a0 = c H0, added as a spherical halo | none |
| `veg_verlinde_free` | the same with a0 free | a0 |
| `fr_bounded` | f(R) gravity, nu = 1 + delta_sc exp(-x/x_c), x = g_N/a0, delta_sc <= 1/3 | delta_sc, x_c |
| `reg_dms` | refracted gravity solved with its field equation on nested grids, with the parameters of the DiskMass Survey (Cesare et al. 2020) | none |
| `reg_free` | the same with its three parameters free within the priors of Cesare et al. (2020); fitted per reconstruction and, on request (`--models reg_free`), to the ensembles of every radial vector | eps0, Q, rho_c |
| `stvg_universal` | STVG with the parameters of Moffat & Rahvar (2013), solved on the grid | none |
| `stvg_free` | the same with alpha and mu free; one fit per reconstruction | alpha, mu |
| `cdm_nfw`, `cdm_einasto` | NFW and Einasto haloes parametrised by the local dark-matter density | 2, 3 |
| `hmg_s` | s-HMG, anisotropic: rotation curve of `hmg_radial`; vertical field of `hmg_s_rm` with the sphere radius equal to the Galactocentric radius r of each point (r_m = r) | s |
| `hmg_s_rg` | s/r_m-HMG with r_g = r, anisotropic: as `hmg_s` with the sphere radius r/s | s |
| `hmg_s_rm` | s/r_m-HMG, anisotropic: rotation curve of `hmg_radial`; vertical field with the mean baryonic density within a sphere of radius r_m centred on each point, from the curl-free part of the spatial correction a_s (`vgrav/vicinity.py`) | s, r_m |
| `hmg_s_iso`, `hmg_s_rg_iso`, `hmg_s_rm_iso` | isotropic versions of the three: the vertical field takes the curl-free part of a_C - a_N instead of a_s, where a_C = sqrt(a_N (a_N + 2 a_s)) is the circular acceleration of the rotation curve and a_N = \|grad Phi_N\| | as above |

The equations are in Appendix B of the paper and in `vgrav/models.py`; labels and numbers of parameters are in `vgrav/registry.py`. Every fit starts from a grid of points at 1/4, 1/2 and 3/4 of the range of each parameter (`vgrav/fitting.py`) and uses L-BFGS-B, except the HMG models (`vgrav/vicinity.py`), fitted in the same way in both versions: s-HMG and s/r_m-HMG with r_g = r are fitted separately for s < 1 and s > 1 from the best point of a grid in log10 s (bounded Brent with the disc fixed; with the disc fitted, a profile in log10 s with the disc factors minimised at each node, then Nelder–Mead over the disc factors and log10 s), and s/r_m-HMG starts from the best point of a grid in (log10 s, log10 r_m) and is refined with Nelder–Mead.

The vertical field of the HMG models uses the mean baryonic density within a sphere of radius r_m centred on each point (`vgrav/vicinity.py`). For r_m of at least 1.5 kpc the mean sums the mass of every grid ring times the fraction of its circumference inside the sphere; smaller spheres span few grid cells and are covered instead by 48 x 48 rings in (R, z), with the density interpolated bilinearly (`quadrature.hmg_rm_sphere_quadrature`). For the ensembles, these means are stored in `outputs/vicinity_cache/` with the parameters that fix them and computed again when those parameters change.

### Parameters

Every number of the analysis that is not a universal constant (`vgrav/_constants.py`) is in `data/parameters.json`, with its unit and its source: the reference for values from the literature (mass models, local densities, systematic errors, the STVG and refracted-gravity parameters, the solar radius, a0, H0 and the age of the Universe) and the section of the paper for analysis choices (kernel and uncertainties of the bands, Monte Carlo settings, calibration of the density, ranges of the fitted parameters, grids).

## Data

| File | Content | Source |
|---|---|---|
| `data/wang2026_rotation_curve.csv` | rotation curve with statistical and total uncertainties | Wang et al. (2026) |
| `data/wang2026_vertical_potential.csv` | 44 vertical-potential points | Wang et al. (2026) |
| `data/fig2_observational_catalog.csv` | all rotation-curve and mass constraints, with `used_in_fit` | column `source_paper` |
| `data/fig2_observational_data.csv` | the constraints shown in Fig. 2, with the vertical points | as above |
| `data/MW2018modelWSD.dat` | bulge, disc and gas surface densities of the Milky Way model of McGaugh (2016), rescaled to R0 = 8.122 kpc | McGaugh (2016, 2019) |
| `data/mw_density_params.fits` | parameters and masses of the APOGEE stellar populations | Imig et al. (2025), https://github.com/astrojimig/mw_density_imig2025 (CC BY 4.0) |
| `data/parameters.json` | all parameters of the analysis | see above |

## Layout

```
data/       observational data, published mass models, parameters.json
vgrav/      library: parameters, observations, likelihood, reconstructions, baryonic,
            realisations, solver, models, vicinity, registry, fitting, marginal,
            results, figures
scripts/    the commands above
outputs/    baryons/ (reconstructions, bands, realisations), reconstructions/ and
            ensembles/ (fits), marginal_bic_<variant>.txt
tables/     rows of the BIC tables of the paper
figs/       Figs. 1 and 2
docs/       release notes
```

## Citation

```bibtex
@article{monjosasi2026vertical,
  author = {Monjo, Robert and Sasi, Ardra E.},
  title  = {Radial--vertical gravity decoupling in the {Milky Way}: modified gravity and dark matter tests using {Gaia DR3}},
  year   = {2026},
  note   = {in preparation},
}
```

## Licence

MIT (`LICENSE`). `data/mw_density_params.fits` is distributed by Imig et al. under CC BY 4.0.
