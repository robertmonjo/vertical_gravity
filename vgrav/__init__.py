"""vgrav: radial-vertical gravity decoupling in the Milky Way.

Modules
-------
_constants       universal constants and unit conversions
parameters       numbers of the analysis, read from data/parameters.json
observations     rotation-curve and vertical-potential data, radial data vectors
reconstructions  published baryonic mass models and their circular speed
baryonic         baryonic densities, calibration, Monte Carlo realisations
realisations     realisations of the baryonic ensembles and the inputs of the models at each one
solver           axisymmetric Poisson, Helmholtz and permittivity solver
models           gravity models
vicinity         vertical field of the HMG models with the vicinity centred on each point
registry         keys, table labels and numbers of free parameters of the models
likelihood       likelihood terms
fitting          bounded multi-start minimisation
marginal         BIC marginalised over the baryonic model
results          readers of the fit results
figures          Figs. 1 and 2

The scripts that reproduce the tables and figures of the paper are listed in README.md.
"""

__version__ = "2.2.0"
