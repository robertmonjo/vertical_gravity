"""vgrav: radial-vertical gravity decoupling in the Milky Way.

Modules
-------
parameters       numbers of the analysis, read from data/parameters.json
observations     rotation-curve and vertical-potential data, radial data vectors
reconstructions  published baryonic mass models and their circular speed
baryonic         baryonic densities, calibration, Monte Carlo realisations
solver           axisymmetric Poisson, Helmholtz and permittivity solver
models           gravity models
likelihood       likelihood terms
figures          Figs. 1 and 2

The scripts that reproduce the tables and figures of the paper are listed in README.md.
"""

__version__ = "2.1.0"
