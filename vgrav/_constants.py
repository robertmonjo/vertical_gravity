"""Universal constants and unit conversions; units are kpc, km/s and Msun throughout.

Every other number used by the analysis is in data/parameters.json (vgrav.parameters).
"""

G = 4.300917270e-6           # gravitational constant [kpc (km/s)^2 Msun^-1]
C_KMS = 299_792.458          # speed of light [km/s]
YEAR_S = 365.25 * 24 * 3600  # Julian year [s]
KPC_KM = 3.085677581e16      # kiloparsec [km]
KPC_M = 3.085677581e19       # kiloparsec [m]
KPC_CM = 3.085677581e21      # kiloparsec [cm]
MSUN_G = 1.98892e33          # solar mass [g]
GEV_CM3_TO_MSUN_KPC3 = 2.63366e7  # 1 GeV c^-2 cm^-3 in Msun kpc^-3
