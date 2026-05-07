"""
finite_fault_py — Python translation of the USGS NEIC finite-fault inversion (WISP).

Implements the wavelet-domain kinematic finite-fault inversion method of
Ji et al. (2002, 2003), as maintained by the USGS National Earthquake
Information Center.

Version: 1.0.0
Source: https://code.usgs.gov/ghsc/neic/algorithms/neic-finitefault

Quick Start
-----------
>>> from finite_fault_py.core.inversion import WISPInversion
>>> inv = WISPInversion(tensor_info, data_types=["body", "strong"])
>>> result = inv.run()

Modules
-------
- core.wavelet_transform : dyadic wavelet transform (Meyer-Yamada)
- core.simulated_annealing : SA optimizer (Cauchy + Metropolis)
- core.forward_modeling : synthetic seismograms, radiation patterns
- core.regularization : Laplace smoothing
- core.misfit : wavelet-domain misfit evaluation
- core.green_functions : FK Green's functions (Haskell propagator)
- core.inversion : top-level pipeline (ties all above together)

Dependencies
------------
- numpy >= 1.21
- scipy >= 1.7
- obspy >= 1.3

References
----------
Ji et al. (2002), BSSA 92(4), 1192-1207.
Koch et al. (2019), SRL 90(5), 1971-1986.
Goldberg et al. (2022), SRL 93, 3308-3323.
Zhu & Rivera (2002), GJI 148(3), 619-627.
"""

__version__ = "1.0.0"

__all__ = [
    "core",
]
