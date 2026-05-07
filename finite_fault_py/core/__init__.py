"""
finite_fault_py.core — Python translation of the USGS NEIC finite-fault inversion algorithm (WISP).

This package translates the Fortran core of the WISP (Wavelet Inversion for SliP) codebase
into modern, idiomatic Python using NumPy, SciPy, and ObsPy.

Modules:
- wavelet_transform: Dyadic wavelet transform (FFT + filter bank)
- simulated_annealing: Simulated annealing optimization for finite-fault inversion
- forward_modeling: Synthetic seismograms, radiation patterns, Green's function convolution
- regularization: Laplace smoothing for slip and time domains
- misfit: Waveform misfit in wavelet domain + static displacement misfit
- green_functions: FK Green's function computation for layered elastic half-space
- config: Configuration management, I/O parameter handling
"""

__all__ = [
    "wavelet_transform",
    "simulated_annealing",
    "forward_modeling",
    "regularization",
    "misfit",
    "green_functions",
    "config",
]
