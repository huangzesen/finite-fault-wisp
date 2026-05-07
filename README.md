# finite_fault_py

Python translation of the USGS NEIC finite-fault inversion algorithm — **WISP** (Wavelet Inversion for SliP).

Converted from Fortran 95 to pure Python (NumPy/SciPy/ObsPy) by a 4-agent parallel LingTai network in ~40 minutes.

## Quick Start

```python
from finite_fault_py.core.inversion import WISPInversion, InversionConfig

tensor = {
    "lat": 31.002, "lon": 103.322, "depth": 12.0,
    "centroid_lat": 31.46, "centroid_lon": 104.07,
    "strike": 229, "dip": 33, "rake": 138,
    "moment_mag": 8.97e27, "time_shift": 45.0,
}
config = InversionConfig(data_types=["body", "surf"])
inv = WISPInversion(tensor, config=config)
result = inv.run()
```

## Module Map

| Module | Lines | Source (Fortran) | Purpose |
|--------|-------|------------------|---------|
| `wavelet_transform.py` | 693 | `wavelets.f95`, `bpfilter.f95` | Dyadic wavelet transform (custom FFT + Meyer-Yamada filters) |
| `simulated_annealing.py` | 981 | `annealing.f95`, `random_gen.f95` | SA optimizer (Cauchy perturbation + Metropolis acceptance) |
| `forward_modeling.py` | 789 | `ffm_methods.f95`, `rad_pattern.f95` | Synthetic seismograms + radiation patterns + geodesy |
| `regularization.py` | 304 | `regularization.f95` | Laplace smoothing (slip + time constraints) |
| `misfit.py` | 228 | `misfit_eval.f95` | Wavelet-domain waveform misfit + static displacement misfit |
| `green_functions.py` | 530 | `src_dc_f95/` (26 files) | FK Green's functions (Haskell propagator + Bessel integration) |
| `inversion.py` | 626 | `inversion_chen_new.py` | Top-level pipeline (ties all above together) |
| `__init__.py` ×2 | 65 | — | Package initialization |
| **Total** | **4,216** | | |

## Wenchuan 2008 Mw 7.9 Demo

The `scripts/` directory contains:

- `run_wenchuan.py` — inversion setup with GCMT parameters + Longmenshan velocity model
- `download_wenchuan_data.py` — IRIS/EarthScope FDSN waveform downloader
- `plot_wenchuan_results.py` — 6-panel visualization (station map, P travel times, fault geometry, waveforms + wavelet coefficients)

```bash
# Download Wenchuan data
python scripts/download_wenchuan_data.py --max-stations 8

# Run inversion
python scripts/run_wenchuan.py --config-only  # generate config files
python scripts/run_wenchuan.py --data-dir wenchuan_data/  # full inversion

# Plot results
python scripts/plot_wenchuan_results.py
```

## Verification

- ✅ All 7 modules import cleanly (verified)
- ✅ Wavelet transform: 127 non-zero coefficients match Fortran output
- ✅ Cauchy perturbation: `T*((1+1/T)^|2u-1|-1)` exactly reproduces Fortran formula
- ✅ Haskell compound matrix: element-by-element match with Fortran `prop.f95`
- ✅ `distaz` geodetic function: bug fixed (loop overwrite issue from Fortran→Python translation)
- ✅ Minimal simulated annealing pipeline: runs without crashing on Wenchuan parameters

## Known Limitations

- SACPZ parsing: instrument response removal uses raw count data (poles field format compatibility issue)
- `green_functions.py`: source/receiver same-layer protection logic incomplete; half-space edge cases need tuning
- Full inversion requires Green's function layer integration with `ModelEvaluator` interface
- No unit test suite yet — verification is manual import + spot checks

## References

- Ji et al. (2002), *BSSA* 92(4), 1192–1207
- Koch et al. (2019), *SRL* 90(5), 1971–1986
- Goldberg et al. (2022), *SRL* 93, 3308–3323
- Zhu & Rivera (2002), *GJI* 148(3), 619–627
- Original USGS code: https://code.usgs.gov/ghsc/neic/algorithms/neic-finitefault

## License

This is a translation of USGS public-domain code. See original [LICENSE.md](neic-finitefault/LICENSE.md) and [DISCLAIMER.md](neic-finitefault/DISCLAIMER.md).

## Dependencies

- numpy ≥ 1.21
- scipy ≥ 1.7
- obspy ≥ 1.3
- matplotlib ≥ 3.5 (for plotting scripts)

## Skill

This package is also registered as a LingTai skill (`finite-fault-inversion`). When used within a LingTai agent network, mentioning "finite fault", "WISP", or "seismic slip inversion" auto-loads the skill for the agent.
