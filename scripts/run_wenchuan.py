"""
Wenchuan 2008 Mw 7.9 Finite-Fault Inversion
============================================

Setup script for running WISP finite-fault inversion for the 2008 Wenchuan
(Sichuan, China) earthquake using the translated Python codebase.

Key parameters from Global CMT and literature:
  - Origin: 2008-05-12 06:28:01 UTC
  - Epicenter: 31.002°N, 103.322°E
  - Centroid: 31.46°N, 104.07°E, depth 12 km
  - Mw: 7.9, M0: 8.97e27 dyne-cm
  - NP1 (fault): strike 229°, dip 33°, rake 138°
  - NP2 (aux): strike 8°, dip 66°, rake 61°

References:
  Ji & Hayes (2008), Preliminary Result of the May 12, 2008 Mw 7.9
    Eastern Sichuan, China Earthquake. USGS NEIC.
  Nakamura et al. (2010), Rupture process of the 2008 Wenchuan earthquake.
  Global CMT Catalog: https://www.globalcmt.org/
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

# ── Wenchuan Earthquake Parameters ────────────────────────────────────────

WENCHUAN_TENSOR = {
    # Epicenter
    "lat": 31.002,
    "lon": 103.322,
    "depth": 12.0,  # km (centroid depth from GCMT)
    # Centroid (from Global CMT)
    "centroid_lat": 31.46,
    "centroid_lon": 104.07,
    # Focal mechanism — NP1 (NW-dipping plane, preferred fault)
    "strike": 229,
    "dip": 33,
    "rake": 138,
    # NP2 (auxiliary plane)
    "strike2": 8,
    "dip2": 66,
    "rake2": 61,
    # Source parameters
    "moment_mag": 8.97e27,  # dyne-cm (Global CMT: 8.97e20 N-m)
    "time_shift": 45.0,     # half-duration in seconds (typical for Mw 7.9)
    "timedelta": None,      # will be set at runtime
}

# ── Velocity Model for Longmenshan Region ─────────────────────────────────
# Based on crustal structure studies in the Sichuan Basin / Longmenshan area
# (simplified from Wang et al., 2007; Liu et al., 2014)
# Format: [Vp(km/s), Vs(km/s), density(g/cm³), thickness(km), Qp, Qs]

LONGMENSHAN_VELMODEL = {
    "p_vel":   [5.40, 5.80, 6.20, 6.60, 7.20, 7.80, 8.10],
    "s_vel":   [2.90, 3.20, 3.50, 3.70, 4.00, 4.30, 4.50],
    "dens":    [2.55, 2.65, 2.75, 2.85, 2.95, 3.10, 3.25],
    "thick":   [2.0,  8.0,  10.0, 15.0, 15.0, 25.0, 0.0],  # 0 = halfspace
    "qa":      [600.0, 600.0, 600.0, 600.0, 600.0, 400.0, 300.0],
    "qb":      [300.0, 300.0, 300.0, 300.0, 300.0, 200.0, 150.0],
}

# ── Inversion Configuration ───────────────────────────────────────────────

def create_config(output_dir="wenchuan_inversion"):
    """Create the inversion configuration for Wenchuan earthquake."""
    from finite_fault_py.core.simulated_annealing import AnnealingConfig
    from finite_fault_py.core.inversion import InversionConfig

    config = InversionConfig(
        output_dir=pathlib.Path(output_dir),
        data_types=["body", "surf"],  # teleseismic P + SH + surface waves
        wavelet_lnpt=10,
        wavelet_jmin=3,
        wavelet_jmax=7,
        body_filter=(0.01, 1.0),
        surf_filter=(0.01, 0.1),
        dt_body=0.2,
        dt_surf=1.0,
        annealing=AnnealingConfig(
            n_iter=300,
            t0=0.01,
            cooling_rate=0.970,
            seed=-7,
            smooth_moment=0.1,
            smooth_slip=0.15,
            smooth_time=0.15,
        ),
    )
    return config


def run_wenchuan_inversion(data_dir: str = "wenchuan_data"):
    """Run the full Wenchuan finite-fault inversion.

    Parameters
    ----------
    data_dir : str
        Directory containing waveform data (SAC files, SACPZ responses, etc.)

    Returns
    -------
    result : dict
        Best-fit slip model.

    Notes
    -----
    Requires waveform data in data_dir/. If data is not available, this
    function returns the setup configuration without running the inversion.
    """
    from finite_fault_py.core.inversion import WISPInversion

    data_path = pathlib.Path(data_dir)
    output_path = pathlib.Path("wenchuan_inversion")

    # Create output directories
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "NP1").mkdir(exist_ok=True)
    (output_path / "NP2").mkdir(exist_ok=True)
    (output_path / "logs").mkdir(exist_ok=True)

    # Write tensor_info.json
    with open(output_path / "tensor_info.json", "w") as f:
        tensor_copy = {k: v for k, v in WENCHUAN_TENSOR.items() if v is not None}
        json.dump(tensor_copy, f, indent=4)

    # Write velocity model
    with open(output_path / "velmodel_data.json", "w") as f:
        json.dump(LONGMENSHAN_VELMODEL, f, indent=4)

    config = create_config(str(output_path))

    # Check for data availability
    has_body = (data_path / "body").exists()
    has_surf = (data_path / "surf").exists()
    has_strong = (data_path / "strong").exists()

    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║       Wenchuan 2008 Mw 7.9 Finite-Fault Inversion       ║
    ╚══════════════════════════════════════════════════════════╝

    Epicenter:  {WENCHUAN_TENSOR['lat']:.3f}°N, {WENCHUAN_TENSOR['lon']:.3f}°E
    Depth:      {WENCHUAN_TENSOR['depth']} km
    Fault:      Strike {WENCHUAN_TENSOR['strike']}° / Dip {WENCHUAN_TENSOR['dip']}° / Rake {WENCHUAN_TENSOR['rake']}°
    Moment:     {WENCHUAN_TENSOR['moment_mag']:.2e} dyne-cm (Mw 7.9)

    Velocity model: {len(LONGMENSHAN_VELMODEL['p_vel'])} layers
    Annealing:    {config.annealing.n_iter} iterations × T₀={config.annealing.t0} × rate={config.annealing.cooling_rate}

    Data availability:
      Body waves:  {'✅' if has_body else '❌'}
      Surface:     {'✅' if has_surf else '❌'}
      Strong mot.: {'✅' if has_strong else '❌'}
    """)

    if not has_body and not has_surf and not has_strong:
        print("    ⚠️  No waveform data found. Configuration prepared but inversion not run.")
        print("    Place SAC/PZ files in 'wenchuan_data/' and re-run.")
        return None

    inv = WISPInversion(WENCHUAN_TENSOR, config=config, velmodel=LONGMENSHAN_VELMODEL)
    result = inv.run()
    return result


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Wenchuan 2008 Finite-Fault Inversion (WISP)"
    )
    parser.add_argument(
        "--data-dir", default="wenchuan_data",
        help="Directory with waveform data (default: wenchuan_data/)"
    )
    parser.add_argument(
        "--output-dir", default="wenchuan_inversion",
        help="Output directory (default: wenchuan_inversion/)"
    )
    parser.add_argument(
        "--config-only", action="store_true",
        help="Only write configuration files, do not run inversion"
    )
    args = parser.parse_args()

    if args.config_only:
        output_path = pathlib.Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with open(output_path / "tensor_info.json", "w") as f:
            json.dump(WENCHUAN_TENSOR, f, indent=4)
        with open(output_path / "velmodel_data.json", "w") as f:
            json.dump(LONGMENSHAN_VELMODEL, f, indent=4)
        print(f"✅ Configuration written to {output_path}/")
    else:
        result = run_wenchuan_inversion(args.data_dir)
        if result:
            print(f"\n✅ Inversion complete!")
            print(f"   Final misfit: {result.get('misfit', 'N/A')}")
            print(f"   Total moment: {result.get('moment', 'N/A')}")
