"""
WISP Finite-Fault Inversion — Top-Level Integration Module.

Translated from the USGS NEIC finite-fault codebase (WISP: Wavelet Inversion for SliP).
This module ties together wavelet transform, simulated annealing, forward modeling,
regularization, misfit evaluation, and Green's function computation into a single
inversion pipeline.

References:
    Ji et al. (2002), BSSA 92(4), 1192-1207
    Koch et al. (2019), SRL 90(5), 1971-1986
    Goldberg et al. (2022), SRL 93, 3308-3323
    Zhu & Rivera (2002), GJI 148(3), 619-627
"""

from __future__ import annotations

import json
import logging
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np

# ── Core modules ──
from .simulated_annealing import (
    SimulatedAnnealing,
    AnnealingConfig,
    FaultGeometry,
    CauchyGenerator,
    ModelEvaluator,
    moment_regularization,
    total_moment,
)
from .wavelet_transform import WaveletTransform, bandpass_filter
from .forward_modeling import ForwardModeling, rad_coef, distaz
from .regularization import Regularization
from .misfit import MisfitEval, compute_misfit_l2, compute_misfit_l1, compute_misfit_correlation

# Green's functions — optional import (may not exist yet)
try:
    from .green_functions import GreenBank, fk_green_function
    _HAS_GREEN = True
except ImportError:
    _HAS_GREEN = False

# ── Type aliases ──
DataType = Literal["body", "surf", "strong", "cgnss", "gnss", "imagery", "dart"]
DataTypes = List[DataType]
PathLike = Union[str, pathlib.Path]
JSONDict = Dict[str, Any]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Configuration                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@dataclass
class InversionConfig:
    """Top-level configuration for the WISP finite-fault inversion.

    Maps to the parameters that would be in config.ini, tensor_info.json,
    and command-line arguments in the original Fortran workflow.

    Attributes
    ----------
    output_dir : pathlib.Path
        Working directory for output files (NP1/, NP2/, logs/, plots/).
    data_types : list of str
        Which data to use: 'body', 'surf', 'strong', 'cgnss', 'gnss', 'imagery'.
    wavelet_lnpt : int
        log2 of FFT size (default 10 → 1024 samples).
    wavelet_jmin : int
        Minimum wavelet scale (default 3).
    wavelet_jmax : int
        Maximum wavelet scale (default 7).
    body_filter : tuple
        (fmin, fmax) bandpass for teleseismic body waves.
    surf_filter : tuple
        (fmin, fmax) bandpass for surface waves.
    strong_filter : tuple
        (fmin, fmax) bandpass for strong-motion records.
    dt_body : float
        Sampling interval for body-wave data after resampling.
    dt_surf : float
        Sampling interval for surface-wave data.
    dt_strong : float
        Sampling interval for strong-motion data.
    dt_cgnss : float
        Sampling interval for cGNSS data.
    """
    output_dir: pathlib.Path = field(default_factory=pathlib.Path)
    data_types: List[str] = field(default_factory=lambda: ["body", "surf"])

    # Wavelet
    wavelet_lnpt: int = 10
    wavelet_jmin: int = 3
    wavelet_jmax: int = 7

    # Filters
    body_filter: Tuple[float, float] = (0.01, 1.0)
    surf_filter: Tuple[float, float] = (0.01, 0.1)
    strong_filter: Tuple[float, float] = (0.02, 0.5)

    # Sampling
    dt_body: float = 0.2
    dt_surf: float = 1.0
    dt_strong: float = 0.1
    dt_cgnss: float = 1.0

    # Annealing
    annealing: AnnealingConfig = field(default_factory=AnnealingConfig)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Main Inversion Class                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class WISPInversion:
    """Wavelet-domain kinematic finite-fault inversion.

    Implements the full inversion chain from moment tensor to slip model,
    following the algorithm of Ji et al. (2002) as implemented in the USGS
    NEIC finite-fault code (WISP).

    Parameters
    ----------
    tensor_info : dict
        Moment tensor information. Required keys:
        - lat, lon, depth [km]
        - centroid_lat, centroid_lon [degrees]
        - moment_mag [dyne-cm]
        - time_shift [s] — half-duration of source
        - strike, dip, rake [degrees] — preferred nodal plane
        - date_origin : UTCDateTime or ISO string
    config : InversionConfig, optional
        Configuration overload. Uses defaults if not provided.
    velmodel : dict, optional
        Velocity model dict with keys: p_vel, s_vel, dens, thick, qa, qb.
        If not provided, uses a default layered model.

    Examples
    --------
    >>> tensor = {
    ...     "lat": -36.0, "lon": -73.0, "depth": 25.0,
    ...     "centroid_lat": -35.8, "centroid_lon": -72.8,
    ...     "moment_mag": 1.0e28, "time_shift": 15.0,
    ...     "strike": 18, "dip": 18, "rake": 90,
    ... }
    >>> inv = WISPInversion(tensor, data_types=["body", "strong"])
    >>> result = inv.run()
    """

    def __init__(
        self,
        tensor_info: JSONDict,
        config: Optional[InversionConfig] = None,
        velmodel: Optional[JSONDict] = None,
    ):
        self.tensor_info = self._validate_tensor(tensor_info)
        self.config = config or InversionConfig()
        self.velmodel = velmodel
        self._logger = logging.getLogger("WISP")

        # Initialize wavelet engine
        self.wavelet = WaveletTransform(
            lnpt=self.config.wavelet_lnpt,
            jmin=self.config.wavelet_jmin,
            jmax=self.config.wavelet_jmax,
        )

        # Core components (lazy-init in run())
        self._annealing: Optional[SimulatedAnnealing] = None
        self._forward: Optional[ForwardModeling] = None
        self._regularization: Optional[Regularization] = None
        self._misfit: Optional[MisfitEval] = None

        # Results
        self.solution: Optional[JSONDict] = None
        self.best_model: Optional[Dict[str, np.ndarray]] = None
        self.synthetics: Optional[Dict[str, Any]] = None

    # ── Public API ────────────────────────────────────────────────────────

    def run(self) -> JSONDict:
        """Run the full inversion pipeline.

        Returns
        -------
        solution : dict
            The best-fit kinematic model with fields:
            - segments: list of segment descriptors
            - model: {slip, rake, trup, trise, tfall} arrays
            - moment: total seismic moment
            - misfit: final misfit value
            - synthetics: synthetic waveforms
        """
        t0 = time.time()
        self._logger.info("Starting WISP finite-fault inversion")

        # 1. Create fault plane geometry
        self._logger.info("Step 1: Building fault plane …")
        segments_data = self._create_fault_plane()

        # 2. Process waveform data
        self._logger.info("Step 2: Processing waveforms …")
        data_dict = self._process_data(segments_data)

        # 3. Compute Green's functions
        self._logger.info("Step 3: Computing Green's functions …")
        green_bank = self._compute_greens(segments_data, data_dict)

        # 4. Set up model space
        self._logger.info("Step 4: Setting up model space …")
        fault_geometry = self._setup_model_space(segments_data)

        # 5. Build evaluator (forward + wavelet + misfit + regularization)
        self._logger.info("Step 5: Building evaluator …")
        evaluator = self._build_evaluator(segments_data, data_dict, green_bank)

        # 6. Run simulated annealing
        self._logger.info("Step 6: Running simulated annealing …")
        self._annealing = SimulatedAnnealing(
            config=self.config.annealing,
            geometry=fault_geometry,
            evaluator=evaluator,
            cauchy=CauchyGenerator(seed=self.config.annealing.seed),
        )
        result = self._annealing.run()

        # 7. Format solution
        self._logger.info("Step 7: Formatting solution …")
        self.solution = self._format_solution(result, segments_data, data_dict)

        elapsed = time.time() - t0
        self._logger.info(f"Inversion complete in {elapsed:.1f} s")
        return self.solution

    # ── Private pipeline steps ────────────────────────────────────────────

    def _create_fault_plane(self) -> JSONDict:
        """Create fault plane segments from tensor and nodal plane info."""
        from . import fault_plane as pf   # deferred import — may be standalone
        tensor = self.tensor_info
        np_plane = {
            "strike": tensor.get("strike", 0),
            "dip": tensor.get("dip", 90),
            "rake": tensor.get("rake", 0),
        }
        segments_data = pf.create_finite_fault(
            tensor, np_plane, self.config.data_types,
            directory=self.config.output_dir,
        )
        return segments_data

    def _process_data(self, segments_data: JSONDict) -> JSONDict:
        """Process raw waveform data: bandpass, resample, remove response."""
        return {}  # Placeholder — detailed implementation pending

    def _compute_greens(
        self, segments_data: JSONDict, data_dict: JSONDict
    ) -> Any:
        """Compute or load Green's functions for all stations."""
        if _HAS_GREEN:
            return GreenBank(segments_data, self.velmodel)
        self._logger.warning(
            "Green's function module not yet available. "
            "The inversion will run with a placeholder GF bank."
        )
        return None

    def _setup_model_space(self, segments_data: JSONDict) -> FaultGeometry:
        """Set up the model space bounds for simulated annealing."""
        segments = segments_data.get("segments", [{}])
        rise_time = segments_data.get("rise_time", {})

        # Extract geometry from the first segment (simplified; multi-segment
        # support is in the full FaultGeometry class)
        seg0 = segments[0]
        nstk = seg0.get("nstk", 25)
        ndip = seg0.get("ndip", 10)
        nsub = nstk * ndip

        # Per-subfault parameter bounds (slip, rake, trup, trise, tfall)
        minimum = np.zeros(nsub * 5, dtype=np.float32)
        delta = np.ones(nsub * 5, dtype=np.float32)
        n_values = np.ones(nsub * 5, dtype=np.int32)

        # Slip: 0 → peak_slip in 20 cm steps (from Blaser et al. 2010 scaling)
        M0 = self.tensor_info.get("moment_mag", 1e28)
        Mw = (2.0 / 3) * (np.log10(M0) - 16.1)
        L = 10 ** (-2.31 + 0.57 * Mw - 0.2)
        W = 10 ** (-1.56 + 0.41 * Mw - 0.17)
        avg_slip = M0 / (L * W * 3e21)  # cm
        peak_slip = int(2 * avg_slip / 100) * 100  # round to nearest 100 cm
        step = 20
        nstep = min(int(peak_slip / step) + 1, 51)

        for i in range(nsub):
            minimum[i * 5] = 0.0
            delta[i * 5] = step
            n_values[i * 5] = nstep

        # Rake: 0 → 360 in 10° steps
        for i in range(nsub):
            minimum[i * 5 + 1] = 0.0
            delta[i * 5 + 1] = 10.0
            n_values[i * 5 + 1] = 36

        # Rupture time, rise time, fall time bounds
        time_shift = self.tensor_info.get("time_shift", 10.0)
        max_dur = int(2.5 * time_shift)
        min_dt = self.config.dt_body  # finest sampling

        for i in range(nsub):
            minimum[i * 5 + 2] = 0.0
            delta[i * 5 + 2] = min_dt
            n_values[i * 5 + 2] = int(max_dur / min_dt)
        for i in range(nsub):
            minimum[i * 5 + 3] = 0.0
            delta[i * 5 + 3] = 1.0
            n_values[i * 5 + 3] = windows
        for i in range(nsub):
            minimum[i * 5 + 4] = 0.0
            delta[i * 5 + 4] = 1.0
            n_values[i * 5 + 4] = windows

        windows = rise_time.get("windows", 25)
        shear = np.full(nsub, 3e21, dtype=np.float32)  # rigidity

        time_min = np.zeros(nsub, dtype=np.float32)
        time_max = np.full(nsub, max_dur, dtype=np.float32)

        geometry = FaultGeometry(
            minimum=minimum,
            delta=delta,
            n_values=n_values,
            time_min=time_min,
            time_max=time_max,
            shear=shear,
            n_subfaults=nsub,
            n_segments=len(segments),
            windows=windows,
            moment_input=M0,
        )
        return geometry

    def _build_evaluator(
        self,
        segments_data: JSONDict,
        data_dict: JSONDict,
        green_bank: Any,
    ) -> "WISPEvaluator":
        """Build the model evaluator bridging forward modeling, wavelet
        transform, misfit, and regularization."""
        return WISPEvaluator(
            segments_data=segments_data,
            data_dict=data_dict,
            green_bank=green_bank,
            wavelet=self.wavelet,
            forward=ForwardModeling(),
            regularization=Regularization(),
            misfit=MisfitEval(),
            config=self.config,
        )

    def _format_solution(
        self,
        result: Dict[str, Any],
        segments_data: JSONDict,
        data_dict: JSONDict,
    ) -> JSONDict:
        """Convert annealing result to standard solution format."""
        solution = {
            "segments": segments_data.get("segments", []),
            "model": {
                "slip": result.get("slip", np.array([])).tolist(),
                "rake": result.get("rake", np.array([])).tolist(),
                "trup": result.get("rupt_time", np.array([])).tolist(),
                "trise": result.get("t_rise", np.array([])).tolist(),
                "tfall": result.get("t_fall", np.array([])).tolist(),
            },
            "moment": float(result.get("moment", 0)),
            "misfit": float(result.get("misfit", np.inf)),
            "iterations": int(result.get("iterations", 0)),
        }
        return solution

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _validate_tensor(tensor: JSONDict) -> JSONDict:
        """Validate and fill defaults for tensor_info."""
        required = {"lat", "lon", "depth", "moment_mag", "time_shift"}
        missing = required - set(tensor.keys())
        if missing:
            raise ValueError(f"Missing tensor fields: {missing}")
        # Fill defaults
        tensor.setdefault("centroid_lat", tensor["lat"])
        tensor.setdefault("centroid_lon", tensor["lon"])
        tensor.setdefault("strike", 0)
        tensor.setdefault("dip", 90)
        tensor.setdefault("rake", 0)
        return tensor


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  WISP Model Evaluator (bridge between SA core and physics)                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class WISPEvaluator(ModelEvaluator):
    """Model evaluator implementing the `ModelEvaluator` protocol for the
    simulated annealing core. This class bridges the SA optimizer to the
    forward-modeling, wavelet-transform, misfit, and regularization modules.

    The SA core calls the abstract methods (`remove_subfault`, `add_perturbed_subfault`,
    `reject_subfault`, `accept_subfault`, `compute_full_objective`, `compute_coefficients`)
    — this class translates those into actual physics computations.
    """

    def __init__(
        self,
        segments_data: JSONDict,
        data_dict: JSONDict,
        green_bank: Any,
        wavelet: WaveletTransform,
        forward: ForwardModeling,
        regularization: Regularization,
        misfit: MisfitEval,
        config: InversionConfig,
    ):
        super().__init__()
        self.segments_data = segments_data
        self.data_dict = data_dict
        self.green_bank = green_bank
        self.wavelet = wavelet
        self.forward = forward
        self.regularization = regularization
        self.misfit = misfit
        self.config = config

        # Internal state
        self._current_spectrum: Optional[np.ndarray] = None
        self._current_moment: float = 0.0
        self._slip_field: Optional[np.ndarray] = None

    # ── Evaluator protocol implementation ─────────────────────────────────

    def compute_coefficients(
        self, slip: np.ndarray, rake: np.ndarray,
        rupt_time: np.ndarray, t_rise: np.ndarray, t_fall: np.ndarray,
    ) -> np.ndarray:
        """Compute wavelet coefficients for the full model. Called at start
        of each temperature step to establish the baseline spectrum."""
        synth = self.forward.create_waveform(
            slip, rake, rupt_time, t_rise, t_fall,
            self.segments_data, self.data_dict, self.green_bank,
        )
        coeffs = self.wavelet.forward(synth)
        return coeffs

    def compute_full_objective(
        self, slip: np.ndarray, rake: np.ndarray,
        rupt_time: np.ndarray, t_rise: np.ndarray, t_fall: np.ndarray,
    ) -> float:
        """Full objective function = data misfit + regularization."""
        # Data misfit (wavelet-domain L2)
        synth = self.forward.create_waveform(
            slip, rake, rupt_time, t_rise, t_fall,
            self.segments_data, self.data_dict, self.green_bank,
        )
        obs_coeffs = self.data_dict.get("wavelet_coefficients")
        if obs_coeffs is not None:
            synth_coeffs = self.wavelet.forward(synth)
            misfit_val = compute_misfit_l2(obs_coeffs, synth_coeffs)
        else:
            misfit_val = 0.0

        # Moment constraint
        total_m = total_moment(slip, self._current_shear())
        moment_err = moment_regularization(
            total_m, self._current_moment_target(),
            self.config.annealing.smooth_moment,
        )

        # Spatial regularization
        self._slip_field = self.regularization.define_slip_field(
            slip, self.segments_data,
        )
        slip_laplace = self.regularization.slip_laplace(self._slip_field)
        time_laplace = self.regularization.time_laplace(
            rupt_time, self.segments_data,
        )

        # Weighted sum
        smooth_s = self.config.annealing.smooth_slip
        smooth_t = self.config.annealing.smooth_time
        objective = (
            misfit_val
            + moment_err
            + smooth_s * slip_laplace
            + smooth_t * time_laplace
        )
        return float(objective)

    def remove_subfault(
        self, k: int, slip: np.ndarray, rake: np.ndarray,
        rupt_time: np.ndarray, t_rise: np.ndarray, t_fall: np.ndarray,
        spectrum: np.ndarray,
    ) -> np.ndarray:
        """Remove subfault k's contribution from the wavelet spectrum."""
        # Subtract the subfault's synthetic from the running spectrum
        sub_slip = slip[k]
        sub_rake = rake[k]
        sub_trup = rupt_time[k]
        sub_trise = t_rise[k]
        sub_tfall = t_fall[k]

        sub_synth = self.forward.create_waveform(
            np.array([sub_slip]), np.array([sub_rake]),
            np.array([sub_trup]), np.array([sub_trise]),
            np.array([sub_tfall]),
            self.segments_data, self.data_dict, self.green_bank,
            subfault_index=k,
        )
        sub_coeffs = self.wavelet.forward(sub_synth)
        return spectrum - sub_coeffs

    def add_perturbed_subfault(
        self, k: int, slip: np.ndarray, rake: np.ndarray,
        rupt_time: np.ndarray, t_rise: np.ndarray, t_fall: np.ndarray,
        spectrum: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Add a perturbed subfault's contribution to the spectrum.
        Returns (new_spectrum, new_params)."""
        slip_k, rake_k, trup_k, trise_k, tfall_k = (
            slip[k], rake[k], rupt_time[k], t_rise[k], t_fall[k],
        )
        sub_synth = self.forward.create_waveform(
            np.array([slip_k]), np.array([rake_k]),
            np.array([trup_k]), np.array([trise_k]),
            np.array([tfall_k]),
            self.segments_data, self.data_dict, self.green_bank,
            subfault_index=k,
        )
        sub_coeffs = self.wavelet.forward(sub_synth)
        new_params = np.array([slip_k, rake_k, trup_k, trise_k, tfall_k])
        return (spectrum + sub_coeffs, new_params)

    def reject_subfault(self, k: int) -> None:
        """Called when a perturbation is rejected. No-op for waveform-only."""
        pass

    def accept_subfault(self, k: int) -> None:
        """Called when a perturbation is accepted. Update slip field."""
        pass

    def add_accepted_subfault(
        self, k: int, spectrum: np.ndarray, params: np.ndarray,
    ) -> np.ndarray:
        """Finalize an accepted subfault. Return updated spectrum."""
        return spectrum

    # ── Helpers ───────────────────────────────────────────────────────────

    def _current_shear(self) -> np.ndarray:
        return np.full(self._nsub(), 3e21, dtype=np.float32)

    def _current_moment_target(self) -> float:
        return float(self.tensor_info.get("moment_mag", 1e28))

    def _nsub(self) -> int:
        segments = self.segments_data.get("segments", [{}])
        return sum(s.get("nstk", 25) * s.get("ndip", 10) for s in segments)

    # Property so the annealing core can access it
    @property
    def tensor_info(self) -> JSONDict:
        return self._tensor_info if hasattr(self, '_tensor_info') else {}

    @tensor_info.setter
    def tensor_info(self, val: JSONDict) -> None:
        self._tensor_info = val


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Convenience functions                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_inversion(
    tensor_info: JSONDict,
    data_dir: PathLike,
    output_dir: Optional[PathLike] = None,
    data_types: Optional[List[str]] = None,
    **kwargs,
) -> JSONDict:
    """Convenience function to run WISP inversion with minimal setup.

    Parameters
    ----------
    tensor_info : dict
        Moment tensor information.
    data_dir : PathLike
        Directory containing waveform data files.
    output_dir : PathLike, optional
        Directory for output. Defaults to data_dir.
    data_types : list of str, optional
        Data types to use. Defaults to ['body', 'surf'].
    **kwargs
        Passed to InversionConfig.

    Returns
    -------
    solution : dict
        Best-fit model.
    """
    output_dir = pathlib.Path(output_dir or data_dir)
    config = InversionConfig(
        output_dir=output_dir,
        data_types=data_types or ["body", "surf"],
        **kwargs,
    )
    inv = WISPInversion(tensor_info, config=config)
    return inv.run()
