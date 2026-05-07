"""
Simulated Annealing optimization for finite-fault kinematic inversion.

Translated from the Fortran WISP (NEIC finite-fault) codebase:
    neic-finitefault/fortran_code/bin_inversion_gfortran_f95/

Core algorithm (from annealing.f95, random_gen.f95):
    - Cauchy-distributed perturbations of slip, rake, rupture time, rise/fall time
    - Metropolis-Hastings acceptance criterion
    - Exponential cooling schedule (T_k = T0 * cooling_rate^k)
    - Random-order subfault visitation within each temperature step
    - Multi-segment and multi-event support
    - Kahan summation for moment accumulation
    - Incremental forward-spectrum updates

Parameters (from modelling_inputs.f95, constants.f95):
    - n_iter: number of temperature steps
    - t0: initial temperature
    - cooling_rate: exponential cooling factor
    - max_move=50: perturbations per subfault per temperature step
    - accept_max=5: maximum acceptances per subfault per temperature step
    - emin0: floor for moment-constraint coefficient computation

References:
    Ji et al. (2002), "Source Description of the 1999 Hector Mine, California,
    Earthquake, Part I: Wavelet Domain Inversion Theory and Resolution Analysis",
    Bull. Seismol. Soc. Am., 92(4), 1192-1207.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Protocol, Protocol
from abc import ABC, abstractmethod

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnnealingConfig:
    """Simulated annealing hyperparameters. Translates Fortran `annealing.txt` and
    `modelling_inputs` module variables.

    Attributes
    ----------
    n_iter : int —  temperature steps (Fortran: `n_iter`).
    t0 : float  —  initial temperature (Fortran: `t0`).
    cooling_rate : float  —  multiplicative cooling factor
        T_{k+1} = T_k * cooling_rate  (Fortran: `cooling_rate`). Typical: 0.98-0.999.
    seed : int  —  random seed (Fortran: `seed0`).
    max_move : int  —  max perturbations *per subfault* at *each* temperature step
        (Fortran: `max_move = 50`).
    accept_max : int  —  max acceptances *per subfault* at *each* temperature step
        (Fortran: `accept_max = 5`). If enough moves are accepted early,
        perturbation of that subfault stops.
    smooth_moment : float  —  weight for moment-misfit term (Fortran: `smooth_moment`).
    smooth_slip : float  —  weight for slip-Laplacian term (Fortran: `smooth_slip`).
    smooth_time : float  —  weight for time-Laplacian term (Fortran: `smooth_time`).
    emin0 : float  —  floor value for moment-constraint coefficient computation
        (Fortran: `emin0`).
    start_annealing : int  —  0→random initial model; 1→from provided model.
    """

    n_iter: int = 1000
    t0: float = 1.0
    cooling_rate: float = 0.98
    t_stop: float = 1e-3
    t_mid: float = 0.5
    seed: int = 42
    max_move: int = 50
    accept_max: int = 5
    smooth_moment: float = 1.0
    smooth_slip: float = 1.0
    smooth_time: float = 1.0
    emin0: float = 0.0
    start_annealing: int = 0

@dataclass
class FaultGeometry:
    """Fault discretization and physical parameters.

    Translates data from `fault&rise_time.txt`, `point_sources.txt`,
    `shear_model.txt`, `model_space.txt`, and `segments_events.txt`.

    The parameter grid has 4 values per subfault:
        [slip, rake, rupture_velocity, rise_time]
    plus corresponding `delta` and `n_values`.

    Attributes
    ----------
    segments : int  —  number of fault segments.
    subfaults : int  —  total number of subfaults.
    nxs_sub : ndarray (segments,)  —  subfaults along strike per segment.
    nys_sub : ndarray (segments,)  —  subfaults along dip per segment.
    dxs, dys : float  —  subfault dimensions (km), area = dxs * dys * 1e10 cm².
    shear : ndarray (subfaults,)  —  shear modulus (Pa) per subfault.
    minimum : ndarray (4*subfaults,)  —  min allowed value for each discrete parameter.
    delta : ndarray (4*subfaults,)  —  grid spacing for each discrete parameter.
    n_values : ndarray (4*subfaults,)  —  number of discrete values for each parameter.
    time_min : ndarray (subfaults,)  —  earliest rupture initiation time (s).
    time_max : ndarray (subfaults,)  —  latest rupture initiation time (s).
    rise_param1, rise_param2 : float  —  rise-time params:
        t_rise = param1 + (irise-1)*param2, irise in [1, windows].
    windows : int  —  number of rise-time windows.
    events : int  —  number of sub-events.
    moment_event : ndarray (events,)  —  target moment (dyne·cm) per event.
    segment_in_event : ndarray (segments, events) bool.
    subfault_in_event : ndarray (subfaults, events) bool.
    has_static : bool  —  whether static (GNSS/InSAR) data are used.
    has_imagery : bool  —  whether optical imagery offset data are used.
    """

    segments: int = 1
    subfaults: int = 1
    nxs_sub: Optional[np.ndarray] = None
    nys_sub: Optional[np.ndarray] = None
    dxs: float = 1.0
    dys: float = 1.0
    shear: Optional[np.ndarray] = None
    minimum: Optional[np.ndarray] = None
    delta: Optional[np.ndarray] = None
    n_values: Optional[np.ndarray] = None
    time_min: Optional[np.ndarray] = None
    time_max: Optional[np.ndarray] = None
    rise_param1: float = 0.0
    rise_param2: float = 1.0
    windows: int = 1
    events: int = 1
    moment_event: Optional[np.ndarray] = None
    segment_in_event: Optional[np.ndarray] = None
    subfault_in_event: Optional[np.ndarray] = None
    has_static: bool = False
    has_imagery: bool = False

    @property
    def area_cm2(self) -> float:
        """Subfault area in cm^2."""
        return self.dxs * self.dys * 1e10

    @property
    def n_params_per_subfault(self) -> int:
        return 4  # slip, rake, rupture_velocity, rise_time

    def __post_init__(self):
        sf = self.subfaults
        if self.nxs_sub is None:
            self.nxs_sub = np.array([sf], dtype=np.int32)
        if self.nys_sub is None:
            self.nys_sub = np.array([sf], dtype=np.int32)
        if self.shear is None:
            self.shear = np.ones(sf, dtype=np.float64) * 3e10
        n_p = self.n_params_per_subfault * sf
        if self.minimum is None:
            self.minimum = np.zeros(n_p, dtype=np.float64)
        if self.delta is None:
            self.delta = np.ones(n_p, dtype=np.float64)
        if self.n_values is None:
            self.n_values = np.ones(n_p, dtype=np.int32) * 10
        if self.time_min is None:
            self.time_min = np.zeros(sf, dtype=np.float64)
        if self.time_max is None:
            self.time_max = np.ones(sf, dtype=np.float64) * 60.0
        if self.moment_event is None:
            self.moment_event = np.ones(self.events, dtype=np.float64) * 1e25
        if self.segment_in_event is None:
            self.segment_in_event = np.ones((self.segments, self.events), dtype=bool)
        if self.subfault_in_event is None:
            self.subfault_in_event = np.ones((sf, self.events), dtype=bool)

# ═══════════════════════════════════════════════════════════════════════════════
# Cauchy Perturbation
# ═══════════════════════════════════════════════════════════════════════════════

class CauchyGenerator:
    """Cauchy-distributed random perturbation for simulated annealing.

    Translates Fortran `cauchy` subroutine in `random_gen.f95`.

    Algorithm
    ---------
    Given temperature *T* and uniform random u in [0,1]:

        sign = +1 if u >= 0.5 else -1
        value = |2*u - 1|
        perturb = sign * T * ((1 + 1/T)^value - 1)

    Concentrates perturbations near zero at low temperatures and allows
    large jumps at high temperatures (Szu & Hartley, 1987).

    Fortran uses `ran3()` (Knuth subtractive generator) for uniform draws;
    here we use `numpy.random.Generator`.

    References
    ----------
    Szu, H. & Hartley, R. (1987). Fast simulated annealing.
    Physics Letters A, 122(3-4), 157-162.
    """

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)

    def sample(self, temperature: float) -> float:
        """Single Cauchy perturbation at given temperature.

        Returns
        -------
        float  —  Cauchy-distributed perturbation.
        """
        if temperature <= 0.0:
            return 0.0
        u = self._rng.random()
        sgn = 1.0 if u >= 0.5 else -1.0
        val = abs(2.0 * u - 1.0)
        return sgn * temperature * ((1.0 + 1.0 / temperature) ** val - 1.0)

    def sample_bounded(
        self,
        temperature: float,
        current: float,
        param_range: float,
        lo: float,
        hi: float,
        max_attempts: int = 200,
    ) -> float:
        """Perturb within [lo, hi), rejecting out-of-bounds samples.

        Parameters
        ----------
        temperature : float  —  current SA temperature.
        current : float  —  current parameter value.
        param_range : float  —  scale factor for the Cauchy perturbation.
        lo, hi : float  —  inclusive lower, exclusive upper bound.
        max_attempts : int  —  max rejection attempts before fallback clamping.

        Returns
        -------
        float  —  perturbed value guaranteed in [lo, hi).
        """
        for _ in range(max_attempts):
            perturb = self.sample(temperature)
            val = current + perturb * param_range
            if lo <= val < hi:
                return val
        return float(np.clip(current, lo, hi - 1e-12))

    def sample_integer_index(
        self,
        temperature: float,
        current: float,
        base: float,
        step: float,
        min_idx: int,
        max_idx: int,
        max_attempts: int = 200,
    ) -> int:
        """Perturb integer-indexed parameter (e.g., rise-time window).

        Fortran formula:
            irise = int((trise0 + cauchy*rise_time_max - rise_param1)/rise_param2 + 0.5) + 1
        """
        idx_range = (max_idx - min_idx) * step
        for _ in range(max_attempts):
            perturb = self.sample(temperature)
            new_val = current + perturb * idx_range
            idx = int(round((new_val - base) / step)) + 1
            if min_idx <= idx <= max_idx:
                return idx
        idx = int(round((current - base) / step)) + 1
        return max(min_idx, min(idx, max_idx))

    def sample_rupture_time(
        self,
        temperature: float,
        current: float,
        lo: float,
        hi: float,
        min_dt: float,
        max_attempts: int = 200,
    ) -> float:
        """Perturb rupture time, discretized by the minimum station dt.

        Fortran:
            rupt_time1 = min_dt * nint((rupt_time0 + cauchy*rupt_max) / min_dt)
        """
        rupt_range = hi - lo
        if rupt_range <= min_dt:
            return lo
        for _ in range(max_attempts):
            perturb = self.sample(temperature)
            raw = current + perturb * rupt_range
            val = min_dt * round(raw / min_dt)
            if lo <= val <= hi:
                return val
        return float(np.clip(current, lo, hi))

# ═══════════════════════════════════════════════════════════════════════════════
# Model Evaluator interface
# ═══════════════════════════════════════════════════════════════════════════════

class ModelEvaluator(ABC):
    """Abstract interface connecting SA optimizer to forward modeling.

    The SimulatedAnnealing runner calls these methods at well-defined points.
    Subclass this to wire up Green's functions, wavelet transforms, and
    regularization — without modifying the SA core.
    """

    @abstractmethod
    def evaluate_initial(
        self,
        slip: np.ndarray,
        rake: np.ndarray,
        rupt_time: np.ndarray,
        t_rise: np.ndarray,
        t_fall: np.ndarray,
    ) -> float:
        """Compute initial objective-function value. Called once.

        Should populate internal forward spectrum and return
        E(slip, rake, rupt_time, t_rise, t_fall).
        """
        ...

    @abstractmethod
    def remove_subfault(self, idx: int) -> None:
        """Remove subfault *idx* from accumulated forward spectrum.

        Fortran: the block before perturbation that subtracts the subfault's
        Green's function * source-time-function from forward_real2/im2.
        """
        ...

    @abstractmethod
    def add_perturbed_subfault(
        self,
        idx: int,
        slip: float,
        rake: float,
        rupt_time: float,
        irise: int,
        ifall: int,
    ) -> None:
        """Temporarily add the *perturbed* subfault contribution for evaluation."""
        ...

    @abstractmethod
    def reject_subfault(self, idx: int) -> None:
        """Revert to pre-perturbation forward spectrum state. Called on rejection."""
        ...

    @abstractmethod
    def accept_subfault(self, idx: int) -> None:
        """Commit the accepted perturbed state for this subfault."""
        ...

    @abstractmethod
    def add_accepted_subfault(self, idx: int) -> None:
        """Add final (accepted) subfault back into persistent forward spectrum.

        Fortran: block after `finish the perturbation` that adds `green_subf`
        back into forward_real2/im2 using accepted parameters.
        """
        ...

    @abstractmethod
    def compute_full_objective(self) -> float:
        """Return the full objective function value:

            E = misfit_waveform
                + coef_moment * sum moment_reg(event)
                + coef_slip   * slip_laplacian
                + coef_time   * time_laplacian
                + coef_gnss   * gnss_misfit
                + coef_imagery * imagery_misfit

        The SA runner uses this as the energy in Metropolis decisions.
        """
        ...

    @abstractmethod
    def compute_coefficients(
        self,
        misfit_waveform: float,
        slip_laplacian: float,
        time_laplacian: float,
        gnss_misfit: float,
        imagery_misfit: float,
    ) -> Tuple[float, float, float, float, float]:
        """Compute regularization coefficients from initial misfit.

        Returns (coef_moment, coef_slip, coef_time, coef_gnss, coef_imagery).
        """
        ...

# ═══════════════════════════════════════════════════════════════════════════════
# Core Simulated Annealing
# ═══════════════════════════════════════════════════════════════════════════════

class SimulatedAnnealing:
    """Simulated annealing optimizer for finite-fault kinematic inversion.

    Implements the WISP (Wavelet Inversion for SliP) algorithm:
      - Cauchy-distributed perturbations (fast SA)
      - Metropolis-Hastings acceptance
      - Exponential cooling
      - Random subfault visitation order
      - Multi-segment and multi-event support
      - Kahan-compensated moment summation

    Parameters
    ----------
    config : AnnealingConfig  —  algorithm hyperparameters.
    fault : FaultGeometry  —  fault discretization and bounds.

    Notes
    -----
    The optimizer does **not** perform forward modeling itself. It calls
    methods on a `ModelEvaluator` subclass to evaluate the objective.
    This keeps the SA core independent of the Green's-function library,
    wavelet transform, and data I/O.

    Usage sketch::

        sa = SimulatedAnnealing(config, fault)
        sa.initialize_model(slip0, rake0, rupt0, trise0, tfall0)
        evaluator = MyEvaluator(greens, observed, ...)
        E0 = evaluator.evaluate_initial(sa.slip, sa.rake, ...)
        sa.current_energy = E0
        sa.best_energy = E0
        coeffs = evaluator.compute_coefficients(...)
        sa.coef_moment, sa.coef_slip, ... = coeffs

        for it in range(config.n_iter):
            sa.cool()
            stats = sa.run_temperature_step(evaluator)
    """

    def __init__(self, config: AnnealingConfig, fault: FaultGeometry):
        self.config = config
        self.fault = fault
        self._rng = np.random.default_rng(config.seed)
        self._cauchy = CauchyGenerator(config.seed)

        # State
        self.temperature: float = config.t0
        self.iteration: int = 0

        n = fault.subfaults
        self.slip: np.ndarray = np.zeros(n, dtype=np.float64)
        self.rake: np.ndarray = np.zeros(n, dtype=np.float64)
        self.rupt_time: np.ndarray = np.zeros(n, dtype=np.float64)
        self.t_rise: np.ndarray = np.zeros(n, dtype=np.float64)
        self.t_fall: np.ndarray = np.zeros(n, dtype=np.float64)

        # Regularization coefficients — populated after initial eval
        self.coef_moment: float = 0.0
        self.coef_slip: float = 0.0
        self.coef_time: float = 0.0
        self.coef_gnss: float = 0.0
        self.coef_imagery: float = 0.0

        # Energy
        self.current_energy: float = np.inf
        self.best_energy: float = np.inf

        # Minimum station dt — set externally before running
        self.min_dt: float = 1.0

        # Pre-compute segment→subfault index lookup
        self._seg_offsets = self._build_segment_offsets()

    # ── helpers ──────────────────────────────────────────────────────────

    def _build_segment_offsets(self) -> np.ndarray:
        """Cumulative subfault counts per segment (0-indexed offsets)."""
        offsets = np.zeros(self.fault.segments + 1, dtype=np.int32)
        for s in range(self.fault.segments):
            offsets[s + 1] = offsets[s] + int(
                self.fault.nxs_sub[s] * self.fault.nys_sub[s]
            )
        return offsets

    def _segment_of(self, idx: int) -> Tuple[int, int]:
        """Return (segment_index, local_subfault_index)."""
        for s in range(self.fault.segments):
            if idx < self._seg_offsets[s + 1]:
                return s, idx - self._seg_offsets[s]
        return self.fault.segments - 1, idx - self._seg_offsets[-2]

    def _kahan(self, values: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """Kahan compensated summation."""
        total = 0.0
        c = 0.0
        for i in range(len(values)):
            if mask is not None and not mask[i]:
                continue
            y = values[i] - c
            t = total + y
            c = (t - total) - y
            total = t
        return total

    def compute_moment(self, event_idx: Optional[int] = None) -> float:
        """Seismic moment (dyne·cm) for a single event or total.

        M0 = sum(slip_i * shear_i) * area_cm2
        """
        if event_idx is not None and self.fault.subfault_in_event is not None:
            mask = self.fault.subfault_in_event[:, event_idx]
        else:
            mask = None
        slip_x_shear = self.slip * self.fault.shear
        return self._kahan(slip_x_shear, mask) * self.fault.area_cm2

    @staticmethod
    def moment_regularization(moment: float, target: float) -> float:
        """Regularized moment ratio (Fortran `moment_reg`).

        Piecewise transformation:
            |reg| >= 0.1  ->  sqrt(5 * |reg| + 0.5)
            |reg| <  0.1  ->  (10 * |reg|) ** 4

        where reg = moment / target - 1.
        """
        reg = moment / target - 1.0
        a = abs(reg)
        if a >= 0.10:
            return float(np.sqrt(5.0 * a + 0.5))
        else:
            return float((10.0 * a) ** 4)

    # ── initial model ────────────────────────────────────────────────────

    def initialize_model(
        self,
        slip0: Optional[np.ndarray] = None,
        rake0: Optional[np.ndarray] = None,
        rupt_time0: Optional[np.ndarray] = None,
        t_rise0: Optional[np.ndarray] = None,
        t_fall0: Optional[np.ndarray] = None,
    ) -> None:
        """Populate model vectors.

        If `start_annealing == 0` or all inputs are None, generates a random
        initial model respecting the discrete parameter grid.
        Otherwise copies the provided arrays.
        """
        if self.config.start_annealing == 0 or slip0 is None:
            self._random_initial()
        else:
            n = self.fault.subfaults
            self.slip = np.asarray(slip0, dtype=np.float64).copy()
            self.rake = (np.asarray(rake0, dtype=np.float64).copy()
                         if rake0 is not None else np.zeros(n))
            self.rupt_time = (np.asarray(rupt_time0, dtype=np.float64).copy()
                              if rupt_time0 is not None else np.zeros(n))
            self.t_rise = (np.asarray(t_rise0, dtype=np.float64).copy()
                           if t_rise0 is not None
                           else np.full(n, self.fault.rise_param1))
            self.t_fall = (np.asarray(t_fall0, dtype=np.float64).copy()
                           if t_fall0 is not None
                           else np.full(n, self.fault.rise_param1))

    def _random_initial(self) -> None:
        """Generate random initial model (Fortran `initial_model`)."""
        n = self.fault.subfaults
        npp = self.fault.n_params_per_subfault  # 4

        for s in range(n):
            base = s * npp

            # slip
            nv = int(self.fault.n_values[base])
            if nv > 1:
                k = self._rng.integers(0, nv)
                self.slip[s] = (
                    self.fault.minimum[base] + k * self.fault.delta[base]
                )
            else:
                self.slip[s] = self.fault.minimum[base]

            # rake
            nv = int(self.fault.n_values[base + 1])
            if nv > 1:
                k = self._rng.integers(0, nv)
                self.rake[s] = (
                    self.fault.minimum[base + 1] + k * self.fault.delta[base + 1]
                )
            else:
                self.rake[s] = self.fault.minimum[base + 1]

            # rise / fall time — uniformly random window
            w = self._rng.integers(0, self.fault.windows)
            self.t_rise[s] = (
                self.fault.rise_param1 + w * self.fault.rise_param2
            )
            w = self._rng.integers(0, self.fault.windows)
            self.t_fall[s] = (
                self.fault.rise_param1 + w * self.fault.rise_param2
            )

            # rupture time
            tmin = self.fault.time_min[s]
            tmax = self.fault.time_max[s]
            self.rupt_time[s] = self._rng.random() * (tmax - tmin) + tmin

    # ── shuffle ──────────────────────────────────────────────────────────

    def _shuffle_indices(self) -> np.ndarray:
        """Fisher-Yates shuffle of subfault indices.

        Fortran: double-loop in `annealing_iter3` that swaps `n_subfault`,
        ensuring index != k.
        """
        n = self.fault.subfaults
        indices = np.arange(n, dtype=np.int32)
        for k in range(n - 1):
            j = k + self._rng.integers(0, n - k)
            while j == k or j >= n:
                j = k + self._rng.integers(0, n - k)
            indices[k], indices[j] = indices[j], indices[k]
        return indices

    # ── perturbation ─────────────────────────────────────────────────────

    def _perturb_one(self, idx: int) -> Tuple[float, float, float, int, int]:
        """Perturb all five parameters of a single subfault.

        Returns (slip1, rake1, rupt1, irise, ifall).
        Implements the five perturbation blocks from
        `annealing_iter3/annealing_iter4/annealing_iter6`.
        """
        T = self.temperature
        base = idx * self.fault.n_params_per_subfault  # 4

        # -- slip --
        nv = int(self.fault.n_values[base])
        delta = self.fault.delta[base]
        lo = self.fault.minimum[base]
        slip_range = (nv - 1) * delta
        hi = lo + slip_range
        slip1 = self._cauchy.sample_bounded(
            T, self.slip[idx], slip_range, lo, hi
        )

        # -- rake --
        nv = int(self.fault.n_values[base + 1])
        delta = self.fault.delta[base + 1]
        lo = self.fault.minimum[base + 1]
        angle_range = (nv - 1) * delta
        hi = lo + angle_range
        rake1 = self._cauchy.sample_bounded(
            T, self.rake[idx], angle_range, lo, hi
        )

        # -- rupture time --
        t_lo = self.fault.time_min[idx]
        t_hi = self.fault.time_max[idx]
        rupt1 = self._cauchy.sample_rupture_time(
            T, self.rupt_time[idx], t_lo, t_hi, self.min_dt
        )

        # -- rise time (integer window index) --
        irise = self._cauchy.sample_integer_index(
            T,
            self.t_rise[idx],
            self.fault.rise_param1,
            self.fault.rise_param2,
            1,
            self.fault.windows,
        )

        # -- fall time --
        ifall = self._cauchy.sample_integer_index(
            T,
            self.t_fall[idx],
            self.fault.rise_param1,
            self.fault.rise_param2,
            1,
            self.fault.windows,
        )

        return slip1, rake1, rupt1, irise, ifall

    # ── coefficients ─────────────────────────────────────────────────────

    def compute_coefficients(
        self,
        misfit_waveform: float,
        slip_laplacian: float,
        time_laplacian: float,
        gnss_misfit: float = 0.0,
        imagery_misfit: float = 0.0,
    ) -> Tuple[float, float, float, float, float]:
        """Derive regularization coefficients from initial misfit.

        Fortran: `get_coeff` block in `print_summary`/`print_summary2`.

        Returns (coef_moment, coef_slip, coef_time, coef_gnss, coef_imagery).
        """
        amp = 1.0

        cm = self.config.smooth_moment * (misfit_waveform - self.config.emin0)
        cm = min(cm, 1.0)

        cs = self.config.smooth_slip * misfit_waveform / max(
            slip_laplacian * amp, 1e-30
        )
        cs = min(cs, 0.003)

        ct = self.config.smooth_time * misfit_waveform / max(
            time_laplacian * amp, 1e-30
        )

        cg = 0.0
        if self.fault.has_static and gnss_misfit > 1e-10:
            cg = misfit_waveform / (gnss_misfit * amp)

        ci = 0.0
        if self.fault.has_imagery and imagery_misfit > 1e-10:
            ci = misfit_waveform / (imagery_misfit * amp)

        self.coef_moment = cm
        self.coef_slip = cs
        self.coef_time = ct
        self.coef_gnss = cg
        self.coef_imagery = ci

        return cm, cs, ct, cg, ci

    # ── Metropolis ───────────────────────────────────────────────────────

    def metropolis(self, delta_e: float) -> bool:
        """Metropolis-Hastings acceptance criterion.

        Always accept if ΔE <= 0; otherwise accept with probability
        exp(-ΔE / T).
        """
        if delta_e <= 0.0:
            return True
        p = np.exp(-delta_e / max(self.temperature, 1e-30))
        return self._rng.random() < p

    # ── cooling ──────────────────────────────────────────────────────────

    def cool(self) -> None:
        """Exponential cooling: T = T0 * (cooling_rate)^iteration."""
        self.temperature = self.config.t0 * (
            self.config.cooling_rate ** self.iteration
        )

    # ── one temperature step ─────────────────────────────────────────────

    def run_temperature_step(self, evaluator: ModelEvaluator) -> Dict:
        """Run a single temperature step: perturb all subfaults once.

        Parameters
        ----------
        evaluator : ModelEvaluator  —  forward modeling and misfit evaluation.

        Returns
        -------
        dict  —  step stats: temperature, energy, accepted count, etc.
        """
        T = self.temperature
        order = self._shuffle_indices()

        n_pert = 0
        n_accept = 0

        for subfault in order:
            # Skip subfaults with only one allowed value
            nv = int(self.fault.n_values[
                self.fault.n_params_per_subfault * subfault
            ])
            if nv < 2:
                continue

            # Remove from forward spectrum
            evaluator.remove_subfault(subfault)

            accept_count = 0
            for _move in range(self.config.max_move):
                # Save state
                s0 = float(self.slip[subfault])
                r0 = float(self.rake[subfault])
                rt0 = float(self.rupt_time[subfault])
                tr0 = float(self.t_rise[subfault])
                tf0 = float(self.t_fall[subfault])

                # Perturb
                s1, r1, rt1, ir, ifl = self._perturb_one(subfault)
                n_pert += 1

                # Temporarily add perturbed subfault
                evaluator.add_perturbed_subfault(
                    subfault, s1, r1, rt1, ir, ifl
                )

                # Evaluate
                new_e = evaluator.compute_full_objective()
                delta = new_e - self.current_energy

                if self.metropolis(delta):
                    self.current_energy = new_e
                    self.slip[subfault] = s1
                    self.rake[subfault] = r1
                    self.rupt_time[subfault] = rt1
                    self.t_rise[subfault] = (
                        (ir - 1) * self.fault.rise_param2
                        + self.fault.rise_param1
                    )
                    self.t_fall[subfault] = (
                        (ifl - 1) * self.fault.rise_param2
                        + self.fault.rise_param1
                    )
                    evaluator.accept_subfault(subfault)
                    accept_count += 1
                    n_accept += 1
                else:
                    self.slip[subfault] = s0
                    self.rake[subfault] = r0
                    self.rupt_time[subfault] = rt0
                    self.t_rise[subfault] = tr0
                    self.t_fall[subfault] = tf0
                    evaluator.reject_subfault(subfault)

                if accept_count >= self.config.accept_max:
                    break

            # Re-add final (accepted or original) subfault to persistent spectrum
            evaluator.add_accepted_subfault(subfault)

        if self.current_energy < self.best_energy:
            self.best_energy = self.current_energy

        return {
            "temperature": T,
            "energy": self.current_energy,
            "best_energy": self.best_energy,
            "perturbations": n_pert,
            "accepted": n_accept,
            "iteration": self.iteration,
        }

    # ── full run ─────────────────────────────────────────────────────────

    def run(
        self,
        evaluator: ModelEvaluator,
        initial_energy: Optional[float] = None,
        callback: Optional[Callable[[int, Dict], None]] = None,
        verbose: bool = True,
        print_interval: Optional[int] = None,
    ) -> Dict:
        """Full simulated annealing optimization.

        Parameters
        ----------
        evaluator : ModelEvaluator  —  forward-modeling interface.
        initial_energy : float, optional  —  pre-computed initial energy.
            If None, calls `evaluator.evaluate_initial(...)`.
        callback : callable, optional  —  called as `callback(it, stats)` after each step.
        verbose : bool  —  print progress.
        print_interval : int, optional  —  print every N steps
            (default: n_iter // 20, at least 1).

        Returns
        -------
        dict with keys: slip, rake, rupt_time, t_rise, t_fall, energy,
            best_energy, energy_history, history, n_iterations, final_temperature.
        """
        if initial_energy is None:
            initial_energy = evaluator.evaluate_initial(
                self.slip, self.rake, self.rupt_time,
                self.t_rise, self.t_fall,
            )
        self.current_energy = initial_energy
        self.best_energy = initial_energy

        energy_hist = [initial_energy]
        history: List[Dict] = []

        if print_interval is None:
            print_interval = max(1, self.config.n_iter // 20)

        for it in range(self.config.n_iter):
            self.iteration = it
            self.cool()

            if self.temperature < 1e-30:
                break

            stats = self.run_temperature_step(evaluator)
            energy_hist.append(stats["energy"])
            history.append(stats)

            if callback is not None:
                callback(it, stats)

            if verbose and (
                it % print_interval == 0
                or it == self.config.n_iter - 1
            ):
                print(
                    f"  iter {it:5d}  T={stats['temperature']:.4e}  "
                    f"E={stats['energy']:.6e}  best={stats['best_energy']:.6e}  "
                    f"acc={stats['accepted']}"
                )

        return {
            "slip": self.slip.copy(),
            "rake": self.rake.copy(),
            "rupt_time": self.rupt_time.copy(),
            "t_rise": self.t_rise.copy(),
            "t_fall": self.t_fall.copy(),
            "energy": self.current_energy,
            "best_energy": self.best_energy,
            "energy_history": np.array(energy_hist),
            "history": history,
            "n_iterations": self.iteration + 1,
            "final_temperature": self.temperature,
        }

# ═══════════════════════════════════════════════════════════════════════════════
# Utility: moment regularization (standalone)
# ═══════════════════════════════════════════════════════════════════════════════

def moment_regularization(moment: float, target: float) -> float:
    """Regularized moment misfit (same as SimulatedAnnealing.moment_regularization).

    Piecewise transformation from Fortran `print_summary` / `print_summary2`:
        reg = moment / target - 1
        |reg| >= 0.1  ->  sqrt(5 * |reg| + 0.5)
        |reg| <  0.1  ->  (10 * |reg|) ** 4

    This asymmetric quartic-to-square-root mapping penalizes moment
    overestimation more gently than underestimation for large deviations,
    while being very forgiving inside ±10%.
    """
    reg = moment / target - 1.0
    a = abs(reg)
    if a >= 0.10:
        return float(np.sqrt(5.0 * a + 0.5))
    else:
        return float((10.0 * a) ** 4)


def total_moment(
    slip: np.ndarray,
    shear: np.ndarray,
    dxs: float,
    dys: float,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Compute seismic moment with Kahan summation.

    Parameters
    ----------
    slip : ndarray (N,)  —  slip values (cm).
    shear : ndarray (N,)  —  shear modulus (Pa).
    dxs, dys : float  —  subfault dimensions (km).
    mask : ndarray of bool, optional  —  which subfaults to include.

    Returns
    -------
    float  —  M0 in dyne·cm.
    """
    area_cm2 = dxs * dys * 1e10
    total = 0.0
    c = 0.0
    for i in range(len(slip)):
        if mask is not None and not mask[i]:
            continue
        y = slip[i] * shear[i] - c
        t = total + y
        c = (t - total) - y
        total = t
    return total * area_cm2
