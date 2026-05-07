"""
misfit.py
=========
Translation of WISP Fortran misfit_eval.f95:
- Wavelet-domain misfit evaluation between observed and synthetic waveforms
- Multiple misfit norms: L1, L2, mixed L1+L2, correlation-based

Uses NumPy with class encapsulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Re-use constants (assumes forward_modeling defines these)
MAX_STATIONS: int = 500
WAVE_PTS: int = 1024
WAVE_PTS2: int = 2048


@dataclass
class MisfitEval:
    """Wavelet-domain misfit evaluation.

    Implements per-channel misfit computation in the wavelet domain,
    supporting L1, L2, hybrid L1+L2, and correlation-based norms.

    The misfit is computed scale-by-scale within a user-specified
    time window [t_min, t_max] on wavelet coefficients.
    """

    # Data properties
    lnpt: int = 10          # log2 of transform length
    jmin: int = 0           # minimum wavelet scale index
    jmax: int = 0           # maximum wavelet scale index
    nlen: int = 1024        # transform length
    max_freq: int = 513     # max frequency index

    # Per-station data
    weight: NDArray[np.float32] = field(
        default_factory=lambda: np.ones(MAX_STATIONS, dtype=np.float32))
    wave_obs: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((WAVE_PTS2, MAX_STATIONS), dtype=np.float32))
    max_coeff: NDArray[np.float32] = field(
        default_factory=lambda: np.ones(MAX_STATIONS, dtype=np.float32))

    # Misfit configuration per scale per station
    misfit_type: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((12, MAX_STATIONS), dtype=np.int32))
    wavelet_weight: NDArray[np.float32] = field(
        default_factory=lambda: np.ones((12, MAX_STATIONS), dtype=np.float32))
    t_min: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_STATIONS, dtype=np.int32))
    t_max: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_STATIONS, dtype=np.int32))

    # ========================
    # set_data_properties
    # ========================

    def set_data_properties(self,
                            lnpt: int, jmin: int, jmax: int,
                            nlen: int, max_freq: int,
                            weight: NDArray[np.float32],
                            misfit_type: NDArray[np.int32],
                            t_min: NDArray[np.int32],
                            t_max: NDArray[np.int32],
                            wavelet_weight: NDArray[np.float32],
                            wave_obs: NDArray[np.float32],
                            max_coeff: NDArray[np.float32]) -> None:
        """Initialize all data properties.

        Args:
            lnpt: log2(transform_length)
            jmin, jmax: min/max wavelet scale indices
            nlen: transform length
            max_freq: max frequency index
            weight: channel weights
            misfit_type: per-scale misfit norm codes (12 scales × n_stations)
            t_min, t_max: per-station time window indices
            wavelet_weight: per-scale weights
            wave_obs: observed wavelet coefficients (wave_pts2 × n_stations)
            max_coeff: per-station max coefficient for normalization
        """
        self.lnpt = lnpt
        self.jmin = jmin
        self.jmax = jmax
        self.nlen = nlen
        self.max_freq = max_freq
        self.weight = weight
        self.misfit_type = misfit_type
        self.t_min = t_min
        self.t_max = t_max
        self.wavelet_weight = wavelet_weight
        self.wave_obs = wave_obs
        self.max_coeff = max_coeff

    # ========================
    # misfit_channel
    # ========================

    def misfit_channel(self, channel: int,
                       wave_syn: NDArray[np.float32]) -> Tuple[float, float]:
        """Compute misfit between synthetic and observed wavelet coefficients.

        Scales within [jmin, jmax], time window within [t_min, t_max].

        Args:
            channel: 1-based channel index.
            wave_syn: synthetic wavelet coefficients (wave_pts2,).
                      Modified in-place (normalized by max_coeff).

        Returns:
            weighted_misfit: misfit * weight(channel)
            misfit: unweighted misfit
        """
        ch = channel - 1  # 0-based

        # Normalize by max coefficient
        max_coeff0 = self.max_coeff[ch]
        if max_coeff0 > 0:
            n1 = 2 ** (self.jmin - 1)
            n2 = min(2 ** self.jmax - 1, WAVE_PTS2 - 1)
            for i in range(n1, n2 + 1):
                wave_syn[i] = wave_syn[i] / max_coeff0

        misfit_total = 0.0

        for j in range(self.jmin, self.jmax + 1):
            mtype = self.misfit_type[j - 1, ch]
            scale_weight = self.wavelet_weight[j - 1, ch]

            if mtype == 0:
                continue
            if scale_weight < 1e-5:
                continue

            start_scale = 2 ** (j - 1)
            scale_size = self.nlen // start_scale
            n1 = start_scale + int(self.t_min[ch] / scale_size)
            n2 = start_scale + int(self.t_max[ch] / scale_size + 0.5) - 1
            n2 = max(n1, n2)
            npts = n2 - n1 + 1
            if npts <= 0:
                continue

            if mtype == 1:  # L1 norm
                value = 0.0
                for k in range(n1, n2 + 1):
                    value += abs(wave_syn[k] - self.wave_obs[k, ch])
                misfit_scale = scale_weight * (value / npts)

            elif mtype == 2:  # L2 norm
                value = 0.0
                for k in range(n1, n2 + 1):
                    diff = wave_syn[k] - self.wave_obs[k, ch]
                    value += diff * diff
                misfit_scale = scale_weight * np.sqrt(value / npts)

            elif mtype == 3:  # Hybrid L1+L2
                v1 = 0.0
                v2 = 0.0
                for k in range(n1, n2 + 1):
                    diff = abs(wave_syn[k] - self.wave_obs[k, ch])
                    v1 += diff
                    v2 += diff * diff
                misfit_scale = 0.5 * scale_weight * (
                    np.sqrt(v2 / npts) + v1 / npts)

            elif mtype == 4:  # Correlation-based
                v1 = 0.0  # cross-term
                v2 = 0.0  # syn energy
                v3 = 0.0  # obs energy
                for k in range(n1, n2 + 1):
                    v1 += wave_syn[k] * self.wave_obs[k, ch]
                    v2 += wave_syn[k] * wave_syn[k]
                    v3 += self.wave_obs[k, ch] * self.wave_obs[k, ch]
                denom = v1 + v2
                if denom > 0:
                    misfit_scale = scale_weight * (1.0 - 2.0 * v3 / denom)
                else:
                    misfit_scale = scale_weight * 1.0

            else:
                continue  # unknown type

            misfit_total += misfit_scale

        n_scales = self.jmax - self.jmin + 1
        if n_scales > 0:
            misfit_total /= n_scales

        weight_val = self.weight[ch]
        weighted_misfit = misfit_total * weight_val

        return float(weighted_misfit), float(misfit_total)


# ==============================================================================
# Module-level convenience functions
# ==============================================================================

def compute_misfit_l1(syn: NDArray[np.float32],
                      obs: NDArray[np.float32]) -> float:
    """Compute L1 norm between two wavelet coefficient arrays."""
    return float(np.mean(np.abs(syn - obs)))


def compute_misfit_l2(syn: NDArray[np.float32],
                      obs: NDArray[np.float32]) -> float:
    """Compute RMS (L2 norm) between two wavelet coefficient arrays."""
    return float(np.sqrt(np.mean((syn - obs) ** 2)))


def compute_misfit_correlation(syn: NDArray[np.float32],
                               obs: NDArray[np.float32]) -> float:
    """Compute correlation-based misfit: 1 - 2*E_obs/(E_cross + E_syn)."""
    v1 = float(np.sum(syn * obs))       # cross-term
    v2 = float(np.sum(syn * syn))       # syn energy
    v3 = float(np.sum(obs * obs))       # obs energy
    denom = v1 + v2
    if denom > 0:
        return 1.0 - 2.0 * v3 / denom
    return 1.0
