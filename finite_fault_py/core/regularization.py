"""
regularization.py
=================
Translation of WISP Fortran regularization.f95:
- Laplacian smoothing of slip vector field
- Laplacian smoothing of rupture initiation time

Uses NumPy with class encapsulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Re-use constants from forward_modeling
from .forward_modeling import DPI, MAX_SEG, MAX_SUBFAULTS


@dataclass
class Regularization:
    """Laplacian regularization for finite-fault slip inversion.

    Implements:
    - slip_laplace: 2-component (vector) Laplacian smoothing on slip field
    - time_laplace: Laplacian smoothing on rupture initiation time
    - define_slip_field / modify_slip_field: decompose slip-rake into slip components
    """

    # Segment geometry
    segments: int = 0
    subfaults: int = 0
    nxs_sub: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))
    nys_sub: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))
    cum_subfaults: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))

    # Neighbor indices: segment, i, j for left/right/up/down
    nleft: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((3, MAX_SUBFAULTS), dtype=np.int32))
    nright: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((3, MAX_SUBFAULTS), dtype=np.int32))
    nup: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((3, MAX_SUBFAULTS), dtype=np.int32))
    ndown: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((3, MAX_SUBFAULTS), dtype=np.int32))

    # Minimum rake (used to shift rake into slip field components)
    rake_min: float = 0.0

    # Slip field: 2 components (in-plane, anti-plane)
    slip_field: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((2, MAX_SUBFAULTS), dtype=np.float32))

    # ========================
    # set_fault_parameters
    # ========================

    def set_fault_parameters(self,
                             nxs_sub: NDArray[np.int32],
                             nys_sub: NDArray[np.int32],
                             dip: NDArray[np.float32],
                             strike: NDArray[np.float32],
                             delay_seg: NDArray[np.float32],
                             seg: int,
                             sf: int,
                             cum_sf: NDArray[np.int32],
                             rake_min: float,
                             nleft: NDArray[np.int32],
                             nright: NDArray[np.int32],
                             nup: NDArray[np.int32],
                             ndown: NDArray[np.int32]) -> None:
        """Initialize fault geometry and neighbor indices.

        Args:
            nxs_sub, nys_sub: subfaults per segment in strike/dip direction
            dip, strike, delay_seg: segment geometry
            seg: number of segments
            sf: total subfaults
            cum_sf: cumulative subfaults per segment
            rake_min: minimum rake value
            nleft, nright, nup, ndown: neighbor indices per subfault
        """
        self.segments = seg
        self.subfaults = sf
        self.nxs_sub[:seg] = nxs_sub[:seg]
        self.nys_sub[:seg] = nys_sub[:seg]
        self.cum_subfaults[:seg] = cum_sf[:seg]
        self.rake_min = rake_min
        self.nleft[:, :sf] = nleft[:, :sf]
        self.nright[:, :sf] = nright[:, :sf]
        self.nup[:, :sf] = nup[:, :sf]
        self.ndown[:, :sf] = ndown[:, :sf]

    # ========================
    # define_slip_field / modify_slip_field
    # ========================

    def define_slip_field(self, slip: NDArray[np.float32],
                          rake: NDArray[np.float32]) -> None:
        """Compute 2-component slip vector field from slip+rake.

        slip_field(1, :) = slip * cos((rake - rake_min) * dpi)
        slip_field(2, :) = slip * sin((rake - rake_min) * dpi)
        """
        for subfault in range(self.subfaults):
            angle = (rake[subfault] - self.rake_min) * DPI
            self.slip_field[0, subfault] = slip[subfault] * np.cos(angle)
            self.slip_field[1, subfault] = slip[subfault] * np.sin(angle)

    def modify_slip_field(self, subfault: int, slip_val: float,
                          rake_val: float) -> None:
        """Update slip_field for a single subfault (0-based index)."""
        angle = (rake_val - self.rake_min) * DPI
        self.slip_field[0, subfault] = slip_val * np.cos(angle)
        self.slip_field[1, subfault] = slip_val * np.sin(angle)

    # ========================
    # _get_neighbor_index
    # ========================

    def _get_neighbor_index(self, subfault: int,
                            neighbor: NDArray[np.int32]) -> int:
        """Compute 0-based subfault index of a neighbor.

        Returns -1 if no neighbor (segment <= 0).
        """
        seg2 = neighbor[0, subfault]
        if seg2 <= 0:
            return -1
        i = neighbor[1, subfault]
        j = neighbor[2, subfault]
        idx = self.cum_subfaults[seg2 - 1] + i + (j - 1) * self.nxs_sub[seg2 - 1]
        return idx - 1  # convert to 0-based

    # ========================
    # slip_laplace
    # ========================

    def slip_laplace(self) -> float:
        """Compute Laplacian regularization of slip vector field.

        For each subfault, computes RMS distance from average of four neighbors
        (left, right, up, down) in both slip components.

        Returns:
            laplacian: RMS Laplacian residual (float)
        """
        laplace2 = 0.0
        for subfault in range(self.subfaults):
            # Neighbor indices
            idx_left = self._get_neighbor_index(subfault, self.nleft)
            idx_right = self._get_neighbor_index(subfault, self.nright)
            idx_up = self._get_neighbor_index(subfault, self.nup)
            idx_down = self._get_neighbor_index(subfault, self.ndown)

            slip_neighbors = np.zeros(4, dtype=np.float32)
            count = 0
            for idx in (idx_left, idx_right, idx_up, idx_down):
                if idx >= 0:
                    slip_neighbors[count] = self.slip_field[0, idx]
                    count += 1
            neighbor_avg = slip_neighbors[:count].mean() if count > 0 else self.slip_field[0, subfault]
            diff = self.slip_field[0, subfault] - neighbor_avg
            laplace2 += diff * diff

            slip_neighbors.fill(0)
            count = 0
            for idx in (idx_left, idx_right, idx_up, idx_down):
                if idx >= 0:
                    slip_neighbors[count] = self.slip_field[1, idx]
                    count += 1
            neighbor_avg = slip_neighbors[:count].mean() if count > 0 else self.slip_field[1, subfault]
            diff = self.slip_field[1, subfault] - neighbor_avg
            laplace2 += diff * diff

        return float(np.sqrt(laplace2 / max(self.subfaults, 1)))

    # ========================
    # time_laplace
    # ========================

    def time_laplace(self, rupt_time: NDArray[np.float32]) -> float:
        """Compute Laplacian regularization of rupture initiation time.

        For each subfault, computes RMS distance from average of four neighbors.

        Args:
            rupt_time: rupture time at each subfault
        Returns:
            laplacian: RMS Laplacian residual (float)
        """
        laplace2 = 0.0
        for subfault in range(self.subfaults):
            time_center = rupt_time[subfault]

            # Collect neighbor times
            times = np.empty(4, dtype=np.float32)
            count = 0

            idx_left = self._get_neighbor_index(subfault, self.nleft)
            idx_right = self._get_neighbor_index(subfault, self.nright)
            idx_up = self._get_neighbor_index(subfault, self.nup)
            idx_down = self._get_neighbor_index(subfault, self.ndown)

            for idx in (idx_left, idx_right, idx_up, idx_down):
                if idx >= 0:
                    times[count] = rupt_time[idx]
                    count += 1

            neighbor_avg = times[:count].mean() if count > 0 else time_center
            diff = time_center - neighbor_avg
            laplace2 += diff * diff

        return float(np.sqrt(laplace2 / max(self.subfaults, 1)))


# ==============================================================================
# Module-level convenience functions
# ==============================================================================

def compute_slip_laplace(slip_field: NDArray[np.float32],
                         nleft: NDArray[np.int32], nright: NDArray[np.int32],
                         nup: NDArray[np.int32], ndown: NDArray[np.int32],
                         cum_subfaults: NDArray[np.int32],
                         nxs_sub: NDArray[np.int32],
                         subfaults: int) -> float:
    """Standalone slip Laplacian without class instantiation.

    Args:
        slip_field: (2, n_subfaults) slip vector field
        nleft/nright/nup/ndown: (3, n_subfaults) neighbor indices
        cum_subfaults: cumulative subfault count per segment
        nxs_sub: subfaults in strike direction per segment
        subfaults: total number of subfaults

    Returns:
        RMS Laplacian residual
    """
    reg = Regularization()
    reg.subfaults = subfaults
    reg.cum_subfaults = cum_subfaults
    reg.nxs_sub = nxs_sub
    reg.nleft = nleft
    reg.nright = nright
    reg.nup = nup
    reg.ndown = ndown
    reg.slip_field = slip_field
    return reg.slip_laplace()


def compute_time_laplace(rupt_time: NDArray[np.float32],
                         nleft: NDArray[np.int32], nright: NDArray[np.int32],
                         nup: NDArray[np.int32], ndown: NDArray[np.int32],
                         cum_subfaults: NDArray[np.int32],
                         nxs_sub: NDArray[np.int32],
                         subfaults: int) -> float:
    """Standalone time Laplacian without class instantiation.

    Args:
        rupt_time: rupture time at each subfault
        nleft/nright/nup/ndown: (3, n_subfaults) neighbor indices
        cum_subfaults: cumulative subfault count per segment
        nxs_sub: subfaults in strike direction per segment
        subfaults: total number of subfaults

    Returns:
        RMS Laplacian residual
    """
    reg = Regularization()
    reg.subfaults = subfaults
    reg.cum_subfaults = cum_subfaults
    reg.nxs_sub = nxs_sub
    reg.nleft = nleft
    reg.nright = nright
    reg.nup = nup
    reg.ndown = ndown
    return reg.time_laplace(rupt_time)


def decompose_slip_field(slip: NDArray[np.float32], rake: NDArray[np.float32],
                         rake_min: float, subfaults: int) -> NDArray[np.float32]:
    """Decompose (slip, rake) into 2-component slip field.

    Args:
        slip: slip magnitude per subfault
        rake: rake angle per subfault (degrees)
        rake_min: minimum rake (degrees)
        subfaults: number of subfaults

    Returns:
        slip_field: (2, subfaults) array
    """
    field = np.zeros((2, subfaults), dtype=np.float32)
    for sf in range(subfaults):
        angle = (rake[sf] - rake_min) * DPI
        field[0, sf] = slip[sf] * np.cos(angle)
        field[1, sf] = slip[sf] * np.sin(angle)
    return field
