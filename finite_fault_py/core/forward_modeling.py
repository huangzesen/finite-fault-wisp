"""
forward_modeling.py
===================
Translation of WISP Fortran forward modeling pipeline:
- run_modelling.f95  → main driver
- ffm_methods.f95   → waveform_ffm / static_ffm / mixed_ffm
- run_forward.f95   → forward-only mode
- save_forward.f95  → create_waveform + write_forward
- rad_pattern.f95   → rad_coef (double-couple radiation pattern)
- geodesics.f95     → distaz (distance/azimuth on ellipsoid)
- retrieve_gf.f95   → Green's function loading
- static_data.f95   → GNSS static displacement
- imagery_data.f95  → InSAR / imagery data

Uses NumPy/SciPy with class encapsulation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray


# ==============================================================================
# Constants (from constants.f95)
# ==============================================================================

PI: float = float(np.pi)
TWOPI: float = 2.0 * PI
DPI: float = PI / 180.0

MAX_DIP_PSOURCES: int = 25
MAX_STK_PSOURCES: int = 25
MAX_STK_SUBFAULTS: int = 50
MAX_DIP_SUBFAULTS: int = 20
MAX_RISE_TIME_RANGE: int = 25
MAX_SUBF: int = MAX_STK_SUBFAULTS * MAX_DIP_SUBFAULTS
MAX_PSOURCES: int = MAX_DIP_PSOURCES * MAX_STK_PSOURCES
LOG2_PTS: int = 10
WAVE_PTS: int = 2 ** LOG2_PTS
WAVE_PTS2: int = 2 * WAVE_PTS
N_DATA: int = 10000
MAX_STATIONS: int = 500
MAX_SEG: int = 30
MAX_SUBFAULTS: int = 1000
MAX_SUBFAULTS2: int = 5000
NPUSE: int = 1 + WAVE_PTS // 2
BLOCK_STG: int = NPUSE * 130
BLOCK_FAR: int = 256 * 1024
LTDE: int = 320000
NNY: int = 310
NLAY: int = 50
NDIS: int = 1100
NT: int = 1025
NNSTA_TELE: int = 150
N_STATIONS: int = 500
MAX_POINTS: int = 9000

# Earth ellipsoid (geodesics.f95)
RAD: float = 6378.155
GL: float = 0.99327733
EC: float = 0.672267002e-2
CONST: float = 57.2957795


# ==============================================================================
# Geodesics (from geodesics.f95)
# ==============================================================================

def distaz(lat_sta: float, lon_sta: float,
           lat_e: float, lon_e: float) -> dict:
    """Distance, azimuth, back-azimuth between two Earth-surface points.

    Returns dict: {'dis': km, 'azz': deg, 'baz': deg}
    """
    if abs(lat_sta - lat_e) < 1e-5 and abs(lon_sta - lon_e) < 1e-5:
        return {'dis': 0.0, 'azz': 0.0, 'baz': 180.0}

    th = np.array([lat_sta, lat_e], dtype=np.float64) / CONST
    phi = np.array([lon_sta, lon_e], dtype=np.float64) / CONST

    ev = 1  # event index in th/phi arrays
    sink = np.sin(th[ev]); cosk = np.cos(th[ev])
    tank = sink / cosk
    arg = np.arctan(GL * tank)
    c = np.sin(arg)
    a = np.cos(arg) * np.cos(phi[ev])
    b_v = np.cos(arg) * np.sin(phi[ev])

    el = EC / (1.0 - EC)

    st = 0  # station index
    sini = np.sin(th[st]); cosi = np.cos(th[st])
    tani = sini / cosi
    arg_i = np.arctan(GL * tani)
    C1 = np.sin(arg_i)
    A1 = np.cos(arg_i) * np.cos(phi[st])
    B1 = np.cos(arg_i) * np.sin(phi[st])

    sc = a * A1 + b_v * B1 + c * C1
    sd1 = (a - A1)**2 + (b_v - B1)**2 + (c - C1)**2
    sd = (a + A1)**2 + (b_v + B1)**2 + (c + C1)**2
    sd = np.sqrt(sd1 * sd / 4.0)
    xdeg = np.arctan(sd / sc) * CONST
    if sc < 0:
        xdeg += 180.0

    x = (1.0 + el + tani**2) / (1.0 + el + tank**2)
    CDL = np.cos(phi[st] - phi[ev])
    SDL = np.sin(phi[st] - phi[ev])

    al12 = tani / (1.0 + el) / tank + EC * np.sqrt(x) - CDL
    al21 = tank / (1.0 + el) / tani + EC * np.sqrt(1.0 / x) - CDL
    DUM = sink * al12
    A12 = np.arctan(SDL / DUM) if abs(DUM) > 1e-30 else np.sign(SDL) * PI / 2
    DUM1 = sini * al21

    az_arr = A12 * CONST
    baz_arr = np.arctan(-SDL / DUM1) * CONST if abs(DUM1) > 1e-30 else 0.0

    if SDL < 0:
        if DUM < 0: az_arr -= 180.0
    elif DUM < 0:
        az_arr = 180.0 + az_arr
    if -SDL < 0:
        if DUM1 < 0: baz_arr -= 180.0
    elif DUM1 < 0:
        baz_arr += 180.0
    if az_arr < 0: az_arr += 360.0
    if baz_arr < 0: baz_arr += 360.0

    cs12 = np.cos(A12)
    eo = el * ((cosk * cs12)**2 + sink**2)

    c0 = 1.0 + eo/4.0 - 3.0*eo**2/64.0 + 5.0*eo**3/256.0
    c2 = -eo/8.0 + eo**2/32.0 - 15.0*eo**3/1024.0
    c4 = -eo**2/256.0 + 3.0*eo**3/1024.0

    V1 = RAD / np.sqrt(1.0 - EC * sink**2)
    V2 = RAD / np.sqrt(1.0 - EC * sini**2)
    Z1 = V1 * (1.0 - EC) * sink
    Z2 = V2 * (1.0 - EC) * sini
    X2 = V2 * cosi * CDL

    chck = xdeg * 111.32

    arg_u = tank / cs12 / np.sqrt(1.0 + eo)
    u1 = np.arctan(arg_u)
    X = (X2 * cs12 - V2 * cosi * SDL * sink * np.sin(A12)) * np.sqrt(1.0 + eo)
    arg_u2 = (V1 * sink + (1.0 + eo) * (Z2 - Z1)) / X
    u2 = np.arctan(arg_u2)

    b0 = V1 * np.sqrt(1.0 + el * (cosk * cs12)**2) / (1.0 + eo)

    def arc_dist(b, u, s):
        return b * (c0*(u - s) + c2*(np.sin(2*u) - np.sin(2*s))
                   + c4*(np.sin(4*u) - np.sin(4*s)))

    coeffs = [arc_dist(b0, u1, u2),
              arc_dist(b0, u1, u2 + PI),
              arc_dist(b0, u1, u2 - PI)]
    tests = [abs(chck - abs(c)) for c in coeffs]
    if tests[0] < 30: dist = abs(coeffs[0])
    elif tests[1] < 30: dist = abs(coeffs[1])
    elif tests[2] < 30: dist = abs(coeffs[2])
    else: dist = chck

    return {'dis': float(dist), 'azz': float(az_arr), 'baz': float(baz_arr)}


# ==============================================================================
# Radiation Pattern (from rad_pattern.f95)
# ==============================================================================

def rad_coef(dip: float, theta: float, az: float, ang_d: float) -> tuple:
    """Double-couple radiation pattern coefficients.

    Returns: coef_v (2×3), coef_r (2×5), ang_d_out (rad)
    """
    ang_d_r = -ang_d * DPI
    rad_rot = np.cos(ang_d_r)
    tan_rot = -np.sin(ang_d_r)

    dip_r, dip_r2 = dip * DPI, 2.0 * dip * DPI
    sind = np.sin(dip_r); cosd = np.cos(dip_r)
    sin2d = np.sin(dip_r2); cos2d = np.cos(dip_r2)

    saz = (az - theta) * DPI; saz2 = 2.0 * saz
    sinaz = np.sin(saz); cosaz = np.cos(saz)
    sin2az = np.sin(saz2); cos2az = np.cos(saz2)

    coef_v = np.zeros((2, 3), dtype=np.float64)
    coef_r = np.zeros((2, 5), dtype=np.float64)

    # vertical
    coef_v[0, 0] = 0.5 * sin2d * cos2az       # SS
    coef_v[0, 1] = -sinaz * cos2d             # DS
    coef_v[0, 2] = 0.5 * sin2d                # 45°DS
    coef_v[1, 0] = sind * sin2az
    coef_v[1, 1] = cosaz * cosd
    coef_v[1, 2] = 0.0

    # horizontal
    coef_r[0, 0] = -0.5 * sin2d * sin2az * tan_rot
    coef_r[0, 1] = -cosaz * cos2d * tan_rot
    coef_r[0, 2] = 0.5 * sin2d * cos2az * rad_rot
    coef_r[0, 3] = -sinaz * cos2d * rad_rot
    coef_r[0, 4] = 0.5 * sin2d * rad_rot

    coef_r[1, 0] = sind * cos2az * tan_rot
    coef_r[1, 1] = -sinaz * cosd * tan_rot
    coef_r[1, 2] = sind * sin2az * rad_rot
    coef_r[1, 3] = cosaz * cosd * rad_rot
    coef_r[1, 4] = 0.0

    return coef_v, coef_r, ang_d_r


# ==============================================================================
# ForwardModeling class
# ==============================================================================

@dataclass
class ForwardModeling:
    """Forward modelling for finite-fault kinematic rupture.

    Translates the Fortran WISP forward modeling pipeline (ffm_methods.f95,
    save_forward.f95, retrieve_gf.f95, static_data.f95, imagery_data.f95).
    """

    # Fault parameters
    slip: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))
    rake: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))
    rupt_time: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))
    t_rise: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))
    t_fall: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))

    # Segment geometry
    segments: int = 0
    subfaults: int = 0
    nxs_sub: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))
    nys_sub: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))
    dip: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.float32))
    strike: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.float32))
    delay_seg: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.float32))
    cum_subfaults: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_SEG, dtype=np.int32))

    # Subfault grid
    dxs: float = 0.0; dys: float = 0.0
    nx_p: int = 0; ny_p: int = 0
    v_ref: float = 0.0
    shear: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_SUBFAULTS, dtype=np.float32))

    # Annealing
    n_iter: int = 0; t0: float = 0.0; cooling_rate: float = 0.0
    t_stop: float = 0.0; start_annealing: int = 0; t_mid: float = 0.0

    # GF arrays: (npuse, max_stations, max_subfaults)
    green_dip: Optional[NDArray[np.complex64]] = None
    green_stk: Optional[NDArray[np.complex64]] = None

    use_waveforms: bool = False; use_static: bool = False
    many_events: bool = False

    # Station data
    sta_name: NDArray = field(default_factory=lambda: np.full(MAX_STATIONS, '', dtype='U15'))
    component: NDArray = field(default_factory=lambda: np.full(MAX_STATIONS, '', dtype='U3'))
    dt_channel: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(MAX_STATIONS, dtype=np.float32))
    channels: int = 0; lnpt: int = 10; nlen: int = 1024; max_freq: int = 513
    event_sta: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros(MAX_STATIONS, dtype=np.int32))
    segment_in_event: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((MAX_SEG, 10), dtype=np.int32))
    subfault_in_event: NDArray[np.int32] = field(
        default_factory=lambda: np.zeros((MAX_SUBFAULTS, 10), dtype=np.int32))

    # Rise time
    rise_param1: float = 0.0; rise_param2: float = 0.0; windows: int = 0

    # Static GNSS
    static_init: bool = False
    n_chan_s: int = 0
    sta_name_s: NDArray = field(default_factory=lambda: np.full(N_STATIONS, '', dtype='U6'))
    lat_s: NDArray[np.float32] = field(default_factory=lambda: np.zeros(N_STATIONS, dtype=np.float32))
    lon_s: NDArray[np.float32] = field(default_factory=lambda: np.zeros(N_STATIONS, dtype=np.float32))
    green_s: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((N_STATIONS, 6, MAX_SUBFAULTS), dtype=np.float32))
    syn_disp: NDArray[np.float32] = field(default_factory=lambda: np.zeros((N_STATIONS, 3), dtype=np.float32))
    obse_s: NDArray[np.float32] = field(default_factory=lambda: np.zeros((N_STATIONS, 3), dtype=np.float32))
    weight_s: NDArray[np.float32] = field(default_factory=lambda: np.zeros((N_STATIONS, 3), dtype=np.float32))
    synm_s: NDArray[np.float64] = field(default_factory=lambda: np.zeros((N_STATIONS, 3), dtype=np.float64))
    wsum_s: float = 0.0; max_gnss: float = 0.0
    evsta_s: NDArray[np.int32] = field(default_factory=lambda: np.zeros(N_STATIONS, dtype=np.int32))

    # Imagery
    imagery_init: bool = False
    tracks: int = 0; points: int = 0
    pt_tracks: NDArray[np.int32] = field(default_factory=lambda: np.zeros(6, dtype=np.int32))
    wt_tracks: NDArray[np.float32] = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    green_i: Optional[NDArray[np.float32]] = None  # (6, max_points, max_subfaults)
    obse_i: NDArray[np.float32] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float32))
    look: NDArray[np.float32] = field(default_factory=lambda: np.zeros((3, MAX_POINTS), dtype=np.float32))
    weight_i: NDArray[np.float32] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float32))
    syn_disp_i: NDArray[np.float32] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float32))
    synm_i: NDArray[np.float64] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float64))
    wsum_i: float = 0.0; max_los: float = 0.0
    sta_name_i: NDArray = field(default_factory=lambda: np.full(MAX_POINTS, '', dtype='U6'))
    lat_i: NDArray[np.float32] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float32))
    lon_i: NDArray[np.float32] = field(default_factory=lambda: np.zeros(MAX_POINTS, dtype=np.float32))
    ramp_len: int = 0
    ramp_types: NDArray = field(default_factory=lambda: np.full(6, '', dtype='U10'))
    ramp_gf: NDArray[np.float64] = field(default_factory=lambda: np.zeros((36, MAX_POINTS), dtype=np.float64))

    # ========================
    # check_* helpers
    # ========================

    @staticmethod
    def check_waveforms(strong: bool, cgnss: bool, body: bool,
                        surf: bool, dart: bool) -> bool:
        return strong or cgnss or body or surf or dart

    @staticmethod
    def check_static(static: bool, imagery: bool) -> bool:
        return static or imagery

    # ========================
    # create_waveform
    # ========================

    def create_waveform(self, channel: int,
                        source2: NDArray[np.complex64]) -> NDArray[np.complex64]:
        """Compute frequency-domain synthetic for one channel.

        channel: 1-based channel index.
        source2: pre-computed STF (wave_pts, windows, windows).
        """
        forward = np.zeros(WAVE_PTS, dtype=np.complex64)
        dt = self.dt_channel[channel - 1]
        df = 1.0 / (2**self.lnpt) / dt

        for s in range(1, self.subfaults + 1):
            j = int((self.t_rise[s - 1] - self.rise_param1) / self.rise_param2 + 0.5) + 1
            k = int((self.t_fall[s - 1] - self.rise_param1) / self.rise_param2 + 0.5) + 1
            j = max(1, min(j, MAX_RISE_TIME_RANGE))
            k = max(1, min(k, MAX_RISE_TIME_RANGE))

            rake_r = self.rake[s - 1] * DPI
            slip_dip = np.sin(rake_r) * self.slip[s - 1]
            slip_stk = np.cos(rake_r) * self.slip[s - 1]

            for i in range(1, self.max_freq + 1):
                shift = -(i - 1) * TWOPI * df * self.rupt_time[s - 1]
                z = complex(np.cos(shift), np.sin(shift))
                c = (slip_dip * self.green_dip[i - 1, channel - 1, s - 1] +
                     slip_stk * self.green_stk[i - 1, channel - 1, s - 1])
                forward[i - 1] += c * source2[i - 1, j - 1, k - 1] * z
        return forward

    # ========================
    # GNSS static
    # ========================

    def initial_gnss(self, slip: NDArray[np.float32], rake: NDArray[np.float32],
                     many_events: bool = False) -> None:
        """Load GNSS static data and compute initial synthetics."""
        if not os.path.exists('static_data.txt'):
            return
        self.wsum_s = 0.0
        with open('static_data.txt', 'r') as f:
            self.n_chan_s = int(f.readline().strip()); f.readline()
            for i in range(self.n_chan_s):
                p = f.readline().strip().split()
                self.sta_name_s[i] = p[1]; self.lat_s[i] = float(p[2])
                self.lon_s[i] = float(p[3])
                for k in range(3): self.obse_s[i, k] = float(p[4 + k])
                for k in range(3):
                    self.weight_s[i, k] = float(p[7 + k])
                    self.wsum_s += self.weight_s[i, k]
        self.max_gnss = max(abs(self.obse_s[:self.n_chan_s, :]).max(), 1e-30)

        if os.path.exists('static_events.txt'):
            with open('static_events.txt', 'r') as f:
                for i in range(self.n_chan_s):
                    self.evsta_s[i] = int(f.readline().strip().split()[2])

        if not os.path.exists('Green_static_subfault.txt'):
            return
        with open('Green_static_subfault.txt', 'r') as f:
            f.readline()
            for ch in range(1, self.n_chan_s + 1):
                ev = self.evsta_s[ch - 1] if many_events else 1
                f.readline(); sf = 0
                for seg in range(1, self.segments + 1):
                    f.readline()
                    for _ in range(self.nys_sub[seg - 1] * self.nxs_sub[seg - 1]):
                        sf += 1; vals = f.readline().strip().split()
                        for k in range(6):
                            self.green_s[ch - 1, k, sf - 1] = float(vals[k])
                        if many_events and not self.subfault_in_event[sf - 1, ev - 1]:
                            self.green_s[ch - 1, :, sf - 1] = 0.0

        for k in range(3):
            j = 2 * k
            for ch in range(self.n_chan_s):
                d = 0.0
                for sf in range(1, self.subfaults + 1):
                    a = rake[sf - 1] * DPI
                    d += slip[sf - 1] * (np.sin(a) * self.green_s[ch, j, sf - 1] +
                                          np.cos(a) * self.green_s[ch, j + 1, sf - 1])
                self.syn_disp[ch, k] = d

        with open('static_synthetics.txt', 'w') as f:
            f.write(f'{self.n_chan_s}\n')
            for ch in range(self.n_chan_s):
                f.write(f'{ch+1} {self.sta_name_s[ch]} {self.lat_s[ch]} {self.lon_s[ch]} '
                        f'{self.syn_disp[ch, 0]} {self.syn_disp[ch, 1]} {self.syn_disp[ch, 2]}\n')
        self.static_init = True

    def static_synthetic(self, slip: NDArray[np.float32],
                         rake: NDArray[np.float32]) -> float:
        """Compute weighted GNSS RMS misfit."""
        if not self.static_init:
            self.initial_gnss(slip, rake)
        self.synm_s[:, :] = 0.0; err2 = 0.0
        for k in range(3):
            j = 2 * k
            for ch in range(self.n_chan_s):
                d = 0.0
                for sf in range(1, self.subfaults + 1):
                    a = rake[sf - 1] * DPI
                    d += slip[sf - 1] * (np.sin(a) * self.green_s[ch, j, sf - 1] +
                                          np.cos(a) * self.green_s[ch, j + 1, sf - 1])
                self.synm_s[ch, k] = d
                dif = d - self.obse_s[ch, k]
                err2 += self.weight_s[ch, k] * dif * dif / (self.max_gnss * self.max_gnss)
        return float(np.sqrt(err2 / max(self.wsum_s, 1e-30)))

    def static_remove_subfault(self, sf: int, s: float, r: float) -> None:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a)
        for k in range(3):
            j = 2 * k
            for ch in range(self.n_chan_s):
                self.synm_s[ch, k] -= s * (sa * self.green_s[ch, j, sf - 1] +
                                           ca * self.green_s[ch, j + 1, sf - 1])

    def static_add_subfault(self, sf: int, s: float, r: float) -> None:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a)
        for k in range(3):
            j = 2 * k
            for ch in range(self.n_chan_s):
                self.synm_s[ch, k] += s * (sa * self.green_s[ch, j, sf - 1] +
                                           ca * self.green_s[ch, j + 1, sf - 1])

    def static_modify_subfault(self, sf: int, s: float, r: float) -> float:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a); err2 = 0.0
        for k in range(3):
            j = 2 * k
            for ch in range(self.n_chan_s):
                d = s * (sa * self.green_s[ch, j, sf - 1] +
                         ca * self.green_s[ch, j + 1, sf - 1])
                dif = (self.synm_s[ch, k] + d) - self.obse_s[ch, k]
                err2 += self.weight_s[ch, k] * dif * dif / (self.max_gnss * self.max_gnss)
        return float(np.sqrt(err2 / max(self.wsum_s, 1e-30)))

    # ========================
    # Imagery / InSAR
    # ========================

    def get_imagery_gf(self) -> None:
        self.green_i = np.zeros((6, MAX_POINTS, MAX_SUBFAULTS), dtype=np.float32)

    def get_imagery_data(self) -> None:
        if not os.path.exists('imagery_weights.txt'):
            return
        with open('imagery_weights.txt', 'r') as f:
            self.tracks = int(f.readline().strip())
            p2 = 0; self.wsum_i = 0.0; cp = np.zeros(6, dtype=np.int32)
            for t in range(self.tracks):
                ln = f.readline().strip().split()
                self.pt_tracks[t] = int(ln[0]); self.wt_tracks[t] = float(ln[1])
                self.wsum_i += self.pt_tracks[t] * self.wt_tracks[t]
                p2 += self.pt_tracks[t]; cp[t] = p2

        if not os.path.exists('imagery_data.txt'):
            return
        with open('imagery_data.txt', 'r') as f:
            self.points = int(f.readline().strip()); f.readline()
            tr = 0
            for i in range(self.points):
                ln = f.readline().strip().split()
                self.sta_name_i[i] = ln[1]
                self.lat_i[i] = float(ln[2]); self.lon_i[i] = float(ln[3])
                self.obse_i[i] = float(ln[4])
                for k in range(3): self.look[k, i] = float(ln[5 + k])
                if i >= cp[tr]: tr += 1
                self.weight_i[i] = self.wt_tracks[tr]
        self.max_los = max(abs(self.obse_i[:self.points]).max(), 1e-30)
        self.imagery_init = True

    def is_ramp(self) -> bool:
        self.ramp_len = 0
        if not os.path.exists('ramp_gf.txt'):
            return False
        with open('ramp_gf.txt', 'r') as f:
            self.ramp_types[:self.tracks] = f.readline().strip().split()
            for i in range(self.tracks):
                rt = self.ramp_types[i].strip()
                if rt == 'static': self.ramp_len += 1
                elif rt == 'linear': self.ramp_len += 3
                elif rt == 'bilinear': self.ramp_len += 6
                elif rt == 'quadratic': self.ramp_len += 5
            pt = 0
            for tr in range(self.tracks):
                rt = self.ramp_types[tr].strip()
                for _ in range(self.pt_tracks[tr]):
                    if pt >= MAX_POINTS: break
                    self.ramp_gf[:, pt] = 0.0
                    if rt != 'None':
                        vals = list(map(float, f.readline().strip().split()))
                        n = min(len(vals), self.ramp_len)
                        self.ramp_gf[:n, pt] = vals[:n]
                    pt += 1
        return True

    @staticmethod
    def initial_ramp(ramp: NDArray[np.float64]) -> None:
        ramp[:] = 0.0; ramp[0::2] = 20.0; ramp[1::2] = -20.0

    def initial_imagery(self, slip: NDArray[np.float32], rake: NDArray[np.float32],
                        ramp: Optional[NDArray[np.float64]] = None) -> None:
        if not os.path.exists('Insar_static_subfault.txt'):
            return
        if self.green_i is None:
            self.get_imagery_gf()

        with open('Insar_static_subfault.txt', 'r') as f:
            f.readline()
            for pt in range(self.points):
                f.readline(); sf = 0
                for seg in range(1, self.segments + 1):
                    f.readline()
                    for _ in range(self.nys_sub[seg - 1] * self.nxs_sub[seg - 1]):
                        sf += 1; vals = f.readline().strip().split()
                        for k in range(6):
                            self.green_i[k, pt, sf - 1] = float(vals[k])

        for pt in range(self.points):
            self.syn_disp_i[pt] = 0.0
            for k in range(3):
                j = 2 * k; d = 0.0
                for sf in range(1, self.subfaults + 1):
                    a = rake[sf - 1] * DPI
                    d += slip[sf - 1] * (np.sin(a) * self.green_i[j, pt, sf - 1] +
                                          np.cos(a) * self.green_i[j + 1, pt, sf - 1])
                self.syn_disp_i[pt] += d * self.look[k, pt]
            if ramp is not None:
                self.syn_disp_i[pt] += np.dot(self.ramp_gf[:self.ramp_len, pt],
                                               ramp[:self.ramp_len])

        with open('imagery_synthetics.txt', 'w') as f:
            f.write(f'{self.points}\n')
            for pt in range(self.points):
                f.write(f'{pt+1} {self.sta_name_i[pt]} {self.lat_i[pt]} '
                        f'{self.lon_i[pt]} {self.syn_disp_i[pt]}\n')
        if ramp is not None:
            with open('ramp_coefficients.txt', 'w') as f:
                f.write(' '.join(f'{r:.6f}' for r in ramp[:self.ramp_len]) + '\n')
            with open('imagery_ramp.txt', 'w') as f:
                f.write(f'{self.points}\n')
                for pt in range(self.points):
                    r2 = np.dot(self.ramp_gf[:self.ramp_len, pt], ramp[:self.ramp_len])
                    f.write(f'{pt+1} {self.sta_name_i[pt]} {self.lat_i[pt]} '
                            f'{self.lon_i[pt]} {r2:.6f}\n')

    def imagery_synthetic(self, slip: NDArray[np.float32], rake: NDArray[np.float32],
                          ramp: Optional[NDArray[np.float64]] = None) -> float:
        self.synm_i[:] = 0.0; err2 = 0.0
        for pt in range(self.points):
            for k in range(3):
                j = 2 * k; d = 0.0
                for sf in range(1, self.subfaults + 1):
                    a = rake[sf - 1] * DPI
                    d += slip[sf - 1] * (np.sin(a) * self.green_i[j, pt, sf - 1] +
                                          np.cos(a) * self.green_i[j + 1, pt, sf - 1])
                self.synm_i[pt] += d * self.look[k, pt]
            if ramp is not None:
                self.synm_i[pt] += np.dot(self.ramp_gf[:self.ramp_len, pt],
                                           ramp[:self.ramp_len])
            dif = self.synm_i[pt] - self.obse_i[pt]
            err2 += self.weight_i[pt] * dif * dif / (self.max_los * self.max_los)
        return float(np.sqrt(err2 / max(self.wsum_i, 1e-30)))

    def imagery_remove_subfault(self, sf: int, s: float, r: float) -> None:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a)
        for pt in range(self.points):
            d = 0.0
            for k in range(3):
                j = 2 * k
                d += s * self.look[k, pt] * (sa * self.green_i[j, pt, sf - 1] +
                                              ca * self.green_i[j + 1, pt, sf - 1])
            self.synm_i[pt] -= d

    def imagery_add_subfault(self, sf: int, s: float, r: float) -> None:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a)
        for pt in range(self.points):
            d = 0.0
            for k in range(3):
                j = 2 * k
                d += s * self.look[k, pt] * (sa * self.green_i[j, pt, sf - 1] +
                                              ca * self.green_i[j + 1, pt, sf - 1])
            self.synm_i[pt] += d

    def imagery_modify_subfault(self, sf: int, s: float, r: float) -> float:
        a = r * DPI; sa = np.sin(a); ca = np.cos(a); err2 = 0.0
        for pt in range(self.points):
            d = 0.0
            for k in range(3):
                j = 2 * k
                d += s * self.look[k, pt] * (sa * self.green_i[j, pt, sf - 1] +
                                              ca * self.green_i[j + 1, pt, sf - 1])
            dif = (self.synm_i[pt] + d) - self.obse_i[pt]
            err2 += self.weight_i[pt] * dif * dif / (self.max_los * self.max_los)
        return float(np.sqrt(err2 / max(self.wsum_i, 1e-30)))

    def imagery_remove_ramp(self, ramp: NDArray[np.float64]) -> None:
        for pt in range(self.points):
            self.synm_i[pt] -= np.dot(self.ramp_gf[:self.ramp_len, pt],
                                       ramp[:self.ramp_len])

    def imagery_add_ramp(self, ramp: NDArray[np.float64]) -> None:
        for pt in range(self.points):
            self.synm_i[pt] += np.dot(self.ramp_gf[:self.ramp_len, pt],
                                       ramp[:self.ramp_len])

    def imagery_modify_ramp(self, ramp: NDArray[np.float64]) -> float:
        err2 = 0.0
        for pt in range(self.points):
            r2 = np.dot(self.ramp_gf[:self.ramp_len, pt], ramp[:self.ramp_len])
            dif = (self.synm_i[pt] + r2) - self.obse_i[pt]
            err2 += self.weight_i[pt] * dif * dif / (self.max_los * self.max_los)
        return float(np.sqrt(err2 / max(self.wsum_i, 1e-30)))

    def deallocate_imagery_gf(self) -> None:
        self.green_i = None

    # ========================
    # GF management
    # ========================

    def allocate_gf(self) -> None:
        self.green_dip = np.zeros((NPUSE, MAX_STATIONS, MAX_SUBFAULTS), dtype=np.complex64)
        self.green_stk = np.zeros((NPUSE, MAX_STATIONS, MAX_SUBFAULTS), dtype=np.complex64)

    def deallocate_gf(self) -> None:
        self.green_dip = None; self.green_stk = None

    # ========================
    # _build_source2
    # ========================

    def _build_source2(self, df: float) -> NDArray[np.complex64]:
        src = np.zeros((WAVE_PTS, MAX_RISE_TIME_RANGE, MAX_RISE_TIME_RANGE),
                       dtype=np.complex64)
        for j in range(1, self.windows + 1):
            for k in range(1, self.windows + 1):
                t1 = self.rise_param1 + (j - 1) * self.rise_param2
                t2 = self.rise_param1 + (k - 1) * self.rise_param2
                for i in range(1, 2 * self.max_freq + 1):
                    freq = (i - 1) * df
                    src[i - 1, j - 1, k - 1] = self._asym_cosine(freq, t1, t2)
        return src

    @staticmethod
    def _asym_cosine(freq: float, t1: float, t2: float) -> complex:
        """Asymmetric cosine STF in frequency domain."""
        if freq == 0.0:
            return complex(0.5 * (t1 + t2), 0.0)
        omega = 2.0 * np.pi * freq
        T_eff = t1 + t2
        if T_eff < 1e-20:
            return complex(0.0, 0.0)
        val = np.sinc(omega * T_eff / (2.0 * np.pi))
        phase = -omega * t1 / 2.0
        return complex(val * np.cos(phase), val * np.sin(phase))

    # ========================
    # write_forward
    # ========================

    def write_forward(self, slip: NDArray[np.float32], rake: NDArray[np.float32],
                      rupt_time: NDArray[np.float32], trise: NDArray[np.float32],
                      tfall: NDArray[np.float32],
                      strong: bool, cgnss: bool, body: bool,
                      surf: bool, dart: bool) -> None:
        first = 0
        for flag, fname, oname in [
            (strong, 'channels_strong.txt', 'synthetics_strong.txt'),
            (cgnss, 'channels_cgnss.txt', 'synthetics_cgnss.txt'),
        ]:
            if flag and os.path.exists(fname):
                first = self._write_nf_forward(slip, rake, rupt_time, trise, tfall,
                                               first, fname, oname)

        if body and os.path.exists('channels_body.txt'):
            first = self._write_body_forward(slip, rake, rupt_time, trise, tfall, first)
        if surf and os.path.exists('channels_surf.txt'):
            first = self._write_surf_forward(slip, rake, rupt_time, trise, tfall, first)
        if dart and os.path.exists('channels_dart.txt'):
            first = self._write_dart_forward(slip, rake, rupt_time, trise, tfall, first)

    def _read_nchan(self, fname: str) -> int:
        with open(fname, 'r') as f:
            for _ in range(5): f.readline()
            parts = f.readline().strip().split()
            return int(parts[1]) if len(parts) >= 2 else 0

    def _write_nf_forward(self, slip, rake, rtime, trise, tfall,
                          first: int, chf: str, outf: str) -> int:
        dt = self.dt_channel[first]; df = 1.0 / (2**self.lnpt) / dt
        src = self._build_source2(df); n = self._read_nchan(chf)
        with open(outf, 'w') as fo:
            for i in range(1, n + 1):
                ch = i + first; fwd = self.create_waveform(ch, src)
                comp = self.component[ch - 1].strip()
                synth = np.fft.irfft(fwd[:self.max_freq].astype(np.complex128),
                                     n=self.nlen)
                fo.write(f'{self.nlen} {dt:.6f} {self.sta_name[ch-1].strip()} {comp}\n')
                for s in synth:
                    fo.write(f'{s.real:.6f} {s.imag:.6f}\n')
        return first + n

    def _write_body_forward(self, slip, rake, rtime, trise, tfall, first: int) -> int:
        dt = self.dt_channel[first]; df = 1.0 / (2**self.lnpt) / dt
        src = self._build_source2(df); n = self._read_nchan('channels_body.txt')
        with open('synthetics_body.txt', 'w') as fo:
            for i in range(1, n + 1):
                ch = i + first; fwd = self.create_waveform(ch, src)
                comp = 'BHT' if hasattr(self, 'llove') and self.llove[i - 1] == 1 else 'BHZ'
                synth = np.fft.irfft(fwd[:self.max_freq].astype(np.complex128),
                                     n=self.nlen)
                fo.write(f'{self.nlen} {dt:.6f} {self.sta_name[ch-1].strip()} {comp}\n')
                for s in synth:
                    fo.write(f'{s.real:.6f} {s.imag:.6f}\n')
        return first + n

    def _write_surf_forward(self, slip, rake, rtime, trise, tfall, first: int) -> int:
        dt = self.dt_channel[first]; df = 1.0 / (2**self.lnpt) / 4.0
        src = self._build_source2(df); n = self._read_nchan('channels_surf.txt')
        with open('synthetics_surf.txt', 'w') as fo:
            for i in range(1, n + 1):
                ch = i + first; fwd = self.create_waveform(ch, src)
                comp = 'BHT' if hasattr(self, 'io_up') and self.io_up[i - 1] != 1 else 'BHZ'
                synth = np.fft.irfft(fwd[:self.max_freq].astype(np.complex128),
                                     n=self.nlen)
                fo.write(f'{self.nlen} {dt:.6f} {self.sta_name[ch-1].strip()} {comp}\n')
                for s in synth:
                    fo.write(f'{s.real:.6f} {s.imag:.6f}\n')
        return first + n

    def _write_dart_forward(self, slip, rake, rtime, trise, tfall, first: int) -> int:
        dt = self.dt_channel[first]; df = 1.0 / (2**self.lnpt) / dt
        src = self._build_source2(df); n = self._read_nchan('channels_dart.txt')
        with open('synthetics_dart.txt', 'w') as fo:
            for i in range(1, n + 1):
                ch = i + first; fwd = self.create_waveform(ch, src)
                synth = np.fft.irfft(fwd[:self.max_freq].astype(np.complex128),
                                     n=self.nlen)
                fo.write(f'{self.nlen} {dt:.6f} {self.sta_name[ch-1].strip()} dart\n')
                for s in synth:
                    fo.write(f'{s.real:.6f} {s.imag:.6f}\n')
        return first + n
