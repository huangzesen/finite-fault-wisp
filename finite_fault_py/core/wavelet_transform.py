"""
Wavelet Transform Module for Finite Fault Inversion
====================================================
Pure Python/NumPy translation of USGS WISP Fortran modules:

  - wavelets.f95      : Meyer-Yamada dyadic wavelet transform with
                        custom FFT + filter bank + coefficient extraction
  - wavelet_param.f95 : parameter management (lnpt, jmin, jmax, nlen, max_freq)
  - bpfilter.f95      : Butterworth/Bessel IIR bandpass filter
  - constants.f95     : array sizes and physical constants

The core algorithm is a forward dyadic wavelet decomposition:
  1. Forward FFT of the real-valued time-domain signal
  2. Apply Meyer-Yamada wavelet filters in frequency domain
  3. Inverse FFT each frequency band to obtain time-domain coefficients
  4. Stack coefficients by scale (2^k coefficients per scale)

Translated from Fortran by wavelet_translator, 2026-05-01.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Constants (from constants.f95)
# ---------------------------------------------------------------------------

PI: float = np.float64(np.pi)
TWOPI: float = np.float64(2.0 * np.pi)
DPI: float = np.float64(np.pi / 180.0)

# Array size constants (Fortran parameters)
WAVE_PTS: int = 1024       # 2**log2_pts  (log2_pts = 10)
WAVE_PTS2: int = 2048       # 2 * wave_pts
MAX_STATIONS: int = 500
NPUSE: int = 1 + WAVE_PTS // 2  # = 513

# FFT precomputation bounds
MAX_FFT_N: int = 12         # maximum log2 FFT size precomputed
MAX_FFT_LEN: int = 1 << MAX_FFT_N  # 4096


# ---------------------------------------------------------------------------
# Bandpass Filter (from bpfilter.f95)
# ---------------------------------------------------------------------------

def bandpass_filter(
    data: NDArray[np.float64],
    dt: float,
    n_but: int = 4,
    i_pass: int = 2,
    lowcorner: Optional[float] = None,
    highcorner: Optional[float] = None,
) -> NDArray[np.float64]:
    """Apply a zero-phase Butterworth bandpass filter to a time series.

    Translates the Fortran ``BandPassFilter`` / ``IIRFILT`` from
    ``bpfilter.f95``.  Uses ``scipy.signal`` for the filter design
    and forward-backward (``filtfilt``) application, which is
    mathematically equivalent to the original Sacramento/LLNL IIR
    cascade.

    Parameters
    ----------
    data : ndarray of float64
        1-D input time series (filtered **in-place** in Fortran;
        here a filtered *copy* is returned).
    dt : float
        Sampling interval in seconds.
    n_but : int, default=4
        Butterworth filter order (number of poles).
    i_pass : int, default=2
        Number of passes: ``1`` = forward only, ``2`` = zero-phase
        (forward + reverse).
    lowcorner : float or None
        Low-frequency corner in Hz.  If ``None`` or ``<= 0``, a
        low-pass filter is used instead.
    highcorner : float or None
        High-frequency corner in Hz (used for both band-pass and
        low-pass modes).

    Returns
    -------
    filtered : ndarray of float64
        Filtered copy of the input data.
    """
    try:
        from scipy.signal import butter, filtfilt, lfilter
    except ImportError:
        raise ImportError(
            "bandpass_filter requires scipy.  "
            "Install with: pip install scipy"
        )

    nyquist = 0.5 / dt
    data = np.asarray(data, dtype=np.float64)

    if lowcorner is not None and lowcorner > 0.0:
        # Band-pass
        Wn = np.array([lowcorner / nyquist, highcorner / nyquist])
        btype = "bandpass"
    else:
        # Low-pass
        Wn = highcorner / nyquist
        btype = "lowpass"

    # Clamp Wn to (0, 1) to avoid scipy warnings
    Wn = np.clip(np.atleast_1d(Wn), 1e-12, 1.0 - 1e-12)

    b, a = butter(n_but, Wn, btype=btype)

    if i_pass >= 2:
        return filtfilt(b, a, data)
    else:
        return lfilter(b, a, data)


# ---------------------------------------------------------------------------
# Wavelet Transform Class
# ---------------------------------------------------------------------------

class WaveletTransform:
    """Dyadic Meyer-Yamada wavelet transform for seismic source inversion.

    Replicates the Fortran ``wavelets.f95`` module exactly, including
    the custom Cooley-Tukey FFT with precomputed twiddle factors and
    bit-reversal tables.

    Parameters
    ----------
    lnpt : int, default=10
        log2 of the data array length (``nlen = 2 ** lnpt``).
    jmin : int, default=0
        Minimum wavelet scale index.
    jmax : int, default=7
        Maximum wavelet scale index (controls number of dyadic scales).
    max_freq : int, default=10
        Maximum frequency to model (informational).
    """

    # ---- Fortran module-level variables -----------------------------------
    _wavelet1: NDArray[np.complex128]   # (wave_pts2, 12)
    _wavelet2: NDArray[np.complex128]   # (wave_pts2, 12)
    _c1: np.complex128
    _c2: np.complex128
    _switch_index: NDArray[np.int32]    # (max_fft_len, max_fft_n+1)
    _cos_fft: NDArray[np.float64]       # (max_fft_len,)
    _sin_fft: NDArray[np.float64]       # (max_fft_len,)

    def __init__(
        self,
        lnpt: int = 10,
        jmin: int = 0,
        jmax: int = 7,
        max_freq: int = 10,
    ) -> None:
        # ---- wavelet_param equivalents ----
        self.lnpt: int = lnpt
        self.jmin: int = jmin
        self.jmax: int = jmax
        self.nlen: int = 1 << lnpt       # 2**lnpt
        self.max_freq: int = max_freq

        if jmax > MAX_FFT_N:
            raise ValueError(
                f"jmax ({jmax}) must not exceed MAX_FFT_N ({MAX_FFT_N})"
            )
        if self.nlen > WAVE_PTS2:
            raise ValueError(
                f"nlen ({self.nlen}) must not exceed WAVE_PTS2 ({WAVE_PTS2})"
            )

        # ---- precompute FFT tables and wavelet filters --------------------
        self._allocate()
        self._compute_fourier_coefficients()
        self._compute_meyer_yamada()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_params(
        self,
        lnpt: int,
        jmin: int,
        jmax: int,
        nlen: int,
        max_freq: int,
    ) -> None:
        """Set wavelet parameters (Fortran ``set_params``)."""
        self.lnpt = lnpt
        self.jmin = jmin
        self.jmax = jmax
        self.nlen = nlen
        self.max_freq = max_freq

        if self.nlen > WAVE_PTS2:
            raise ValueError(f"nlen ({nlen}) > WAVE_PTS2 ({WAVE_PTS2})")

    def get_params(self) -> Tuple[int, int, int, int, int]:
        """Return current wavelet parameters (Fortran ``get_data_param``)."""
        return (self.lnpt, self.jmin, self.jmax, self.nlen, self.max_freq)

    def forward(self, data: NDArray[np.float64]) -> NDArray[np.float64]:
        """Complete forward wavelet transform: FFT -> decompose -> coefficients.

        Parameters
        ----------
        data : ndarray of float64
            1-D real-valued time-domain signal.  Must have length
            at least ``nlen``; only the first ``nlen`` samples are used.

        Returns
        -------
        coeffs : ndarray of float64
            Dyadic wavelet coefficients.  The layout matches the Fortran
            ``wavelet_syn`` output:

            - ``coeffs[0:3]``   -> first two scales (special c1/c2 handling)
            - ``coeffs[3:7]``   -> scale j=3  (4 coefficients)
            - ``coeffs[7:15]``  -> scale j=4  (8 coefficients)
            - ``coeffs[15:31]`` -> scale j=5  (16 coefficients)
            - ... up to ``jmax``.
        """
        data = np.asarray(data, dtype=np.float64)
        if data.size < self.nlen:
            raise ValueError(
                f"data length ({data.size}) < nlen ({self.nlen})"
            )

        # 1. Forward FFT of real data
        real1, imag1 = self._forward_fft_real(data)

        # 2. Dyadic wavelet decomposition (wavelet_syn)
        coeffs = self._wavelet_syn(real1, imag1)

        return coeffs

    # ------------------------------------------------------------------
    # FFT precomputation (Fortran fourier_coefs)
    # ------------------------------------------------------------------

    def _allocate(self) -> None:
        """Allocate module-level arrays."""
        self._cos_fft = np.zeros(MAX_FFT_LEN, dtype=np.float64)
        self._sin_fft = np.zeros(MAX_FFT_LEN, dtype=np.float64)
        self._switch_index = np.zeros(
            (MAX_FFT_LEN, MAX_FFT_N + 1), dtype=np.int32
        )
        self._wavelet1 = np.zeros((WAVE_PTS2, 12), dtype=np.complex128)
        self._wavelet2 = np.zeros((WAVE_PTS2, 12), dtype=np.complex128)
        self._c1 = np.complex128(0.0)
        self._c2 = np.complex128(0.0)

    def _compute_fourier_coefficients(self) -> None:
        """Precompute ``cos_fft``, ``sin_fft``, and ``switch_index``.

        Translates Fortran ``fourier_coefs()`` exactly.

        These tables are shared by ``cfft`` and ``cifft`` for all
        FFT sizes ``n = 2 .. MAX_FFT_N``.  The values are computed
        using the Cooley-Tukey bit-reversal ordering so that
        ``cos_fft[i]`` yields the correct twiddle factor for stage
        ``L`` of any FFT size.
        """
        cos = self._cos_fft
        sin = self._sin_fft
        swx = self._switch_index

        for n in range(2, MAX_FFT_N + 1):   # Fortran: n = 2, 12
            k = 0
            length1 = 1 << (n - 1)           # 2**(n-1)
            length2 = 1 << n                 # 2**n

            for i in range(length1):         # Fortran: i = 1, length1
                omega = TWOPI * k / length2
                cos[i] = np.cos(omega)
                sin[i] = np.sin(omega)

                # bit-reversal update for k
                for j in range(2, n + 1):
                    step = 1 << (n - j)
                    if k < step:
                        break
                    k -= step
                k += 1 << (n - j)

            # switch_index for this n
            k = 0
            for i in range(length2):
                swx[i, n] = k                # Fortran: switch_index(i+1, n)
                for j in range(1, n + 1):
                    step = 1 << (n - j)
                    if k < step:
                        break
                    k -= step
                k += 1 << (n - j)

    # ------------------------------------------------------------------
    # Meyer-Yamada wavelet (Fortran wave / meyer_yamada)
    # ------------------------------------------------------------------

    @staticmethod
    def _wave(omega: float, ic: int) -> np.complex128:
        """Meyer-Yamada wavelet function in the frequency domain.

        Translates Fortran ``function wave(omega, ic)``.

        The wavelet has compact frequency support:
        :math:`2\\pi/3 < |\\omega| < 8\\pi/3`, with smooth
        transition bands based on the Meyer auxiliary function.

        Parameters
        ----------
        omega : float
            Angular frequency (radians).
        ic : int
            ``1`` -> return wavelet value;  otherwise -> complex conjugate.

        Returns
        -------
        complex128
            Wavelet frequency-domain value.
        """
        p43 = 4.0 * PI / 3.0       # 4pi/3
        p23 = 2.0 * PI / 3.0       # 2pi/3

        half_omega = omega * 0.5
        rotation = np.cos(half_omega) - 1j * np.sin(half_omega)

        abs_omega = abs(omega)

        # Outside support -> zero
        if abs_omega > 2.0 * p43 or abs_omega < p23:
            return np.complex128(0.0)

        abs_value = 0.0

        # Lower transition band: omega in [2pi/3, 4pi/3]
        if p23 <= omega <= p43:
            d1 = omega - p23
            d2 = p43 - omega
            fun1 = np.exp(-1.0 / (d1 * d1))
            fun2 = np.exp(-1.0 / (d2 * d2))
            abs_value = np.exp(-0.5 / (d1 * d1)) / np.sqrt(fun1 + fun2)

        # Upper transition band: omega/2 in [2pi/3, 4pi/3]
        elif p23 <= half_omega <= p43:
            d1 = half_omega - p23
            d2 = p43 - half_omega
            fun1 = np.exp(-1.0 / (d1 * d1))
            fun2 = np.exp(-1.0 / (d2 * d2))
            abs_value = np.exp(-0.5 / (d2 * d2)) / np.sqrt(fun1 + fun2)

        wave0 = rotation * abs_value

        if ic == 1:
            return wave0
        else:
            return np.conj(wave0)

    def _compute_meyer_yamada(self) -> None:
        """Precompute wavelet filter bank ``wavelet1``, ``wavelet2``.

        Translates Fortran ``meyer_yamada()``.

        Also computes the complex constants ``c1`` and ``c2`` used for
        the first two wavelet scales.
        """
        # c1, c2 for first scale
        self._c1 = np.complex128(2.0 * self._wave(TWOPI, 2))
        self._c2 = np.complex128(2.0 * self._wave(PI, 2))

        w1 = self._wavelet1
        w2 = self._wavelet2

        for j in range(12):                    # Fortran: j = 1, 12
            kmax_f = 1 << j                     # 2**j
            for i in range(kmax_f):             # Fortran: i = 1, kmax
                omega1 = TWOPI * i / kmax_f
                omega2 = omega1 + TWOPI
                w1[i, j] = np.complex128(2.0 * self._wave(omega1, 2))
                w2[i, j] = np.complex128(2.0 * self._wave(omega2, 2))

    # ------------------------------------------------------------------
    # Forward FFT -- real input (cfft wrapper)
    # ------------------------------------------------------------------

    def _forward_fft_real(
        self, data: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute forward FFT of a real-valued signal.

        Returns ``(real1, imag1)`` arrays of length ``wave_pts2``,
        ready for ``_wavelet_syn``.
        """
        # Pad to wave_pts2 with zeros
        n = self.nlen
        real1 = np.zeros(WAVE_PTS2, dtype=np.float64)
        imag1 = np.zeros(WAVE_PTS2, dtype=np.float64)
        real1[:n] = data[:n]

        # Forward FFT
        self._cfft(real1, imag1, self.lnpt)

        return real1, imag1

    # ------------------------------------------------------------------
    # Custom Cooley-Tukey FFT (Fortran cfft / cifft)
    # ------------------------------------------------------------------

    def _cfft(
        self,
        real1: NDArray[np.float64],
        imag1: NDArray[np.float64],
        n: int,
    ) -> None:
        """In-place forward FFT (Cooley-Tukey, decimation-in-time).

        Translates Fortran ``cfft(real1, imag1, n)``.

        The result is **normalised** by ``1 / N`` (matching the
        Fortran convention).

        Parameters
        ----------
        real1, imag1 : ndarray of float64
            Real and imaginary parts (modified in-place).
        n : int
            log2 of the transform length (``length = 2**n``).
        """
        length1 = 1 << n
        norm = float(length1)
        chunks = 1
        length2 = length1

        cos = self._cos_fft
        sin = self._sin_fft
        swx = self._switch_index

        # ---- Butterfly stages ----
        for _ in range(n):
            length3 = length2 // 2
            for i in range(chunks):
                real2 = cos[i]
                imag2 = -sin[i]             # negative sine -> forward
                start = length2 * i
                for j in range(start, start + length3):
                    j1 = j + length3
                    re3 = real1[j1] * real2 - imag1[j1] * imag2
                    im3 = real1[j1] * imag2 + imag1[j1] * real2

                    re_j, im_j = real1[j], imag1[j]
                    real1[j1] = re_j - re3
                    imag1[j1] = im_j - im3
                    real1[j] = re_j + re3
                    imag1[j] = im_j + im3
            chunks <<= 1                   # *= 2
            length2 >>= 1                  # //= 2

        # ---- Bit-reversal permutation ----
        for j in range(length1):
            k = swx[j, n]                  # Fortran: switch_index(j+1, n)
            if k <= j:                     # already swapped or self
                continue
            re2 = real1[j]
            im2 = imag1[j]
            real1[j] = real1[k]
            imag1[j] = imag1[k]
            real1[k] = re2
            imag1[k] = im2

        # ---- Normalisation ----
        inv_norm = 1.0 / norm
        real1[:length1] *= inv_norm
        imag1[:length1] *= inv_norm

    def _cifft(
        self,
        real1: NDArray[np.float64],
        imag1: NDArray[np.float64],
        n: int,
    ) -> None:
        """In-place inverse FFT (Cooley-Tukey).

        Translates Fortran ``cifft(real1, imag1, n)``.

        **No normalisation** is applied (matching Fortran convention).
        Only the real part is bit-reversed (matching Fortran behaviour
        where the imaginary part is discarded after inverse transform).

        Parameters
        ----------
        real1, imag1 : ndarray of float64
            Real and imaginary parts (modified in-place).  Only the
            first ``2**n`` elements are touched.
        n : int
            log2 of the transform length.
        """
        length1 = 1 << n
        chunks = 1
        length2 = length1

        cos = self._cos_fft
        sin = self._sin_fft
        swx = self._switch_index

        # ---- Butterfly stages (positive sine -> inverse) ----
        for _ in range(n):
            length3 = length2 // 2
            for i in range(chunks):
                real2 = cos[i]
                imag2 = sin[i]              # positive sine -> inverse
                start = length2 * i
                for j in range(start, start + length3):
                    j1 = j + length3
                    re3 = real1[j1] * real2 - imag1[j1] * imag2
                    im3 = real1[j1] * imag2 + imag1[j1] * real2

                    re_j, im_j = real1[j], imag1[j]
                    real1[j1] = re_j - re3
                    imag1[j1] = im_j - im3
                    real1[j] = re_j + re3
                    imag1[j] = im_j + im3
            chunks <<= 1
            length2 >>= 1

        # ---- Bit-reversal (real part only, matching Fortran) ----
        for j in range(length1):
            k = swx[j, n]
            if k <= j:
                continue
            re2 = real1[j]
            real1[j] = real1[k]
            real1[k] = re2
            # NOTE: Fortran cifft does NOT swap imag part

    # ------------------------------------------------------------------
    # Dyadic wavelet decomposition (Fortran wavelet_syn)
    # ------------------------------------------------------------------

    def _wavelet_syn(
        self,
        real1: NDArray[np.float64],
        imag1: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Extract dyadic wavelet coefficients from frequency-domain data.

        Translates Fortran ``wavelet_syn(real1, imag1, coeffs)``.

        The input ``real1`` / ``imag1`` should already contain the
        forward FFT of the original time-domain signal (normalised
        by ``1/nlen`` inside ``_cfft``).

        Parameters
        ----------
        real1, imag1 : ndarray of float64
            Frequency-domain data arrays of length ``wave_pts2``.
            **Modified in-place** (used as workspace).

        Returns
        -------
        coeffs : ndarray of float64
            Dyadic wavelet coefficients, length ``wave_pts2``.
            Only the first ``2**jmax - 1`` entries are filled;
            the remainder is zero.
        """
        w1 = self._wavelet1
        w2 = self._wavelet2
        nlen = self.nlen
        jmax = self.jmax

        coeffs = np.zeros(WAVE_PTS2, dtype=np.float64)

        # ---- Enforce Hermitian symmetry (real input) ----
        half_length = nlen // 2
        for k in range(1, half_length):
            real1[half_length + k] = real1[half_length - k]
            imag1[half_length + k] = -imag1[half_length - k]
        imag1[half_length] = 0.0

        # ---- Build fft_array (complex, divided by nlen) ----
        fft_array = np.empty(nlen, dtype=np.complex128)
        inv_nlen = 1.0 / nlen
        for q in range(nlen):
            fft_array[q] = complex(real1[q] * inv_nlen,
                                   imag1[q] * inv_nlen)

        # ---- First two scales (special c1/c2 handling) ----
        c1 = self._c1
        c2 = self._c2
        coeffs[0] = (fft_array[1] * c1).real
        coeffs[1] = (fft_array[1] * c2 + fft_array[2] * c1).real
        coeffs[2] = (-fft_array[1] * c2 + fft_array[2] * c1).real

        # ---- Dyadic scales j = 3 .. jmax ----
        kmax = 2
        for j in range(3, jmax + 1):      # Fortran: j = 3, jmax
            kmax <<= 1                      # kmax = 2 * kmax

            # Apply wavelet filter in frequency domain
            for k in range(kmax):
                cc = (
                    fft_array[k] * w1[k, j - 1]
                    + fft_array[k + kmax] * w2[k, j - 1]
                )
                real1[k] = cc.real
                imag1[k] = cc.imag

            # Inverse FFT of length kmax = 2**(j-1)
            self._cifft(real1, imag1, j - 1)

            # Extract real coefficients
            for k in range(kmax):
                coeffs[kmax + k - 1] = real1[k]

        return coeffs

    # ------------------------------------------------------------------
    # Real transform (Fortran realtr)
    # ------------------------------------------------------------------

    @staticmethod
    def realtr(
        real1: NDArray[np.float64],
        imag1: NDArray[np.float64],
        n: int,
    ) -> None:
        """Apply real-transform symmetry (Fortran ``realtr``).

        Enforces Hermitian symmetry on the FFT of a real signal:
        mirrors the first half of the frequency spectrum to the
        second half.

        Parameters
        ----------
        real1, imag1 : ndarray of float64
            Frequency-domain arrays (modified in-place).
        n : int
            log2 of the full transform length.
        """
        half_length = 1 << (n - 1)
        index1 = half_length

        for k in range(1, half_length):
            real1[index1 + k] = real1[index1 - k]
            imag1[index1 + k] = -imag1[index1 - k]
        imag1[index1] = 0.0

    # ------------------------------------------------------------------
    # Convenience: direct wavelet filter application
    # ------------------------------------------------------------------

    def apply_wavelet_filter(
        self,
        fft_data: NDArray[np.complex128],
        scale: int,
    ) -> NDArray[np.complex128]:
        """Apply the Meyer-Yamada wavelet filter at a given scale.

        Parameters
        ----------
        fft_data : ndarray of complex128
            Frequency-domain data, length >= ``2 * 2**scale``.
        scale : int
            Dyadic scale index (0-based, corresponds to Fortran
            ``j = scale + 1``).

        Returns
        -------
        filtered : ndarray of complex128
            The filtered data for scale ``scale``.
        """
        j = scale + 1
        kmax = 1 << (j - 1)
        w1 = self._wavelet1
        w2 = self._wavelet2

        result = np.zeros(kmax, dtype=np.complex128)
        for k in range(kmax):
            result[k] = (
                fft_data[k] * w1[k, j - 1]
                + fft_data[k + kmax] * w2[k, j - 1]
            )
        return result

    @property
    def wavelet_filters(self) -> Tuple[NDArray[np.complex128],
                                        NDArray[np.complex128]]:
        """Return copies of the precomputed wavelet filter banks."""
        return self._wavelet1.copy(), self._wavelet2.copy()
