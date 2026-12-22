"""Log-mel features from framed audio, using numpy alone.

The defaults follow the Slaney convention that common audio libraries use: a mel
scale that is linear below 1 kHz and logarithmic above, and triangular filters
normalized to unit area. The pipeline is: periodic Hann window, power spectrum,
mel filterbank, then decibels (``10 * log10``) with a floor.

>>> import numpy as np
>>> frames = np.zeros((3, 512))
>>> log_mel(frames, sr=16000, n_mels=40).shape
(3, 40)
"""

import operator
import warnings
from functools import lru_cache

import numpy as np

# Slaney mel scale: linear up to the break frequency, logarithmic above it
_SLANEY_HZ_PER_MEL = 200.0 / 3
_SLANEY_BREAK_HZ = 1000.0
_SLANEY_BREAK_MEL = _SLANEY_BREAK_HZ / _SLANEY_HZ_PER_MEL
_SLANEY_LOG_STEP = np.log(6.4) / 27.0

# HTK mel scale: 2595 * log10(1 + hz / 700)
_HTK_FACTOR = 2595.0
_HTK_CORNER_HZ = 700.0

DFLT_FLOOR_DB = -100.0


def _slaney_hz_to_mel(hz):
    hz = np.asarray(hz, dtype=float)
    above = _SLANEY_BREAK_MEL + (
        np.log(np.maximum(hz, _SLANEY_BREAK_HZ) / _SLANEY_BREAK_HZ) / _SLANEY_LOG_STEP
    )
    return np.where(hz < _SLANEY_BREAK_HZ, hz / _SLANEY_HZ_PER_MEL, above)


def _slaney_mel_to_hz(mel):
    mel = np.asarray(mel, dtype=float)
    above = _SLANEY_BREAK_HZ * np.exp(_SLANEY_LOG_STEP * (mel - _SLANEY_BREAK_MEL))
    return np.where(mel < _SLANEY_BREAK_MEL, mel * _SLANEY_HZ_PER_MEL, above)


def _htk_hz_to_mel(hz):
    return _HTK_FACTOR * np.log10(1.0 + np.asarray(hz, dtype=float) / _HTK_CORNER_HZ)


def _htk_mel_to_hz(mel):
    return _HTK_CORNER_HZ * (10 ** (np.asarray(mel, dtype=float) / _HTK_FACTOR) - 1.0)


_MEL_SCALES = {
    "slaney": (_slaney_hz_to_mel, _slaney_mel_to_hz),
    "htk": (_htk_hz_to_mel, _htk_mel_to_hz),
}
_NORMS = ("slaney", None)


@lru_cache(maxsize=32)
def _cached_filterbank(sr, n_fft, n_mels, fmin, fmax, mel_scale, norm):
    hz_to_mel, mel_to_hz = _MEL_SCALES[mel_scale]
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    widths = np.diff(edges)
    ramps = edges[:, None] - fft_freqs[None, :]
    rising = -ramps[:-2] / widths[:-1, None]
    falling = ramps[2:] / widths[1:, None]
    filters = np.maximum(0.0, np.minimum(rising, falling))
    if norm == "slaney":
        filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    filters.setflags(write=False)  # shared by all callers through the cache
    return filters


def mel_filterbank(
    sr, n_fft, n_mels=64, *, fmin=0.0, fmax=None, mel_scale="slaney", norm="slaney"
):
    """Triangular mel filters, as a read-only ``(n_mels, n_fft // 2 + 1)`` array.

    The construction follows that of ``librosa.filters.mel`` (ISC licence).

    :param sr: Sample rate, in Hz
    :param n_fft: FFT length the filters apply to
    :param n_mels: Number of filters
    :param fmin: Lowest filter edge, in Hz
    :param fmax: Highest filter edge, in Hz (default: ``sr / 2``)
    :param mel_scale: ``'slaney'`` or ``'htk'``
    :param norm: ``'slaney'`` (unit area filters) or None (unit peak triangles)

    >>> filters = mel_filterbank(16000, 512, 40)
    >>> filters.shape
    (40, 257)
    """
    return _filterbank(
        sr, n_fft, n_mels, fmin=fmin, fmax=fmax, mel_scale=mel_scale, norm=norm
    )


def _filterbank(sr, n_fft, n_mels, *, fmin, fmax, mel_scale, norm):
    """:func:`mel_filterbank`, for public functions to call: it warns at their caller."""
    if mel_scale not in _MEL_SCALES:
        raise ValueError(f"mel_scale must be one of {list(_MEL_SCALES)}: {mel_scale!r}")
    if norm not in _NORMS:
        raise ValueError(f"norm must be one of {list(_NORMS)}: {norm!r}")
    # Plain Python numbers: they are the cache key, and set the precision
    if isinstance(sr, (str, bytes)):
        raise TypeError(f"sr must be a number: {sr!r}")
    sr, fmin = float(sr), float(fmin)
    if not 0 < sr < float("inf"):
        raise ValueError(f"sr must be positive and finite: {sr=}")
    n_fft, n_mels = operator.index(n_fft), operator.index(n_mels)
    if n_fft < 1 or n_mels < 1:
        raise ValueError(f"n_fft and n_mels must be positive: {n_fft=}, {n_mels=}")
    fmax = sr / 2 if fmax is None else float(fmax)
    if not 0 <= fmin < fmax <= sr / 2:
        raise ValueError(f"Need 0 <= fmin < fmax <= sr / 2: {fmin=}, {fmax=}, {sr=}")
    filters = _cached_filterbank(sr, n_fft, n_mels, fmin, fmax, mel_scale, norm)
    if not filters.any(axis=1).all():
        warnings.warn(
            f"Some mel filters are empty: {n_mels=} is too many for {n_fft=} "
            f"over {fmin:g}-{fmax:g} Hz",
            stacklevel=3,  # the caller of mel_filterbank or of log_mel
        )
    return filters


def _periodic_hann(length):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)


def log_mel(
    frames,
    sr,
    n_mels=64,
    *,
    n_fft=None,
    fmin=0.0,
    fmax=None,
    mel_scale="slaney",
    norm="slaney",
    window=_periodic_hann,
    floor_db=DFLT_FLOOR_DB,
):
    """Log-mel features (in dB) of already framed audio.

    Framing (and any padding or centering of the signal) is left to the caller.
    Samples are used as given: integer PCM is not rescaled to [-1, 1].
    Use ``functools.partial`` to get a ``frames -> features`` featurizer.

    :param frames: Array of shape ``(n_frames, frame_length)``
    :param sr: Sample rate, in Hz
    :param n_mels: Number of mel bands
    :param n_fft: FFT length, at least ``frame_length`` (the default)
    :param window: Function ``length -> window array``, an array of length
        ``frame_length``, or None for no window
    :param floor_db: Lower bound of the output, in dB
    :return: Array of shape ``(n_frames, n_mels)``

    The other parameters are those of :func:`mel_filterbank`.

    >>> import numpy as np
    >>> from functools import partial
    >>> featurize = partial(log_mel, sr=8000, n_mels=8)
    >>> featurize(np.zeros((2, 256))).tolist()[0][:3]
    [-100.0, -100.0, -100.0]
    """
    frames = np.asarray(frames)
    if np.iscomplexobj(frames):
        raise ValueError("frames must be real-valued")
    frames = frames.astype(float)
    if frames.ndim != 2 or frames.shape[1] == 0:
        raise ValueError(
            f"frames must have shape (n_frames, frame_length): got {frames.shape}"
        )
    frame_length = frames.shape[1]
    n_fft = frame_length if n_fft is None else n_fft
    if n_fft < frame_length:
        raise ValueError(f"n_fft ({n_fft}) is less than {frame_length=}")
    filters = _filterbank(
        sr, n_fft, n_mels, fmin=fmin, fmax=fmax, mel_scale=mel_scale, norm=norm
    )
    if window is not None:
        weights = np.asarray(window(frame_length) if callable(window) else window)
        if weights.shape != (frame_length,):
            raise ValueError(
                f"window must have shape ({frame_length},): got {weights.shape}"
            )
        frames = frames * weights
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel_power = power @ filters.T
    floor_power = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(mel_power, floor_power))
