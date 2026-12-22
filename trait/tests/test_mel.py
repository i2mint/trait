"""Tests for trait.mel, against a small table of reference values.

The table was computed once with librosa 0.11.0 (not a dependency of this
package): ``melspectrogram(sr=8000, n_fft=128, hop_length=128, center=False,
n_mels=6, htk=..., dtype=float64)`` on the two frames built by ``_frames``,
then ``10 * log10(max(1e-10, S))``.
"""

import subprocess
import sys

import numpy as np
import pytest

from trait import log_mel, mel_filterbank
from trait.mel import _cached_filterbank

SR, N, N_MELS = 8000, 128, 6

# fmt: off
REFERENCE_DB = {
    "slaney": [
        [-1.04160963, -4.43947618, -71.98880944, -90.35504577, -12.63267989, -12.39435828],
        [-20.60510456, -14.19439164, -15.80813655, -17.21342585, -12.68512306, -8.02444373],
    ],
    "htk": [
        [-4.56928485, -0.50597541, -52.75997977, -87.20375927, -12.4389091, -12.68367252],
        [-21.60172282, -16.70847768, -14.38100538, -17.35160654, -12.7499986, -7.84869533],
    ],
}
# fmt: on


def _frames():
    t = np.arange(N)
    tones = 0.5 * np.sin(2 * np.pi * 440 * t / SR)
    tones += 0.25 * np.sin(2 * np.pi * 2500 * t / SR)
    saw = ((t * 37) % 101) / 101 - 0.5
    return np.stack([tones, saw])


@pytest.mark.parametrize("mel_scale", ["slaney", "htk"])
def test_matches_reference_table(mel_scale):
    out = log_mel(_frames(), SR, N_MELS, mel_scale=mel_scale)
    np.testing.assert_allclose(out, REFERENCE_DB[mel_scale], rtol=0, atol=1e-5)


def test_slaney_filters_have_unit_area_in_hz():
    n_fft = 1 << 16
    filters = mel_filterbank(SR, n_fft, N_MELS)
    np.testing.assert_allclose(filters.sum(axis=1) * SR / n_fft, 1.0, rtol=1e-3)


def test_unnormalized_filters_have_unit_peak():
    filters = mel_filterbank(SR, 1 << 16, N_MELS, norm=None)
    np.testing.assert_allclose(filters.max(axis=1), 1.0, rtol=1e-2)


def test_longer_n_fft_and_no_window():
    out = log_mel(_frames(), SR, N_MELS, n_fft=256, window=None)
    padded = np.pad(_frames(), ((0, 0), (0, 128)))
    np.testing.assert_allclose(out, log_mel(padded, SR, N_MELS, window=None))


def test_floor_and_empty_input():
    silence = np.zeros((1, N))
    assert (log_mel(silence, SR, N_MELS, floor_db=-60) == -60).all()
    assert log_mel(np.empty((0, N)), SR, N_MELS).shape == (0, N_MELS)


def test_cached_filterbank_cannot_be_modified():
    with pytest.raises(ValueError):
        mel_filterbank(SR, N, N_MELS)[0, 0] = 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mel_scale": "bark"},
        {"norm": "l2"},
        {"n_fft": N - 1},
        {"fmin": 100, "fmax": 100},
        {"fmax": SR},
        {"n_mels": 0},
    ],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        log_mel(_frames(), SR, **kwargs)


@pytest.mark.parametrize("frames", [np.zeros(N), np.zeros((2, 0)), np.ones((1, N)) * 1j])
def test_bad_frames(frames):
    with pytest.raises(ValueError):
        log_mel(frames, SR)


def test_needs_numpy_alone():
    code = (
        "import sys, trait, numpy; trait.log_mel(numpy.zeros((1, 64)), 8000, 4); "
        "heavy = {'torch', 'librosa', 'scipy', 'sklearn'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_odd_n_fft_with_frequency_limits():
    saw = _frames()[1:, : N - 1]
    out = log_mel(saw, SR, 4, fmin=300, fmax=3000)
    reference = [[-14.5790587, -15.7642254, -17.49844802, -11.67348719]]
    np.testing.assert_allclose(out, reference, rtol=0, atol=1e-5)


def test_numpy_scalars_do_not_lower_the_precision_of_cached_filters():
    sr = 8001  # not cached by another test
    first = mel_filterbank(np.float32(sr), np.int16(N), np.int8(N_MELS))
    assert first is mel_filterbank(sr, N, N_MELS)
    assert first.dtype == np.float64
    np.testing.assert_allclose(
        first, mel_filterbank(sr, N, N_MELS, fmax=np.array(sr / 2)), rtol=0
    )
    edge_exact = _cached_filterbank.__wrapped__(
        float(sr), N, N_MELS, 0.0, sr / 2, "slaney", "slaney"
    )
    np.testing.assert_array_equal(first, edge_exact)


@pytest.mark.parametrize("kwargs", [{"n_mels": 6.0}, {"n_fft": 128.0}])
def test_float_sizes_are_refused(kwargs):
    with pytest.raises(TypeError):
        log_mel(_frames(), SR, **kwargs)


def test_empty_filters_are_warned_about():
    with pytest.warns(UserWarning, match="empty"):
        mel_filterbank(16000, 512, 128, mel_scale="htk")


def test_custom_window_function_or_array():
    half = np.full(N, 0.5)
    halved = log_mel(_frames() / 2, SR, N_MELS, window=None)
    for window in (half, lambda length: np.full(length, 0.5)):
        np.testing.assert_allclose(
            log_mel(_frames(), SR, N_MELS, window=window), halved
        )
    with pytest.raises(ValueError, match="window"):
        log_mel(_frames(), SR, N_MELS, window=half[:-1])


def test_nan_is_not_hidden_by_the_floor():
    frames = _frames()
    frames[0, 3] = np.nan
    out = log_mel(frames, SR, N_MELS)
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: mel_filterbank(16000, 512, 40, fmin=1000, fmax=1100),
        lambda: log_mel(np.zeros((1, 512)), 16000, 40, fmin=1000, fmax=1100),
    ],
    ids=["mel_filterbank", "log_mel"],
)
def test_empty_filter_warning_names_the_band_and_the_caller(call):
    with pytest.warns(UserWarning, match="1000-1100 Hz") as caught:
        call()
    assert caught[0].filename == __file__


@pytest.mark.parametrize(
    "sr, error",
    [("16000", TypeError), (float("inf"), ValueError), (0, ValueError)],
)
def test_a_bad_sample_rate_is_named(sr, error):
    with pytest.raises(error, match="sr must be"):
        mel_filterbank(sr, 512, 40)
