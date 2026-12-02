"""Tests of the pitch tracking module."""

import numpy as np
import pytest

from conftest import synth_voice
from tararira.pitch import pitch, diffsign, matlab_resample, postpro


def cents(f, fref):
    return 1200 * np.log2(f / fref)


@pytest.mark.parametrize('midi', [45, 52, 57, 64, 69, 74])
def test_constant_tone(midi):
    fs = 8000
    y = synth_voice([(0, 1.5, midi)], fs=fs)
    f0s, t = pitch(y, fs)
    fref = 440 * 2 ** ((midi - 69) / 12)
    # frames well inside the note
    inside = (t > 0.45) & (t < 1.65)
    assert np.all(f0s[inside] > 0)
    # error below 20 cents (the tone has a +-7 cents vibrato)
    assert np.max(np.abs(cents(f0s[inside], fref))) < 20


def test_silence_is_unvoiced():
    fs = 8000
    y = 1e-4 * np.random.default_rng(0).standard_normal(fs)
    f0s, _ = pitch(y, fs)
    assert np.all(f0s == 0)


def test_output_times():
    fs, hop = 8000, 0.01
    y = synth_voice([(0, 1.0, 60)], fs=fs)
    f0s, t = pitch(y, fs, hoptime=hop)
    assert len(f0s) == len(t) == len(y) // int(fs * hop)
    np.testing.assert_allclose(t, np.arange(1, len(t) + 1) * hop)


def test_resampling_gives_same_pitch():
    # a 44.1 kHz input is resampled by 5 (to 8820 Hz) before the analysis
    notes = [(0, 1.0, 57)]
    f0_hi, t_hi = pitch(synth_voice(notes, fs=44100), 44100)
    f0_lo, t_lo = pitch(synth_voice(notes, fs=8820), 8820)
    inside = (t_lo > 0.45) & (t_lo < 1.15)
    n = min(len(f0_hi), len(f0_lo))
    assert np.max(np.abs(cents(f0_hi[:n][inside[:n]], f0_lo[:n][inside[:n]]))) < 5


def test_matlab_resample_length():
    x = np.random.default_rng(0).standard_normal(10001)
    for q in (2, 3, 5):
        assert len(matlab_resample(x, 1, q)) == int(np.ceil(len(x) / q))


def test_diffsign_matches_definition():
    # normalized difference function, as the loop of the original code
    rng = np.random.default_rng(1)
    N, Lmax = 212, 148
    y = rng.standard_normal(N + Lmax)
    d = np.zeros(Lmax)
    dnorm = np.zeros(Lmax)
    dnorm[0] = 1
    sumd = 0
    for i in range(1, Lmax):
        d[i] = np.sum((y[:N] - y[i:N + i]) ** 2)
        sumd += d[i]
        dnorm[i] = d[i] / (sumd / i)
    dnorm += np.arange(1, Lmax + 1) * 0.0015
    np.testing.assert_allclose(diffsign(y, Lmax, N), dnorm, rtol=1e-10)


def test_postpro_removes_glitch():
    f0 = np.full(100, 200.0)
    f0[50] = 400.0  # octave error in a single frame
    out = postpro(f0, 3, 0.1)
    assert out[50] == 200.0
    assert np.all(out[np.arange(100) != 50] == 200.0)


def test_query_example(query_example):
    y, fs = query_example
    f0s, t = pitch(y, fs)
    voiced = f0s > 0
    assert len(f0s) == 1241
    assert 0.45 < np.mean(voiced) < 0.65
    # male voice
    assert 100 < np.median(f0s[voiced]) < 170
