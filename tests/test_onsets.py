"""Tests of the onset detection module."""

import numpy as np
import pytest

from conftest import synth_voice, notes_from_midi
from tararira.onsets import (onsets, merge_close_onsets, dynamic_threshold_forward,
                             dynamic_threshold_backward, peak_detection)


@pytest.mark.parametrize('fs', [8000, 16000, 44100])
def test_separate_notes(fs):
    notes = notes_from_midi([60, 62, 64, 65, 67, 65, 64], dur=0.4, gap=0.15)
    y = synth_voice(notes, fs=fs, lead=0.3)
    tons_strong, tons_weak, w_strong, w_weak = onsets(y, fs)
    true_ms = 1000 * (0.3 + np.array([n[0] for n in notes]))
    # one strong onset close to each note onset (within 50 ms), no extra ones
    assert len(tons_strong) == len(true_ms)
    assert np.max(np.abs(tons_strong - true_ms)) < 50
    assert len(w_strong) == len(tons_strong)
    assert np.all(w_strong > 0.07)


def test_silence_has_no_onsets():
    fs = 8000
    y = 1e-4 * np.random.default_rng(0).standard_normal(2 * fs)
    y[fs:fs + 400] += 0.5 * np.sin(2 * np.pi * 220 * np.arange(400) / fs)  # avoid max(y) ~ 0
    tons_strong, tons_weak, _, _ = onsets(y, fs)
    assert len(tons_strong) <= 1
    assert len(tons_weak) == 0


def test_merge_close_onsets():
    # candidates within 6 frames are merged: median position, weight = count * max
    pos = np.array([10.0, 12.0, 14.0, 40.0])
    val = np.array([0.1, 0.3, 0.2, 0.5])
    p, v = merge_close_onsets(pos, val)
    np.testing.assert_allclose(p, [12.0, 40.0])
    np.testing.assert_allclose(v, [0.9, 0.5])


def test_dynamic_thresholds():
    # a weak candidate shortly after (before) a strong one is removed
    pos = np.array([10.0, 13.0, 60.0])
    val = np.array([1.0, 0.2, 0.3])
    p, v = dynamic_threshold_forward(pos, val)
    np.testing.assert_allclose(p, [10.0, 60.0])
    pos = np.array([10.0, 50.0, 53.0])
    val = np.array([0.3, 0.2, 1.0])
    p, v = dynamic_threshold_backward(pos, val)
    np.testing.assert_allclose(p, [10.0, 53.0])


def test_peak_detection_keeps_highest_in_group():
    dl = np.zeros(40)
    dl[[10, 13, 30]] = [0.05, 0.08, 0.06]
    d = np.zeros(40)
    d[[10, 13, 30]] = [0.1, 0.4, 0.2]
    pos, val = peak_detection(dl, d, 0.04)
    # positions are frame indices with the values of the original code (index + 1)
    np.testing.assert_allclose(pos, [14, 31])
    np.testing.assert_allclose(val, [0.4, 0.2])


def test_query_example(query_example):
    y, fs = query_example
    tons_strong, tons_weak, _, _ = onsets(y, fs)
    assert len(tons_strong) == 20
    assert abs(tons_strong[0] - 580) < 20
    assert np.all(np.diff(tons_strong) > 0)
