"""Tests of the transcription module."""

import numpy as np
import pytest

from conftest import synth_voice, notes_from_midi
from tararira.transcription import transcription, matlab_round, equal_tempered_scale


def test_matlab_round():
    np.testing.assert_array_equal(matlab_round([0.5, 1.5, 2.5, -0.5, -1.5, 2.4]),
                                  [1, 2, 3, -1, -2, 2])


def test_equal_tempered_scale():
    midi = np.array([60, 62, 64, 65, 67])
    hz = 440 * 2 ** ((midi - 69) / 12)
    np.testing.assert_array_equal(equal_tempered_scale(hz), midi)
    # a consistent deviation of the whole sequence (tuning) is compensated
    for dev in (-0.4, -0.2, 0.3, 0.45):
        np.testing.assert_array_equal(equal_tempered_scale(hz * 2 ** (dev / 12)), midi)


MELODIES = {
    'separate': (notes_from_midi([60, 62, 64, 65, 67, 65, 64, 62, 60], dur=0.4, gap=0.1), 0),
    # pairs of notes sung legato (a pitch change with no energy increase)
    'legato': ([(0.0, 0.5, 57), (0.5, 0.5, 59), (1.08, 0.5, 60), (1.58, 0.5, 62),
                (2.16, 0.5, 64), (2.66, 0.5, 62), (3.24, 0.5, 60), (3.74, 0.5, 59)], 0),
    'detuned': (notes_from_midi([55, 60, 64, 67, 64, 60], dur=0.45, gap=0.1), 0.3),
    'low voice': (notes_from_midi([45, 47, 48, 50, 52], dur=0.5, gap=0.1), 0),
}


@pytest.mark.parametrize('name', list(MELODIES))
def test_synthetic_melodies(name):
    notes, detune = MELODIES[name]
    fs = 16000
    y = synth_voice([(on, d, m + detune) for on, d, m in notes], fs=fs)
    infomidi, f0log = transcription(y, fs)
    np.testing.assert_array_equal(infomidi[:, 2], [m for _, _, m in notes])
    # onsets within 60 ms of the true ones (times in tens of ms, 0.3 s of lead)
    true_ons = 100 * (0.3 + np.array([on for on, _, _ in notes]))
    assert np.max(np.abs(infomidi[:, 0] - true_ons)) <= 6


def test_output_format(query_example):
    y, fs = query_example
    infomidi, f0log = transcription(y, fs)
    assert infomidi.shape[1] == 3
    assert np.all(infomidi[:, 0] <= infomidi[:, 1])
    assert np.all(np.diff(infomidi[:, 0]) > 0)
    assert np.all(infomidi[:-1, 1] <= infomidi[1:, 0])
    # f0log has one value every 10 ms
    assert len(f0log) == 1241


def test_query_example(query_example):
    y, fs = query_example
    infomidi, _ = transcription(y, fs)
    np.testing.assert_array_equal(
        infomidi[:, 2],
        [44, 46, 45, 48, 48, 48, 48, 48, 46, 48, 51, 48, 46, 46, 45, 46, 46, 48, 48, 48])


def test_synthesis_files(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fs = 8000
    y = synth_voice(notes_from_midi([60, 64, 67]), fs=fs)
    transcription(y, fs, verbose=2, synth_dir=tmp_path)
    plt.close('all')
    for name in ('output_free_pitch.wav', 'mixed_free_pitch.wav', 'output_midi_pitch.wav'):
        assert (tmp_path / name).exists()
