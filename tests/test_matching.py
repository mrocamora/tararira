"""Tests of the matching module."""

import numpy as np
import pytest

from conftest import synth_voice, notes_from_midi
from tararira.matching import (matching, melody_coding, dp_matching, dtwl, read_infomidi,
                               DIR_DB, N_FILES_DB)
from tararira.database_num2name import database_num2name


def test_database():
    files = [DIR_DB / str(i) for i in range(1, N_FILES_DB + 1)]
    assert all(f.exists() for f in files)
    info = read_infomidi(DIR_DB / '43')
    assert info.shape[1] == 3 and len(info) > 50
    assert np.all(np.diff(info[:, 0]) >= 0)
    assert database_num2name(43) == 'Yesterday - Help!'
    assert database_num2name(75) == 'Misery - Please please me'


def test_melody_coding_invariance():
    info = read_infomidi(DIR_DB / '43')[:20]
    pitch, dur = melody_coding(info)
    # transposition and tempo change
    other = info.copy()
    other[:, 2] += 5
    other[:, 0] *= 1.3
    other[:, 1] *= 1.3
    pitch2, dur2 = melody_coding(other)
    np.testing.assert_array_equal(pitch, pitch2)
    np.testing.assert_array_equal(dur, dur2)
    assert len(pitch) == len(info) - 1 and len(dur) == len(info) - 2


def test_dp_matching_finds_fragment():
    pitch_db, dur_db = melody_coding(read_infomidi(DIR_DB / '43'))
    first, length = 20, 15
    q = pitch_db[first:first + length]
    durq = dur_db[first:first + length - 1]
    beginning, ending, score, last_q, last_d, first_q, first_d = dp_matching(
        q, pitch_db, durq, np.append(dur_db, 0))
    # exact match: -1 for each interval
    assert score == -length
    # the matching fragment is located in the database element
    assert first_d == first + 1 and first_q == 1
    assert last_d - first_d == last_q - first_q


def test_dtwl():
    x = np.sin(np.linspace(0, 6, 80))
    assert dtwl(x, x, 10) == 0
    # tolerant to a small time shift, not to a pitch change
    assert dtwl(x, np.roll(x, 3), 10) < dtwl(x, x + 0.5, 10)
    # too short series
    assert dtwl(x[:15], x[:15], 10) == 1000


@pytest.mark.parametrize('song,first,shift,tempo',
                         [(43, 0, -5, 1.1), (1, 10, 3, 0.9), (167, 5, -2, 1.0)])
def test_synthetic_query(song, first, shift, tempo):
    info = read_infomidi(DIR_DB / str(song))[first:first + 14].copy()
    info[:, 0] = (info[:, 0] - info[0, 0]) * tempo
    gaps = np.append(np.diff(info[:, 0]), 10) - 0.06
    info[:, 1] = np.maximum(np.minimum(info[:, 1] * tempo, gaps), 0.08)
    info[:, 2] += shift
    fs = 16000
    y = synth_voice(info, fs=fs)
    _, res = matching(y, fs)
    assert res['result'][0] == song


@pytest.mark.parametrize('version', ['qbh', 'matching'])
def test_query_example(query_example, version):
    y, fs = query_example
    candidates, res = matching(y, fs, version=version)
    assert res['result'][0] == 18  # A hard day's night
    assert res['notes_query'] == 20
    assert len(res['candidates_sorted']) == N_FILES_DB
    assert res['candidates_sorted'][0] == 18
    assert np.all(np.diff(res['scores_sorted']) <= 0)


def test_mis_example(mis_example):
    y, fs = mis_example
    _, res = matching(y, fs)
    assert res['result'][0] == 75  # Misery


def test_too_few_notes():
    # silence and a two-note query cannot be searched
    with pytest.raises(ValueError, match='at least 3 notes'):
        matching(np.zeros(8000 * 3), 8000)
    y, fs = synth_voice(notes_from_midi([57, 59])), 8000
    with pytest.raises(ValueError, match='at least 3 notes'):
        matching(y, fs)


def test_very_short_query():
    # candidates without a matching fragment are skipped instead of failing
    y, fs = synth_voice(notes_from_midi([57, 59, 60, 62])), 8000
    candidates, results = matching(y, fs)
    assert len(results['result']) > 0
