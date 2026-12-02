"""Shared fixtures: paths to the example audio files and a singing-like synthesizer."""

from pathlib import Path

import numpy as np
import pytest

AUDIO_DIR = Path(__file__).resolve().parents[1] / 'audio'


def synth_voice(notes, fs=8000, vibrato=0.004, noise=1e-3, seed=0, lead=0.3, tail=0.5):
    """Synthesize a singing-like signal from a list of notes.

    Each note is (onset s, duration s, MIDI pitch). Each note is a harmonic tone
    (8 harmonics) with a slight vibrato and attack/release ramps. Consecutive
    notes with no gap between them are synthesized as one continuous tone with
    a pitch change (legato). ``lead`` seconds of silence are added before the
    first note.
    """
    notes = np.asarray(notes, dtype=float)
    end = notes[-1, 0] + notes[-1, 1]
    n_total = int((lead + end + tail) * fs)
    y = np.zeros(n_total)

    # group legato notes (next onset == current offset)
    groups = [[notes[0]]]
    for prev, nxt in zip(notes[:-1], notes[1:]):
        if abs(nxt[0] - (prev[0] + prev[1])) < 1e-9:
            groups[-1].append(nxt)
        else:
            groups.append([nxt])

    for grp in groups:
        f = np.concatenate([np.full(int(round(d * fs)), 440 * 2 ** ((m - 69) / 12))
                            for _, d, m in grp])
        n = len(f)
        t = np.arange(n) / fs
        f = f * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f) / fs
        x = sum((0.8 ** h) * np.sin(h * ph) for h in range(1, 9))
        env = np.minimum(1, np.minimum(t / 0.03, (t[-1] - t) / 0.05 + 1e-9))
        start = int(round((lead + grp[0][0]) * fs))
        y[start:start + n] += 0.3 * env * x

    rng = np.random.default_rng(seed)
    return y + noise * rng.standard_normal(n_total)


def notes_from_midi(midis, dur=0.4, gap=0.1, legato=False):
    """Note list (onset, duration, MIDI) with fixed durations and gaps."""
    notes = []
    t = 0.0
    for m in midis:
        notes.append((t, dur, m))
        t += dur + (0 if legato else gap)
    return notes


@pytest.fixture(scope='session')
def audio_dir():
    return AUDIO_DIR


@pytest.fixture(scope='session')
def query_example():
    import soundfile as sf
    return sf.read(AUDIO_DIR / 'query_example.wav')


@pytest.fixture(scope='session')
def mis_example():
    import soundfile as sf
    return sf.read(AUDIO_DIR / 'mis.wav')
