"""Transcription example.

Transcribes a monophonic (sung or hummed) audio file into a sequence of notes
(onset, offset and pitch) and plots the pitch contour and the notes. The
intermediate results of pitch tracking and onset detection are also plotted,
and the transcription is synthesized with sinusoids:

    <outdir>/output_free_pitch.wav  notes with the estimated pitch
    <outdir>/mixed_free_pitch.wav   the input mixed with the synthesis above
    <outdir>/output_midi_pitch.wav  notes with equal-tempered pitch

Usage:
    python scripts/transcription_example.py [audio.wav] [--outdir DIR] [--no-show]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.transcription import transcription  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('audio_file', nargs='?', default=str(REPO / 'audio' / 'query_example.wav'))
    parser.add_argument('--outdir', default=str(REPO / 'results'),
                        help='folder for the synthesized audio and the figures')
    parser.add_argument('--no-show', action='store_true', help='do not show the figures')
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    y, fs = sf.read(args.audio_file)

    verbose = 2  # text messages, plots and synthesis
    infomidi, f0log = transcription(y, fs, verbose, synth_dir=outdir)

    print(f'{len(infomidi)} notes')
    print(' onset  offset  pitch   (onset/offset in tens of ms, pitch as MIDI number)')
    for on, off, note in infomidi:
        print(f'{on:6.0f}  {off:6.0f}  {note:5.0f}')
    print(f'Synthesized transcription written to {outdir}')

    # the last figure is the transcription
    out = outdir / (Path(args.audio_file).stem + '_transcription.png')
    plt.gcf().savefig(out, dpi=150)
    print(f'Figure saved to {out}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
