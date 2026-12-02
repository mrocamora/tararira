"""Pitch tracking example.

Estimates the fundamental frequency (f0) contour of a monophonic audio file
and plots it over the spectrogram of the signal.

Usage:
    python scripts/pitch_example.py [audio.wav] [--save DIR] [--no-show]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.pitch import pitch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('audio_file', nargs='?', default=str(REPO / 'audio' / 'query_example.wav'))
    parser.add_argument('--save', metavar='DIR', help='save the figure into this folder')
    parser.add_argument('--no-show', action='store_true', help='do not show the figure')
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    y, fs = sf.read(args.audio_file)

    # analysis parameters
    wintime = 0.0265  # window size (seconds)
    hoptime = 0.010   # hop size (seconds)
    verbose = 2       # text messages and plots

    f0s, t = pitch(y, fs, wintime, hoptime, verbose)

    voiced = f0s > 0
    print(f'{len(f0s)} frames ({t[-1]:.2f} s), {100 * np.mean(voiced):.1f} % voiced')
    if np.any(voiced):
        print(f'f0 range: {f0s[voiced].min():.1f} - {f0s[voiced].max():.1f} Hz, '
              f'median {np.median(f0s[voiced]):.1f} Hz')

    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
        out = Path(args.save) / (Path(args.audio_file).stem + '_pitch.png')
        plt.gcf().savefig(out, dpi=150)
        print(f'Figure saved to {out}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
