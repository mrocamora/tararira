"""Onset detection example.

Detects note onsets (strong and weak candidates) in a monophonic audio file
and plots them over the waveform.

Usage:
    python scripts/onsets_example.py [audio.wav] [--save DIR] [--no-show]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.onsets import onsets  # noqa: E402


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

    verbose = 2  # text messages and plots
    tons_strong, tons_weak, weight_strong, weight_weak = onsets(y, fs, verbose)

    print('strong onsets (ms):', ' '.join(f'{t:.0f}' for t in tons_strong))
    print('weak onsets (ms):  ', ' '.join(f'{t:.0f}' for t in tons_weak))

    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
        out = Path(args.save) / (Path(args.audio_file).stem + '_onsets.png')
        plt.gcf().savefig(out, dpi=150)
        print(f'Figure saved to {out}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
