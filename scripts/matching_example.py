"""Query-by-humming example (Python version of main_matching_example.m).

Transcribes a sung query, matches it against the melody database and prints
the list of candidates and the final result.

Usage:
    python scripts/matching_example.py [audio.wav] [--plot] [--version {qbh,matching}]
"""

import argparse
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.matching import matching  # noqa: E402
from tararira.database_num2name import database_num2name  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('audio_file', nargs='?', default=str(REPO / 'audio' / 'mis.wav'))
    parser.add_argument('--plot', action='store_true',
                        help='plot the pitch contour, onsets and transcription of the query')
    parser.add_argument('--version', choices=['qbh', 'matching'], default='qbh',
                        help='decision logic of the matching (default: qbh, as in the PRL paper)')
    args = parser.parse_args()

    y, fs = sf.read(args.audio_file)

    # verbosity: 1 shows the matching results, 2 also plots the transcription
    verbose = 2 if args.plot else 1

    candidates, results = matching(y, fs, verbose, version=args.version)

    print('--------------------------------------------------------')
    print(f'Best match: {database_num2name(results["result"][0])} '
          f'(database element {results["result"][0]})')

    if args.plot:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == '__main__':
    main()
