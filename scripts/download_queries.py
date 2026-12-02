"""Download the query dataset from Zenodo.

Downloads ``queries.zip`` from the Zenodo record of the dataset
(https://doi.org/10.5281/zenodo.24750005), checks its MD5 checksum and
extracts the 106 query wav files into ``audio/queries/`` (or into
``<data_dir>/queries/``). If the queries are already there, nothing is
downloaded unless ``--force`` is given.

Usage:
    python scripts/download_queries.py [--data-dir DIR] [--force]
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.datasets import download_queries  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='Download the query dataset from Zenodo.')
    parser.add_argument('--data-dir', default=str(REPO / 'audio'),
                        help='folder where the queries folder is created (default: audio/)')
    parser.add_argument('--force', action='store_true',
                        help='download again, replacing the existing queries')
    args = parser.parse_args()
    download_queries(args.data_dir, force=args.force)


if __name__ == '__main__':
    main()
