"""Evaluation of the query-by-humming system.

Python port of the Matlab evaluation script (``qbh_evaluation.m``). The
matching uses the decision logic of the paper (``version='qbh'``).

Every query of the dataset is matched against the database and the rank of the
correct song in the retrieved list is computed. Performance is reported as in
the paper (Table 1):

    M. Rocamora, P. Cancela, A. Pardo, "Query by humming: Automatically
    building the database from music recordings", Pattern Recognition Letters
    36 (2014), pp. 272-280.

with the mean reciprocal rank, MRR = (1/N) sum_i 1/r_i, and the top-X hit
rates (proportion of queries with r_i <= X, for X = 1, 5, 10).

Query files are named ``query_<nr>_<singer>_<song id>_<song name>.wav``. The
query dataset (106 queries) is not included in this repository; it is
published on Zenodo (https://doi.org/10.5281/zenodo.24750005). Either use
``--download`` to download it automatically into ``audio/queries/``, or
download ``queries.zip`` yourself and pass the folder of the wav files as an
argument (by default, ``audio/queries/`` is used).

By default the MIDI-based melody database of the package is used. With
``--database audio``, the database with melodies transcribed from the audio
recordings is used instead; it is downloaded from Zenodo into
``data/melodies_audio/`` if it is not there yet.

The rank of a query is its position in the final result list returned by the
matching (after the pitch time series refinement). If the correct song is not
in that list, the position in the list of all the database elements sorted by
the note matching score is used.

Usage:
    python scripts/qbh_evaluation.py --download [--database {midi,audio}] [--outdir DIR]
                                     [--jobs N] [--no-plot]
    python scripts/qbh_evaluation.py [queries_dir] [--database {midi,audio}] [--outdir DIR]
                                     [--jobs N] [--no-plot]

Results reported in the paper (Table 1):
    MIDI database:              MRR 0.89, top-1 88.68 %, top-5 89.62 %, top-10 91.51 %
    audio database ("audio 1"): MRR 0.75, top-1 69.81 %, top-5 79.25 %, top-10 84.91 %
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))  # use the code of this repository

from tararira.datasets import DATASET_URL, download_melodies_audio, download_queries  # noqa: E402
from tararira.matching import DIR_DB, matching  # noqa: E402

# folder where the query dataset is downloaded
AUDIO_DIR = REPO / 'audio'
# path to audio input files
PATH_AUDIO_FILES = AUDIO_DIR / 'queries'
# folder where the audio-based melody database is downloaded
DATA_DIR = REPO / 'data'
# folder for the output files
OUTPUT_DIR = REPO / 'results'
# performance log file
OUTPUT_LOG_FILE = 'output_performance_log.txt'
# scores of the correct song and of the best incorrect song for each query
OUTPUT_SCORES_FILE = 'scores_hit_miss.npz'

verbose = 0


def parse_query_name(audio_file):
    """Labels of a query from its filename: (singer, song id, song name)."""
    labels = Path(audio_file).stem.split('_')
    return int(labels[2]), int(labels[3]), labels[4]


def evaluate_query(audio_file, dir_db=DIR_DB):
    """Match a query against the melody database in ``dir_db`` and compute the
    rank of the correct song.

    Returns a dict with the rank, the number of notes in the query, the
    decision step of the matching, and the note matching scores of the correct
    song and of the best scored incorrect song.
    """
    _, idx_song, _ = parse_query_name(audio_file)

    # read audio file
    y, fs = sf.read(audio_file)

    # matching, with the decision logic used in the paper
    _, res = matching(y, fs, verbose, dir_db=dir_db, version='qbh')

    result = list(res['result'])
    candidates_sorted = np.asarray(res['candidates_sorted'])
    scores_sorted = np.asarray(res['scores_sorted'])

    # compute rank into returned candidates (notes and sequence matching)
    if idx_song in result:
        rank = result.index(idx_song) + 1
    else:
        # if the correct index is not returned compute rank using notes matching
        rank = int(np.flatnonzero(candidates_sorted == idx_song)[0]) + 1

    # note matching score of the correct song and highest score of the
    # incorrect songs (Fig. 9 of the paper)
    correct = candidates_sorted == idx_song
    score_hit = float(scores_sorted[correct][0])
    score_err = float(np.max(scores_sorted[~correct]))

    return {'rank': rank, 'notes': int(res['notes_query']), 'step': res['step'],
            'score_hit': score_hit, 'score_err': score_err}


def performance_measures(ranks):
    """Mean reciprocal rank and top-1, top-5, top-10 hit rates (%)."""
    ranks = np.asarray(ranks, dtype=float)
    mrr = np.mean(1 / ranks)
    top1 = np.mean(ranks == 1) * 100
    top5 = np.mean(ranks <= 5) * 100
    top10 = np.mean(ranks <= 10) * 100
    return mrr, top1, top5, top10


def evaluate_queries(files, dir_db=DIR_DB, jobs=None, verbose=True):
    """Evaluate a list of query files (in parallel, with ``jobs`` processes).

    With ``verbose=True`` the result of each query is printed; with
    ``verbose='progress'`` only a counter of processed queries, updated in place.

    Returns the list of results of ``evaluate_query``, in the order of the files.
    """
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for ind_file, (audio_file, r) in enumerate(
                zip(files, ex.map(evaluate_query, files, [dir_db] * len(files))), start=1):
            if verbose == 'progress':
                print(f'\rQueries processed: {ind_file}/{len(files)}', end='', flush=True)
            elif verbose:
                print('----------------------------------------------------')
                print(f'Processing file ({ind_file}/{len(files)}) : {Path(audio_file).stem}')
                print(f'Rank: {r["rank"]} ({Path(audio_file).stem})  Notes: {r["notes"]}  '
                      f'({r["step"]})')
            results.append(r)
    if verbose == 'progress':
        print()
    return results


def write_log(filename, files, results):
    """Performance log: one line per query, then the performance measures."""
    ranks = np.array([r['rank'] for r in results])
    MRR, Top1, Top5, Top10 = performance_measures(ranks)
    mean_num_notes = np.mean([r['notes'] for r in results])
    with open(filename, 'w') as fid:
        fid.write('nr\tsinger\tnotes\trank\tid_song\tname_song\n')
        for ind_file, (audio_file, r) in enumerate(zip(files, results), start=1):
            singer, idx_song, name = parse_query_name(audio_file)
            fid.write(f'{ind_file:3d} \t {singer:2d} \t {r["notes"]:3d} \t {r["rank"]:3d} \t '
                      f'{idx_song:3d} \t {name} \n')
        fid.write('MRR\tTop01\tTop05\tTop10\tMean # notes\n')
        fid.write(f'{MRR:.2f} \t {Top1:.2f} \t {Top5:.2f} \t {Top10:.2f} \t {mean_num_notes:.2f} \n')


def plot_scores(scores_hit, scores_err, filename=None, title='MIDI database'):
    """Score of the correct song against the highest score of the incorrect
    songs, for each query (as in Fig. 9 of the paper)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(scores_hit, scores_err, 'ok', markerfacecolor='none')
    ax.plot([0, 100], [0, 100], '-k', linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect('equal')
    ax.set_xlabel('Score of correct song')
    ax.set_ylabel('Highest score of incorrect songs')
    ax.set_title(title)
    fig.tight_layout()
    if filename is not None:
        fig.savefig(filename, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description='Evaluation of the query-by-humming system.')
    parser.add_argument('queries_dir', nargs='?', default=None,
                        help=f'folder with the query wav files (default: {PATH_AUDIO_FILES})')
    parser.add_argument('--download', action='store_true',
                        help=f'download the query dataset from Zenodo into {PATH_AUDIO_FILES} '
                             '(only if it is not there yet)')
    parser.add_argument('--database', choices=['midi', 'audio'], default='midi',
                        help='melody database: MIDI-based (default) or with melodies '
                             f'transcribed from audio (downloaded into {DATA_DIR})')
    parser.add_argument('--outdir', default=str(OUTPUT_DIR), help='folder for the output files')
    parser.add_argument('--jobs', type=int, default=os.cpu_count(),
                        help='number of queries processed in parallel')
    parser.add_argument('--no-plot', action='store_true', help='do not show the score plot')
    args = parser.parse_args()
    if args.download and args.queries_dir is not None:
        parser.error('--download uses the default folder: do not pass queries_dir')

    # queries downloaded automatically to the default folder, or given by the user
    if args.download:
        queries_dir = download_queries(AUDIO_DIR)
    else:
        queries_dir = Path(args.queries_dir or PATH_AUDIO_FILES)

    # get the filenames
    files = sorted(Path(queries_dir).glob('*.wav'))
    num_files = len(files)
    if num_files == 0:
        sys.exit(f'No wav files found in {queries_dir}.\n'
                 f'Run with --download to download the query dataset from Zenodo '
                 f'into {PATH_AUDIO_FILES},\nor download it yourself ({DATASET_URL}) '
                 'and pass its folder as an argument.')
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # melody database
    if args.database == 'audio':
        dir_db = download_melodies_audio(DATA_DIR)
        title = 'Audio database'
    else:
        dir_db = DIR_DB
        title = 'MIDI database'

    # process each file (in parallel, results are kept in file order)
    t0 = time.time()
    results = evaluate_queries(files, dir_db, args.jobs)

    ranks = np.array([r['rank'] for r in results])
    num_notes = np.array([r['notes'] for r in results])
    scores1_hit = np.array([r['score_hit'] for r in results])
    scores1_err = np.array([r['score_err'] for r in results])

    np.savez(outdir / OUTPUT_SCORES_FILE, scores1_hit=scores1_hit, scores1_err=scores1_err,
             ranks=ranks, num_notes=num_notes)

    # compute performance measures
    MRR, Top1, Top5, Top10 = performance_measures(ranks)
    # mean number of notes
    mean_num_notes = np.mean(num_notes)

    # performance log
    write_log(outdir / OUTPUT_LOG_FILE, files, results)

    # display results
    print('=======================================================')
    print(f'{title}')
    print('MRR\tTop01\tTop05\tTop10\tMean # notes')
    print(f'{MRR:.2f} \t {Top1:.2f} \t {Top5:.2f} \t {Top10:.2f} \t {mean_num_notes:.2f} ')
    print('=======================================================')
    print(f'{num_files} queries processed in {time.time() - t0:.1f} s')
    print(f'Log written to {outdir / OUTPUT_LOG_FILE}')

    # plot scores
    import matplotlib
    if args.no_plot:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot_scores(scores1_hit, scores1_err, outdir / 'scores_hit_miss.png', title)
    if not args.no_plot:
        plt.show()


if __name__ == '__main__':
    main()
