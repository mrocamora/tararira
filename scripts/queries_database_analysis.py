"""Analysis of the query dataset used in the QBH experiments.

Python version of the Matlab script ``database_analysis.m``. It plots the
distribution of the queries among the songs and among the singers as two pie
charts (as in Fig. 7 of the Pattern Recognition Letters paper), and saves the
figure as a PNG image.

The number of queries per song and per singer is obtained from the names of
the query files (``query_<nr>_<singer>_<song id>_<song name>.wav``) found in
``audio/queries/`` (or the folder given as argument). If no query files are
found, the counts of the published dataset are used.

Usage:
    python scripts/queries_database_analysis.py [queries_dir] [--output FILE] [--no-show]
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

REPO = Path(__file__).resolve().parents[1]

# path to the query files
PATH_AUDIO_FILES = REPO / 'audio' / 'queries'
# output image
OUTPUT_FILE = REPO / 'results' / 'pie_queries.png'

# short names of the songs, by database number
SONG_NAMES = {
    72: 'secret',      # Do you want to know a secret
    94: 'fornoone',    # For no one
    186: 'callname',   # I call your name
    36: 'seenface',    # I've just seen a face
    61: 'foolhill',    # The fool on the hill
    140: 'girl',       # Girl
    202: 'heyjude',    # Hey Jude
    144: 'michelle',   # Michelle
    107: 'rocky',      # Rocky raccoon
    164: 'sixtyfour',  # When I'm sixty-four
    43: 'yesterday',   # Yesterday
    96: 'blackbird',   # Blackbird
}

# queries per song and per singer in the published dataset (106 queries)
# (songs in order of first appearance in the dataset)
DATASET_SONG_QUERIES = {72: 7, 94: 8, 186: 4, 36: 8, 61: 11, 140: 10,
                        202: 7, 144: 10, 107: 8, 164: 8, 43: 13, 96: 12}
DATASET_SINGER_QUERIES = {1: 15, 2: 7, 3: 14, 4: 14, 5: 6, 6: 7, 7: 17, 8: 10, 9: 7, 10: 9}


def count_queries(files):
    """Queries per song (in order of first appearance) and per singer (sorted).

    Returns two dicts: {song id: count} and {singer: count}.
    """
    songs = []
    singers = []
    for f in files:
        labels = Path(f).stem.split('_')
        singers.append(int(labels[2]))
        songs.append(int(labels[3]))
    song_counts = Counter(songs)
    singer_counts = Counter(singers)
    song_queries = {s: song_counts[s] for s in dict.fromkeys(songs)}
    singer_queries = {s: singer_counts[s] for s in sorted(singer_counts)}
    return song_queries, singer_queries


def pie_chart(ax, counts, labels, fontfamily=None):
    """Pie chart in the style of Matlab's pie with exploded slices and a gray
    colormap: slices go counterclockwise from the top, from black to white,
    and the number of queries is written inside each slice."""
    n = len(counts)
    grays = np.linspace(0, 1, n)
    colors = [(g, g, g) for g in grays]
    wedges, texts, autotexts = ax.pie(
        counts, labels=labels, colors=colors, explode=[0.08] * n,
        startangle=90, counterclock=True, labeldistance=1.17,
        autopct=lambda p: f'{p * sum(counts) / 100:.0f}', pctdistance=0.68,
        wedgeprops={'edgecolor': 'black', 'linewidth': 0.8},
        textprops={'fontsize': 10, 'fontfamily': fontfamily})
    # white numbers on the darkest slices
    for g, t in zip(grays, autotexts):
        t.set_color('white' if g < 0.3 else 'black')
    ax.set_aspect('equal')


def plot_queries(song_queries, singer_queries):
    """Pie charts of the queries per song (left) and per singer (right)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Helvetica or Arial if installed (as in the paper figure), otherwise the
    # default font. Only installed fonts are requested, so that matplotlib
    # does not warn about missing ones (e.g. in Colab), and the font is set
    # only for the texts of this figure (not globally)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ('Helvetica', 'Arial') if f in installed]
    fontfamily = fonts + ['DejaVu Sans'] if fonts else None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.1))
    # queries per song
    pie_chart(ax1, list(song_queries.values()),
              [SONG_NAMES.get(s, str(s)) for s in song_queries], fontfamily)
    # queries per singer
    pie_chart(ax2, list(singer_queries.values()),
              [rf'$\mathregular{{s_{{{s}}}}}$' for s in singer_queries], fontfamily)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('queries_dir', nargs='?', default=str(PATH_AUDIO_FILES))
    parser.add_argument('--output', default=str(OUTPUT_FILE), help='output PNG file')
    parser.add_argument('--no-show', action='store_true', help='do not show the figure')
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    files = sorted(Path(args.queries_dir).glob('*.wav'))
    if files:
        song_queries, singer_queries = count_queries(files)
        print(f'{len(files)} queries found in {args.queries_dir}')
    else:
        song_queries, singer_queries = DATASET_SONG_QUERIES, DATASET_SINGER_QUERIES
        print(f'No query files found in {args.queries_dir}: '
              'using the counts of the published dataset')

    print('queries per song:  ', ', '.join(f'{SONG_NAMES.get(s, s)} {c}'
                                           for s, c in song_queries.items()))
    print('queries per singer:', ', '.join(f's{s} {c}' for s, c in singer_queries.items()))

    fig = plot_queries(song_queries, singer_queries)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f'Figure saved to {output}')
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
