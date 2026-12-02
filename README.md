<p align="center">
  <img src="figures/tararira_logo.png" alt="Tararira" width="243">
</p>

# Tararira: a query-by-humming system

**Tararira** is a query-by-humming (QBH) system: given an audio recording of a
sung or hummed melody, it retrieves the matching songs from a database of
melodies. The query is transcribed into a sequence of notes, encoded so that
it doesn't depend on key or tempo, and searched in the database by
approximate matching. The best candidates are then refined by comparing pitch
contours.

This repository contains a Python implementation of the system, ported from
the original Matlab code. With the original database of 208 songs by The
Beatles, it reproduces the results reported in the Pattern Recognition Letters
paper (see [Evaluation](#evaluation)).

## Method

<p align="center">
  <img src="figures/tararira_block_diagram.svg" alt="Block diagram of the QBH system" width="100%">
</p>

*Block diagram of the QBH system. The input is a monophonic singing voice. The
two main stages are the transcription of the query and the matching of the
melody against the elements of the database. The output is a ranked list of
songs.*

QBH systems usually follow one of two approaches: note-by-note comparison of a
transcription of the query against a database of tunes, or direct comparison
of melodies as fundamental frequency (F0) time series, which avoids
transcription errors. Tararira combines both to exploit the advantages of each
[1, 2]. First, a small group of candidates is selected from the database by
note-by-note matching. Then the selection is refined by comparing F0 time
series. Finally, a list of songs is retrieved in order of similarity. The
system has two main stages, shown in the figure above.

### Transcription of the query

The first stage transcribes the query into a sequence of notes
([`src/tararira/transcription.py`](src/tararira/transcription.py)):

- **Pitch tracking** ([`pitch.py`](src/tararira/pitch.py)): the F0 contour is
  computed with a technique based on the difference function [3].
- **Segmentation** ([`onsets.py`](src/tararira/onsets.py)): the signal is
  segmented into notes by computing energy envelopes in different frequency
  bands and detecting salient events [4]. Clear pitch changes without an
  energy increase (e.g. legato notes) are also identified and used in the
  segmentation.
- **Tuning adjustment**: each note is described by a pitch, an onset time and
  a duration. A note's pitch is the median of its F0 contour. The tuning of
  the whole sequence is then adjusted: the most frequent deviation from the
  equal-tempered scale is computed, subtracted from every note, and the result
  is rounded to the nearest MIDI number [5].

### Melody matching

In the second stage, the notes of the query are matched against the melodies
of the database ([`src/tararira/matching.py`](src/tararira/matching.py)).

**Melody coding.** The pitch sequence $A = (a_1, a_2, \ldots, a_n)$ is encoded
as the sequence of intervals $(a_2 - a_1, a_3 - a_2, \ldots, a_n - a_{n-1})$,
so that a transposed melody has the same representation. Similarly, from the
duration sequence $B = (b_1, b_2, \ldots, b_n)$, a tempo-invariant
representation is given by the relative durations
$(b_2/b_1, b_3/b_2, \ldots, b_n/b_{n-1})$ [6]. Durations tend to be sung
loosely, so the inter-onset interval is used instead of the note duration
because it is more consistent. The relative durations are smoothed and
quantized as $q_i = \mathrm{round}\left(10 \log_{10}(b_{i+1}/b_i)\right)$ [5].

**Note sequence matching.** Finding good occurrences of the coded query in the
database is an approximate string matching problem. It is solved by dynamic
programming, using an edit distance that combines pitch and duration
information [7]. Pitch counts for more than duration, since duration is less
discriminative and less reliable. The edit distance is computed recursively
as

$$
d_{i,j} = \min \begin{cases}
d_{i-1,j} + 1 & \text{(insertion)} \\
d_{i,j-1} + 1 & \text{(deletion)} \\
d_{i-1,j-1} + 1 & \text{(note substitution)} \\
d_{i-1,j-1} - 1 & \text{if } |a_i - a'_j| < 2 \text{ and } |q_i - q'_j| < 2 \text{ (coincidence)} \\
d_{i-1,j-1} & \text{if } |a_i - a'_j| < 2 \text{ (duration substitution)}
\end{cases}
$$

where $a$ and $a'$ are the pitch intervals of the query and the database
element, and $q$ and $q'$ their quantized relative durations. The last two
values are only considered when their conditions are met. The query can match
anywhere in the database melody. The final edit distance $d$ is normalized
into a similarity score between 0 and 100,

$$
\text{score} = 100 \, \frac{(m - 1) - d}{2m},
$$

where $m$ is the number of notes in the query.

**Pitch time series refinement.** The note matching identifies fragments
similar to the query in the melodies of the database. F0 time series of these
fragments are built from the matching MIDI notes and compared to the F0
contour of the query by Local Dynamic Time Warping (LDTW). The sequences are
time-scaled to the same duration and transposed to the same tuning (mean
removed). Given two sequences $x$ and $y$ of length $m$, the $k$-th LDTW
distance is computed with a matrix $D$ built recursively as

$$
D_{i,j} = \begin{cases}
|x_i - y_j| + \min\left(D_{i-1,j-1},\, D_{i,j-1},\, D_{i-1,j}\right) & |i - j| \le k \\
\infty & |i - j| > k
\end{cases}
$$

initialized with $D_{1,j} = |x_1 - y_j|$ and $D_{i,1} = |x_i - y_1|$ for
$i, j \le k + 1$. The distance is the minimum of $D_{m,j}$ and $D_{i,m}$ for
$i, j \in [m - k, m]$, normalized by $m$. Each sequence may be warped locally
relative to the other by at most $k$ samples, and $k = 0$ gives the city-block
(L1) distance. LDTW is computed by dynamic programming restricted to a
diagonal band of width $2k + 1$. In this implementation, the F0 series are
averaged over 100 ms frames and $k = 10$ (1 s).

LDTW is applied only to a small group of candidates (the 10 best, or a few
more in case of ties), so it is computationally efficient. It imposes no
constraints on the query, since the coinciding fragments are found
automatically by the note matching. If the best candidate of the note
matching is a clear winner (the second-best score is below 90% of the best),
the candidates keep the note-matching order. Otherwise they are sorted by
LDTW distance.

## Repository structure

```
src/tararira/      Python package
    pitch.py           pitch tracking
    onsets.py          onset detection
    transcription.py   transcription of the query into notes
    matching.py        melody coding, note matching and LDTW refinement
    database_num2name.py, database/   melody database (208 songs by The Beatles)
    datasets.py        download of the query dataset from Zenodo
scripts/           examples, the evaluation script and the download of the queries
tests/             unit and regression tests (pytest)
audio/             example queries (query_example.wav, mis.wav); the query
                   dataset is downloaded into audio/queries/
notebooks/         Jupyter notebooks that explain the system step by step
figures/           logo and block diagram
```

Each database element is a text file with one note per line: onset (s),
duration (s) and MIDI pitch.

## Installation

```bash
git clone git@github.com:mrocamora/tararira.git
cd tararira
pip install -e ".[dev]"
```

Requirements: Python ≥ 3.8, `numpy`, `scipy`, `soundfile` and `matplotlib`
(and `pytest` to run the tests). The scripts also work without installing the
package, since they use the code in `src/`.

## Usage

```python
import soundfile as sf
from tararira.matching import matching
from tararira.database_num2name import database_num2name

y, fs = sf.read('audio/mis.wav')
candidates, results = matching(y, fs, verbose=1)
print(database_num2name(results['result'][0]))   # Misery - Please please me
```

The examples in `scripts/` show how each part of the system works on an audio
file, and plot the results:

```bash
python scripts/pitch_example.py           # F0 contour over the spectrogram
python scripts/onsets_example.py          # strong and weak onsets over the waveform
python scripts/transcription_example.py   # notes and pitch contour, plus synthesis (results/)
python scripts/matching_example.py        # query by humming of audio/mis.wav
```

Each script accepts another audio file as its argument (`--help` lists the
options).

To run the tests:

```bash
pytest
```

## Notebooks

The notebooks in `notebooks/` explain how the system works, step by step,
with plots of the intermediate results:

| Notebook | Content | |
|----------|---------|---|
| [`01_transcription.ipynb`](notebooks/01_transcription.ipynb) | Transcription of a sung query into notes: pitch tracking, onset detection, note segmentation and pitch quantization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrocamora/tararira/blob/main/notebooks/01_transcription.ipynb) |
| [`02_matching.ipynb`](notebooks/02_matching.ipynb) | Matching of the query against the database: melody coding, note sequence matching by dynamic programming, and pitch time series refinement by local DTW | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrocamora/tararira/blob/main/notebooks/02_matching.ipynb) |
| [`03_demo.ipynb`](notebooks/03_demo.ipynb) | Demo of the whole system: record a query (or use `audio/mis.wav`), see its transcription and the best candidates, and listen to the matching melody | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrocamora/tararira/blob/main/notebooks/03_demo.ipynb) |
| [`04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) | Replication of the evaluation of the PRL paper [8] with the Zenodo dataset: query distribution (Fig. 7), MRR and top-X rates with the MIDI and the audio-based databases (Table 1), and scores of correct and incorrect songs (Fig. 9) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrocamora/tararira/blob/main/notebooks/04_evaluation.ipynb) |

They can also be run in Google Colab, with no installation (use the badges
above); in Colab, the demo can record a query in the browser or upload an
audio file. To run them on your own computer, install Jupyter
(`pip install -e ".[notebooks]"`, which also installs `sounddevice` to record
queries in the demo) and start it from the repository folder:

```bash
jupyter lab notebooks/
```

## Evaluation

`scripts/qbh_evaluation.py` evaluates the system as in the Pattern Recognition
Letters paper [8], using the MIDI-based database. The query dataset has 106
sung queries recorded by 10 untrained singers (6 male and 4 female), covering
12 songs. The singers were free to sing with lyrics, hum, or combine both. The
figure below shows how the queries are distributed among the songs and among
the singers.

<p align="center">
  <img src="figures/pie_queries.png" alt="Distribution of the queries among songs and singers" width="80%">
</p>

*Distribution of the queries among the 12 songs (left) and the 10 singers
s<sub>i</sub> (right). Generated with `scripts/queries_database_analysis.py`.*

The 12 songs of the queries, all by The Beatles (the label is the one used in
the figure, and the number is the song's element in the database):

| Label     | Song                          | Album                                 | Database # | Queries |
|-----------|-------------------------------|---------------------------------------|-----------:|--------:|
| secret    | Do You Want to Know a Secret  | Please Please Me                      |         72 |       7 |
| fornoone  | For No One                    | Revolver                              |         94 |       8 |
| callname  | I Call Your Name              | Past Masters Vol. 1                   |        186 |       4 |
| seenface  | I've Just Seen a Face         | Help!                                 |         36 |       8 |
| foolhill  | The Fool on the Hill          | Magical Mystery Tour                  |         61 |      11 |
| girl      | Girl                          | Rubber Soul                           |        140 |      10 |
| heyjude   | Hey Jude                      | Past Masters Vol. 2                   |        202 |       7 |
| michelle  | Michelle                      | Rubber Soul                           |        144 |      10 |
| rocky     | Rocky Raccoon                 | The Beatles (White Album)             |        107 |       8 |
| sixtyfour | When I'm Sixty-Four           | Sgt. Pepper's Lonely Hearts Club Band |        164 |       8 |
| yesterday | Yesterday                     | Help!                                 |         43 |      13 |
| blackbird | Blackbird                     | The Beatles (White Album)             |         96 |      12 |

The query dataset is not included in this repository. It is available from
Zenodo ([doi:10.5281/zenodo.24750005](https://doi.org/10.5281/zenodo.24750005)),
together with the MIDI-based melody database and the database with melodies
transcribed from the audio recordings. There are two ways to get the queries:

1. **Automatic download.** With `--download`, the evaluation script downloads
   `queries.zip` from Zenodo (26 MB), checks its checksum and extracts the wav
   files into `audio/queries/`. This is done only the first time; afterwards
   the queries in `audio/queries/` are used.

   ```bash
   python scripts/qbh_evaluation.py --download
   ```

   The queries can also be downloaded without running the evaluation, with
   `python scripts/download_queries.py`, or from Python:

   ```python
   from tararira.datasets import download_queries
   queries_dir = download_queries('audio')   # audio/queries/
   ```

2. **Manual download.** Download `queries.zip` from the Zenodo record and
   extract it. If you extract it in `audio/` (so that the wav files are in
   `audio/queries/`), no argument is needed; otherwise, pass the folder of the
   queries as an argument:

   ```bash
   python scripts/qbh_evaluation.py [queries_dir]
   ```

The script computes the mean reciprocal rank (MRR) and the top-X hit rates
(proportion of queries whose correct song is ranked in the first X
positions). It writes a log with the rank of every query and a plot of the
score of the correct song against the highest score of the incorrect songs to
`results/`.

By default, the MIDI-based database of the package is used. With
`--database audio`, the queries are matched against the database in which
the melodies of 14 songs were transcribed automatically from the audio
recordings (downloaded from Zenodo into `data/melodies_audio/`):

```bash
python scripts/qbh_evaluation.py --download --database audio
```

| Database           |                        | MRR  | Top-1 (%) | Top-5 (%) | Top-10 (%) |
|--------------------|------------------------|------|-----------|-----------|------------|
| MIDI               | PRL paper [8], Table 1 | 0.89 | 88.68     | 89.62     | 91.51      |
|                    | This implementation    | 0.89 | 88.68     | 89.62     | 91.51      |
| Audio ("audio 1")  | PRL paper [8], Table 1 | 0.75 | 69.81     | 79.25     | 84.91      |
|                    | This implementation    | 0.75 | 69.81     | 79.25     | 84.91      |

The notebook [`04_evaluation.ipynb`](notebooks/04_evaluation.ipynb) runs the
whole evaluation, also in Colab.

## History

Tararira was originally developed in Scilab by Ernesto López and Martín
Rocamora, and presented at the Brazilian Symposium on Computer Music (SBCM) in
2005 [1]. Martín Rocamora later wrote a Matlab version based on the Scilab
code, which was used for the experiments in the Pattern Recognition
Letters paper [8]. This repository is a Python port of the Matlab version.

## Citation

If you use this code, please cite:

1. E. López and M. Rocamora, "Tararira: Sistema de búsqueda de música por
   melodía cantada," in *Proceedings of the X Brazilian Symposium on Computer
   Music (SBCM)*, pp. 142–153, 2005.
2. E. López and M. Rocamora, "Tararira: Query by singing system," in *The
   Second Annual Music Information Retrieval Evaluation eXchange (MIREX
   2006), Abstract Collection*, pp. 80–83, 2006 (extended abstract).
3. M. Rocamora, P. Cancela and A. Pardo, "Query by humming: Automatically
   building the database from music recordings," *Pattern Recognition
   Letters*, vol. 36, pp. 272–280, 2014 (available online 2013).
   [doi:10.1016/j.patrec.2013.04.006](https://doi.org/10.1016/j.patrec.2013.04.006)

If you use the query dataset, please also cite it:
[doi:10.5281/zenodo.24750005](https://doi.org/10.5281/zenodo.24750005).

```bibtex
@inproceedings{lopez2005tararira,
  author    = {L{\'o}pez, Ernesto and Rocamora, Mart{\'i}n},
  title     = {Tararira: Sistema de b{\'u}squeda de m{\'u}sica por melod{\'i}a cantada},
  booktitle = {Proceedings of the X Brazilian Symposium on Computer Music (SBCM)},
  pages     = {142--153},
  year      = {2005}
}

@inproceedings{lopez2006tararira,
  author    = {L{\'o}pez, Ernesto and Rocamora, Mart{\'i}n},
  title     = {Tararira: Query by singing system},
  booktitle = {The Second Annual Music Information Retrieval Evaluation eXchange (MIREX 2006), Abstract Collection},
  pages     = {80--83},
  year      = {2006},
  note      = {Extended abstract}
}

@article{rocamora2014qbh,
  author  = {Rocamora, Mart{\'i}n and Cancela, Pablo and Pardo, Alvaro},
  title   = {Query by humming: Automatically building the database from music recordings},
  journal = {Pattern Recognition Letters},
  volume  = {36},
  pages   = {272--280},
  year    = {2014},
  doi     = {10.1016/j.patrec.2013.04.006}
}
```

## References

[1] E. López and M. Rocamora, "Tararira: Sistema de búsqueda de música por
melodía cantada," SBCM 2005.

[2] E. López and M. Rocamora, "Tararira: Query by singing system," MIREX 2006.

[3] A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator
for speech and music," *The Journal of the Acoustical Society of America*,
111(4), pp. 1917–1930, 2002.

[4] A. Klapuri, "Sound onset detection by applying psychoacoustic knowledge,"
in *Proceedings of the IEEE International Conference on Acoustics, Speech, and
Signal Processing (ICASSP)*, pp. 3089–3092, 1999.

[5] E. Pollastri, "Processing singing voice for music retrieval," Ph.D.
thesis, Università degli Studi di Milano, Italy, 2003.

[6] B. Pardo and W. P. Birmingham, "Encoding timing information for musical
query matching," in *Proceedings of the 3rd International Conference on Music
Information Retrieval (ISMIR)*, pp. 267–268, 2002.

[7] K. Lemström, "String matching techniques for music retrieval," Ph.D.
thesis, Department of Computer Science, University of Helsinki, Finland, 2000.

[8] M. Rocamora, P. Cancela and A. Pardo, "Query by humming: Automatically
building the database from music recordings," *Pattern Recognition Letters*,
vol. 36, pp. 272–280, 2014.

## License

Copyright (C) 2005–2026 Ernesto López and Martín Rocamora

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the [LICENSE](LICENSE) file for details.

The query dataset on Zenodo is distributed separately, under the Creative
Commons Attribution 4.0 license.
