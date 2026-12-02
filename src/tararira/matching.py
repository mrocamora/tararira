"""Query by humming: transcription of a query and matching to a melody database.

Python port of the Matlab implementation (``matching.m``).

From:
    "Tararira: Query by singing system", Ernesto López, Martín Rocamora.
    Music Information Retrieval Evaluation eXchange (MIREX), 2006.

The query is transcribed into notes, which are coded as pitch intervals and
(log) inter-onset-interval ratios, so that the representation is invariant to
key and tempo. The coded query is matched against every melody of the database
by dynamic programming (approximate string matching with flexible similarity
rules). If no candidate clearly wins, the best candidates are re-ranked by
comparing pitch time series with a local dynamic time warping (DTW).

Each database element is a text file with one note per line: onset (s),
duration (s) and pitch (MIDI number), separated by tabs.

Index convention
----------------
As in ``transcription``, onsets/offsets are frame numbers (tens of ms, 1-based)
and note/interval numbers are 1-based, with the same values as in the Matlab
code. Arrays that are indexed with them are stored with a leading dummy
element (see ``_framed``), so that the original logic is kept unchanged.

Examples
--------
>>> import soundfile as sf
>>> y, fs = sf.read('audiofile.wav')
>>> candidates, results = matching(y, fs, verbose=1)
"""

from pathlib import Path

import numpy as np

from .transcription import transcription, matlab_round
from .database_num2name import database_num2name

HERE = Path(__file__).resolve().parent

# location of the database
DIR_DB = HERE / 'database'
# number of files in the database
N_FILES_DB = 208


def matching(y, fs, verbose=0, dir_db=DIR_DB, n_files_db=N_FILES_DB, version='qbh'):
    """Query by humming: transcribe the query and search the database.

    Parameters
    ----------
    y : array_like
        Audio samples of the query.
    fs : float
        Sampling rate (Hz).
    verbose : int
        Verbosity (0: none, 1: text messages, 2: plots).
    dir_db : str or Path
        Directory of the database (files named 1, 2, ..., n_files_db).
    n_files_db : int
        Number of files in the database.
    version : {'qbh', 'matching'}
        Decision logic after the note matching step:
        'qbh' (default) - the version used for the evaluation in the Pattern
        Recognition Letters paper (Matlab ``qbh/matching.m``): the pitch time
        series refinement is always computed; if the second candidate scores
        less than 0.9 times the first one, the whole list of candidates is
        returned in note matching order ('step 1'), otherwise it is sorted by
        the refinement distance ('step 2b').
        'matching' - the MIREX 2006 version (Matlab ``matching/matching.m``):
        the refinement is only performed if the second candidate scores at
        least 0.9 times the first one ('step 1' returns only the first
        candidate), and the first candidate is returned alone if it is also
        the first after the refinement ('step 2a').

    Returns
    -------
    candidates_returned : ndarray of int
        Database numbers of the best candidates of the note matching step.
    results : dict
        Full matching results:
        'step' (which decision step gave the result: 'step 1', 'step 2a' or
        'step 2b'), 'result' (database numbers of the final result),
        'score1' (note matching score of each result), 'score2' (pitch time
        series distance of each result), 'scores_returned' (scores of the
        candidates), 'candidates_sorted' and 'scores_sorted' (all the
        database elements sorted by the note matching score, and their
        scores), 'notes_query' (number of notes in the query), 'infomidi'
        (transcription of the query).
    """
    dir_db = Path(dir_db)

    # ------------------------------------------------------
    #  Q U E R Y   M E L O D Y   T R A N S C R I P T I O N
    # ------------------------------------------------------
    if verbose > 0:
        print('--------------------------------------------------------')
        print('  Q U E R Y   M E L O D Y   T R A N S C R I P T I O N')
        print('--------------------------------------------------------')

    # melody transcription (f0 is the pitch contour as MIDI numbers)
    infomidi, f0 = transcription(y, fs, verbose)

    # (the Matlab code fails for queries with too few notes)
    if infomidi.shape[0] < 3:
        raise ValueError(f'The query has {infomidi.shape[0]} notes: at least 3 notes are '
                         'needed to search the database (sing a longer fragment)')

    # ------------------------------------------------------
    #  M E L O D Y   C O D I N G   I N T O   C O N T O U R S
    # ------------------------------------------------------
    pitch_query, dur_query = melody_coding(infomidi)

    # ------------------------------------------------------
    #     N O T E   S E Q U E N C E S   M A T C H I N G
    # ------------------------------------------------------

    # matching results for each file (index i-1 for file i)
    scores = np.zeros(n_files_db)
    beginnings = np.zeros(n_files_db, dtype=int)
    endings = np.zeros(n_files_db, dtype=int)
    # first and last matching intervals in query and database elements
    firsts_query = np.zeros(n_files_db, dtype=int)
    firsts_datab = np.zeros(n_files_db, dtype=int)
    lasts_query = np.zeros(n_files_db, dtype=int)
    lasts_datab = np.zeros(n_files_db, dtype=int)

    for i in range(n_files_db):
        # filename in the database
        filename = dir_db / str(i + 1)

        # read data for filename
        pitch_db, dur_db = read_database_data(filename)

        # dynamic programming matching
        (beginnings[i], endings[i], scores[i], lasts_query[i], lasts_datab[i],
         firsts_query[i], firsts_datab[i]) = dp_matching(
            pitch_query, pitch_db, dur_query, np.append(dur_db, 0))

    # sort candidates based on scores (ascending order)
    k = np.argsort(scores, kind='stable')
    scores_sorted = scores[k]
    candidates_sorted = k + 1  # database numbers
    # normalization of the score considering query length
    m = infomidi.shape[0]
    scores_sorted = 100 * (m - (scores_sorted + 1)) / (2 * m)

    # number of candidates to return
    n_cand = 10
    scores_returned = scores_sorted[:n_cand]
    candidates_returned = candidates_sorted[:n_cand]

    # ------------------------------------------------------
    #   P I T C H   T I M E   S E R I E S   M A T C H I N G
    # ------------------------------------------------------

    # if matching score of second candidate is smaller than 0.9 * first
    # candidate score, then no pitch time series matching is performed
    if version == 'matching' and scores_returned[1] < scores_returned[0] * 0.9:
        step = 'step 1'
        result = candidates_returned[:1]
        score1 = scores_returned[:1]
        score2 = np.zeros(1)
    else:
        # a list of best performing candidates: there will be 10, or some more
        # (up to 20) if candidates above 10th have the same score
        # (positions are 1-based as in the original)
        def ss(p):
            return scores_sorted[p - 1]

        cand10 = 10
        i = 10
        while i < n_files_db and ss(i + 1) == ss(cand10):
            i += 1
        if i > 20 and ss(1) > ss(cand10):
            i = 10
            while ss(i - 1) == ss(cand10):
                i -= 1
            i -= 1
        # number of candidates
        n_cand = i

        scores_returned = scores_sorted[:n_cand]
        candidates_returned = candidates_sorted[:n_cand]

        # pitch time series matching using DTWL (Local Dynamic Time Warping)

        # initial and ending time of the query
        ons_all = infomidi[:, 0].astype(int)
        offs_all = infomidi[:, 1].astype(int)
        tini_query = ons_all[0]
        tend_query = offs_all[-1]

        # re-fill zero values of the f0 contour (to have a time series with
        # less jumps): gaps between notes take the pitch of the previous note
        f = _framed(f0)
        for n in range(m - 1):
            if ons_all[n + 1] != offs_all[n]:
                f[offs_all[n] + 1:ons_all[n + 1]] = np.median(f[ons_all[n]:offs_all[n] + 1])
        # consider the contour only between beginning and ending time
        f0q = f[tini_query:tend_query + 1]

        # onset and offset times on the query (frames from 1)
        ons_q = _framed(ons_all - ons_all[0] + 1).astype(int)
        offs_q = _framed(offs_all - ons_all[0] + 1).astype(int)

        # scores of the second matching step
        scores2 = np.zeros(n_cand)
        # width of diagonal band to compute dynamic programming
        band_width = 10
        # decimation factor
        fdec = 10

        # query pitch time series decimation and mean subtraction
        f0dec_full = decimate_mean(f0q, fdec)
        f0dec_full = f0dec_full - np.mean(f0dec_full)

        for i in range(n_cand):
            c = candidates_sorted[i] - 1  # index of the candidate's results
            # time index for the first and last note that matches
            tiniqm = ons_q[firsts_query[c]]
            tendqm = offs_q[lasts_query[c]]
            # time limits of query (tens of ms)
            t_back = tiniqm - 1
            # (note: absolute ending time minus a time relative to the query
            # beginning, as in the original code)
            t_forward = tend_query - tendqm

            # pitch time series of the database element in normal form
            filename = dir_db / str(candidates_sorted[i])
            # initial and ending note of the candidate
            ninibd = firsts_datab[c]
            nendbd = lasts_datab[c]
            # get data of the candidate from database
            ons, dur, note = read_database_data2(filename, ninibd, nendbd)
            if len(ons) == 0:
                # no matching fragment in the candidate (it can happen with very
                # short queries; the Matlab code would fail): it is not compared
                scores2[i] = 1000
                continue
            # normalization of time (tens of ms)
            ons = (ons - ons[0]) * 100
            dur = dur * 100
            n = len(ons)
            tini = ons[0]
            tend = ons[-1] + dur[-1]
            # normalization factor
            with np.errstate(divide='ignore', invalid='ignore'):
                norm_factor = (tendqm - tiniqm) / (tend - tini)

            # ignore candidate if normalization factor implies to halve or
            # duplicate tempo
            if 0.5 < norm_factor < 2:
                # adjust onsets and duration considering normalization factor
                ons = matlab_round(ons * norm_factor).astype(int) + 1
                dur = matlab_round(dur * norm_factor).astype(int)
                # build f0 contour for the candidate (1-based positions)
                fbd = np.zeros(0)
                for j in range(n - 1):
                    fbd = _assign(fbd, ons[j], ons[j + 1], note[j])
                fbd = _assign(fbd, ons[n - 1], ons[n - 1] + dur[n - 1], note[n - 1])
                # add tails at beginning and end of the contour
                fbd = tails(t_back, t_forward, ninibd, nendbd, fbd, norm_factor, filename)
                # pitch time series decimation and mean subtraction
                fbddec = decimate_mean(fbd, fdec)
                if fbddec.size == 0:
                    # too short to be compared (dtwl would also give 1000)
                    scores2[i] = 1000
                    continue
                fbddec = fbddec - np.mean(fbddec)

                # trim contours to same length
                k = min(len(f0dec_full), len(fbddec))
                # local dtw between query and database element
                scores2[i] = dtwl(f0dec_full[:k], fbddec[:k], band_width)
            else:
                scores2[i] = 1000

        # find minimum distance candidate
        ind = int(np.argmin(scores2))

        if version == 'qbh' and scores_returned[1] < scores_returned[0] * 0.9:
            # if matching score of second candidate is smaller than 0.9 * first
            # candidate score, then pitch time series matching sorting is not used
            step = 'step 1'
            result = candidates_returned
            score1 = scores_returned
            score2 = scores2
        elif (version == 'matching'
              and scores[candidates_sorted[0] - 1] < scores[candidates_sorted[1] - 1]
              and ind == 0):
            # if a candidate is first in step 1 and in step 2 then return it alone
            step = 'step 2a'
            result = candidates_sorted[:1]
            score1 = scores_returned[:1]
            score2 = scores2[:1]
        else:
            inds = np.argsort(scores2, kind='stable')
            scores_sorted2 = scores2[inds]
            inds = inds[:min(len(inds), 10)]
            step = 'step 2b'
            result = candidates_sorted[inds]
            score1 = scores_returned[inds]
            score2 = scores_sorted2

    # ------------------------------------------------------
    #   S H O W   R E S U L T S   O F   M A T C H I N G
    # ------------------------------------------------------
    if verbose > 0:
        print('--------------------------------------------------------')
        print('       R E S U L T S   O F   M A T C H I N G ')
        print('--------------------------------------------------------')

        print(f'Number of notes in query: {infomidi.shape[0]}')

        print('=== C A N D I D A T E S ===')
        for s, c in zip(scores_returned, candidates_returned):
            print(f' {s:.2f}\t {database_num2name(c)}')

        print('===    R E S U L T S    ===')
        print(step)
        for i in range(len(result)):
            print(f'{score1[i]:.2f}\t {score2[i]:.2f}\t {database_num2name(result[i])}')

    results = {'step': step, 'result': np.asarray(result), 'score1': np.asarray(score1),
               'score2': np.asarray(score2), 'scores_returned': scores_returned,
               'candidates_sorted': candidates_sorted, 'scores_sorted': scores_sorted,
               'notes_query': infomidi.shape[0], 'infomidi': infomidi}
    return candidates_returned, results


# -----------------------------------
#   Additional functions
# -----------------------------------

def _framed(x):
    """Copy of x with a leading dummy element, so that element n is x[n]."""
    return np.concatenate([[0.0], np.asarray(x, dtype=float)])


def _assign(x, a, b, v):
    """Matlab's x(a:b) = v for a 1-based row vector stored in x[0:].

    The vector grows (padded with zeros) if b is beyond its end; an empty
    range (b < a) leaves it unchanged.
    """
    if b < a:
        return x
    if b > len(x):
        x = np.concatenate([x, np.zeros(b - len(x))])
    x[a - 1:b] = v
    return x


def decimate_mean(x, fdec):
    """Decimation by averaging consecutive blocks of fdec samples."""
    n = len(x) // fdec
    return np.asarray(x[:n * fdec], dtype=float).reshape(n, fdec).mean(axis=1)


def melody_coding(infomidi):
    """Code a note sequence into pitch and duration contours.

    The pitch contour is the sequence of intervals (in semitones) and the
    duration contour is the log ratio of consecutive inter-onset-intervals,
    rounded to integers: round(10*log10(IOI[k+1] / IOI[k])). Both are
    invariant to transposition and tempo changes.
    """
    infomidi = np.asarray(infomidi, dtype=float)
    # pitch contour
    pitch = np.diff(infomidi[:, 2])
    # duration contour (Inter-Onset-Intervals)
    durations = np.diff(infomidi[:, 0])
    # durations smoothing by a log function
    with np.errstate(divide='ignore', invalid='ignore'):
        dur = matlab_round(10 * np.log10(durations[1:] / durations[:-1]))
    return pitch, dur


def read_infomidi(filename):
    """Read a database file: one note per line (onset, duration, MIDI pitch)."""
    rows = []
    with open(filename) as fid:
        for line in fid:
            vals = line.split()
            if vals:
                rows.append([float(v) for v in vals[:3]])
    return np.array(rows, dtype=float).reshape(-1, 3)


def read_database_data(filename):
    """Pitch and duration contours of a database element."""
    return melody_coding(read_infomidi(filename))


def read_database_data2(filename, first, last):
    """Onsets, durations and MIDI notes of notes first..last (1-based, inclusive)."""
    infomidi = read_infomidi(filename)
    sel = infomidi[first - 1:last]
    return sel[:, 0], sel[:, 1], sel[:, 2]


def dp_matching(q, d, durq, durd):
    """Approximate matching of the query contours (q, durq) within the database
    element contours (d, durd) by dynamic programming.

    The query may match anywhere in the database element (free beginning and
    end in the database). Costs: insertion/deletion 1; substitution -1 if both
    pitch and duration match, 0 if only pitch matches, 1 otherwise (a pitch
    difference smaller than 2 semitones and a duration code difference smaller
    than 2 are considered matches).

    Returns
    -------
    beginning, ending : int
        Columns of the DP matrix where the best match begins and ends.
    score : float
        Matching cost (the smaller, the better).
    last_q, last_d, first_q, first_d : int
        Last and first matching intervals (1-based) in query and database.
    """
    m = len(q) + 1
    n = len(d) + 1
    # 1-based arrays (index 0 unused)
    qq, dd, dq, ddur = _framed(q), _framed(d), _framed(durq), _framed(durd)
    A = np.zeros((m + 1, n + 1))

    # costs definition
    dele = 1
    exact = -1
    mismatch1 = 0
    mismatch2 = 1

    # initialization
    A[1, 1:n + 1] = 0
    A[2:m + 1, 1] = np.arange(1, m)

    jj = np.arange(2, n + 1)
    # running minimum used for the insertions along a row:
    # A(i,j) = min(c(j), A(i,j-1) + del) = min_{k<=j} (c(k) + (j-k)*del)
    idx = np.arange(1, n + 1)

    # dynamic programming (rows are computed at once, which gives the same
    # result as the double loop of the original code)
    for i in range(2, m + 1):
        pitch_ok = np.abs(qq[i - 1] - dd[jj - 1]) < 2
        if i < m:
            dur_ok = np.abs(dq[i - 1] - ddur[jj - 1]) < 2
            subst = np.where(pitch_ok & dur_ok, exact,
                             np.where(pitch_ok, mismatch1, mismatch2))
        else:
            # last row: duration of the last interval is not considered
            subst = np.where(pitch_ok, exact, mismatch1)
        c = np.minimum(A[i - 1, jj - 1] + subst, A[i - 1, jj] + dele)
        c = np.concatenate([[A[i, 1]], c])
        A[i, 1:n + 1] = np.minimum.accumulate(c - idx * dele) + idx * dele

    # best score in the last row (first minimum)
    row = A[m, 1:n + 1]
    indScore = int(np.argmin(row)) + 1
    score = row[indScore - 1]

    # take the last column with the minimum score within the query length
    rango = min(len(q), n - indScore)
    i = indScore + rango
    while A[m, i] != score:
        i -= 1
    indScore = i

    last_q = m - 1
    last_d = indScore
    first_q = 1
    first_d = max(1, indScore - m + 1)

    def match(i, j, tol_pitch):
        return abs(qq[i - 1] - dd[j - 1]) < tol_pitch and abs(dq[i - 1] - ddur[j - 1]) < 2

    # best path is followed backwards to find the starting point
    i = m - 1
    j = indScore - 1
    found_last = False
    while i > 1 and j > 1:
        vect1 = np.array([A[i - 1, j - 1], A[i - 1, j], A[i, j - 1]])
        indminv1 = int(np.argmin(vect1)) + 1
        cont = int(np.sum(vect1 == vect1[indminv1 - 1]))
        if cont == 1:
            if indminv1 == 1:
                if not found_last and match(i, j, 1):
                    last_d = j - 1
                    last_q = i - 1
                    found_last = True
                if match(i, j, 1):
                    first_d = j - 1
                    first_q = i - 1
                i -= 1
                j -= 1
            elif indminv1 == 2:
                i -= 1
            else:
                j -= 1
        else:
            # ties: the step is decided using the costs
            if match(i, j, 2):
                vect1[0] = A[i - 1, j - 1] + exact
                if not found_last:
                    last_d = j - 1
                    last_q = i - 1
                    found_last = True
                if match(i, j, 1):
                    first_d = j - 1
                    first_q = i - 1
            elif abs(qq[i - 1] - dd[j - 1]) < 2:
                vect1[0] = A[i - 1, j - 1] + mismatch1
            else:
                vect1[0] = A[i - 1, j - 1] + mismatch2
            vect1[1] = A[i - 1, j] + dele
            vect1[2] = A[i, j - 1] + dele
            indminv1 = int(np.argmin(vect1)) + 1
            if indminv1 == 1:
                i -= 1
                j -= 1
            elif indminv1 == 2:
                i -= 1
            else:
                j -= 1

    beginning = j
    ending = indScore
    return beginning, ending, score, last_q, last_d, first_q, first_d


def dtwl(q, d, band_width):
    """Local dynamic time warping distance between two time series of the same
    length, restricted to a diagonal band, with free ending within the band.

    Returns a large value (1000) if the series are too short for the band
    (the original code would fail in that case).
    """
    m = len(q)
    if m < 2 * band_width + 1:
        return 1000.0
    qq, dd = _framed(q), _framed(d)
    # matrix large enough for all the cells written by the original code
    # (cells that are never written are zero, as in Matlab)
    A = np.zeros((m + 1, m + band_width + 2))

    # initialization
    A[1, 1:band_width + 2] = np.abs(qq[1] - dd[1:band_width + 2])
    A[2:band_width + 2, 1] = np.abs(dd[1] - qq[2:band_width + 2])

    for j in range(1, m - band_width):
        A[j + band_width + 1, j] = 100000
    for i in range(1, m - band_width):
        A[i, i + band_width + 1] = 100000

    # dynamic programming
    for i in range(2, band_width + 2):
        for j in range(2, i + band_width + 1):
            A[i, j] = min(A[i - 1, j - 1], A[i - 1, j], A[i, j - 1]) + abs(qq[i] - dd[j])

    for i in range(band_width + 2, m + 1):
        for j in range(max(1, i - band_width), min(m, i + band_width) + 1):
            A[i, j] = min(A[i - 1, j - 1], A[i - 1, j], A[i, j - 1]) + abs(qq[i] - dd[j])

    score1 = np.min(A[m, m - band_width:m + 1]) * 100 / m
    score2 = np.min(A[m - band_width:m + 1, m]) * 100 / m
    return min(score1, score2)


def tails(t_back, t_forward, first, last, fbd, norm_factor, filename):
    """Add to the candidate's pitch time series the notes of the database
    element that precede and follow the matching fragment, to cover the
    portions of the query outside the match (t_back and t_forward, tens of ms).
    """
    # read melody information as onset time, duration and MIDI pitch
    infomidi = read_infomidi(filename)
    m = infomidi.shape[0]
    infomidi[:, 0:2] = infomidi[:, 0:2] * norm_factor
    # 1-based row access
    ons_s = _framed(infomidi[:, 0])
    dur_s = _framed(infomidi[:, 1])
    note = _framed(infomidi[:, 2])

    t_bk = t_back / 100       # seconds
    t_fw = t_forward / 100    # seconds

    t_back = int(matlab_round(t_back))
    t_forward = int(matlab_round(t_forward))

    tbeg = ons_s[first]
    tend = ons_s[last] + dur_s[last]

    # backward portion is built
    t = tbeg - t_bk
    i = first
    while t < ons_s[i] and i > 1:
        i -= 1

    ons = matlab_round(ons_s * 100).astype(int)
    f_at = np.zeros(0)
    for j in range(i, first):
        f_at = _assign(f_at, ons[j] - ons[i] + 1, ons[j + 1] - ons[i], note[j])

    if len(f_at) > 0:
        t_back = min(t_back, len(f_at))
        f_at = f_at[len(f_at) - t_back:]

    # forward portion is built
    t = tend + t_fw
    i = last
    while t > ons_s[i + 1] and i + 1 < m:
        i += 1

    f_ad = np.zeros(0)
    for j in range(last, i + 1):
        f_ad = _assign(f_ad, ons[j] - ons[last] + 1, ons[j + 1] - ons[last], note[j])
    n_aux = ons[last + 1] - int(matlab_round(tend * 100))
    aux = np.full(max(n_aux, 0), note[last])
    f_ad = np.concatenate([aux, f_ad])
    f_ad = f_ad[:max(min(t_forward, len(f_ad)), 0)]

    return np.concatenate([f_at, fbd, f_ad])
