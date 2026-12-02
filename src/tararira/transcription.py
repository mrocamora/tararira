"""Transcription of a monophonic audio signal into notes (pitch, onset, duration).

Python port of the Matlab implementation (``transcription.m``).

From:
    "Tararira: Query by singing system", Ernesto López, Martín Rocamora.
    Music Information Retrieval Evaluation eXchange (MIREX), 2006.

The algorithm is tailored to singing voice transcription. It involves pitch
estimation (using an algorithm based on the difference function, adapted from
YIN) and note onset detection (using energy envelopes from different frequency
bands). This information is then combined in a two step process to obtain a
transcription to notes. Firstly, strong events given by the segmentation
algorithm are considered genuine note onsets and note offsets are identified
when there is a new note onset or when the f0 contour is zero for a certain
minimum duration. Secondly, missing notes are found by considering significant
pitch changes and weak events provided by the segmentation algorithm. Finally,
frequency values are quantized to pitch values from an equal-tempered scale
(A4 = 440 Hz) using the most frequent deviation between the performance and
the scale.

Time convention
---------------
Note onsets and offsets are frame numbers of the f0 contour, which has one
value every 10 ms, the first one at 10 ms. Frame number ``n`` is therefore the
time ``n`` in tens of milliseconds, exactly as in the Matlab code (1-based).
Inside the note-processing functions the f0 contour is stored with a leading
dummy element (``f[n]`` is the f0 value at frame ``n``), so that frame numbers
can be used directly as indices and the original logic is kept unchanged.

Examples
--------
>>> import soundfile as sf
>>> y, fs = sf.read('audiofile.wav')
>>> infomidi, f0log = transcription(y, fs, verbose=2)
"""

from pathlib import Path

import numpy as np
from scipy import signal

from .pitch import pitch, matlab_resample
from .onsets import onsets


def transcription(y, fs, verbose=0, synth_dir=None):
    """Transcription of a monophonic audio signal into notes.

    Parameters
    ----------
    y : array_like
        Audio samples (mono; multichannel input is averaged to mono).
    fs : float
        Sampling rate (Hz).
    verbose : int
        Verbosity (0: none, 1: text messages, 2: plots and synthesis).
    synth_dir : str or Path, optional
        If given (and verbose > 1), the transcription is synthesized with
        sinusoids and written to this folder: output_free_pitch.wav,
        mixed_free_pitch.wav and output_midi_pitch.wav.

    Returns
    -------
    infomidi : ndarray, shape (K, 3)
        Notes information, one row per note:
        column 0 - onsets  (in tens of milliseconds)
        column 1 - offsets (in tens of milliseconds)
        column 2 - pitch   (as MIDI numbers)
    f0log : ndarray
        Pitch contour as MIDI numbers with decimals (unvoiced frames are set
        to 55 Hz, i.e. MIDI 33).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim > 1:
        y = y.mean(axis=1)

    # maximum sampling frequency (higher values can turn the filters unstable)
    fs_max = 8000
    Q = int(np.floor(fs / fs_max))
    # resample if necessary
    if Q > 1:
        fs = fs / Q
        print(f'Warning: resampling input audio signal. New fs = {fs:g} Hz')
        y = matlab_resample(y, 1, Q)

    # ------------------------------------------------------
    #       F U N D A M E N T A L   F R E Q U E N C Y
    # ------------------------------------------------------
    wintime = 0.0265  # seconds
    hoptime = 0.010   # seconds

    f0, tf0 = pitch(y, fs, wintime, hoptime, verbose)

    # ------------------------------------------------------
    #  O N S E T S   F R O M   F R E Q U E N C Y   B A N D S
    # ------------------------------------------------------
    tons_strong, tons_weak, _, _ = onsets(y, fs, verbose)

    # temporal values of onsets in tens of milliseconds
    tons_strong = matlab_round(tons_strong / 10).astype(int)
    tons_weak = matlab_round(tons_weak / 10).astype(int)

    # tiny time correction for weak onsets (2 tens of milliseconds)
    tons_weak = tons_weak - 2

    # ------------------------------------------------------
    #   G L O B A L   A M P L I T U D E   E N V E L O P E
    # ------------------------------------------------------
    # decimation factor
    D = int(np.floor(fs / 100))
    # threshold on the envelope (percentage of the mean)
    th_env = 0.3
    # signal envelope computation
    env = envelope(y, D, fs)
    # threshold based on the envelope's mean value
    u = th_env * np.mean(env)
    aux = np.zeros(len(f0))
    n = min(len(env), len(f0))
    aux[:n] = env[:n] > u
    # thresholded f0 contour to avoid low energy portions
    f0 = f0 * aux

    # ------------------------------------------------------
    #  B A S I C   N O T E   O N S E T S   &   O F F S E T S
    # ------------------------------------------------------
    # initial note onsets and offsets determination from f0 contour and segmentation

    if verbose > 0:
        print('transcription to notes ...')

    # the following values define a window within a note onset is looked for
    # when there is a change in f0 contour from zero to a non-zero value
    tolpre = 2       # backward tolerance window length
    tolpost = 15     # forward  tolerance window length
    # minimum duration of a non-zero pitch contour fragment to create an onset
    durmin1 = 3
    # frequency deviation tolerance from which an offset is created
    tolfrec = 0.04
    # minimum duration of a zero pitch contour fragment to create an offset
    duroff = 8

    # onsets and offsets determination from f0 contour and strong onsets
    ons, offs, f0seg = onsoff(tons_strong, f0, tolpre, tolpost, durmin1, tolfrec, duroff)

    # ------------------------------------------------------
    #    N E W   N O T E   O N S E T S   &   O F F S E T S
    # ------------------------------------------------------
    # addition of new notes from pitch contour changes and weak onsets

    # pitch change associated to a weak onset in order to be validated
    semitone = 0.03
    # minimum duration of a new note
    durmin2 = 7
    # tolerance on the deviation of the pitch contour within the new note
    toldesv = 0.15
    # maximum length of the analysis interval before and after the weak onset
    maxinter = 30

    # addition of new onsets considering weak onsets (segmentation with a low threshold)
    if tons_weak.size > 0:
        ons, offs = onsoff2(ons, offs, tons_weak, f0seg, semitone, durmin2, toldesv, maxinter)

    # ------------------------------------------------------
    # note onsets are adjusted to match changes in f0 from zero to non-zero
    # threshold on the derivative of the f0 contour to identify a transition
    th_der = 0.01
    # the following values define a window within the note onset can be moved
    pos = 3    # forward  length
    pre = 10   # backward length

    # note onsets location moved to f0 transitions from zero to non-zero
    ons, offs = move_ons(ons, offs, f0seg, th_der, pos, pre)

    # ------------------------------------------------------
    # too short notes that arise in previous steps are merged
    # threshold on minimum note duration
    th_min_dur = 5
    ons, offs = remove_notes(ons, offs, th_min_dur, f0seg)

    # ------------------------------------------------------
    # new notes are added from evident pitch changes
    # minimum duration of a new note
    durmin3 = 15
    # minimum time interval in which the pitch contour has to remain stable
    testable = 12  # (within a 1% band from the assigned pitch value)
    # tolerance on the deviation of the f0 contour to be divided (bigger = more restrictive)
    tolf01 = 0.03
    # tolerance threshold on the stability of a pitch contour (smaller = more stable)
    tolf02 = 0.01

    # addition of new notes from evident pitch changes (until no new note is added)
    addit = True
    while addit:
        ons, offs, longs, addit = new_notes_pitch(ons, offs, f0seg, durmin3, testable,
                                                  tolf01, tolf02)

    # ------------------------------------------------------
    #           P I T C H   Q U A N T I Z A T I O N
    # ------------------------------------------------------
    if verbose > 0:
        print('pitch quantization ...')

    # set pitch value to each note as median of f0 contour
    f = _framed(f0seg)
    f0nota = np.array([np.median(f[on:off + 1]) for on, off in zip(ons, offs)])

    # quantize pitch values to equal-tempered scale
    f0midi = equal_tempered_scale(f0nota)

    # transcription result:
    # + onset and offset (tens of milliseconds)
    # + pitch as MIDI number
    infomidi = np.column_stack([ons, offs, f0midi])

    # pitch contour as MIDI numbers with decimals
    f0seg_log = np.where(f0seg == 0, 55.0, f0seg)
    f0log = 69 + 12 * np.log2(f0seg_log / 440)

    # ------------------------------------------------------
    #             S O U N D   S Y N T H E S I S
    # ------------------------------------------------------
    if verbose > 1 and synth_dir is not None and len(ons) > 0:
        import soundfile as sf
        synth_dir = Path(synth_dir)

        # audio synthesis with sinusoids before pitch quantization
        ysint = audio_synthesis(ons, offs, f0nota, fs)
        sf.write(synth_dir / 'output_free_pitch.wav', np.clip(ysint, -1, 1), int(fs))

        # audio mix of the original signal and transcription synthesis
        ysint_mix = np.zeros(len(y))
        n = min(len(y), len(ysint))
        ysint_mix[:n] = (np.max(y) / np.max(ysint)) * ysint[:n]
        juntas = (y + ysint_mix) / 2
        sf.write(synth_dir / 'mixed_free_pitch.wav', np.clip(juntas, -1, 1), int(fs))

        # audio synthesis with sinusoids using equal-tempered pitches
        noteMidiHz = 440 * 2 ** ((f0midi - 69) / 12)
        ymidi = audio_synthesis(ons, offs, noteMidiHz, fs)
        sf.write(synth_dir / 'output_midi_pitch.wav', np.clip(ymidi, -1, 1), int(fs))

    # ------------------------------------------------------
    #      P L O T S   O F   T R A N S C R I P T I O N
    # ------------------------------------------------------
    if verbose > 1:
        plot_transcription(y, fs, tf0, f0log, ons, offs, f0midi)

    return infomidi, f0log


# -----------------------------------
#   Additional functions
# -----------------------------------

def matlab_round(x):
    """Round half away from zero, as Matlab's round (numpy rounds half to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _framed(x):
    """Copy of x with a leading dummy element, so that frame n is x[n]."""
    return np.concatenate([[0.0], np.asarray(x, dtype=float)])


def envelope(y, D, fs):
    """Signal's amplitude envelope (rectification, low-pass filter, decimation)."""
    # rectification
    yrect = np.abs(y)
    # low-pass filter
    b, a = signal.butter(6, 40 / (fs / 2))
    x = signal.lfilter(b, a, yrect)
    # decimation (Matlab: x(1:D:X-D+1))
    X = len(x)
    return x[0:X - D + 1:D]


def onsoff(tons, f0seg, tolpre, tolpost, durmin, tolfrec, duroff):
    """Initial note onsets and offsets from the f0 contour and the strong onsets.

    A note starts where the f0 contour becomes non-zero (for at least durmin
    frames). If a strong onset lies within a window around that point, zero
    values of the contour up to the onset are filled. The note offset is found
    by ``busco_offset``.

    Parameters
    ----------
    tons : ndarray of int
        Strong onsets (frame numbers).
    f0seg : ndarray
        f0 contour (one value per frame).
    tolpre, tolpost : int
        Backward and forward tolerance window (frames) to look for onsets.
    durmin : int
        Minimum duration of a non-zero contour fragment to create an onset.
    tolfrec : float
        Relative frequency deviation tolerance from which an offset is created.
    duroff : int
        Minimum duration of a zero contour fragment to create an offset.

    Returns
    -------
    ons, offs : list of int
        Note onsets and offsets (frame numbers).
    f0seg : ndarray
        f0 contour with gaps filled within notes.
    """
    F = len(f0seg)

    # zero padding of durmin values at the end of f0seg (and leading dummy)
    f = np.concatenate([[0.0], f0seg, np.zeros(durmin)])

    # onset detection function: 1 at frames with a strong onset
    # (Matlab grows the array if an onset is beyond the end of the contour)
    O = max([F] + [int(t) for t in tons])
    onsdect = np.zeros(O + 1, dtype=int)
    onsdect[np.asarray(tons, dtype=int)] = 1
    onsdect[0] = 0

    ons = []
    offs = []

    i = 1
    while i < F:
        # advance while f0 = 0
        while f[i] == 0 and i < F:
            i += 1

        if i < F:
            # check that the duration is longer than durmin (30 ms)
            if np.min(f[i:i + durmin + 1]) != 0:

                # look for onsets within a window around the first value of
                # f0 ~= 0 (i-tolpre:i+tol); the window start is clipped to the
                # first frame (the Matlab code would fail there)
                tol = min(F - i, tolpost)
                start = max(i - tolpre, 1)
                s = np.sum(onsdect[start:i + tol + 1])

                # the note is added at the first value of f0 ~= 0
                ons.append(i)
                if s != 0:
                    # look for the first onset in the window
                    j = start
                    while onsdect[j] != 1:
                        j += 1
                    if j > i:
                        # fill zero values of f0seg up to the onset
                        if np.min(f[i:j + 1]) == 0:
                            i += 1
                            while i <= j:
                                if f[i] == 0:
                                    f[i] = f[i - 1]
                                i += 1
                        i = j

                # look for the offset (in both cases)
                off, f = busco_offset(i, f, onsdect, tolfrec, duroff)
                offs.append(off)
                i = off
            else:
                i += 1

    # removal of the dummy and the durmin zeros added at the end of f0seg
    return ons, offs, f[1:F + 1]


def busco_offset(ons, f0, onsdect, tolfrec, duroff):
    """Look for the offset of the note that starts at frame ``ons``.

    The offset is set at a new onset, at the end of the contour, or where the
    contour falls to zero for at least ``duroff`` frames. Short zero gaps are
    filled if the contour comes back to a close frequency (or its octave).

    ``f0`` and ``onsdect`` are framed arrays (leading dummy element).
    Returns the offset frame and the (possibly filled) contour.
    """
    f0out = f0.copy()
    O = len(onsdect) - 1

    j = ons + 1
    offset = False

    # correction for an onset at the end
    if j == O:
        j = O - 1

    off = j + 1

    while not offset:

        # if a new onset is found or the end of the contour is reached,
        # an offset is set
        if j == O - 1 or onsdect[j] == 1:
            offset = True
            off = j
        else:
            # otherwise check if the frequency falls to zero:
            # if so, it is taken as an offset candidate
            if f0[j] == 0:
                candoff = j - 1
                fref = f0out[j - 1]
                cont = 0

                # while there is no new onset, the duration of the zero
                # fragment is shorter than duroff and the frequency is zero
                while onsdect[j] != 1 and cont < duroff and f0[j] == 0 and j < O:
                    j += 1
                    cont += 1

                if cont >= duroff:
                    offset = True
                    off = candoff
                elif onsdect[j] == 1:
                    offset = True
                    off = candoff
                elif f0[j] != 0:
                    diffrec = abs(f0[j] - fref)
                    # check if the frequency is close to the reference or its octave
                    if diffrec < tolfrec * fref or abs(diffrec - fref) < tolfrec * fref:
                        f0out[candoff + 1:j] = fref
                        if abs(diffrec - fref) < tolfrec * fref:
                            f0out[j] = fref
                        j += 1
                    else:
                        offset = True
                        off = candoff
                else:
                    offset = True
                    off = candoff
            else:
                j += 1

    return off, f0out


def onsoff2(ons, offs, tons_weak, f0seg, semitone, durmin2, toldesv, maxinter):
    """Addition of new onsets from weak onsets that show a pitch change."""
    tons_weak = np.asarray(tons_weak)
    f = _framed(f0seg)
    onsnuevos = []
    offsnuevos = []

    for on, off in zip(ons, offs):
        hayons = (tons_weak > on) & (tons_weak < off)
        if np.sum(hayons) > 0:
            onsn, offsn = nuevas_notas(on, off, tons_weak, hayons, f[on:off + 1],
                                       semitone, durmin2, toldesv, maxinter)
            onsnuevos.extend(onsn)
            offsnuevos.extend(offsn)
        else:
            onsnuevos.append(on)
            offsnuevos.append(off)

    return onsnuevos, offsnuevos


def nuevas_notas(on, off, tons_weak, hayons, f0, semitone, durmin, toldesv, maxinter):
    """Split the note [on, off] at the weak onsets within it that show a
    significant and stable pitch change.

    ``f0`` is the contour of the note, f0[0] being the value at frame ``on``.
    """
    # candidates: the first contiguous run of weak onsets within the note
    N = len(hayons)
    j = 0
    while not hayons[j] and j < N - 1:
        j += 1
    k = j
    while hayons[k] and k < N - 1:
        k += 1
    if k == N - 1 and hayons[k]:
        k += 1

    rango = [on] + [int(t) for t in tons_weak[j:k]] + [off]
    Tr = len(rango)

    onsn = [on]
    offsn = []

    for i in range(1, Tr - 1):
        interpre = min(maxinter, rango[i] - rango[i - 1])
        interpos = min(maxinter, rango[i + 1] - rango[i])
        # (f0 index of frame n is n - on)
        alturapre = np.median(f0[rango[i] - interpre - on:rango[i] - on + 1])
        alturapos = np.median(f0[rango[i] - on:rango[i] + interpos - on + 1])

        sdpre = _std(f0[rango[i - 1] - on:rango[i] - on + 1])
        sdpos = _std(f0[rango[i] - on:rango[i + 1] - on + 1])

        if (abs(alturapre - alturapos) > semitone * alturapre
                and rango[i + 1] - rango[i] > durmin
                and sdpre < toldesv * alturapre
                and sdpos < toldesv * alturapos):
            onsn.append(rango[i])
            offsn.append(rango[i])

    offsn.append(off)
    return onsn, offsn


def _median(x):
    """Median that returns NaN for an empty segment (as Matlab) without warnings."""
    return float(np.median(x)) if len(x) else np.nan


def _std(x):
    """Sample standard deviation (N-1), 0 for a single value, as Matlab's std."""
    return 0.0 if len(x) < 2 else float(np.std(x, ddof=1))


def move_ons(ons, offs, f0seg, th_der, pos, pre):
    """Move note onsets to the nearby largest change of the f0 contour."""
    ons = list(ons)
    offs = list(offs)
    F = len(f0seg)
    f = _framed(f0seg)
    derf0 = _framed(np.abs(np.concatenate([[0.0], np.diff(f0seg)])))
    umbral = f * th_der

    for i in range(len(ons)):
        m1 = max(ons[i] - pre, 1)
        m2 = min(ons[i] + pos, F)
        dif = derf0[m1:m2 + 1] - umbral[m1:m2 + 1]
        k = int(np.argmax(dif)) + 1
        m = dif[k - 1]
        # (the frame before the first one is taken as zero)
        if m > 0 and f[ons[i] - 1] != 0:
            # note: the new position is computed relative to ons - pre, as in
            # the original code, even when the window start was clipped
            if i > 0 and offs[i - 1] == ons[i]:
                offs[i - 1] = ons[i] - pre + k - 1
            ons[i] = ons[i] - pre + k - 1

    return ons, offs


def remove_notes(ons, offs, threshold, f0seg):
    """Merge notes shorter than ``threshold`` frames with an adjacent note
    (the one with closer pitch, if contiguous on both sides)."""
    ons = list(ons)
    offs = list(offs)
    L = len(ons)
    if L < 2:
        # (the Matlab code fails or duplicates the note in this case)
        return ons, offs
    f = _framed(f0seg)

    onsnue = []
    offsnue = []

    if offs[0] - ons[0] < threshold and offs[0] == ons[1]:
        ons[1] = ons[0]
    else:
        onsnue.append(ons[0])
        offsnue.append(offs[0])

    for i in range(1, L - 1):
        notapre = False
        notapos = False
        if offs[i] - ons[i] < threshold:
            if offs[i - 1] == ons[i]:
                alturapre = _median(f[ons[i - 1]:offs[i - 1] + 1])
                notapre = True
            if offs[i] == ons[i + 1]:
                alturapos = _median(f[ons[i + 1]:offs[i + 1] + 1])
                notapos = True
            altura = _median(f[ons[i]:offs[i] + 1])

            if notapre and notapos:
                if abs(altura - alturapre) < abs(altura - alturapos):
                    offsnue[-1] = offs[i]
                else:
                    ons[i + 1] = ons[i]
            elif notapre:
                offsnue[-1] = offs[i]
            elif notapos:
                ons[i + 1] = ons[i]
        else:
            onsnue.append(ons[i])
            offsnue.append(offs[i])

    if offs[L - 1] - ons[L - 1] < threshold and offs[L - 2] == ons[L - 1]:
        offsnue[-1] = offs[L - 1]
    else:
        onsnue.append(ons[L - 1])
        offsnue.append(offs[L - 1])

    return onsnue, offsnue


def new_notes_pitch(ons, offs, f0, durmin, testable, tolf01, tolf02):
    """Addition of new notes from evident pitch changes within long notes.

    Returns the new onsets and offsets, the number of deviating points of each
    long note, and whether a note was added.
    """
    f = _framed(f0)
    K = len(ons)

    # pitch of each note (an odd number of values is used for the median)
    f0nota = np.zeros(K)
    for i in range(K):
        seg = f[ons[i]:offs[i] + 1]
        if (offs[i] - ons[i] + 1) % 2 != 0:
            f0nota[i] = np.median(seg)
        else:
            f0nota[i] = np.median(np.concatenate([seg, [f[offs[i]]]]))

    onsnue = []
    offsnue = []
    longs = []
    agrega = False

    for i in range(K):
        onsnue.append(ons[i])
        durnota = offs[i] - ons[i]
        if durnota > 2 * durmin:
            # desv and aux are indexed from 1 (desv[1] is the value at ons[i])
            desv = _framed(np.abs(f[ons[i]:offs[i] + 1] - f0nota[i]))
            aux = (desv > tolf01 * f0nota[i]).astype(int)
            long_ = int(np.sum(aux[1:]))
            longs.append(long_)
            # check if the note can be split
            if long_ > durmin:
                # look for the beginning
                j = 1
                agrego = False
                while j < durnota - durmin and not agrego:
                    while aux[j] == 0 and j < durnota - durmin:
                        j += 1
                    # j can be the beginning
                    comienzo = j
                    while aux[j] == 1 and j < durnota:
                        j += 1
                    fin = j if j == durnota else j - 1
                    # check if it is a note
                    dur = fin - comienzo
                    if dur > durmin:
                        f0rel = np.median(desv[comienzo:fin + 1])
                        # number of points close to f0rel
                        cont = int(np.sum(np.abs(desv[comienzo:fin + 1] - f0rel)
                                          < tolf02 * f0nota[i]))
                        # if it remains stable for testable frames it is a note
                        if cont > testable or (f0rel > 0.12 * f0nota[i] and cont > testable / 4):
                            if comienzo < durmin and fin < durnota - durmin:
                                onsnuevo = ons[i] + fin
                                onsnue.append(onsnuevo)
                                offsnue.append(onsnuevo)
                                agrego = True
                                agrega = True
                            elif comienzo > durmin:
                                onsnuevo = ons[i] + comienzo - 1
                                onsnue.append(onsnuevo)
                                offsnue.append(onsnuevo)
                                agrego = True
                                agrega = True
        offsnue.append(offs[i])

    return onsnue, offsnue, longs, agrega


def equal_tempered_scale(f0nota):
    """Quantize pitch values to the equal-tempered scale (A4 = 440 Hz), using the
    most frequent deviation between the performance and the scale.

    Each note votes for two adjacent deviation intervals of 0.1 semitones
    (the interval of its deviation and the next one); the deviation used for
    quantization is the mean deviation of the most voted interval.
    """
    f0nota = np.asarray(f0nota, dtype=float)
    with np.errstate(divide='ignore'):
        f0midi = 69 + 12 * np.log2(f0nota / 440)

    # (notes with zero pitch would make the Matlab code fail; they are
    # left out of the deviation histogram)
    valid = np.isfinite(f0midi)
    desvs = np.trunc(1000 * np.mod(f0midi[valid], 1)) / 1000
    intervalo = np.floor(10 * desvs).astype(int)

    # bins 1..10 as in the original (index 0 unused)
    cont = np.zeros(11)
    sumdesvs = np.zeros(11)

    for d, iv in zip(desvs, intervalo):
        if iv != 0:
            cont[iv] += 1
            sumdesvs[iv] += d
        else:
            cont[10] += 1
            sumdesvs[10] += 1 - d
        cont[iv + 1] += 1
        sumdesvs[iv + 1] += d

    inter = int(np.argmax(cont[1:])) + 1
    desviacion = sumdesvs[inter] / cont[inter] if cont[inter] > 0 else 0.0

    semitones = f0midi - 69  # 12*log2(f0nota/440)
    if desviacion < 0.5:
        notas = 69 + matlab_round(semitones - desviacion)
    else:
        notas = 69 + matlab_round(semitones + 1 - desviacion)
    return notas


def audio_synthesis(ons, offs, f0nota, fs):
    """Synthesis of the notes as sinusoids with a smooth amplitude envelope."""
    T = 10
    amp = 0.3
    fsms = int(np.floor(fs / 100))

    long_ = T * fsms
    half = long_ // 2
    # Matlab's hanning (without the zero end points)
    hn = signal.windows.hann(long_ + 2, sym=True)[1:-1]
    hnizq = hn[:half]
    hnder = hn[half:2 * half]

    ysint = np.zeros(offs[-1] * fsms)

    for on, off, f0 in zip(ons, offs, f0nota):
        n = (off - on) * fsms
        if off - on > T:
            env = np.ones(n)
            env[:half] = hnizq
            env[n - half:] = hnder
        else:
            M = n // 2
            env = np.ones(n)
            env[:M] = hnizq[:M]
            env[M:2 * M] = hnder[half - M:half]
        t = np.arange(1, n + 1)
        tono = amp * np.sin(f0 * t * 2 * np.pi / fs)
        ysint[on * fsms:off * fsms] = env * tono

    return ysint


def plot_transcription(y, fs, tf0, f0log, ons, offs, f0midi):
    """Plot the waveform, the pitch contour and the transcribed notes."""
    import matplotlib.pyplot as plt

    t_wave = np.arange(len(y)) / fs
    tmax = min(tf0[-1], t_wave[-1])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [1, 3]})
    ax1.plot(t_wave, y, 'k', linewidth=0.5)
    ax1.set_xlim(tf0[0], tmax)
    ax1.set_yticks([])
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Transcription: pitch contour and notes')

    for on, off, note in zip(ons, offs, f0midi):
        ax2.plot([on / 100, off / 100], [note, note], color=(0.5, 0.5, 1),
                 linewidth=10, solid_capstyle='butt')
    kt = tf0 <= tmax
    ax2.plot(tf0[kt], f0log[kt], 'r', linewidth=2)
    ax2.grid(True)
    if len(f0midi):
        ax2.set_ylim(np.min(f0midi) - 5, np.max(f0midi) + 5)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('MIDI note')
    fig.tight_layout()
    return fig
