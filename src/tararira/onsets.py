"""Note onset detection based on energy envelopes from different frequency bands.

Python port of the Matlab implementation (``onsets.m``).

From:
    "Tararira: Query by singing system", Ernesto López, Martín Rocamora.
    Music Information Retrieval Evaluation eXchange (MIREX), 2006.

The technique is based on:
    "Sound onset detection by applying psychoacoustic knowledge", A. P. Klapuri,
    Proc. of the IEEE International Conference on Acoustics, Speech and Signal
    Processing (ICASSP), 1999.

Onset positions are handled internally as envelope frame indices with the same
values as in the Matlab code (one frame = D samples, i.e. 10 ms at 8 kHz), so
that the output times are identical. Time windows (50, 100 and 200 ms) are
expressed in frames assuming a frame rate of 100 Hz, as in the original.

Examples
--------
>>> import soundfile as sf
>>> y, fs = sf.read('audiofile.wav')
>>> tons_strong, tons_weak, weight_strong, weight_weak = onsets(y, fs, verbose=2)
"""

import numpy as np
from scipy import signal

from .pitch import matlab_resample


def onsets(y, fs, verbose=0):
    """Note onset detection.

    Parameters
    ----------
    y : array_like
        Audio samples (mono; multichannel input is averaged to mono).
    fs : float
        Sampling rate (Hz).
    verbose : int
        Verbosity (0: none, 1: text messages, 2: plots).

    Returns
    -------
    tons_strong : ndarray
        Time value of strong onset candidates (ms).
    tons_weak : ndarray
        Time value of weak onset candidates (ms).
    weight_strong : ndarray
        Weight value of strong onset candidates.
    weight_weak : ndarray
        Weight value of weak onset candidates.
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

    # --- parameters --- #

    # decimation factor to compute amplitude envelopes
    D = 80
    # length of the half Hanning window (ms)
    H = 100
    # gamma value for the mu-law
    gama = 100
    # threshold on the derivative of the log-amplitude envelopes
    th_onsets = 0.04
    # threshold to decide if an onset is strong
    th_onsets_strong = 0.07
    # threshold to decide if an onset is weak
    th_onsets_weak = 0.015

    # amplitude normalization of waveform (by the maximum, as in the original)
    val_max = 0.9
    y = y * val_max / np.max(y)

    # split the signal into different frequency bands (6 bands)
    if verbose > 0:
        print('computing different frequency bands ...')
    bands = filter_bank(y, fs)

    if verbose > 0:
        print('computing energy envelopes ...')
    # bands rectified
    bands_rect = np.abs(bands)

    # decimation to produce amplitude envelopes
    envelopes = decimation(bands_rect, D, fs)

    # convolution with a half Hanning window (length H ms), keeping the first
    # L samples (equivalent to conv(win, env)(1:L))
    n = int(np.floor(2 * H * fs / (D * 1000)))
    win2 = signal.windows.hann(n, sym=True)
    win = win2[n // 2:]
    envelopes_hann = signal.lfilter(win, 1.0, envelopes, axis=0)

    # log-amplitude envelopes using mu-law
    envelopes_log = np.log(1 + gama * envelopes_hann) / np.log(1 + gama)

    # derivative of the log-amplitude envelopes
    # peaks of these functions are considered onset candidates
    derivatives_log = np.diff(envelopes_log, axis=0)

    # derivative of the amplitude envelopes
    # onset weights are obtained from these functions
    derivatives = np.diff(envelopes_hann, axis=0)

    if verbose > 0:
        print('detecting onsets ...')
    pos_all = []
    val_all = []
    for b in range(bands.shape[1]):
        # onset candidates: peak detection in the amplitude envelopes
        # (temporal position and weight value)
        pos_b, val_b = peak_detection(derivatives_log[:, b], derivatives[:, b], th_onsets)
        # rejection of candidates using a dynamic threshold from previous candidate
        pos_b, val_b = dynamic_threshold_forward(pos_b, val_b)
        pos_all.append(pos_b)
        val_all.append(val_b)

    # combine onsets from all frequency bands
    pos = np.concatenate(pos_all)
    val = np.concatenate(val_all)
    k = np.argsort(pos, kind='stable')
    pos = pos[k]
    val = val[k]

    # combination of onset candidates within 50 ms
    onset, weight = merge_close_onsets(pos, val)

    # divide onsets between strong and weak using thresholds on weights
    strong = weight > th_onsets_strong
    weak = ~strong & (weight > th_onsets_weak)
    onset_strong, weight_strong = onset[strong], weight[strong]
    onset_weak, weight_weak = onset[weak], weight[weak]

    # rejection of candidates using a dynamic threshold from previous candidate
    onset_strong, weight_strong = dynamic_threshold_forward(onset_strong, weight_strong)
    # rejection of candidates using a dynamic threshold from next candidate
    onset_strong, weight_strong = dynamic_threshold_backward(onset_strong, weight_strong)

    # temporal value of strong onsets (ms)
    tons_strong = onset_strong * (D / fs) * 1000
    # temporal value of weak onsets (ms)
    tons_weak = onset_weak * (D / fs) * 1000

    # ignore weak onsets that are closer than 200 ms to a strong onset
    # (if there are no strong onsets, all weak onsets are discarded, as in the
    # original code)
    if tons_strong.size > 0 and tons_weak.size > 0:
        m = np.min(np.abs(tons_strong[None, :] - tons_weak[:, None]), axis=1)
        keep = m > 200  # (ms)
    else:
        keep = np.zeros(tons_weak.size, dtype=bool)
    tons_weak = tons_weak[keep]
    weight_weak = weight_weak[keep]

    # ------------ plots ------------
    if verbose > 1:
        plot_onsets(y, fs, tons_strong, tons_weak)

    return tons_strong, tons_weak, weight_strong, weight_weak


# -----------------------------------
#   Additional functions
# -----------------------------------

def filter_bank(y, fs):
    """Filterbank to split the signal into 6 frequency bands (octave bands).

    Returns the filtered signals, each one in a different column.
    """
    nyq = fs / 2
    specs = [(127 / nyq, 'lowpass'),
             ([127 / nyq, 254 / nyq], 'bandpass'),
             ([254 / nyq, 508 / nyq], 'bandpass'),
             ([508 / nyq, 1016 / nyq], 'bandpass'),
             ([1016 / nyq, 2032 / nyq], 'bandpass'),
             (2032 / nyq, 'highpass')]
    bands = np.empty((len(y), len(specs)))
    for i, (wn, btype) in enumerate(specs):
        # Same Butterworth filters as the Matlab code (butter/filter), but as
        # second-order sections: in transfer function (b, a) form, the 12th
        # order 127-254 Hz bandpass loses precision (its poles are close to
        # z = 1) and its frequency response shows a small ripple
        sos = signal.butter(6, wn, btype=btype, output='sos')
        bands[:, i] = signal.sosfilt(sos, y)
    return bands


def decimation(bands, D, fs):
    """Low-pass filter and decimate each column of ``bands`` by a factor D."""
    # anti-aliasing filter
    bf, af = signal.butter(6, 0.8 * fs / (2 * D) / (fs / 2), btype='lowpass')
    out_filt = signal.lfilter(bf, af, bands, axis=0)
    # decimation
    return out_filt[::D, :]


def peak_detection(dl, d, th):
    """Peak detection in amplitude envelopes to identify note onset candidates.

    Onset candidates are detected by means of a threshold on the peaks of the
    derivative of the log-amplitude envelopes, and a weight is assigned to each
    candidate from the derivative of the amplitude envelopes.

    Parameters
    ----------
    dl : ndarray
        Derivative of the log-amplitude envelope.
    d : ndarray
        Derivative of the amplitude envelope.
    th : float
        Threshold on the derivative of the log-amplitude envelope.

    Returns
    -------
    pos : ndarray
        Position of the candidates (frame index, same values as in Matlab).
    val : ndarray
        Weight of the candidates.
    """
    N = len(dl)
    pos = []
    val = []

    # detection of peaks on the derivative of the log-amplitude envelope
    i = 1
    while i < N - 1:
        # if local maximum above threshold
        if dl[i - 1] < dl[i] and dl[i] > dl[i + 1] and dl[i] > th:
            # store position (Matlab 1-based index of the derivative)
            pos.append(i + 1)
            # set the weight value to the detected peak as the value of the
            # closest maximum of the derivative of the amplitude envelope
            while d[i + 1] > d[i] and i + 2 < N:
                i += 1
            val.append(d[i])
        i += 1

    pos = np.asarray(pos, dtype=float)
    val = np.asarray(val, dtype=float)

    # onset candidates within 50 ms are merged into a single candidate:
    # in each group only the one with the highest weight is kept
    P = len(pos)
    kill = []
    for i in range(P - 1):
        k = _group_forward(pos, i, 6)
        imax = int(np.argmax(val[i:i + k + 1]))
        kill.extend(j for j in range(i, i + k + 1) if j != i + imax)

    return killer(pos, val, kill)


def _group_forward(pos, i, width):
    """Number of candidates after pos[i] that are closer than ``width`` frames
    to pos[i] (the following candidates are scanned while they are close)."""
    P = len(pos)
    k = 0
    while i + 1 + k < P and pos[i + 1 + k] - pos[i] < width:
        k += 1
    return k


def _group_backward(pos, i, width):
    """Number of candidates before pos[i] that are closer than ``width``
    frames to pos[i] (the previous candidates are scanned while they are close)."""
    k = 0
    while i - 1 - k >= 0 and pos[i] - pos[i - 1 - k] < width:
        k += 1
    return k


def killer(pos, val, kill):
    """Remove the elements of ``pos`` and ``val`` whose index is in ``kill``."""
    keep = np.ones(len(pos), dtype=bool)
    keep[np.asarray(kill, dtype=int)] = False
    return pos[keep], val[keep]


def merge_close_onsets(pos, val):
    """Combination of onset candidates within 50 ms windows.

    The position of the resulting candidate is the median of the group, and its
    weight is the highest weight multiplied by the number of candidates in it.
    """
    L = len(pos)
    posr = []
    valr = []
    i = 0
    while i < L:
        k = i
        # extend the group while the candidates are within 6 frames of its start
        while i + 1 < L and pos[i + 1] - pos[k] < 6:
            i += 1
        posr.append(np.median(pos[k:i + 1]))
        valr.append((i - k + 1) * np.max(val[k:i + 1]))
        i += 1
    return np.asarray(posr, dtype=float), np.asarray(valr, dtype=float)


def dynamic_threshold_forward(pos, val):
    """Rejection of onset candidates whose weight is below a dynamic threshold
    that starts at the weight of the previous onset and reaches half that value
    at 200 ms."""
    fr = 100
    tdm = 200 / 1000 * fr

    kill = []
    for i in range(len(pos) - 1):
        k = _group_forward(pos, i, tdm)
        if k > 0:
            pend = -0.5 * val[i] / tdm
            for j in range(1, k + 1):
                umb = pend * (pos[i + j] - pos[i]) + val[i]
                if val[i + j] < umb:
                    kill.append(i + j)
    return killer(pos, val, kill)


def dynamic_threshold_backward(pos, val):
    """Rejection of onset candidates whose weight is below a dynamic threshold
    that starts at the weight of the next onset and reaches half that value
    at -100 ms."""
    fr = 100
    tdm = 100 / 1000 * fr

    kill = []
    for i in range(len(pos) - 1, 0, -1):
        k = _group_backward(pos, i, tdm)
        if k > 0:
            pend = -0.5 * val[i] / tdm
            for j in range(1, k + 1):
                umb = pend * (pos[i] - pos[i - j]) + val[i]
                if val[i - j] < umb:
                    kill.append(i - j)
    return killer(pos, val, kill)


def plot_onsets(y, fs, tons_strong, tons_weak):
    """Plot the waveform with the detected onsets."""
    import matplotlib.pyplot as plt

    t = np.arange(len(y)) / fs
    max_amp = np.max(np.abs(y))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(t, y, 'k', linewidth=0.5, label='waveform')
    ax.set_xlim(0, t[-1])
    if tons_strong.size:
        ax.stem(tons_strong / 1000, max_amp * np.ones(tons_strong.size),
                linefmt='r-', markerfmt='rv', basefmt=' ', label='onsets')
    if tons_weak.size:
        ax.stem(tons_weak / 1000, max_amp * np.ones(tons_weak.size),
                linefmt='b--', markerfmt='bv', basefmt=' ', label='weak onsets')
    ax.legend()
    ax.set_ylabel('Amplitude')
    ax.set_xlabel('Time (s)')
    ax.set_title('Onset detection based on energy envelopes from different frequency bands')
    fig.tight_layout()
    return fig
