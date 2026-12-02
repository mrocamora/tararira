"""Pitch tracking in monophonic audio.

Python port of the Matlab implementation (``pitch.m``).

From:
    "Tararira: Query by singing system", Ernesto López, Martín Rocamora.
    Music Information Retrieval Evaluation eXchange (MIREX), 2006.

The technique is based on:
    "YIN, a fundamental frequency estimator for speech and music",
    A. de Cheveigné and H. Kawahara, JASA, vol. 111, pp. 1917-1930, 2002.

Examples
--------
>>> import soundfile as sf
>>> y, fs = sf.read('audiofile.wav')
>>> f0s, t = pitch(y, fs)
>>> f0s, t = pitch(y, fs, wintime=0.0265, hoptime=0.010, verbose=2)
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal


def pitch(samples, sr, wintime=0.0265, hoptime=0.0100, verbose=0):
    """Fundamental frequency tracking in monophonic audio.

    Parameters
    ----------
    samples : array_like
        Audio samples (mono; multichannel input is averaged to mono).
    sr : float
        Sampling rate (Hz).
    wintime : float
        Window size (seconds).
    hoptime : float
        Hop size (seconds).
    verbose : int
        Verbosity (0: none, 1: text messages, 2: plots).

    Returns
    -------
    f0s : ndarray
        Fundamental frequency values (Hz), 0 for unvoiced frames.
    t : ndarray
        Time value for each f0 value (seconds).
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    # maximum sampling frequency (higher values can turn the filters unstable)
    sr_max = 8000
    Q = int(np.floor(sr / sr_max))
    # resample if necessary
    if Q > 1:
        sr = sr / Q
        print(f'Warning: resampling input audio signal. New fs = {sr:g} Hz')
        samples = matlab_resample(samples, 1, Q)

    # bandpass filter
    fcutinf = 50
    fcutsup = 500
    b, a = signal.butter(4, [fcutinf / (sr / 2), fcutsup / (sr / 2)], btype='bandpass')
    x = signal.lfilter(b, a, samples)

    # signal length
    T = len(x)
    # window length in samples
    N = int(np.floor(sr * wintime))
    # hop step in samples
    S = int(np.floor(sr * hoptime))
    # frames in signal
    M = int(np.floor(T / S))
    # minimum frequency considered
    fmin = 60
    # maximum delay allowed
    Lmax = int(np.floor((1 / fmin) * sr)) + 1

    # zero-padding at the end
    dim = T - S * M
    x = np.concatenate([x, np.zeros(max(N + Lmax - S - dim, 0))])

    # fundamental frequency of each frame
    f0s = np.zeros(M)
    # time value for each frame
    t = np.arange(1, M + 1) * hoptime

    if verbose > 0:
        print('computing fundamental frequency ...')

    for i in range(M):
        # signal frame
        tstart = i * S
        y = x[tstart:tstart + N + Lmax]
        # compute difference function
        d = diffsign(y, Lmax, N)
        # estimate fundamental frequency
        f0s[i] = fundamental(d, sr, Lmax)

    # post-processing the f0 contour
    if verbose > 0:
        print('post-processing the f0 contour ...')
    # median filter, considering k-p:k+p points
    p = 3
    # correct points above this threshold
    threshold = 0.1
    f0s = postpro(f0s, p, threshold)

    # ------------ plots ------------
    if verbose > 1:
        plot_pitch(samples, sr, f0s, t, N, S)

    return f0s, t


# -----------------------------------
#   Additional functions
# -----------------------------------

def matlab_resample(x, p, q, n=10, beta=5.0):
    """Rational resampling by p/q, replicating Matlab's ``resample(x, p, q)``.

    Matlab designs the antialiasing filter with ``firls`` and a Kaiser window
    (n = 10, beta = 5); the same filter is designed here and applied with
    ``scipy.signal.resample_poly``, which also compensates the filter delay.
    """
    pq = max(p, q)
    fc = 1 / 2 / pq
    L = 2 * n * pq + 1
    h = signal.firls(L, [0, 2 * fc, 2 * fc, 1], [1, 1, 0, 0]) * np.kaiser(L, beta)
    h = p * h / h.sum()
    return signal.resample_poly(x, p, q, window=h)


def diffsign(y, Lmax, N):
    """Normalized difference function (cumulative mean normalized, as in YIN).

    Parameters
    ----------
    y : ndarray
        Audio signal frame, len(y) = N + Lmax.
    Lmax : int
        Maximum delay allowed.
    N : int
        Window length in samples.

    Returns
    -------
    dnorm : ndarray, shape (Lmax,)
        Normalized difference function; dnorm[k] corresponds to delay k.
    """
    # difference function for delays 1 .. Lmax-1
    shifted = sliding_window_view(y[1:N + Lmax - 1], N)
    d = np.sum((y[:N] - shifted) ** 2, axis=1)
    # normalization by the cumulative mean (0/0 gives NaN, as in Matlab)
    with np.errstate(divide='ignore', invalid='ignore'):
        dn = d * np.arange(1, Lmax) / np.cumsum(d)
    dnorm = np.concatenate([[1.0], dn])
    # add a bias to favour shorter period candidates
    dnorm = dnorm + np.arange(1, Lmax + 1) * 0.0015
    return dnorm


def fundamental(d, fs, Lmax):
    """Estimate the fundamental frequency from the difference function minimum.

    Parameters
    ----------
    d : ndarray
        Difference function (d[k] corresponds to delay k).
    fs : float
        Sampling frequency of d.
    Lmax : int
        Maximum delay allowed.

    Returns
    -------
    f0 : float
        Fundamental frequency estimate (0 if unvoiced).
    """
    # difference function's minimum and corresponding index (NaNs ignored,
    # as Matlab's min does); k is the 1-based index used in the Matlab code
    k0 = int(np.nanargmin(d))
    m = d[k0]
    k = k0 + 1

    # voiced/unvoiced threshold:
    # tolerable aperiodicity and slope to favour shorter period candidates
    threshold = 0.17 + 0.0015 * k
    # if unvoiced f0 = 0
    if (m > threshold) or (k > Lmax - 3):
        return 0.0

    # find all local minimums below threshold (0-based indices 2 .. Lmax-3)
    c = d[2:Lmax - 2]
    is_min = (d[1:Lmax - 3] > c) & (d[3:Lmax - 1] > c) & (c < threshold)
    idx = np.flatnonzero(is_min) + 2
    if idx.size == 0:
        # (the Matlab code would fail here; treat the frame as unvoiced)
        return 0.0

    # approximate the function around each minimum by a parabola
    dmins = np.empty(idx.size)
    kmins = np.empty(idx.size)
    for n, i in enumerate(idx):
        dmins[n], kmins[n] = parabola(d[i - 2:i + 3], i)

    # find minimum of local minimums and estimate f0 from its delay value
    ii = np.argmin(dmins)
    return fs / kmins[ii]


def parabola(d, k):
    """Least squares fit of a parabola to 5 points centred at delay k.

    Parameters
    ----------
    d : ndarray, shape (5,)
        Function values at delays k-2 .. k+2.
    k : int
        Central delay.

    Returns
    -------
    di : float
        Minimum value of the parabola.
    km : float
        Delay of the minimum value.
    """
    # the fit is done on centred abscissae (-2 .. 2) for numerical accuracy;
    # this is mathematically equivalent to the fit on k-2 .. k+2
    c2, c1, c0 = np.polyfit(np.arange(-2, 3), d, 2)
    xm = -c1 / (2 * c2)
    di = c2 * xm ** 2 + c1 * xm + c0
    return di, k + xm


def postpro(f0s, p, threshold):
    """Post-processing of the fundamental frequency contour.

    Local glitches in the contour are median filtered. The points to be
    corrected are identified by comparing the original contour to a smoothed
    (low-pass filtered) version.

    Parameters
    ----------
    f0s : ndarray
        Fundamental frequency contour.
    p : int
        Order of the median filter (k-p .. k+p points).
    threshold : float
        Threshold (relative to the maximum difference) to identify glitches.

    Returns
    -------
    f0sm : ndarray
        Corrected contour.
    """
    # low-pass filter to smooth f0 contour
    b, a = signal.butter(4, 0.45 * 2)
    f0f = signal.lfilter(b, a, f0s)

    # difference between original contour and smoothed contour
    fdif = np.abs(f0s - f0f)
    L = len(fdif)

    # identify points to be corrected, above the threshold
    kfs = np.flatnonzero(fdif > threshold * fdif.max())

    # smoothed contour (filtered in place, sequentially, as in the original)
    f0sm = f0s.copy()
    for kf in kfs:
        for i in (-1, 0, 1):
            j = kf + i
            # if there are enough points in the neighbourhood
            if (j - p >= 0) and (j + p < L - 1):
                f0sm[j] = np.median(f0sm[j - p:j + p + 1])
    return f0sm


def plot_pitch(samples, sr, f0s, t, N, S):
    """Plot the waveform and the spectrogram with the f0 contour overlaid."""
    import matplotlib.pyplot as plt

    t_wave = np.arange(len(samples)) / sr

    # spectrogram (Hann window of N samples, hop S, as Matlab's spectrogram)
    F, T, X = signal.stft(samples, fs=sr, window=signal.windows.hann(N, sym=True),
                          nperseg=N, noverlap=N - S, nfft=N, boundary=None,
                          padded=False, detrend=False, scaling='spectrum')
    X = X * signal.windows.hann(N, sym=True).sum()  # undo scaling: raw |FFT|
    fmax = min(5000, F.max())
    kf = F <= fmax
    tmax = min(t_wave[-1], T[-1])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [1, 3]})
    ax1.plot(t_wave, samples, 'k', linewidth=0.5)
    ax1.set_xlim(0, tmax)
    ax1.set_yticks([])
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Fundamental frequency tracking')

    ax2.pcolormesh(T, F[kf] / 1000, 20 * np.log10(np.abs(X[kf, :]) + 0.005),
                   cmap='gray_r', shading='nearest')
    kt = t <= tmax
    ax2.plot(t[kt], f0s[kt] / 1000, 'r', linewidth=2)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Frequency (kHz)')
    fig.tight_layout()
    return fig
