"""Specialised SFA transform of the temporal dictionary ensemble (TDE)."""

import math
import sys

import numpy as np

# Std at or below which a series is treated as constant.
NUMBA_STD_THRESHOLD = 1e-8

_DBL_MAX = sys.float_info.max

ALPHABET_SIZE = 4
LETTER_BITS = 2


class _TDE_SFA:
    """Symbolic Fourier Approximation transform, TDE feature set only.

    Parameters
    ----------
    word_length : int, default=8
        Number of Fourier coefficients (letters) per word.
    window_size : int, default=12
        Length of the sliding window.
    norm : bool, default=False
        If True, drop the first Fourier coefficient pair (mean normalise).
    levels : int, default=1
        Number of spatial pyramid levels.
    bigrams : bool, default=False
        Whether to add bigram words (pairs of words window_size apart).

    Attributes
    ----------
    breakpoints : 2D np.ndarray (word_length, 4)
        Discretisation boundaries per letter, last column is DBL_MAX.
    """

    def __init__(
        self,
        word_length=8,
        window_size=12,
        norm=False,
        levels=1,
        bigrams=False,
    ):
        if word_length < 1:
            raise ValueError("word_length must be at least 1")
        if not 1 <= levels <= 3:
            raise ValueError("levels must be 1, 2 or 3 (the TDE parameter space)")

        self.word_length = word_length
        self.window_size = window_size
        self.norm = norm
        self.levels = levels
        self.bigrams = bigrams

        self.word_bits = word_length * LETTER_BITS
        if self.word_bits * (2 if bigrams else 1) > 64:
            raise ValueError("words (and bigrams) must fit in 64 bits")

        # number of Fourier values kept per window (even, pairs of real/imag)
        self.dft_length = word_length + word_length % 2
        # extra leading pair computed then dropped when norm is used
        self.norm_offset = 2 if norm else 0
        self.inverse_sqrt_win_size = 1.0 / math.sqrt(window_size)

        self.breakpoints = None
        self.n_timepoints = 0
        self._fit_X = None
        self._fit_mft = None

    def fit(self, X, y=None):
        """Learn breakpoints from X (2D or squeezable 3D array)."""
        X = self._check_X(X)
        n_cases, self.n_timepoints = X.shape
        if self.window_size > self.n_timepoints:
            raise ValueError("window_size larger than series length")

        mft = _mft_all(
            X,
            self.window_size,
            self.dft_length + self.norm_offset,
            self.norm_offset,
            self.inverse_sqrt_win_size,
        )

        num_windows_per_inst = int(math.ceil(self.n_timepoints / self.window_size))
        idx = np.empty(num_windows_per_inst, dtype=np.int64)
        for i in range(num_windows_per_inst - 1):
            idx[i] = i * self.window_size
        idx[-1] = self.n_timepoints - self.window_size

        binning_dft = mft[:, idx, :]

        flat = np.ascontiguousarray(
            binning_dft.reshape(n_cases * num_windows_per_inst, mft.shape[2])
        )
        self.breakpoints = self._mcb_equi_depth(flat)

        self._fit_X = X
        self._fit_mft = mft
        return self

    def transform(self, X):
        """Transform X into bags of words.

        Returns
        -------
        (keys1, keys2, counts, offsets) :
            Concatenated per-case bags. Case i's bag is rows
            offsets[i]:offsets[i+1], sorted lexicographically by
            (keys1, keys2). counts is uint32.
        """
        X = self._check_X(X)
        if self._fit_X is not None and X is self._fit_X:
            mft = self._fit_mft
        else:
            mft = _mft_all(
                X,
                self.window_size,
                self.dft_length + self.norm_offset,
                self.norm_offset,
                self.inverse_sqrt_win_size,
            )
        return self._bags(mft)

    def fit_transform(self, X, y=None):
        """Fit and transform sharing the MFT computation."""
        self.fit(X, y)
        return self._bags(self._fit_mft)

    def _bags(self, dfts):
        return _bags_from_dft(
            dfts,
            self.breakpoints,
            self.word_length,
            self.word_bits,
            self.window_size,
            self.n_timepoints,
            self.levels,
            self.bigrams,
        )

    def _check_X(self, X):
        if X.ndim == 3:
            if X.shape[1] != 1:
                raise ValueError("only univariate input, slice channels in TDE")
            X = X.reshape(X.shape[0], X.shape[2])
        return np.ascontiguousarray(X, dtype=np.float64)

    def _mcb_equi_depth(self, dft):
        total = dft.shape[0]
        breakpoints = np.zeros((self.word_length, ALPHABET_SIZE))
        target_bin_depth = total / ALPHABET_SIZE

        for letter in range(self.word_length):
            # 2dp rounding retained from the original implementation
            column = np.sort(np.rint(dft[:, letter] * 100) / 100)
            bin_index = 0.0
            for bp in range(ALPHABET_SIZE - 1):
                bin_index += target_bin_depth
                breakpoints[letter, bp] = column[int(bin_index)]

        breakpoints[:, ALPHABET_SIZE - 1] = _DBL_MAX
        return breakpoints


def _incremental_stds(series, end, window_size):
    stds = np.zeros(end)
    series_sum = 0.0
    square_sum = 0.0
    for i in range(window_size):
        series_sum += series[i]
        square_sum += series[i] * series[i]

    r_window_length = 1.0 / window_size
    mean = series_sum * r_window_length
    buf = math.sqrt(max(square_sum * r_window_length - mean * mean, 0.0))
    stds[0] = buf if buf > NUMBA_STD_THRESHOLD else 1.0

    for w in range(1, end):
        series_sum += series[w + window_size - 1] - series[w - 1]
        mean = series_sum * r_window_length
        square_sum += (
            series[w + window_size - 1] * series[w + window_size - 1]
            - series[w - 1] * series[w - 1]
        )
        buf = math.sqrt(max(square_sum * r_window_length - mean * mean, 0.0))
        stds[w] = buf if buf > NUMBA_STD_THRESHOLD else 1.0

    return stds


def _mft_all(X, window_size, length, norm_offset, inverse_sqrt_win_size):
    """Normalised sliding-window Fourier coefficients for every case.

    Returns a (n_cases, n_windows, length - norm_offset) array: the first
    norm_offset values (the first coefficient pair when norm is used) are
    dropped from the output.
    """
    n_cases, n_timepoints = X.shape
    end = max(1, n_timepoints - window_size + 1)
    half = length // 2

    phis = np.zeros(length)
    for i in range(half):
        phis[i * 2] = math.cos(2 * math.pi * (-i) / window_size)
        phis[i * 2 + 1] = -math.sin(2 * math.pi * (-i) / window_size)
        if (2 * i) % window_size == 0:
            phis[i * 2 + 1] = 0.0

    # cos/sin(2*pi*t*i/w) is periodic in (t*i) mod w, so one table of size
    # window_size replaces all trig calls in the first-window DFT
    cos_t = np.empty(window_size)
    sin_t = np.empty(window_size)
    for k in range(window_size):
        angle = 2 * math.pi * k / window_size
        cos_t[k] = math.cos(angle)
        sin_t[k] = math.sin(angle)
    if window_size % 2 == 0:
        sin_t[window_size // 2] = 0.0

    out_len = length - norm_offset
    out = np.zeros((n_cases, end, out_len))
    mft = np.zeros(length)

    for c in range(n_cases):
        series = X[c]
        stds = _incremental_stds(series, end, window_size)

        # first window: direct DFT, O(window_size * length)
        for i in range(half):
            step = i % window_size
            real = 0.0
            imag = 0.0
            idx = 0
            for t in range(window_size):
                real += series[t] * cos_t[idx]
                imag += -series[t] * sin_t[idx]
                idx += step
                if idx >= window_size:
                    idx -= window_size
            mft[i * 2] = real
            mft[i * 2 + 1] = imag

        factor = inverse_sqrt_win_size / stds[0]
        for j in range(out_len):
            out[c, 0, j] = mft[norm_offset + j] * factor

        # remaining windows: incremental MFT update
        for w in range(1, end):
            diff = series[w + window_size - 1] - series[w - 1]
            for i2 in range(0, length, 2):
                real = mft[i2] + diff
                imag = mft[i2 + 1]
                mft[i2] = real * phis[i2] - imag * phis[i2 + 1]
                mft[i2 + 1] = real * phis[i2 + 1] + phis[i2] * imag

            factor = inverse_sqrt_win_size / stds[w]
            for j in range(out_len):
                out[c, w, j] = mft[norm_offset + j] * factor

    return out


def _bags_from_dft(
    dfts,
    breakpoints,
    word_length,
    word_bits,
    window_size,
    n_timepoints,
    levels,
    bigrams,
):
    """Words and aggregated bags for all cases from their window DFTs.

    Numerosity reduction is always applied; the alphabet is fixed at 4
    (2 bits per letter). Output bags are sorted lexicographically by
    (key1, key2).

    Bag events carry no explicit values: a bigram always counts 1 and a
    pyramid unigram counts 2**level, which is recoverable from its quadrant.
    With levels <= 3 a unigram event packs into a single int64
    ((word << 3) | quadrant), so per-case bags reduce to plain np.sort of
    key arrays followed by run-length aggregation.

    - levels == 1: unigram words and packed bigrams share one key space
      (key2 = 0), exactly like the flat typed-dict SFA, so a bigram with
      previous word 0 merges with the unigram of the same value.
    - levels > 1: unigrams are packed (word << 3) | quadrant; bigrams are
      kept separately with key2 = -1 and merged in during aggregation.
    """
    n_cases, n_windows, _ = dfts.shape
    events_per_case = n_windows * (levels + (1 if bigrams else 0))

    keys1 = np.empty(n_cases * events_per_case, dtype=np.int64)
    keys2 = np.empty(n_cases * events_per_case, dtype=np.int64)
    counts = np.empty(n_cases * events_per_case, dtype=np.uint32)
    offsets = np.zeros(n_cases + 1, dtype=np.int64)

    words = np.zeros(n_windows, dtype=np.int64)
    # when levels == 1 bigrams share the unigram key space and array
    uni = np.empty(n_windows * (levels + (1 if bigrams else 0)), dtype=np.int64)
    big = np.empty(n_windows if bigrams else 0, dtype=np.int64)

    bounds = breakpoints.tolist()
    pos = 0
    for c in range(n_cases):
        # one word per window; letter = number of breakpoints below the
        # value (branchless, alphabet 4, last breakpoint is DBL_MAX)
        for wi in range(n_windows):
            values = dfts[c, wi].tolist()
            word = 0
            for i in range(word_length):
                v = values[i]
                letter = (
                    int(v > bounds[i][0])
                    + int(v > bounds[i][1])
                    + int(v > bounds[i][2])
                )
                word = (word << LETTER_BITS) | letter
            words[wi] = word

        # emit key events, numerosity reduction always on
        n_u = 0
        n_b = 0
        last_word = -1
        repeat_words = 0
        for wi in range(n_windows):
            word = words[wi]

            if word == last_word:
                repeat_words += 1
            else:
                if levels > 1:
                    window_ind = wi - repeat_words // 2
                    start = 0
                    for level in range(levels):
                        num_quadrants = 2**level
                        quadrant = start + (window_ind + window_size // 2) // (
                            n_timepoints // num_quadrants
                        )
                        uni[n_u] = (word << 3) | quadrant
                        n_u += 1
                        start += num_quadrants
                else:
                    uni[n_u] = word
                    n_u += 1
                last_word = word
                repeat_words = 0

            if bigrams and wi - window_size >= 0:
                bigram = (words[wi - window_size] << word_bits) | word
                if levels > 1:
                    big[n_b] = bigram
                    n_b += 1
                else:
                    # shared key space with unigrams, matching the flat
                    # typed-dict SFA
                    uni[n_u] = bigram
                    n_u += 1

        su = np.sort(uni[:n_u])
        if levels > 1:
            sb = np.sort(big[:n_b])
        else:
            sb = big[:0]
            n_b = 0

        # merge-aggregate the two sorted streams; for a shared key1 the
        # bigram (key2 = -1) sorts before any unigram (key2 >= 0)
        i = 0
        j = 0
        while i < n_u or j < n_b:
            if j < n_b and (i >= n_u or sb[j] <= su[i] >> 3):
                # bigram run
                bk = sb[j]
                run = 1
                j += 1
                while j < n_b and sb[j] == bk:
                    run += 1
                    j += 1
                keys1[pos] = bk
                keys2[pos] = -1
                counts[pos] = run
                pos += 1
            else:
                # unigram run
                uk = su[i]
                run = 1
                i += 1
                while i < n_u and su[i] == uk:
                    run += 1
                    i += 1
                if levels > 1:
                    quadrant = uk & 7
                    # weight 2**level of the quadrant: 0 -> 1, 1-2 -> 2,
                    # 3-6 -> 4
                    if quadrant == 0:
                        weight = 1
                    elif quadrant <= 2:
                        weight = 2
                    else:
                        weight = 4
                    keys1[pos] = uk >> 3
                    keys2[pos] = quadrant
                    counts[pos] = run * weight
                else:
                    keys1[pos] = uk
                    keys2[pos] = 0
                    counts[pos] = run
                pos += 1

        offsets[c + 1] = pos

    return keys1[:pos].copy(), keys2[:pos].copy(), counts[:pos].copy(), offsets
