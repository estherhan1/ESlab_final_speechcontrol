"""Independent pitch and tempo perturbation, to imitate unseen speakers."""

import numpy as np
from scipy.signal import resample


def stretch(x, rate, n=512, tolerance=160):
    """Change tempo without changing pitch (WSOLA). rate > 1 is faster."""
    hop = n // 2
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    length = int(len(x) / rate)
    out = np.zeros(length + 2 * n)
    gain = np.zeros(length + 2 * n)
    padded = np.pad(x, (n, 4 * n))
    prev = None
    for o in range(0, length, hop):
        a = int(o * rate) + n
        if a + n + tolerance + hop >= len(padded):
            break
        if prev is not None:
            target = padded[prev + hop:prev + hop + n]
            search = padded[a - tolerance:a + tolerance + n]
            a += int(np.correlate(search, target, "valid").argmax()) - tolerance
        out[o:o + n] += padded[a:a + n] * window
        gain[o:o + n] += window
        prev = a
    return (out / np.maximum(gain, 1e-3))[:length].astype(np.float32)


def perturb(x, rng, pitch_range, tempo_range):
    """Random pitch and tempo factors; output keeps the input length, centred.

    pitch_range / tempo_range are (low, high) factors, sampled log-uniformly.
    Resampling moves formants together with F0, as a shorter vocal tract does.
    """
    pitch = float(np.exp(rng.uniform(*np.log(pitch_range))))
    tempo = float(np.exp(rng.uniform(*np.log(tempo_range))))
    n = len(x)
    y = stretch(x, tempo / pitch)
    y = resample(y, max(1, int(round(n / tempo)))).astype(np.float32)
    if len(y) >= n:
        left = (len(y) - n) // 2
        return y[left:left + n].copy()
    left = (n - len(y)) // 2
    return np.pad(y, (left, n - len(y) - left))
