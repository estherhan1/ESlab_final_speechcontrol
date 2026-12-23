"""Optional causal high-pass filter for board recordings and KWS inference."""

import numpy as np
from scipy.signal import butter, sosfilt


def highpass(x, hz, sample_rate=16000):
    """Filter a complete stream before extracting command windows."""
    x = np.asarray(x, dtype=np.float32)
    if not hz:
        return x
    sos = butter(2, hz, btype="highpass", fs=sample_rate, output="sos")
    return sosfilt(sos, x).astype(np.float32)
