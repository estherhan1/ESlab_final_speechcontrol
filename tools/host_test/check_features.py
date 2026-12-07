"""Compare KWS_UpDown/KWS/Src/kws_features.c (streaming) against training/features.py."""
import os, subprocess, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "training"))
import features as F

KWS = os.path.join(here, "..", "..", "KWS_UpDown", "KWS")
exe = os.path.join(here, "feat_dump")
subprocess.run(["clang", "-O2", "-I", os.path.join(KWS, "Inc"), "-o", exe, os.path.join(here, "feat_dump.c"),
                os.path.join(KWS, "Src", "kws_features.c"), "-lm"], check=True)

def c_frames(x):
    out = subprocess.run([exe], input=x.astype(np.float32).tobytes(),
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).reshape(-1, F.N_MEL)

rng = np.random.default_rng(0)
t = np.arange(3 * F.SR) / F.SR
tests = {
    "white noise": rng.normal(0, 0.05, len(t)),
    "chirp+dc":    0.3 * np.sin(2 * np.pi * (100 + 1500 * t) * t) + 0.02,
    "quiet mic":   rng.normal(0, 3e-4, len(t)),
}
if len(sys.argv) > 1:
    from scipy.io import wavfile
    tests[sys.argv[1]] = wavfile.read(sys.argv[1])[1].astype(np.float32) / 32768.0
for name, x in tests.items():
    x = x.astype(np.float32)
    c = c_frames(x)
    p = F.frames_logmel(x)
    n = min(len(c), len(p))
    d = np.abs(c[:n] - p[:n])
    # model input of the first 1 s window
    cin, pin = F.normalize(c[:F.N_FRAMES]), F.features(x[:F.SR])
    print(f"{name:12s} frames C={len(c)} py={len(p)}  max|diff| logmel={d.max():.2e}  model-input={np.abs(cin-pin).max():.2e}")
