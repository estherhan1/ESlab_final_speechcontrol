"""Compare the KWS_Chinese firmware C code with the Python evaluation pipeline.

Streams board recordings through the C front end (high-pass + log-mel) and C decision
logic, runs the TFLite model in between, and checks the events against
eval_chinese_stream.events(). The X-CUBE-AI runtime itself is not exercised here.
"""
import argparse
import ctypes
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile

import eval_chinese_stream as E
import features as F

ROOT = Path(__file__).resolve().parents[2]
KWS = ROOT / "KWS_Chinese" / "KWS"
SHIM = """
#include "kws_features.h"
#include "kws_post.h"
static kws_post_t p;
void t_init(void) { kws_features_init(); kws_post_init(&p); }
int t_push(const float *x, float *row) { return kws_features_push(x, row); }
int t_pending(void) { return (int)p.pending; }
int t_post(const float *probs, unsigned frame) { return (int)kws_post_update(&p, probs, frame, 0, 0); }
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("wavs", type=Path, nargs="+")
    args = ap.parse_args()
    cfg = (KWS / "Inc" / "kws_config.h").read_text()
    threshold = float(re.search(r"KWS_THRESHOLD\s+([\d.]+)f", cfg).group(1))
    every = int(re.search(r"KWS_INFER_EVERY\s+(\d+)U", cfg).group(1))
    decision = int(re.search(r"KWS_DECISION_FRAMES\s+(\d+)U", cfg).group(1)) * F.HOP / F.SR
    cooldown = int(re.search(r"KWS_COOLDOWN_FRAMES\s+(\d+)U", cfg).group(1)) * F.HOP / F.SR
    hold_score = float(re.search(r"KWS_HOLD_SCORE\s+([\d.]+)f", cfg).group(1))
    hold = [int(v) for v in re.findall(r"(\d+)U", re.search(
        r"KWS_HOLD_COUNTS\s+\{(.*?)\}", cfg).group(1))]
    if len(hold) != 10:
        raise SystemExit("KWS_HOLD_COUNTS must have 10 values")
    labels = json.loads((args.model.parent / "labels.json").read_text())
    names = re.findall(r'"(\w+)"', re.search(
        r"s_cmd_name\[KWS_N_CLASSES\] = \{(.*?)\};",
        (KWS / "Src" / "kws_app.c").read_text(), re.S).group(1))
    if names[1:] != labels[1:]:
        raise SystemExit(f"class order differs: {names} vs {labels}")
    model = E.TFLiteModel(args.model)
    n = model.input_shape[1]
    float_p = ctypes.POINTER(ctypes.c_float)
    with tempfile.TemporaryDirectory() as tmp:
        shim, lib_path = Path(tmp) / "shim.c", Path(tmp) / "kws.so"
        shim.write_text(SHIM)
        subprocess.run(["clang", "-O2", "-Wall", "-shared", "-fPIC", "-I", KWS / "Inc",
                        "-o", lib_path, shim, KWS / "Src" / "kws_features.c",
                        KWS / "Src" / "kws_post.c", "-lm"], check=True)
        lib = ctypes.CDLL(str(lib_path))
        failures = marginal = total = 0
        worst = 0.0
        for path in args.wavs:
            sr, x = wavfile.read(path)
            assert sr == F.SR, path
            x = x.astype(np.float32)
            lib.t_init()
            rows, row = [], np.zeros(F.N_MEL, np.float32)
            for i in range(0, len(x) - F.HOP + 1, F.HOP):
                hop = np.ascontiguousarray(x[i:i + F.HOP])
                if lib.t_push(hop.ctypes.data_as(float_p), row.ctypes.data_as(float_p)):
                    rows.append(row.copy())
            rows = np.stack(rows)
            ref = F.frames_logmel(E.highpass(x, 300))
            worst = max(worst, float(np.abs(rows - ref[:len(rows)]).max()))
            got, c_scores = [], []
            for end in range(n, len(rows) + 1, every):
                probs = model.predict(F.normalize(rows[end - n:end])[None, ..., None])[0]
                probs = np.ascontiguousarray(probs, np.float32)
                c_scores.append(probs)
                cmd = lib.t_post(probs.ctypes.data_as(float_p), end)
                if cmd:
                    got.append((round((end * F.HOP + F.N_FFT - F.HOP) / F.SR, 3), cmd))
            times, scores = E.stream_scores(model, x, every, 300)

            def python_events(p):
                return [(round(t, 3), c) for t, c, _ in E.events(
                    times[:len(p)], p, threshold, 3, cooldown - 1e-3, max(0.0, decision - 1e-3),
                    hold=hold, hold_score=hold_score, flush=False)]

            def same(want):
                # C reports when it decides, Python when the winning score occurred;
                # the hold rule can add up to 8 inferences.
                return [c for _, c in got] == [c for _, c in want] and all(
                    -1e-3 <= a - b <= decision + 1.1 for (a, _), (b, _) in zip(got, want))

            # Decision logic: identical scores must give identical events, no tolerance.
            want = python_events(np.stack(c_scores))
            total += len(want)
            if not same(want):
                failures += 1
                print("DIFF", path.name, "C", got, "Python", want)
            # Front end: tiny log-mel rounding can still move a score across the threshold.
            elif not same(python_events(scores)):
                marginal += 1
                print("ROUNDING", path.name, "C", got, "Python front end", python_events(scores))
    print(f"{len(args.wavs)} files, {total} events, {failures} files differ, "
          f"{marginal} differ only by front-end rounding; "
          f"max log-mel difference {worst:.1e}")
    raise SystemExit(bool(failures) or worst > 0.01)


if __name__ == "__main__":
    main()
