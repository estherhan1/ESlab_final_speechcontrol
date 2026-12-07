"""
End-to-end streaming simulation on the PC, same pipeline as the MCU:

  continuous audio -> C kws_features (feat_dump) -> ring of 61 frames every 4 hops
  -> mean-normalize -> TFLite model -> C kws_post (ctypes) -> value

The stream is built from *test-split* words the model never saw:
"up", "down", other words and background noise, with random gaps.

  python sim_stream.py --data ../../data/sc --model ../../model/kws_updown.tflite
"""
import argparse, ctypes, os, subprocess, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
KWS_INC = os.path.join(here, "..", "..", "KWS_UpDown", "KWS", "Inc")   # firmware sources (single copy)
KWS_SRC = os.path.join(here, "..", "..", "KWS_UpDown", "KWS", "Src")
sys.path.insert(0, os.path.join(here, "..", "..", "training"))
import features as F
from scipy.io import wavfile
import tensorflow as tf

INFER_EVERY = 4


def build_post_lib():
    so = os.path.join(here, "libkwspost.so")
    subprocess.run(["clang", "-O2", "-shared", "-fPIC", "-I", KWS_INC, "-o", so,
                    os.path.join(KWS_SRC, "kws_post.c"), os.path.join(here, "post_shim.c"), "-lm"], check=True)
    lib = ctypes.CDLL(so)
    lib.kws_post_update.restype = ctypes.c_int
    lib.kws_post_margin.restype = ctypes.c_float
    return lib


class Post:
    """Opaque kws_post_t owned by Python; all logic runs in the firmware C code."""
    def __init__(self, lib, threshold):
        self.lib = lib
        self.buf = ctypes.create_string_buffer(lib.kws_post_sizeof())
        lib.kws_post_init(self.buf, ctypes.c_float(threshold))

    def frame(self, row):
        row = np.ascontiguousarray(row, dtype=np.float32)
        self.lib.kws_post_frame(self.buf, row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(row))

    def update(self, probs, score):
        probs = np.ascontiguousarray(probs, dtype=np.float32)
        return self.lib.kws_post_update(self.buf, probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(score))

    @property
    def value(self):
        return self.lib.kws_post_value(self.buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(here, "..", "..", "data", "sc"))
    ap.add_argument("--model", default=os.path.join(here, "..", "..", "model", "kws_updown.tflite"))
    ap.add_argument("--n", type=int, default=120, help="number of spoken words in the stream")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--gain", type=float, default=0.02, help="simulate the quiet on-board mic level")
    args = ap.parse_args()
    rng = np.random.default_rng(7)

    test = [l.strip() for l in open(os.path.join(args.data, "testing_list.txt")) if l.strip()]
    ups = [t for t in test if t.startswith("up/")]
    downs = [t for t in test if t.startswith("down/")]
    others = [t for t in test if not t.startswith(("up/", "down/"))]
    noise = [wavfile.read(os.path.join(args.data, "_background_noise_", f))[1].astype(np.float32) / 32768
             for f in sorted(os.listdir(os.path.join(args.data, "_background_noise_"))) if f.endswith(".wav")]

    # ---- build stream ----
    pieces, truth, expected = [np.zeros(F.SR, np.float32)], [], 0
    onsets, t_now, others_used = [], F.SR, []
    for _ in range(args.n):
        r = rng.random()
        kind, pool = ("up", ups) if r < 0.35 else ("down", downs) if r < 0.7 else ("other", others)
        chosen = pool[rng.integers(len(pool))]
        w = wavfile.read(os.path.join(args.data, chosen))[1].astype(np.float32) / 32768
        w = np.pad(w, (0, max(0, F.SR - len(w))))[:F.SR]
        gap = int(rng.uniform(0.6, 1.5) * F.SR)
        pieces.append(w)
        pieces.append(np.zeros(gap, np.float32))  # pause
        onsets.append(t_now / F.SR)
        t_now += F.SR + gap
        truth.append(kind)
        others_used.append(pool[0].split("/")[0] if kind != "other" else chosen)
        expected += {"up": 1, "down": -1, "other": 0}[kind]
    x = np.concatenate(pieces)
    nz = noise[1]
    bg = np.resize(nz, len(x)) * 0.05
    x = (x + bg) * args.gain + rng.normal(0, 3e-5, len(x)).astype(np.float32)

    # ---- C features, streaming ----
    out = subprocess.run([os.path.join(here, "feat_dump")], input=x.astype(np.float32).tobytes(),
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.float32).reshape(-1, F.N_MEL)

    # ---- model + C post-processing ----
    interp = tf.lite.Interpreter(model_path=args.model)
    interp.allocate_tensors()
    ii, oo = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    lib = build_post_lib()
    post = Post(lib, args.threshold)
    events = []
    score = ctypes.c_float()
    fed = 0
    for end in range(F.N_FRAMES, len(frames) + 1, INFER_EVERY):
        while fed < end:                      # same order as firmware: every frame feeds the gate
            post.frame(frames[fed]); fed += 1
        win = F.normalize(frames[end - F.N_FRAMES:end])
        interp.set_tensor(ii, win[None, :, :, None].astype(np.float32))
        interp.invoke()
        p = interp.get_tensor(oo)[0].astype(np.float32)
        ev = post.update(p, score)
        if ev:
            events.append(("UP" if ev > 0 else "DOWN", end * F.HOP / F.SR))

    # match each event to the word whose 1 s clip it falls in (+0.6 s latency allowance)
    hit = {"up": 0, "down": 0}
    wrong, false_alarm = 0, 0
    used = set()
    for lab, t in events:
        k = next((i for i, o in enumerate(onsets) if o <= t <= o + 1.6 and i not in used), None)
        if k is None or truth[k] == "other":
            false_alarm += 1
            near = max((i for i, o in enumerate(onsets) if o <= t), default=None)
            why = "silence" if near is None or t > onsets[near] + 2.2 else (
                "double-count" if near in used else f"other word '{others_used[near]}'" if truth[near] == "other" else "late")
            if args.verbose:
                print(f"  false {lab:4s} at {t:6.2f}s  ({why}, {t - onsets[near]:.2f}s after onset)" if near is not None else f"  false {lab} at {t:.2f}s")
            continue
        used.add(k)
        if lab.lower() == truth[k]:
            hit[truth[k]] += 1
        else:
            wrong += 1
    n_up, n_down = truth.count("up"), truth.count("down")
    print(f"stream {len(x)/F.SR:.0f} s, words: up={n_up} down={n_down} other={truth.count('other')}")
    print(f"correct: up {hit['up']}/{n_up}, down {hit['down']}/{n_down}; "
          f"wrong word {wrong}; false triggers (other word / silence) {false_alarm}")
    print(f"expected final value = {expected}, firmware logic value = {post.value}")


if __name__ == "__main__":
    main()
