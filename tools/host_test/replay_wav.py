"""
Replay a board recording (from training/record_board.py) through the firmware pipeline:
C features -> TFLite model -> C kws_post. Prints every detection with its time.

  python replay_wav.py ../../data/board/rec1.wav [--model ../../model/kws_updown.tflite]
"""
import argparse, ctypes, os, subprocess, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", "training"))
import features as F
from scipy.io import wavfile
import tensorflow as tf
from sim_stream import Post, build_post_lib

LABELS = ["silence", "unknown", "up", "down"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model", default=os.path.join(here, "..", "..", "model", "kws_updown.tflite"))
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--every", type=int, default=4, help="KWS_INFER_EVERY")
    ap.add_argument("--trace", action="store_true", help="print probabilities of every inference")
    args = ap.parse_args()

    sr, x = wavfile.read(args.wav)
    x = x.astype(np.float32)
    out = subprocess.run([os.path.join(here, "feat_dump")], input=x.tobytes(), capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.float32).reshape(-1, F.N_MEL)

    interp = tf.lite.Interpreter(model_path=args.model)
    interp.allocate_tensors()
    ii, oo = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    lib = build_post_lib()
    post = Post(lib, args.threshold)
    score = ctypes.c_float()
    n_ev = 0
    fed = 0
    for end in range(F.N_FRAMES, len(frames) + 1, args.every):
        while fed < end:
            post.frame(frames[fed]); fed += 1
        win = F.normalize(frames[end - F.N_FRAMES:end])
        interp.set_tensor(ii, win[None, :, :, None])
        interp.invoke()
        p = interp.get_tensor(oo)[0].astype(np.float32)
        ev = post.update(p, score)
        t = (end * F.HOP + F.N_FFT - F.HOP) / F.SR
        if args.trace:
            print(f"{t:7.2f}s  " + "  ".join(f"{l[:4]} {v:.2f}" for l, v in zip(LABELS, p)))
        if ev:
            n_ev += 1
            print(f"{t:7.2f}s  {'UP  ' if ev > 0 else 'DOWN'}  p={score.value:.2f}  "
                  f"gate={lib.kws_post_margin(post.buf):.0f}dB  value={post.value}")
    print(f"{len(x) / sr:.1f} s audio, {n_ev} detections, final value {post.value}")


if __name__ == "__main__":
    main()
