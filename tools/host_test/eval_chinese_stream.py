"""Replay complete Chinese board recordings through a candidate Keras model.

Reports detections near held-out cue positions. With one session, only the final
20% of the non-command recording is scored because the first 80% trained the
model. This is an offline screen, not a substitute for MCU testing.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import features as F
from audio_filter import highpass


class TFLiteModel:
    def __init__(self, path):
        self.interpreter = tf.lite.Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        self.input_shape = self.interpreter.get_input_details()[0]["shape"]

    def predict(self, windows, batch_size=None, verbose=0):
        outputs = []
        for window in windows:
            self.interpreter.set_tensor(self.input_index, window[None])
            self.interpreter.invoke()
            outputs.append(self.interpreter.get_tensor(self.output_index)[0])
        return np.stack(outputs)


def stream_scores(model, x, every=8, highpass_hz=0.0):
    frames = F.frames_logmel(highpass(x, highpass_hz))
    n = model.input_shape[1]
    ends = np.arange(n, len(frames) + 1, every)
    scores = []
    for i in range(0, len(ends), 128):
        windows = np.stack([frames[e - n:e] for e in ends[i:i + 128]])
        windows = F.normalize(windows)[..., None]
        scores.append(model.predict(windows, batch_size=128, verbose=0))
    times = (ends * F.HOP + F.N_FFT - F.HOP) / F.SR
    return times, np.concatenate(scores)


def events(times, scores, threshold, smooth, cooldown_seconds=2.8,
           decision_window_seconds=0.0, margin=0.0, hold=None, hold_score=0.9,
           flush=True):
    """hold: per-class count of the last 8 raw scores that must exceed hold_score.

    flush reports a decision still open when the recording ends.
    """
    results = []
    hot = np.zeros((8, scores.shape[1]), bool)
    history = np.zeros((smooth, scores.shape[1]), np.float32)
    last_event_time = -float("inf")
    candidate = None
    for t, row in zip(times, scores):
        history[:-1] = history[1:]
        history[-1] = row
        hot[:-1] = hot[1:]
        hot[-1] = row > hold_score
        avg = history.mean(axis=0)
        cls = 1 + int(np.argmax(avg[1:]))
        best = float(avg[cls])
        runner_up = float(np.max(np.delete(avg, cls))) if margin > 0 else 0.0
        if candidate is not None:
            if best > candidate[2]:
                candidate = (candidate[0], float(t), best, cls)
            held = hold is None or hot[:, candidate[3]].sum() >= hold[candidate[3]]
            if t - candidate[0] >= decision_window_seconds and not held:
                if avg[candidate[3]] < threshold:
                    candidate = None
            elif t - candidate[0] >= decision_window_seconds:
                results.append((candidate[1], candidate[3], candidate[2]))
                last_event_time = candidate[0]
                candidate = None
                history[:] = 0
        elif (t - last_event_time >= cooldown_seconds and best >= threshold
              and (margin <= 0 or best - runner_up >= margin)):
            candidate = (float(t), float(t), best, cls)
            if decision_window_seconds == 0:
                results.append((float(t), cls, best))
                last_event_time = float(t)
                candidate = None
                history[:] = 0
    if candidate is not None and flush:
        results.append((candidate[1], candidate[3], candidate[2]))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/board/chinese"))
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=2.8,
                    help="seconds between triggers; does not require an unknown-class reset")
    ap.add_argument("--fold", type=int, choices=range(5), default=0,
                    help="held-out cue indices modulo 5 when only one session exists")
    ap.add_argument("--decision-window", type=float, default=0.0,
                    help="wait this many seconds after threshold crossing and emit the highest score")
    ap.add_argument("--highpass-hz", type=float,
                    help="override model/preprocess.json high-pass setting")
    args = ap.parse_args()
    model = (TFLiteModel(args.model) if args.model.suffix == ".tflite"
             else tf.keras.models.load_model(args.model))
    labels = json.loads((args.model.parent / "labels.json").read_text())
    settings_path = args.model.parent / "preprocess.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    highpass_hz = (settings.get("highpass_hz", 0.0)
                   if args.highpass_hz is None else args.highpass_hz)
    manifest_paths = sorted(args.data.glob("manifest_*.json"))
    if len(manifest_paths) > 1:
        manifest_paths = manifest_paths[-1:]
    training_names = settings.get("training_manifests", [])
    training_replay = bool(manifest_paths and manifest_paths[0].name in training_names)
    independent_session = bool(manifest_paths and training_names and not training_replay)
    for manifest_path in manifest_paths:
        manifest = json.loads(manifest_path.read_text())
        print("session:", manifest_path.name,
              "(training replay)" if training_replay else
              "(independent)" if independent_session else "(training-session split)")
        correct = total = wrong = missed = 0
        for item in manifest["recordings"]:
            sr, x = wavfile.read(args.data / item["file"])
            if sr != F.SR:
                raise ValueError(item["file"])
            if item["label"] == "negative" and not independent_session and not training_replay:
                # The trainer uses the first 80% of this recording as negatives.
                # Exclude it here so the false-alarm count only covers held-out audio.
                x = x[int(len(x) * 0.8):]
            times, scores = stream_scores(model, x.astype(np.float32),
                                         highpass_hz=highpass_hz)
            detected = events(times, scores, args.threshold, args.smooth,
                              args.cooldown, args.decision_window)
            if item["label"] == "negative":
                print(item["file"], f"held-out {len(x) / sr:.0f}s",
                      "false events", len(detected),
                      [(round(t, 1), labels[c], round(p, 2)) for t, c, p in detected[:12]])
                continue
            expected = "mute" if item["label"] == "shut_up" else item["label"]
            if expected not in labels:
                print(item["label"], "non-target command, false events", len(detected))
                continue
            heldout = [cue for i, cue in enumerate(item["cue_seconds"])
                       if independent_session or training_replay or i % 5 == args.fold]
            hits = 0
            for cue in heldout:
                near = [(t, c) for t, c, _ in detected if cue <= t <= cue + 2.8]
                total += 1
                if any(labels[c] == expected for _, c in near):
                    hits += 1
                    correct += 1
                elif near:
                    wrong += 1
                else:
                    missed += 1
            print(item["label"], f"heldout cues {hits}/{len(heldout)}",
                  f"all events {len(detected)}")
        print("training replay summary:" if training_replay else "heldout summary:",
              correct, "/", total, "correct;", wrong,
              "wrong;", missed, "missed")


if __name__ == "__main__":
    main()
