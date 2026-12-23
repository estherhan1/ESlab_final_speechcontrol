"""Prototype Music Studio Chinese keyword model from record_chinese.py recordings.

This is a first-pass model. A second recording session is needed for an independent
streaming evaluation before installing it on the board.
"""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

import features as F
from audio_filter import highpass
from voice_augment import perturb


LABELS = ("unknown", "mode_tuner", "mode_metronome", "mode_both", "faster_10",
          "slower_10", "start", "stop", "mute", "unmute")
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
ACTION = {"shut_up": "mute"}
SR = F.SR
SEED = 1234
WINDOW_SAMPLES = F.N_SAMPLES
FRAME_COUNT = F.N_FRAMES
HIGHPASS_HZ = 0.0
PITCH_RANGE = None      # (low, high) factors; None disables voice perturbation
TEMPO_RANGE = None
IGNORE_JINGYIN = False  # True: 靜音 is trained as "not a command"; only 閉嘴 means mute


def label_id(name):
    """Class of a recording label or folder name (mute = 靜音, shut_up = 閉嘴)."""
    if IGNORE_JINGYIN and name == "mute":
        return 0
    return LABEL_TO_ID[ACTION.get(name, name)]


def command_crop(audio, cue):
    """Pick the loudest model window shortly after the on-screen cue."""
    # Cues are three seconds apart. Keep 0.2 s clear of the next cue so a
    # longer window cannot learn the following utterance under this label.
    latest_start = int((cue + 2.8) * SR) - WINDOW_SAMPLES
    starts = np.arange(int(cue * SR), latest_start + 1, SR // 20)
    starts = starts[starts + WINDOW_SAMPLES <= len(audio)]
    if not len(starts):
        raise ValueError(f"no complete window after cue {cue}")
    powers = [np.mean(audio[s:s + WINDOW_SAMPLES] ** 2) for s in starts]
    return audio[starts[int(np.argmax(powers))]:][:WINDOW_SAMPLES].copy()


def teacher_command_crops(manifests, teacher, single_session):
    """Select training windows using a prior model; never select validation cues."""
    selected = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        for item in manifest["recordings"]:
            if item["label"] == "negative":
                continue
            label = label_id(item["label"])
            sr, audio = wavfile.read(manifest_path.parent / item["file"])
            if sr != SR:
                raise ValueError(item["file"])
            for i, cue in enumerate(item["cue_seconds"]):
                if single_session and i % 5 == 0:
                    continue
                latest_start = int((cue + 2.8) * SR) - WINDOW_SAMPLES
                starts = np.arange(int(cue * SR), latest_start + 1, SR // 10)
                windows = np.stack([audio[s:s + WINDOW_SAMPLES] for s in starts])
                scores = teacher.predict(F.features(windows)[..., None], verbose=0)
                selected.append((windows[int(np.argmax(scores[:, label]))].copy(), label))
    return selected


def read_session(path, holdout_take=None):
    manifest = json.loads(path.read_text())
    root = path.parent
    positives, negatives, qualities = [], [], []
    for item in manifest["recordings"]:
        sr, x = wavfile.read(root / item["file"])
        if sr != SR:
            raise ValueError(f"unexpected sample rate in {item['file']}: {sr}")
        x = highpass(x.astype(np.float32), HIGHPASS_HZ)
        if item["label"] == "negative":
            for s in range(0, len(x) - WINDOW_SAMPLES, WINDOW_SAMPLES // 2):
                negatives.append(x[s:s + WINDOW_SAMPLES].copy())
        else:
            label = label_id(item["label"])
            rms = np.sqrt(np.mean(x[:len(x) // 1600 * 1600].reshape(-1, 1600) ** 2,
                                  axis=1))
            for i, cue in enumerate(item["cue_seconds"]):
                if holdout_take is not None and i % 3 == holdout_take:
                    continue
                positives.append((command_crop(x, cue), label))
                k = round(cue * 10)
                floor = np.median(rms[max(0, k - 8):k])
                peak = np.max(rms[k:k + 28])
                qualities.append(float(peak / (floor + 1e-6)))
    return positives, negatives, qualities


def read_external_negatives(root):
    """Read non-command WAVs as overlapping training windows."""
    clips = []
    if not root.is_dir():
        return clips
    for path in root.rglob("*.wav"):
        sr, raw = wavfile.read(path)
        x = raw.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if np.issubdtype(raw.dtype, np.integer):
            x /= 32768.0
        if sr != SR:
            x = resample_poly(x, SR, sr).astype(np.float32)
        x = highpass(x, HIGHPASS_HZ)
        if len(x) < WINDOW_SAMPLES:
            x = np.pad(x, (0, WINDOW_SAMPLES - len(x)))
        for start in range(0, len(x) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES // 2):
            clips.append(x[start:start + WINDOW_SAMPLES].copy())
    return clips


def read_public_positives(root):
    """Exact-word real speech grouped by action label under a source root."""
    positives = []
    for label in ("start", "stop", "mute"):
        for path in sorted((root / label).glob("*.wav")):
            sr, raw = wavfile.read(path)
            x = raw.astype(np.float32)
            if x.ndim == 2:
                x = x.mean(axis=1)
            if np.issubdtype(raw.dtype, np.integer):
                x /= float(np.iinfo(raw.dtype).max)
            if sr != SR:
                x = resample_poly(x, SR, sr).astype(np.float32)
            x = highpass(x, HIGHPASS_HZ)
            if len(x) < WINDOW_SAMPLES:
                left = (WINDOW_SAMPLES - len(x)) // 2
                x = np.pad(x, (left, WINDOW_SAMPLES - len(x) - left))
            else:
                starts = np.arange(0, len(x) - WINDOW_SAMPLES + 1, SR // 10)
                starts = np.append(starts, len(x) - WINDOW_SAMPLES)
                powers = [np.mean(x[s:s + WINDOW_SAMPLES] ** 2) for s in starts]
                start = int(starts[int(np.argmax(powers))])
                x = x[start:start + WINDOW_SAMPLES]
            positives.append((x.astype(np.float32), LABEL_TO_ID[label]))
    return positives


def read_tts(root):
    """Previously generated Chinese TTS: other speech and the exact word 閉嘴."""
    positives, negatives = [], []
    for folder, label in (("quiet", LABEL_TO_ID["mute"]), ("unknown_zh", 0)):
        for path in sorted((root / folder).glob("*.wav")):
            sr, raw = wavfile.read(path)
            if sr != SR or len(raw) != F.N_SAMPLES:
                continue
            x = highpass(raw.astype(np.float32) / 32768.0, HIGHPASS_HZ)
            if WINDOW_SAMPLES > len(x):
                left = (WINDOW_SAMPLES - len(x)) // 2
                x = np.pad(x, (left, WINDOW_SAMPLES - len(x) - left))
            if label:
                positives.append((x, label))
            else:
                negatives.append(x)
    return positives, negatives


def read_music_tts(root, locales=None, include_edge=False):
    positives = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if not folder.is_dir():
            continue
        if ACTION.get(folder.name, folder.name) not in LABEL_TO_ID:
            continue
        label = label_id(folder.name)
        for path in sorted(folder.glob("*.wav")):
            if not include_edge and path.name.startswith("voice_edge_"):
                continue
            if locales and not any(
                path.name.startswith("voice") if locale == "zh_TW"
                else path.name.startswith(locale + "_") for locale in locales
            ):
                continue
            sr, raw = wavfile.read(path)
            if sr != SR:
                continue
            x = highpass(raw.astype(np.float32) / 32768.0, HIGHPASS_HZ)
            if len(x) < WINDOW_SAMPLES:
                left = (WINDOW_SAMPLES - len(x)) // 2
                x = np.pad(x, (left, WINDOW_SAMPLES - len(x) - left))
            elif len(x) > WINDOW_SAMPLES:
                left = (len(x) - WINDOW_SAMPLES) // 2
                x = x[left:left + WINDOW_SAMPLES]
            positives.append((x, label))
    return positives


SYNTHETIC_LABELS = {
    "tuning_mode": "mode_tuner",
    "metronome_mode": "mode_metronome",
    "both_modes": "mode_both",
    "faster_10": "faster_10",
    "slower_10": "slower_10",
    "start": "start",
    "stop": "stop",
    "mute": "mute",
    "unmute": "unmute",
}


def read_synthetic_command_zip(path, split="train", voice_prefix=None):
    """Read the labeled, speaker-split command archive without extracting it."""
    positives, negatives = [], []
    with ZipFile(path) as archive:
        rows = csv.DictReader(io.TextIOWrapper(archive.open("manifest.csv"),
                                               encoding="utf-8-sig"))
        for row in rows:
            if row["split"] != split:
                continue
            if voice_prefix and not row["tts_voice"].startswith(voice_prefix):
                continue
            label = row["function_label"]
            if label != "no_command" and label not in SYNTHETIC_LABELS:
                raise ValueError(f"unexpected synthetic label: {label}")
            sr, raw = wavfile.read(io.BytesIO(archive.read(row["path"])))
            if sr != SR or raw.ndim != 1 or raw.dtype != np.int16:
                raise ValueError(f"unexpected audio format: {row['path']}")
            x = highpass(raw.astype(np.float32) / 32768.0, HIGHPASS_HZ)
            if len(x) < WINDOW_SAMPLES:
                left = (WINDOW_SAMPLES - len(x)) // 2
                x = np.pad(x, (left, WINDOW_SAMPLES - len(x) - left))
            else:
                left = (len(x) - WINDOW_SAMPLES) // 2
                x = x[left:left + WINDOW_SAMPLES]
            if label == "no_command":
                negatives.append(x.astype(np.float32))
            elif label == "mute":
                positives.append((x.astype(np.float32),
                                  label_id({"靜音": "mute", "閉嘴": "shut_up"}[row["text"]])))
            else:
                positives.append((x.astype(np.float32),
                                  LABEL_TO_ID[SYNTHETIC_LABELS[label]]))
    return positives, negatives


def board_noise_clips(root):
    out = []
    for path in sorted(root.glob("*.wav")):
        sr, x = wavfile.read(path)
        if sr == SR and len(x) >= WINDOW_SAMPLES:
            out.append(highpass(x.astype(np.float32), HIGHPASS_HZ))
    return out


def adapt_tts(positives, negatives, noise, rng):
    """Match synthetic speech level and mic floor to actual board recordings."""
    def one(x):
        x = x * (rng.uniform(0.004, 0.015) / (np.sqrt(np.mean(x * x)) + 1e-8))
        if noise:
            n = noise[int(rng.integers(len(noise)))]
            start = int(rng.integers(len(n) - WINDOW_SAMPLES + 1))
            x = x + n[start:start + WINDOW_SAMPLES] * rng.uniform(0.4, 1.4)
        return x.astype(np.float32)
    return [(one(x), y) for x, y in positives], [one(x) for x in negatives]


def read_ambient(root):
    """Board recordings of the room with nobody giving commands, as dense windows."""
    clips = []
    for x in board_noise_clips(root):
        clips.extend(x[s:s + WINDOW_SAMPLES].copy()
                     for s in range(0, len(x) - WINDOW_SAMPLES + 1, SR // 4))
    return clips


def room_negative_features(files, ambient, rng, hop_seconds, rms_range):
    """Features of speech or sounds played at random levels over the recorded room sound.

    Works window by window, so hours of audio do not have to fit in memory.
    """
    pre = SR // 4    # lets the high-pass filter settle before the window starts
    clips, feats = [], []
    for path in files:
        sr, raw = wavfile.read(path, mmap=True)
        if raw.ndim != 1 or raw.dtype != np.int16 or sr not in (SR, 44100):
            raise ValueError(f"unexpected audio format: {path}")
        if sr != SR:
            raw = resample_poly(raw.astype(np.float32), 160, 441)
        for start in range(0, len(raw) - WINDOW_SAMPLES - pre, int(hop_seconds * SR)):
            x = np.asarray(raw[start:start + pre + WINDOW_SAMPLES], np.float32) / 32768.0
            x = highpass(x, HIGHPASS_HZ)[pre:]
            level = np.sqrt(np.mean(x * x))
            if level < 1e-4:     # digital silence
                continue
            if PITCH_RANGE and rng.random() < 0.5:
                x = perturb(x, rng, PITCH_RANGE, TEMPO_RANGE)
            x = x * np.exp(rng.uniform(*np.log(rms_range))) / level
            if len(ambient) and rng.random() < 0.8:
                x = x + ambient[int(rng.integers(len(ambient)))] * rng.uniform(0.3, 1.5)
            clips.append(x.astype(np.float32))
            if len(clips) == 256:
                feats.append(F.features(np.stack(clips)))
                clips = []
    if clips:
        feats.append(F.features(np.stack(clips)))
    return np.concatenate(feats)[..., None]


def augment(samples, negatives, copies, rng, max_shift=1000, speed_range=0.0, ambient=()):
    clips, labels = [], []
    for x, label in samples:
        for k in range(copies):
            a = x.copy()
            if k:
                if PITCH_RANGE:
                    a = perturb(a, rng, PITCH_RANGE, TEMPO_RANGE)
                if speed_range:
                    speed = rng.uniform(1.0 - speed_range, 1.0 + speed_range)
                    center = (len(a) - 1) / 2
                    positions = center + (np.arange(len(a)) - center) * speed
                    a = np.interp(positions, np.arange(len(a)), a,
                                  left=0.0, right=0.0).astype(np.float32)
                # Small shifts and noise improve tolerance without changing the label.
                shift = int(rng.integers(-max_shift, max_shift + 1))
                a = np.roll(a, shift)
                if shift > 0:
                    a[:shift] = 0
                elif shift < 0:
                    a[shift:] = 0
                a *= rng.uniform(0.65, 1.6)
                if negatives:
                    noise = negatives[int(rng.integers(len(negatives)))]
                    a += noise * rng.uniform(0.0, 0.25)
                if len(ambient) and rng.random() < 0.5:
                    a += ambient[int(rng.integers(len(ambient)))] * rng.uniform(0.3, 1.5)
            clips.append(a)
            labels.append(label)
    for x in negatives:
        clips.append(x)
        labels.append(0)
        if PITCH_RANGE:
            # Same perturbation for non-targets, so it is not a cue for commands.
            clips.append(perturb(x, rng, PITCH_RANGE, TEMPO_RANGE))
            labels.append(0)
    clips = np.stack(clips)
    feats = []
    for i in range(0, len(clips), 128):
        feats.append(F.features(clips[i:i + 128]))
    return np.concatenate(feats)[..., None], np.asarray(labels, np.int32)


def build_model(wide=False, classes=len(LABELS), pool="average", keep_time=False):
    L = tf.keras.layers
    inp = L.Input((FRAME_COUNT, F.N_MEL, 1))
    x = L.Conv2D(24 if wide else 16, (5, 3), strides=(2, 2), padding="same", use_bias=False)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.MaxPooling2D(2)(x)
    filters_list = (40, 64, 80) if wide else (32, 48, 64)
    for block, filters in enumerate(filters_list):
        x = L.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.Conv2D(filters, 1, use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        if not keep_time or block < len(filters_list) - 1:
            x = L.MaxPooling2D(2)(x)
    if pool == "average_max":
        x = L.Concatenate()([L.GlobalAveragePooling2D()(x),
                             L.GlobalMaxPooling2D()(x)])
    else:
        x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(inp, L.Dense(classes, activation="softmax")(x))


def build_tcresnet8(classes=len(LABELS), pool="average"):
    """Temporal residual network using mel bands as channels."""
    L = tf.keras.layers
    inp = L.Input((FRAME_COUNT, F.N_MEL, 1))
    x = L.Reshape((FRAME_COUNT, 1, F.N_MEL))(inp)
    x = L.Conv2D(16, (3, 1), padding="same", use_bias=False)(x)
    for channels in (24, 32, 48):
        y = L.Conv2D(channels, (9, 1), strides=(2, 1), padding="same",
                     use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        y = L.Conv2D(channels, (9, 1), padding="same", use_bias=False)(y)
        y = L.BatchNormalization()(y)
        skip = L.Conv2D(channels, 1, strides=(2, 1), use_bias=False)(x)
        skip = L.BatchNormalization()(skip)
        skip = L.ReLU()(skip)
        x = L.ReLU()(L.Add()([y, skip]))
    if pool == "average_max":
        x = L.Concatenate()([L.GlobalAveragePooling2D()(x),
                             L.GlobalMaxPooling2D()(x)])
    else:
        x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(inp, L.Dense(classes, activation="softmax")(x))


def build_broadcast_resnet_small(classes=len(LABELS), pool="average"):
    """Small broadcast-residual keyword spotter for architecture screening."""
    L = tf.keras.layers
    inp = L.Input((FRAME_COUNT, F.N_MEL, 1))
    x = L.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    for channels in (24, 32, 48):
        y = L.Conv2D(channels, 1, strides=2, use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        y = L.DepthwiseConv2D((1, 3), padding="same", use_bias=False)(y)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        width = int(y.shape[2])
        temporal = L.AveragePooling2D((1, width))(y)
        temporal = L.DepthwiseConv2D((7, 1), padding="same", use_bias=False)(temporal)
        temporal = L.BatchNormalization()(temporal)
        temporal = L.ReLU()(temporal)
        temporal = L.UpSampling2D((1, width))(temporal)
        y = L.Add()([y, temporal])
        y = L.Conv2D(channels, 1, use_bias=False)(y)
        y = L.BatchNormalization()(y)
        skip = L.Conv2D(channels, 1, strides=2, use_bias=False)(x)
        skip = L.BatchNormalization()(skip)
        x = L.ReLU()(L.Add()([y, skip]))
    if pool == "average_max":
        x = L.Concatenate()([L.GlobalAveragePooling2D()(x),
                             L.GlobalMaxPooling2D()(x)])
    else:
        x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    return tf.keras.Model(inp, L.Dense(classes, activation="softmax")(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/board/chinese"))
    ap.add_argument("--extra-data", type=Path, action="append", default=[],
                    help="additional folder with board-recorded command manifests")
    ap.add_argument("--out", type=Path, default=Path("model/chinese_proto"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--external-negatives", type=Path,
                    default=Path("data/external/syntts_commands_samples"))
    ap.add_argument("--extra-negatives", type=Path, action="append", default=[],
                    help="additional non-target speech folders for training")
    ap.add_argument("--once-negatives", type=Path, action="append", default=[],
                    help="additional non-target speech folders used once, without extra-negative-repeat")
    ap.add_argument("--public-positives", type=Path, action="append", default=[],
                    help="folder containing exact-word stop/ and mute/ WAVs")
    ap.add_argument("--public-positive-copies", type=int, default=4)
    ap.add_argument("--extra-negative-repeat", type=int, default=1,
                    help="loss weight for each extra non-target speech clip")
    ap.add_argument("--tts", type=Path, default=Path("data/tts"))
    ap.add_argument("--music-tts", type=Path, default=Path("data/tts_music"))
    ap.add_argument("--include-edge-tts", action="store_true",
                    help="include the partially generated Edge TTS clips")
    ap.add_argument("--synthetic-command-zip", type=Path,
                    help="labeled speaker-split command archive; train split only")
    ap.add_argument("--synthetic-copies", type=int, default=1,
                    help="copies per synthetic command; copies after the first are augmented")
    ap.add_argument("--synthetic-voice-prefix",
                    help="use only synthetic rows whose TTS voice starts with this prefix")
    ap.add_argument("--tts-locales", nargs="+", help="use selected generated TTS locales")
    ap.add_argument("--board-noise", type=Path, default=Path("data/board_noise"))
    ap.add_argument("--ambient", type=Path, action="append", default=[],
                    help="board recordings of room sound: extra negatives, also mixed into real commands")
    ap.add_argument("--speech-negatives", type=Path, action="append", default=[],
                    help="folder of long non-command speech WAVs, mixed with --ambient")
    ap.add_argument("--speech-hop", type=float, default=1.0,
                    help="seconds between training windows of --speech-negatives")
    ap.add_argument("--esc50", type=Path, help="ESC-50 folder: environmental sounds as negatives")
    ap.add_argument("--esc50-test-fold", type=int, default=5, help="ESC-50 fold left out")
    ap.add_argument("--ambient-repeat", type=int, default=2,
                    help="copies of each ambient negative; each copy gets its own perturbation")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--arch", choices=["dscnn", "tcres8", "broadcast_small"],
                    default="dscnn")
    ap.add_argument("--pool", choices=["average", "average_max"], default="average")
    ap.add_argument("--keep-time", action="store_true",
                    help="omit the final spatial downsampling before global pooling")
    ap.add_argument("--shift-ms", type=float, default=62.5,
                    help="maximum time shift when augmenting a training clip")
    ap.add_argument("--speed-range", type=float, default=0.0,
                    help="fractional speaking speed/pitch perturbation, e.g. 0.12")
    ap.add_argument("--min-peak-ratio", type=float, default=0.0,
                    help="discard only training cues whose peak RMS is too close to pre-cue noise")
    ap.add_argument("--boost-start-stop", type=int, default=1,
                    help="repeat real 開始/停止 training clips this many times")
    ap.add_argument("--teacher-crops", type=Path,
                    help="prior Keras model to choose positive training windows within each cue")
    ap.add_argument("--pretrained", type=Path,
                    help="initialize feature layers from an existing DS-CNN Keras model")
    ap.add_argument("--window-seconds", type=float, default=1.0,
                    choices=[1.0, 1.5], help="audio window: 1 s current firmware, or 1.5 s experiment")
    ap.add_argument("--mode-only", action="store_true",
                    help="first milestone: recognize only the three mode switches")
    ap.add_argument("--core-only", action="store_true",
                    help="recognize modes, BPM +/-10, and mute/閉嘴; other commands are negatives")
    ap.add_argument("--tts-pretrain-epochs", type=int, default=0,
                    help="train on synthetic exact commands before fine-tuning on board audio")
    ap.add_argument("--export-tflite", action="store_true",
                    help="write an int8-weight TFLite candidate and check validation predictions")
    ap.add_argument("--fold", type=int, choices=range(5), default=0,
                    help="held-out cue indices modulo 5 for same-session screening")
    ap.add_argument("--train-all", action="store_true",
                    help="train on every available session with a fixed epoch count; no validation score")
    ap.add_argument("--exclude-session", help="omit one session from training, e.g. session3")
    ap.add_argument("--holdout-take", type=int, choices=range(3),
                    help="omit cue indices equal to this modulo 3 from --extra-data manifests")
    ap.add_argument("--small-session-repeat", type=int, default=1,
                    help="repeat real cues from sessions with at most 3 cues per phrase")
    ap.add_argument("--highpass-hz", type=float, default=0.0,
                    help="causal 2nd-order high-pass preprocessing in Hz; evaluation must match")
    ap.add_argument("--pitch-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                    help="random pitch factors for training clips, e.g. 0.75 1.45")
    ap.add_argument("--tempo-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                    default=[1.0, 1.0], help="random tempo factors, used with --pitch-range")
    ap.add_argument("--ignore-jingyin", action="store_true",
                    help="train 靜音 as not a command, so only 閉嘴 triggers mute")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.mode_only and args.core_only:
        ap.error("choose at most one of --mode-only and --core-only")
    if not 0 <= args.speed_range <= 0.25:
        ap.error("--speed-range must be between 0 and 0.25")
    if not 0 <= args.highpass_hz < SR / 2:
        ap.error("--highpass-hz must be between 0 and Nyquist")
    if args.extra_negative_repeat < 1:
        ap.error("--extra-negative-repeat must be at least 1")
    if args.public_positive_copies < 1:
        ap.error("--public-positive-copies must be at least 1")
    if args.public_positives and (args.mode_only or args.core_only):
        ap.error("--public-positives requires the full command set")
    if args.synthetic_command_zip and (args.mode_only or args.core_only):
        ap.error("--synthetic-command-zip requires the full command set")
    if args.synthetic_voice_prefix and not args.synthetic_command_zip:
        ap.error("--synthetic-voice-prefix requires --synthetic-command-zip")
    if args.teacher_crops and args.core_only:
        ap.error("--teacher-crops is not supported with --core-only")
    if (args.holdout_take is not None or args.small_session_repeat != 1) and not args.train_all:
        ap.error("--holdout-take and --small-session-repeat require --train-all")
    if args.small_session_repeat < 1:
        ap.error("--small-session-repeat must be at least 1")
    if args.pitch_range and not args.train_all:
        ap.error("--pitch-range requires --train-all; validation clips must stay unperturbed")
    if min(*(args.pitch_range or [1]), *args.tempo_range) <= 0:
        ap.error("pitch and tempo factors must be positive")
    if args.ignore_jingyin and (args.mode_only or args.core_only or args.public_positives):
        ap.error("--ignore-jingyin requires the full command set without --public-positives")
    global WINDOW_SAMPLES, FRAME_COUNT, HIGHPASS_HZ, PITCH_RANGE, TEMPO_RANGE, IGNORE_JINGYIN
    IGNORE_JINGYIN = args.ignore_jingyin
    PITCH_RANGE, TEMPO_RANGE = args.pitch_range, args.tempo_range
    WINDOW_SAMPLES = int(args.window_seconds * SR)
    FRAME_COUNT = (WINDOW_SAMPLES - F.N_FFT) // F.HOP + 1
    HIGHPASS_HZ = args.highpass_hz
    manifests = sorted(args.data.glob("manifest_*.json"))
    for folder in args.extra_data:
        manifests.extend(sorted(folder.glob("manifest_*.json")))
    if args.exclude_session:
        manifests = [p for p in manifests
                     if not p.stem.endswith("_" + args.exclude_session)]
    if not manifests:
        ap.error(f"no manifest_*.json in {args.data}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    sessions = [read_session(p, args.holdout_take if p.parent in args.extra_data else None)
                for p in manifests]
    for p, (pos, _, qualities) in zip(manifests, sessions):
        cues = max(len(r["cue_seconds"]) for r in json.loads(p.read_text())["recordings"])
        if cues <= 3:
            pos *= args.small_session_repeat
            qualities *= args.small_session_repeat
        print("real cues:", p.name, len(pos))
    if args.train_all:
        train_pos = [v for pos, _, _ in sessions for v in pos]
        train_quality = [q for _, _, quality in sessions for q in quality]
        train_neg = [v for _, neg, _ in sessions for v in neg]
        val_pos, val_neg = [], []
        print("all sessions used for training; no independent validation")
    elif len(sessions) >= 2:
        train_pos = [v for pos, _, _ in sessions[:-1] for v in pos]
        train_quality = [q for _, _, quality in sessions[:-1] for q in quality]
        train_neg = [v for _, neg, _ in sessions[:-1] for v in neg]
        val_pos, val_neg, _ = sessions[-1]
        print("holdout session:", manifests[-1].name)
    else:
        pos, neg, qualities = sessions[0]
        # A same-session split is only a pipeline check, not an accuracy claim.
        train_pos = [v for i, v in enumerate(pos) if i % 5 != args.fold]
        train_quality = [q for i, q in enumerate(qualities) if i % 5 != args.fold]
        val_pos = [v for i, v in enumerate(pos) if i % 5 == args.fold]
        cut = int(len(neg) * 0.8)
        train_neg, val_neg = neg[:cut], neg[cut:]
        print("same-session validation only; record session2 before deployment")
    if args.min_peak_ratio:
        before = len(train_pos)
        train_pos = [v for v, q in zip(train_pos, train_quality)
                     if q >= args.min_peak_ratio]
        print("quality-filtered real training cues:", before, "->", len(train_pos))
    labels = (LABELS[:4] if args.mode_only else
              tuple(name for name in LABELS if name not in ("start", "stop", "unmute"))
              if args.core_only else LABELS)
    if args.mode_only:
        train_neg += [x for x, y in train_pos if y >= 4]
        val_neg += [x for x, y in val_pos if y >= 4]
        train_pos = [(x, y) for x, y in train_pos if y < 4]
        val_pos = [(x, y) for x, y in val_pos if y < 4]
    if args.core_only:
        allowed = {LABEL_TO_ID[name]: i for i, name in enumerate(labels)}
        train_neg += [x for x, y in train_pos if y not in allowed]
        val_neg += [x for x, y in val_pos if y not in allowed]
        train_pos = [(x, allowed[y]) for x, y in train_pos if y in allowed]
        val_pos = [(x, allowed[y]) for x, y in val_pos if y in allowed]
    if args.teacher_crops:
        teacher = tf.keras.models.load_model(args.teacher_crops)
        if teacher.input_shape[1:3] != (FRAME_COUNT, F.N_MEL):
            ap.error("teacher input does not match --window-seconds")
        train_pos = teacher_command_crops(manifests[:-1] if len(manifests) > 1 else manifests,
                                          teacher, len(manifests) == 1)
        if args.mode_only:
            train_pos = [(x, y) for x, y in train_pos if y < 4]
    if args.boost_start_stop > 1:
        train_pos += [(x.copy(), y) for x, y in train_pos
                      if y in (LABEL_TO_ID["start"], LABEL_TO_ID["stop"])
                      for _ in range(args.boost_start_stop - 1)]
    old_tts_pos, tts_neg = read_tts(args.tts)
    music_tts_pos = read_music_tts(args.music_tts, args.tts_locales,
                                   args.include_edge_tts)
    tts_pos = music_tts_pos if music_tts_pos else old_tts_pos[:120]
    rng.shuffle(tts_pos)
    rng.shuffle(tts_neg)
    tts_pos, tts_neg = adapt_tts(tts_pos, tts_neg[:400],
                                 board_noise_clips(args.board_noise), rng)
    max_shift = round(args.shift_ms * SR / 1000)
    ambient = [x for folder in args.ambient for x in read_ambient(folder)]
    if args.ambient:
        if not ambient:
            ap.error("no usable WAVs in --ambient")
        print("ambient windows:", len(ambient))
    x_train, y_train = augment(train_pos, train_neg + ambient * args.ambient_repeat, 12, rng,
                               max_shift, args.speed_range, ambient)
    if not args.train_all:
        x_val, y_val = augment(val_pos, val_neg, 1, rng)
    if tts_pos or tts_neg:
        if args.mode_only:
            tts_neg += [x for x, _ in tts_pos]
            tts_pos = []
        elif args.core_only:
            tts_neg += [x for x, y in tts_pos if y not in allowed]
            tts_pos = [(x, allowed[y]) for x, y in tts_pos if y in allowed]
        x_tts, y_tts = augment(tts_pos, tts_neg, 2 if music_tts_pos else 1,
                               rng, max_shift)
        x_train = np.concatenate([x_train, x_tts])
        y_train = np.concatenate([y_train, y_tts])
    public_pos = []
    for folder in args.public_positives:
        found = read_public_positives(folder)
        if not found:
            ap.error(f"no exact-word WAVs in {folder}")
        public_pos.extend(found)
    if public_pos:
        public_pos, _ = adapt_tts(public_pos, [], board_noise_clips(args.board_noise), rng)
        x_public, y_public = augment(public_pos, [], args.public_positive_copies,
                                     rng, max_shift, args.speed_range)
        x_train = np.concatenate([x_train, x_public])
        y_train = np.concatenate([y_train, y_public])
        print("public exact-word positives:", len(public_pos),
              "weighted samples:", len(y_public))
    if args.synthetic_command_zip:
        synthetic_pos, synthetic_neg = read_synthetic_command_zip(
            args.synthetic_command_zip, "train", args.synthetic_voice_prefix)
        synthetic_pos, synthetic_neg = adapt_tts(
            synthetic_pos, synthetic_neg, board_noise_clips(args.board_noise), rng)
        x_synthetic, y_synthetic = augment(synthetic_pos, synthetic_neg,
                                            args.synthetic_copies,
                                            rng, max_shift)
        x_train = np.concatenate([x_train, x_synthetic])
        y_train = np.concatenate([y_train, y_synthetic])
        print("synthetic archive train positives / negatives:",
              len(synthetic_pos), len(synthetic_neg))
    extra = read_external_negatives(args.external_negatives)
    for folder in args.extra_negatives:
        clips = read_external_negatives(folder)
        print("extra non-target speech windows:", folder, len(clips),
              "weight", args.extra_negative_repeat)
        extra.extend(clips * args.extra_negative_repeat)
    for folder in args.once_negatives:
        clips = read_external_negatives(folder)
        print("once non-target speech windows:", folder, len(clips))
        extra.extend(clips)
    if extra:
        x_extra, y_extra = augment([], extra, 1, rng)
        x_train = np.concatenate([x_train, x_extra])
        y_train = np.concatenate([y_train, y_extra])
        print("external non-target speech windows:", len(extra))
    room_sets = []
    if args.speech_negatives:
        files = [p for folder in args.speech_negatives for p in sorted(folder.rglob("*.wav"))]
        room_sets.append(("speech", files, args.speech_hop, (0.001, 0.015)))
    if args.esc50:
        files = [p for p in sorted((args.esc50 / "audio").glob("*.wav"))
                 if int(p.name.split("-")[0]) != args.esc50_test_fold]
        room_sets.append(("ESC-50", files, 1.6, (0.0005, 0.015)))
    for name, files, hop, levels in room_sets:
        if not files:
            ap.error(f"no WAVs for {name}")
        x_room = room_negative_features(files, ambient, rng, hop, levels)
        print("room negatives:", name, len(files), "files", len(x_room), "windows")
        x_train = np.concatenate([x_train, x_room])
        y_train = np.concatenate([y_train, np.zeros(len(x_room), np.int32)])
    print("train", x_train.shape,
          "val", None if args.train_all else x_val.shape)
    if not args.train_all:
        print("validation labels", {name: int((y_val == i).sum())
                                    for i, name in enumerate(labels)})
    print("TTS positives / negatives:", len(tts_pos), len(tts_neg))
    if args.arch != "dscnn" and (args.wide or args.keep_time):
        ap.error("--wide and --keep-time apply only to DS-CNN")
    model = (build_tcresnet8(len(labels), args.pool) if args.arch == "tcres8"
             else build_broadcast_resnet_small(len(labels), args.pool)
             if args.arch == "broadcast_small"
             else build_model(args.wide, len(labels), args.pool, args.keep_time))
    if args.pretrained:
        if args.wide:
            ap.error("pretrained weights require the small DS-CNN architecture")
        base = tf.keras.models.load_model(args.pretrained)
        copied = 0
        for dst, src in zip(model.layers[:-1], base.layers[:-1]):
            dw, sw = dst.get_weights(), src.get_weights()
            if dw and len(dw) == len(sw) and all(a.shape == b.shape for a, b in zip(dw, sw)):
                dst.set_weights(sw)
                copied += 1
        print("pretrained layers copied:", copied)
    if args.tts_pretrain_epochs:
        if not music_tts_pos:
            ap.error("--tts-pretrain-epochs requires generated data/tts_music clips")
        x_pre, y_pre = augment(tts_pos, tts_neg, 8, rng, max_shift)
        print("TTS pretrain", x_pre.shape)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(x_pre, y_pre, epochs=args.tts_pretrain_epochs,
                  batch_size=64, verbose=2)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4 if args.pretrained else 1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    fit_options = {} if args.train_all else {
        "validation_data": (x_val, y_val),
        "callbacks": [tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True)]}
    model.fit(x_train, y_train, epochs=args.epochs,
              batch_size=64, verbose=2, **fit_options)
    model.save(args.out / "music_commands.keras")
    print("labels:", labels)
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n")
    (args.out / "preprocess.json").write_text(json.dumps({
        "architecture": args.arch,
        "window_seconds": args.window_seconds,
        "highpass_hz": args.highpass_hz,
        "tts_locales": args.tts_locales,
        "public_positive_sources": [str(path) for path in args.public_positives],
        "external_negative_source": str(args.external_negatives),
        "extra_negative_sources": [str(path) for path in args.extra_negatives],
        "extra_negative_repeat": args.extra_negative_repeat,
        "once_negative_sources": [str(path) for path in args.once_negatives],
        "synthetic_command_zip": (str(args.synthetic_command_zip)
                                  if args.synthetic_command_zip else None),
        "synthetic_voice_prefix": args.synthetic_voice_prefix,
        "synthetic_copies": args.synthetic_copies,
        "epochs": args.epochs,
        "pitch_range": args.pitch_range,
        "tempo_range": args.tempo_range,
        "seed": args.seed,
        "ignore_jingyin": args.ignore_jingyin,
        "ambient_sources": [str(path) for path in args.ambient],
        "ambient_repeat": args.ambient_repeat,
        "speech_negatives": [str(path) for path in args.speech_negatives],
        "speech_hop": args.speech_hop,
        "esc50": str(args.esc50) if args.esc50 else None,
        "esc50_test_fold": args.esc50_test_fold,
        "excluded_session": args.exclude_session,
        "holdout_take": args.holdout_take,
        "small_session_repeat": args.small_session_repeat,
        "training_manifests": [path.name for path in manifests if args.train_all],
    }, indent=2) + "\n")
    if not args.train_all:
        pred = model.predict(x_val, verbose=0).argmax(axis=1)
        confusion = tf.math.confusion_matrix(y_val, pred, num_classes=len(labels)).numpy()
        print("validation accuracy:", float(np.mean(pred == y_val)))
        command_mask = y_val != 0
        print("command accuracy:", float(np.mean(pred[command_mask] == y_val[command_mask])))
        print("non-target accuracy:", float(np.mean(pred[~command_mask] == 0)))
        print(confusion)
        np.save(args.out / "confusion.npy", confusion)
    if args.export_tflite:
        def representative():
            for i in rng.choice(len(x_train), min(500, len(x_train)), replace=False):
                yield [x_train[i:i + 1]]
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        tflite = converter.convert()
        (args.out / "music_commands.tflite").write_bytes(tflite)
        interpreter = tf.lite.Interpreter(model_content=tflite)
        interpreter.allocate_tensors()
        input_index = interpreter.get_input_details()[0]["index"]
        output_index = interpreter.get_output_details()[0]["index"]
        print("TFLite bytes:", len(tflite))
        if not args.train_all:
            quant_pred = []
            for row in x_val:
                interpreter.set_tensor(input_index, row[None])
                interpreter.invoke()
                quant_pred.append(int(np.argmax(interpreter.get_tensor(output_index))))
            quant_pred = np.asarray(quant_pred)
            print("TFLite validation accuracy:", float(np.mean(quant_pred == y_val)))
            print("TFLite command accuracy:",
                  float(np.mean(quant_pred[command_mask] == y_val[command_mask])))


if __name__ == "__main__":
    main()
