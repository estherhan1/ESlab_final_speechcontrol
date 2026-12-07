"""
Train a tiny "up" / "down" keyword spotter for STM32Cube.AI (X-CUBE-AI).

Classes: 0 silence, 1 unknown (any other word), 2 up, 3 down
Input:   (61, 40, 1) mean-normalized log-mel, see features.py
Output:  kws_updown.tflite   int8 weights/activations, float32 input/output  <- import this in X-CUBE-AI
         kws_updown.keras    float model (alternative for X-CUBE-AI)

Usage:
  python train_kws.py --data ../data/sc            # folder that contains up/ down/ _background_noise_/ ...
"""
import argparse
import os
import random

import numpy as np
import tensorflow as tf
from scipy.io import wavfile

import features as F

LABELS = ["silence", "unknown", "up", "down"]
SEED = 1234


def read_wav(path):
    sr, x = wavfile.read(path)
    assert sr == F.SR, path
    if x.dtype.kind == "f":          # board clip: remove DC, bring peak to ~0.3 like the dataset
        x = x.astype(np.float32)     # (features are gain invariant, this only keeps the noise
        x = x - x.mean()             #  augmentation levels meaningful)
        x = x * (0.3 / (np.abs(x).max() + 1e-9))
    else:
        x = x.astype(np.float32) / 32768.0
    if len(x) < F.N_SAMPLES:
        x = np.pad(x, (0, F.N_SAMPLES - len(x)))
    return x[:F.N_SAMPLES]


def load_split_lists(root):
    def rd(name):
        with open(os.path.join(root, name)) as f:
            return set(l.strip() for l in f if l.strip())
    return rd("validation_list.txt"), rd("testing_list.txt")


def collect(root, unknown_ratio, edge_ratio=0.6):
    """Return {split: [(relpath, label_idx)]}."""
    val, test = load_split_lists(root)
    words = [d for d in sorted(os.listdir(root))
             if os.path.isdir(os.path.join(root, d)) and not d.startswith("_")]
    items = {"train": [], "val": [], "test": []}
    unknown = {"train": [], "val": [], "test": []}
    for w in words:
        for fn in sorted(os.listdir(os.path.join(root, w))):
            if not fn.endswith(".wav"):
                continue
            rel = f"{w}/{fn}"
            split = "val" if rel in val else "test" if rel in test else "train"
            if w == "up":
                items[split].append((rel, 2))
            elif w == "down":
                items[split].append((rel, 3))
            else:
                unknown[split].append((rel, 1))
    rng = random.Random(SEED)
    for s in items:
        n_kw = len(items[s])
        rng.shuffle(unknown[s])
        items[s] += unknown[s][: int(n_kw * unknown_ratio)]
        # silence placeholders, filled from background noise at load time
        items[s] += [(None, 0)] * int(n_kw * 0.25)
        # "edge" negatives: any word (also up/down) shifted so only a cut-off piece
        # sits at the start/end of the 1 s window -> unknown. In streaming, the window
        # slides past every word, and the model must only fire on a complete word.
        pool = [r for r, _ in items[s] if r is not None]
        items[s] += [("EDGE:" + rng.choice(pool), 1) for _ in range(int(n_kw * edge_ratio))]
        rng.shuffle(items[s])
    return items


def board_word_items(d, rep_kw=60, rep_unk=30, rep_edge=20):
    """Labelled 1 s clips from the board (data/board_words/{up,down,unknown}/*.wav), oversampled.
    Absolute paths, so os.path.join(root, path) returns them unchanged."""
    items = []
    if not d or not os.path.isdir(d):
        return items
    for lab, y, rep in (("up", 2, rep_kw), ("down", 3, rep_kw), ("unknown", 1, rep_unk),
                        ("unknown_hard", 1, rep_kw),    # words that were confused (e.g. hello -> down)
                        ("unknown_stream", 1, 10)):     # same words at every sliding-window position
        sub = os.path.join(d, lab)
        if not os.path.isdir(sub):
            continue
        for fn in sorted(os.listdir(sub)):
            if fn.endswith(".wav"):
                pth = os.path.abspath(os.path.join(sub, fn))
                items += [(pth, y)] * rep
                if y in (2, 3):
                    items += [("EDGE:" + pth, 1)] * rep_edge
    return items


def load_noise(root):
    d = os.path.join(root, "_background_noise_")
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".wav"):
            sr, x = wavfile.read(os.path.join(d, fn))
            out.append(x.astype(np.float32) / 32768.0)
    return out


def random_noise(noise, rng, n=F.N_SAMPLES):
    clip = noise[rng.integers(len(noise))]
    s = rng.integers(0, len(clip) - n)
    return clip[s:s + n]


def load_board_noise(d):
    """Noise-only recordings from the board (record_board.py), used to match the real mic."""
    if not d or not os.path.isdir(d):
        return []
    out = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".wav"):
            _, x = wavfile.read(os.path.join(d, fn))
            if len(x) > F.N_SAMPLES:
                out.append(x.astype(np.float32))
    return out


def add_board_noise(x, board, rng, snr_lo=0.0, snr_hi=20.0):
    """Mix a random 1 s crop of real board noise into x at a random SNR (dB, speech part only)."""
    n = random_noise(board, rng)
    n = n - n.mean()
    fr = x[: F.N_SAMPLES // 256 * 256].reshape(-1, 256)
    e = np.sort((fr ** 2).mean(1))[::-1]
    p_sig = e[: max(1, len(e) // 4)].mean()            # loudest 25% of frames ~ the word
    p_noise = (n ** 2).mean() + 1e-20
    snr = rng.uniform(snr_lo, snr_hi)
    g = np.sqrt(p_sig / (p_noise * 10 ** (snr / 10)))
    return x + g * n


def make_features(items, root, noise, augment, rng, copies=1, batch=1024, board=()):
    """Return (features [N,61,40,1], labels [N]). Audio is converted in batches to save RAM."""
    feats, xs, ys = [], [], []
    for _ in range(copies):
        for rel, y in items:
            if rel is None:  # silence: background noise at a random level (sometimes near zero)
                if board and rng.random() < 0.5:
                    x = random_noise(board, rng) * rng.uniform(0.3, 3.0)
                else:
                    level = rng.choice([0.0, 0.001, 0.01, 0.05, 0.2, 0.5])
                    x = random_noise(noise, rng) * level + rng.normal(0, 1e-4, F.N_SAMPLES).astype(np.float32)
            elif rel.startswith("EDGE:"):
                x = read_wav(os.path.join(root, rel[5:]))
                shift = int(rng.uniform(0.55, 0.85) * F.SR) * (1 if rng.random() < 0.5 else -1)
                x = np.roll(x, shift)
                if shift > 0:
                    x[:shift] = 0
                else:
                    x[shift:] = 0
                x *= rng.uniform(0.3, 1.5)
                if board and rng.random() < 0.7:
                    x = add_board_noise(x, board, rng)
                elif rng.random() < 0.8:
                    x += random_noise(noise, rng) * rng.uniform(0.0, 0.15)
                x += rng.normal(0, 1e-4, F.N_SAMPLES).astype(np.float32)
            else:
                x = read_wav(os.path.join(root, rel))
                if augment:
                    shift = int(rng.integers(-1600, 1601))            # +-100 ms
                    x = np.roll(x, shift)
                    if shift > 0:
                        x[:shift] = 0
                    elif shift < 0:
                        x[shift:] = 0
                    x *= rng.uniform(0.3, 1.5)                        # gain
                    if board and rng.random() < 0.7:                  # real board mic noise, 0-20 dB SNR
                        x = add_board_noise(x, board, rng)
                    elif rng.random() < 0.8:                          # add background noise
                        x += random_noise(noise, rng) * rng.uniform(0.0, 0.15)
                x += rng.normal(0, 1e-4, F.N_SAMPLES).astype(np.float32)  # mic self noise
            xs.append(x.astype(np.float32))
            ys.append(y)
            if len(xs) == batch:
                feats.append(F.features(np.stack(xs)))
                xs = []
    if xs:
        feats.append(F.features(np.stack(xs)))
    return np.concatenate(feats)[..., None], np.array(ys, dtype=np.int32)


def build_model():
    """Small DS-CNN, about 8k parameters, ~0.35 M MACs (~30 ms on STM32L4 @ 80 MHz).
    Downsample early (conv stride 2 + max-pool) so the heavy layers run on a 15x10 map."""
    L = tf.keras.layers
    inp = L.Input((F.N_FRAMES, F.N_MEL, 1))
    x = L.Conv2D(16, (5, 3), strides=(2, 2), padding="same", use_bias=False)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.MaxPooling2D(2)(x)
    for filters in (32, 48, 64):
        x = L.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.Conv2D(filters, 1, use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.2)(x)
    out = L.Dense(len(LABELS), activation="softmax")(x)
    return tf.keras.Model(inp, out, name="kws_updown")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "sc"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "model"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--board-words", default=os.path.join(os.path.dirname(__file__), "..", "data", "board_words"),
                    help="folder with up/ down/ unknown/ 1 s clips recorded on the board (train only)")
    ap.add_argument("--board-noise", default=os.path.join(os.path.dirname(__file__), "..", "data", "board_noise"),
                    help="folder of noise-only board recordings (empty/missing = do not use)")
    ap.add_argument("--unknown-ratio", type=float, default=1.0, help="unknown samples per keyword sample")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)

    items = collect(args.data, args.unknown_ratio)
    bw = board_word_items(args.board_words)
    if bw:
        items["train"] += bw
        random.Random(SEED).shuffle(items["train"])
        print("board word clips (after oversampling):", len(bw))
    noise = load_noise(args.data)
    board = load_board_noise(args.board_noise)
    print("board noise files:", len(board))
    for s in items:
        cnt = np.bincount([y for _, y in items[s]], minlength=4)
        print(s, dict(zip(LABELS, cnt.tolist())))

    print("computing features ...")
    x_train, y_train = make_features(items["train"], args.data, noise, True, rng, copies=2, board=board)
    x_val, y_val = make_features(items["val"], args.data, noise, False, rng)
    x_test, y_test = make_features(items["test"], args.data, noise, False, rng)
    print("train", x_train.shape, "val", x_val.shape, "test", x_test.shape)

    model = build_model()
    model.summary()
    steps = int(np.ceil(len(x_train) / 128)) * args.epochs
    model.compile(
        optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(3e-3, steps)),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, batch_size=128, epochs=args.epochs,
              validation_data=(x_val, y_val), verbose=2)

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"float test accuracy: {acc:.4f}")
    model.save(os.path.join(args.out, "kws_updown.keras"))

    # ---- int8 post-training quantization, float32 I/O ----
    def rep():
        idx = rng.choice(len(x_train), 500, replace=False)
        for i in idx:
            yield [x_train[i:i + 1]]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    # keep inference_input_type / inference_output_type = float32 (firmware feeds float)
    tfl = conv.convert()
    path = os.path.join(args.out, "kws_updown.tflite")
    with open(path, "wb") as f:
        f.write(tfl)
    print("wrote", path, len(tfl), "bytes")

    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    ii, oo = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    pred = []
    for i in range(len(x_test)):
        interp.set_tensor(ii, x_test[i:i + 1])
        interp.invoke()
        pred.append(int(np.argmax(interp.get_tensor(oo))))
    pred = np.array(pred)
    print(f"int8 test accuracy: {(pred == y_test).mean():.4f}")
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y_test, pred):
        cm[t, p] += 1
    print("confusion matrix (rows = true, cols = predicted):", LABELS)
    print(cm)

    # small validation set for X-CUBE-AI "Validate on target / desktop" (optional)
    np.save(os.path.join(args.out, "val_x.npy"), x_test[:200])
    np.save(os.path.join(args.out, "val_y.npy"),
            tf.keras.utils.to_categorical(y_test[:200], 4).astype(np.float32))


if __name__ == "__main__":
    main()
