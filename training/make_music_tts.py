"""Generate exact Music Studio Mandarin command clips with installed macOS voices.

Run in a regular macOS Terminal because the automated workspace sandbox cannot
access the system speech service. No microphone or board is required.
"""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile


COMMANDS = {
    "mode_tuner": "調音模式",
    "mode_metronome": "節拍模式",
    "mode_both": "一起使用",
    "faster_10": "快十拍",
    "slower_10": "慢十拍",
    "start": "開始",
    "stop": "停止",
    "mute": "靜音",
    "shut_up": "閉嘴",
    "unmute": "開聲音",
}
SR = 16000
WINDOW = 24000  # 1.5 s candidate model


def voices(locales):
    output = subprocess.run(["say", "-v", "?"], check=True, capture_output=True,
                            text=True).stdout
    names = []
    for line in output.splitlines():
        for locale in locales:
            if re.search(rf"\b{re.escape(locale)}\b", line):
                name = line.split(locale, 1)[0].strip()
                if name and (locale, name) not in names:
                    names.append((locale, name))
    return names


def center_clip(x):
    integer = np.issubdtype(x.dtype, np.integer)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x.astype(np.float32)
    if integer:
        x /= 32768.0
    if not len(x):
        return None
    win = 320
    env = np.convolve(np.abs(x), np.ones(win, np.float32) / win, mode="same")
    active = np.flatnonzero(env > max(float(env.max()) * 0.025, 1e-5))
    if not len(active):
        return None
    lo, hi = max(0, int(active[0]) - 800), min(len(x), int(active[-1]) + 800)
    part = x[lo:hi]
    if len(part) > WINDOW:
        return None
    out = np.zeros(WINDOW, np.float32)
    start = (WINDOW - len(part)) // 2
    out[start:start + len(part)] = part
    peak = float(np.max(np.abs(out)))
    if peak:
        out *= 0.5 / peak
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/tts_music"))
    ap.add_argument("--rates", type=int, nargs="+", default=[190, 230, 270])
    ap.add_argument("--locales", nargs="+", default=["zh_TW"],
                    help="installed macOS Chinese voice locales, e.g. zh_CN")
    args = ap.parse_args()
    found = voices(args.locales)
    if not found:
        ap.error("找不到已安裝的 zh_TW 系統語音")
    print("中文聲線：", ", ".join(f"{name} [{locale}]" for locale, name in found),
          flush=True)
    total, skipped = 0, 0
    with tempfile.TemporaryDirectory() as temp:
        raw_path = Path(temp) / "speech.wav"
        for label, phrase in COMMANDS.items():
            dest = args.out / label
            dest.mkdir(parents=True, exist_ok=True)
            for i, (locale, voice) in enumerate(found):
                for rate in args.rates:
                    prefix = "" if args.locales == ["zh_TW"] else f"{locale}_"
                    path = dest / f"{prefix}voice{i:02d}_rate{rate}.wav"
                    if path.exists():
                        continue
                    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o",
                                    str(raw_path), "--data-format=LEI16@16000", phrase],
                                   check=True, capture_output=True)
                    sr, raw = wavfile.read(raw_path)
                    if sr != SR:
                        raise RuntimeError(f"unexpected sample rate from say: {sr}")
                    clip = center_clip(raw)
                    if clip is None:
                        skipped += 1
                        continue
                    wavfile.write(path, SR, (clip * 32767).astype(np.int16))
                    total += 1
            print(f"{phrase}: {len(list(dest.glob('*.wav')))} clips", flush=True)
    print(f"完成：新增 {total} 段，跳過 {skipped} 段。輸出：{args.out}")
    if total == 0:
        raise SystemExit("沒有產生可用音檔；請確認 macOS 中文聲線能正常發聲")


if __name__ == "__main__":
    main()
