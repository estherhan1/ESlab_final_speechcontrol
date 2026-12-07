"""
Record raw microphone audio from the board (firmware built with KWS_RECORD_MODE = 1 in kws_config.h).

  python record_board.py --port /dev/cu.usbmodem1203 --seconds 30 --out ../data/board/rec1.wav

Saves float32 WAV at 16 kHz, scaled exactly like the firmware feeds the features
(DFSDM value / 125^3), so it can be replayed through the same pipeline offline.
"""
import argparse
import os
import time

import numpy as np
import serial
from scipy.io import wavfile

HOP = 256
SHIFT = 3            # must match KWS_RECORD_SHIFT in kws_record.c
FS = 1953125.0       # DFSDM Sinc3 FOSR=125 full scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem1203")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--guided", action="store_true", help="print what to say and when (60 s script)")
    ap.add_argument("--hello", action="store_true", help="guided script for hard negatives (hello etc.)")
    args = ap.parse_args()

    s = serial.Serial(args.port, 921600, timeout=0.5)
    s.reset_input_buffer()
    blocks, buf, t0 = [], b"", time.time()
    script = [(0, "請保持安靜（不要說話）"), (10, "說 UP，每 3 秒一次，共 5 次（距離板子 10~15 cm，正常音量）"),
              (27, "說 DOWN，每 3 秒一次，共 5 次"), (44, "說其他話（例如：hello、one、two、three、yes、no、stop、go），避免和 up/down 押韻的字"),
              (56, "再保持安靜")]
    if args.hello:
        script = [(0, "請保持安靜"), (4, "說 HELLO，每 2~3 秒一次，語氣可以變化（約 15 次）"),
                  (45, "說其他常說的話（例如：hey、okay、hello there、what、no、go），每 2 秒一次"),
                  (58, "保持安靜")]
        args.guided = True
    if args.guided:
        args.seconds = max(args.seconds, 62)
    need = int(args.seconds * 16000 / HOP)
    next_cue = 0
    print(f"recording {args.seconds:.0f} s ...")
    while len(blocks) < need and time.time() - t0 < args.seconds + 10:
        buf += s.read(4096)
        while True:
            i = buf.find(b"\xa5\x5a")
            if i < 0 or len(buf) < i + 2 + 2 * HOP:
                break
            blocks.append(np.frombuffer(buf[i + 2:i + 2 + 2 * HOP], dtype="<i2").copy())
            buf = buf[i + 2 + 2 * HOP:]
            t = len(blocks) * HOP / 16000
            if args.guided and next_cue < len(script) and t >= script[next_cue][0]:
                print(f"\n[{t:4.0f} s] >>> {script[next_cue][1]}")
                next_cue += 1
            if len(blocks) % 62 == 0:
                print(f"  {t:5.1f} s", end="\r", flush=True)
    x = np.concatenate(blocks).astype(np.float32) * (1 << SHIFT) / FS
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wavfile.write(args.out, 16000, x)
    print(f"\nsaved {args.out}: {len(x) / 16000:.1f} s, rms {np.sqrt(np.mean((x - x.mean()) ** 2)):.2e}, "
          f"peak {np.abs(x - x.mean()).max():.2e}, clipped {(np.abs(x * FS / (1 << SHIFT)) >= 32767).sum()}")


if __name__ == "__main__":
    main()
