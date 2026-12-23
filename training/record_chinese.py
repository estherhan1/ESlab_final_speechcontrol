"""Guided board recording for the first Music Studio Chinese command set.

Flash model/KWS_UpDown_record.elf first. The user only needs to speak at each cue.
Each command is saved as a separate 16 kHz WAV with a JSON cue manifest.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import serial
from serial.tools import list_ports
from scipy.io import wavfile

from record_board import FS, HOP, SHIFT


COMMANDS = (
    ("mode_tuner", "調音模式"),
    ("mode_metronome", "節拍模式"),
    ("mode_both", "一起使用"),
    ("faster_10", "快十拍"),
    ("slower_10", "慢十拍"),
    ("start", "開始"),
    ("stop", "停止"),
    ("mute", "靜音"),
    ("shut_up", "閉嘴"),
    ("unmute", "開聲音"),
)
SR = 16000
PACKET_BYTES = 2 + 2 * HOP


def choose_port(requested):
    if requested:
        return requested
    candidates = [p.device for p in list_ports.comports() if "usbmodem" in p.device.lower()]
    if len(candidates) != 1:
        raise SystemExit(f"找不到唯一的 STM32 序列埠；請用 --port 指定。找到：{candidates}")
    return candidates[0]


def capture(board, duration, cues):
    """Read complete framed DMA blocks and show cues based on captured audio time."""
    board.reset_input_buffer()
    blocks, pending = [], b""
    target_blocks = int(np.ceil(duration * SR / HOP))
    next_cue = 0
    deadline = time.monotonic() + duration + 15.0
    while len(blocks) < target_blocks:
        if time.monotonic() > deadline:
            raise RuntimeError("錄音逾時；請檢查錄音韌體、序列埠或 USB 連線")
        pending += board.read(4096)
        while len(pending) >= PACKET_BYTES and len(blocks) < target_blocks:
            start = pending.find(b"\xa5\x5a")
            if start < 0:
                pending = pending[-1:]
                break
            if len(pending) - start < PACKET_BYTES:
                pending = pending[start:]
                break
            raw = pending[start + 2:start + PACKET_BYTES]
            blocks.append(np.frombuffer(raw, dtype="<i2").copy())
            pending = pending[start + PACKET_BYTES:]
            seconds = len(blocks) * HOP / SR
            while next_cue < len(cues) and seconds >= cues[next_cue]:
                print(f"  [{seconds:5.1f} 秒] 說！", flush=True)
                next_cue += 1
    samples = np.concatenate(blocks).astype(np.float32) * (1 << SHIFT) / FS
    samples = samples[:int(round(duration * SR))]
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", help="STM32 序列埠；留空時自動找唯一的 usbmodem")
    ap.add_argument("--out", default="data/board/chinese", help="輸出資料夾")
    ap.add_argument("--speaker", required=True, help="說話者代號，例如 speaker1")
    ap.add_argument("--session", required=True, help="錄音場次代號，例如 session1")
    ap.add_argument("--repeats", type=int, default=20, help="每句重複次數，預設 20")
    ap.add_argument("--gap", type=float, default=3.0, help="每次提示的間隔秒數，預設 3")
    ap.add_argument("--negative-seconds", type=int, default=180,
                    help="最後錄非指令聲音的秒數；設 0 可跳過")
    ap.add_argument("--only", help="只錄指定指令，以逗號分隔 label，例如 start,stop")
    args = ap.parse_args()
    if args.repeats < 1 or args.gap < 2 or args.negative_seconds < 0:
        ap.error("repeats 須至少 1、gap 須至少 2 秒、negative-seconds 不可為負")
    commands = COMMANDS
    if args.only:
        selected = set(args.only.split(","))
        valid = {name for name, _ in COMMANDS}
        if not selected <= valid:
            ap.error("未知指令：" + ", ".join(sorted(selected - valid)))
        commands = tuple(item for item in COMMANDS if item[0] in selected)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.speaker}_{args.session}"
    files = [out / f"{name}_{tag}.wav" for name, _ in commands]
    if args.negative_seconds:
        files.append(out / f"negative_{tag}.wav")
    manifest_path = out / f"manifest_{tag}.json"
    existing = [str(p) for p in [*files, manifest_path] if p.exists()]
    if existing:
        ap.error("以下檔案已存在，請改 session 名稱，避免覆蓋：" + ", ".join(existing))

    port = choose_port(args.port)
    print(f"使用 {port}，921600 baud。請確認已燒錄錄音韌體。")
    print("每段前 3 秒保持安靜；看到『說！』就說畫面上的句子。每段之間可以休息。")
    manifest = {"speaker": args.speaker, "session": args.session,
                "sample_rate": SR, "port": port, "recordings": []}
    with serial.Serial(port, 921600, timeout=0.5) as board:
        for idx, ((name, phrase), path) in enumerate(zip(commands, files), 1):
            input(f"\n{idx}/{len(commands)}：準備說「{phrase}」。按 Enter 開始...")
            print(f"請只說「{phrase}」，每次變換語速、音量或距離。")
            cues = [3.0 + i * args.gap for i in range(args.repeats)]
            samples = capture(board, cues[-1] + args.gap + 1.0, cues)
            wavfile.write(path, SR, samples)
            manifest["recordings"].append({"file": path.name, "label": name,
                                            "phrase": phrase, "cue_seconds": cues})
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            print(f"已存 {path}（{len(samples) / SR:.1f} 秒）")
        if args.negative_seconds:
            path = files[-1]
            input("\n最後錄非指令聲音：一般聊天、相近詞、敲擊與環境聲。按 Enter 開始...")
            samples = capture(board, args.negative_seconds, [])
            wavfile.write(path, SR, samples)
            manifest["recordings"].append({"file": path.name, "label": "negative",
                                            "phrase": None, "cue_seconds": []})
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            print(f"已存 {path}（{len(samples) / SR:.1f} 秒）")
    print(f"\n完成。提示時間已存到 {manifest_path}")


if __name__ == "__main__":
    main()
