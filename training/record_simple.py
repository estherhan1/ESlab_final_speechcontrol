"""簡單的中文指令錄音：電腦麥克風或 STM32 板上麥克風。"""

import argparse
import json
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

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
HOP = 256
PACKET_BYTES = 2 + 2 * HOP


def valid_tag(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("只能使用英文字母、數字、_、-")
    return value


def show_cues(seconds, cues):
    while cues and seconds >= cues[0]:
        cues.pop(0)
        print(f"  [{seconds:4.1f} 秒] 說！", flush=True)


def record_computer(duration, cue_times, device):
    if platform.system() != "Darwin":
        raise RuntimeError("電腦麥克風目前支援 macOS；其他系統請使用板子模式")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
               "-i", f":{device}", "-t", str(duration), "-ac", "1", "-ar", str(SR),
               "-f", "f32le", "pipe:1"]
    chunks = []
    cues = cue_times.copy()
    total = 0
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        except FileNotFoundError as exc:
            raise RuntimeError("找不到 ffmpeg；請先執行 brew install ffmpeg") from exc
        try:
            while total < int(duration * SR):
                raw = process.stdout.read(3200)  # 0.1 s of float32 mono audio
                if not raw:
                    break
                chunk = np.frombuffer(raw, dtype="<f4").copy()
                chunks.append(chunk)
                total += len(chunk)
                show_cues(total / SR, cues)
            process.wait(timeout=10)
        except BaseException:
            process.kill()
            process.wait()
            raise
        if process.returncode != 0 or total < int(duration * SR * 0.9):
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip()
            raise RuntimeError(f"電腦錄音失敗：{detail or '沒有收到足夠音訊'}")
    return np.concatenate(chunks)[:int(duration * SR)]


def record_board(duration, cue_times, requested_port):
    import serial
    from serial.tools import list_ports

    candidates = [p.device for p in list_ports.comports() if "usbmodem" in p.device.lower()]
    if requested_port:
        port = requested_port
    elif len(candidates) == 1:
        port = candidates[0]
    else:
        raise RuntimeError(f"找不到唯一的板子序列埠；請指定 --port。找到：{candidates}")
    blocks, pending, cues = [], b"", cue_times.copy()
    target = int(np.ceil(duration * SR / HOP))
    deadline = time.monotonic() + duration + 15
    with serial.Serial(port, 921600, timeout=0.5) as board:
        board.reset_input_buffer()
        while len(blocks) < target:
            if time.monotonic() > deadline:
                raise RuntimeError("板子錄音逾時；請確認已燒錄錄音韌體，並關閉其他序列埠程式")
            pending += board.read(4096)
            while len(pending) >= PACKET_BYTES and len(blocks) < target:
                start = pending.find(b"\xa5\x5a")
                if start < 0:
                    pending = pending[-1:]
                    break
                if len(pending) - start < PACKET_BYTES:
                    pending = pending[start:]
                    break
                blocks.append(np.frombuffer(
                    pending[start + 2:start + PACKET_BYTES], dtype="<i2").copy())
                pending = pending[start + PACKET_BYTES:]
                show_cues(len(blocks) * HOP / SR, cues)
    # Match the scale used by the existing board recording script.
    audio = np.concatenate(blocks).astype(np.float32) * 8 / 1953125.0
    return audio[:int(duration * SR)], port


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("computer", "board"), default="computer")
    ap.add_argument("--speaker", type=valid_tag,
                    help="說話者代號，例如 esther；請勿填真實姓名")
    ap.add_argument("--session", type=valid_tag,
                    help="這次錄音的代號，例如 room1；換一批請換代號")
    ap.add_argument("--labels", default="faster_10,slower_10,start,stop,mute,shut_up,unmute",
                    help="要錄的指令代號，用逗號分隔")
    ap.add_argument("--repeats", type=int, default=3, help="每句說幾次，預設 3")
    ap.add_argument("--gap", type=float, default=3.0, help="每次說話間隔秒數，預設 3")
    ap.add_argument("--negative-seconds", type=int, default=0,
                    help="另錄一段非指令音訊，預設跳過")
    ap.add_argument("--device", default="0", help="macOS ffmpeg 音訊裝置編號，預設 0")
    ap.add_argument("--list-devices", action="store_true", help="列出電腦錄音裝置")
    ap.add_argument("--port", help="板子序列埠，留空時自動偵測唯一的 usbmodem")
    ap.add_argument("--out", type=Path, default=Path("data/recordings"))
    args = ap.parse_args()
    if args.list_devices:
        subprocess.run(["ffmpeg", "-hide_banner", "-list_devices", "true",
                        "-f", "avfoundation", "-i", ""], check=False)
        return
    if not args.speaker or not args.session:
        ap.error("錄音時須指定 --speaker 和 --session")
    if args.repeats < 1 or args.gap < 2 or args.negative_seconds < 0:
        ap.error("--repeats 至少 1、--gap 至少 2、--negative-seconds 不可小於 0")
    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    if not labels or len(labels) != len(set(labels)) or any(x not in COMMANDS for x in labels):
        ap.error("--labels 必須是不重複的有效指令代號")
    out = args.out / f"{args.speaker}_{args.session}"
    package = args.out / f"{args.speaker}_{args.session}.zip"
    manifest_path = out / f"manifest_{args.speaker}_{args.session}.json"
    if out.exists() or package.exists():
        ap.error(f"{out} 或 {package} 已存在；請換 --session，避免覆蓋或混入舊資料")
    if args.source == "board":
        print("板子模式：請先燒錄 model/KWS_UpDown_record.elf", flush=True)
    else:
        print("電腦模式：第一次使用時，請允許終端機存取麥克風", flush=True)
    print("每句開始前會有 3 秒空白；看到『說！』再說指定句子。", flush=True)
    out.mkdir(parents=True)
    manifest = {"speaker": args.speaker, "session": args.session,
                "source": args.source, "sample_rate": SR, "recordings": []}
    for label in labels + (["negative"] if args.negative_seconds else []):
        phrase = COMMANDS.get(label)
        cues = [3.0 + i * args.gap for i in range(args.repeats)] if phrase else []
        duration = cues[-1] + args.gap + 1 if phrase else args.negative_seconds
        instruction = f"說「{phrase}」{args.repeats} 次" if phrase else "錄一般說話、音樂或環境聲；不要說指令"
        input(f"\n準備{instruction}。按 Enter 開始...")
        print("錄音中...", flush=True)
        try:
            if args.source == "computer":
                samples = record_computer(duration, cues, args.device)
                port = None
            else:
                samples, port = record_board(duration, cues, args.port)
        except Exception as exc:
            raise SystemExit(f"錄音失敗：{exc}") from exc
        filename = f"{label}_{args.speaker}_{args.session}.wav"
        wavfile.write(out / filename, SR, samples.astype(np.float32))
        item = {"file": filename, "label": label, "phrase": phrase,
                "cue_seconds": cues}
        manifest["recordings"].append(item)
        if port:
            manifest["port"] = port
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(f"已存 {filename}（{len(samples) / SR:.1f} 秒）", flush=True)
    with ZipFile(package, "x", compression=ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            archive.write(path, arcname=f"{out.name}/{path.name}")
    print(f"\n完成：{out}")
    print(f"請上傳這個檔案：{package}")


if __name__ == "__main__":
    main()
