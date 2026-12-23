"""Turn ASCEND parquet files into one 16 kHz WAV per speaker, for non-command speech.

Segments whose transcript contains a Music Studio command word are dropped.
Needs pyarrow. Usage: import_ascend.py FILE.parquet OUT_DIR
"""
import io
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.io import wavfile

COMMAND_WORDS = ("开始", "開始", "停止", "静音", "靜音", "闭嘴", "閉嘴", "开声音", "開聲音",
                 "十拍", "调音", "調音", "节拍", "節拍", "一起使用")


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    speakers, dropped, seen = {}, 0, 0
    for batch in pq.ParquetFile(source).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            seen += 1
            if any(w in row["transcription"].replace(" ", "") for w in COMMAND_WORDS):
                dropped += 1
                continue
            sr, x = wavfile.read(io.BytesIO(row["audio"]["bytes"]))
            assert sr == 16000 and x.dtype == np.int16 and x.ndim == 1, row["id"]
            speakers.setdefault(row["original_speaker_id"], []).append(x)
    total = 0
    for speaker, clips in speakers.items():
        x = np.concatenate(clips)
        total += len(x)
        wavfile.write(out / f"ascend_speaker{speaker}.wav", 16000, x)
    info = {"source": source.name, "segments": seen, "dropped_command_words": dropped,
            "speakers": sorted(speakers), "minutes": round(total / 16000 / 60, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
