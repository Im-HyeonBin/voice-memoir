"""Unpacks the Zeroth-Korean training set (105 Korean speakers, CC BY 4.0) into a single file that is convenient for training.

The flac audio inside the parquet files is decoded and concatenated into one 16-bit raw file (train_audio.int16), and for each sentence
the start position, length and speaker number are kept in train_index.npz. During training this file is not loaded into memory whole;
only the needed parts are read (about 6 GB).

    python tools/prep_zeroth.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "zeroth"


def main() -> None:
    out = SRC / "train_audio.int16"
    offsets, lengths, speakers = [], [], []
    pos = 0
    with open(out, "wb") as f:
        for part in sorted(SRC.glob("train-*.parquet")):
            for batch in pq.ParquetFile(part).iter_batches(batch_size=256, columns=["speaker_id", "audio"]):
                for spk, a in zip(batch.column("speaker_id").to_pylist(), batch.column("audio").to_pylist()):
                    x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="int16")
                    if sr != 16000 or x.ndim != 1 or len(x) < 16000 * 2:
                        continue
                    f.write(x.tobytes())
                    offsets.append(pos)
                    lengths.append(len(x))
                    speakers.append(spk)
                    pos += len(x)
            print(f"{part.name}: 누적 문장 {len(offsets)}개, {pos / 16000 / 3600:.1f}시간", flush=True)
    np.savez(SRC / "train_index.npz", offsets=np.array(offsets, np.int64), lengths=np.array(lengths, np.int64),
             speakers=np.array(speakers, np.int64))
    print(f"화자 {len(set(speakers))}명, 문장 {len(offsets)}개")


if __name__ == "__main__":
    main()
