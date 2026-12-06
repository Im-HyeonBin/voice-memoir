"""Loads Pansori-TEDxKR (41 speakers from Korean TEDx talks, CC BY-NC-ND 4.0) for testing. It is not used for training.

Unlike Zeroth, which is read speech, this is speech recorded in real lecture halls, used to check that results hold in a different recording environment.
Folder structure: <speaker>/<video ID>/<speaker>-<video ID>-<number>.flac
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "pansori" / "pansori-tedxkr-corpus-1.0"


def load(per_speaker: int = 15, min_sec: float = 2.5) -> tuple[list[np.ndarray], np.ndarray]:
    utts, spk = [], []
    for k, d in enumerate(sorted(p for p in BASE.iterdir() if p.is_dir())):
        mine = []
        for f in sorted(d.rglob("*.flac")):
            x, sr = sf.read(f, dtype="float32")
            if sr == 16000 and x.ndim == 1 and len(x) >= min_sec * sr:
                mine.append(x)
            if len(mine) >= per_speaker:
                break
        if len(mine) >= 5:  # Drop speakers with too few sentences
            utts += mine
            spk += [k] * len(mine)
    return utts, np.array(spk)
