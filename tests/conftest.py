"""Shared test helpers.

To run the whole search flow without a model, there is a fake engine that decides "whose voice it is" from the sound values.
- Samples near +0.5 are the target, samples near -0.5 are another person
- Fingerprint = [share of target samples, share of other-person samples, 0.1], normalized to length 1
So the fingerprint of a segment with two people is mixed too, and removing the other person's samples (the fake extractor) brings it back toward the target.
"""
from __future__ import annotations

import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vm.audio import SR  # noqa: E402
from vm.engine import ECAPA_CAL, VoiceEngine  # noqa: E402
from vm.library import FileRecord  # noqa: E402

ME, OTHER = 0.5, -0.5
DIM = 3

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None and not Path("/opt/homebrew/bin/ffmpeg").exists(),
                                  reason="ffmpeg가 없어요")


def fake_embedding(x: np.ndarray) -> np.ndarray:
    v = np.array([(x > 0.25).mean() if len(x) else 0.0, (x < -0.25).mean() if len(x) else 0.0, 0.1], np.float32)
    return v / np.linalg.norm(v)


class FakeEngine:
    """A fake with only the same shape as VoiceEngine (cal, dim, model, embed, analyze_wave)."""

    def __init__(self, cal=ECAPA_CAL):
        self.cal = cal
        self.dim = DIM
        self.model = "fake"
        self.models_dir = ROOT / "models"
        self.analyzed = 0  # Number of analyze_wave calls (to check whether the cache was used)

    def embed(self, wav: np.ndarray, windows: np.ndarray) -> np.ndarray:
        if len(windows) == 0:
            return np.zeros((0, DIM), np.float32)
        return np.stack([fake_embedding(wav[int(s * SR):int(e * SR)]) for s, e in windows])

    def analyze_wave(self, wav: np.ndarray):
        self.analyzed += 1
        win = VoiceEngine.windows([(0.0, len(wav) / SR)])
        return win, self.embed(wav, win)


class FakeCache:
    """Return the in-memory sound instead of AudioCache."""

    def __init__(self, waves: dict[str, np.ndarray]):
        self.waves = waves

    def get(self, path: str) -> np.ndarray:
        return self.waves[path]

    def slice(self, path: str, start: float, end: float) -> np.ndarray:
        return self.waves[path][int(start * SR):int(end * SR)]


def compose(*parts: tuple[str, float]) -> np.ndarray:
    """Join pieces of ('me'|'other'|'mix'|'quiet', seconds). In 'mix', only 1 of 3 samples is the target."""
    out = []
    for kind, sec in parts:
        n = int(sec * SR)
        if kind == "me":
            out.append(np.full(n, ME, np.float32))
        elif kind == "other":
            out.append(np.full(n, OTHER, np.float32))
        elif kind == "mix":
            x = np.full(n, OTHER, np.float32)
            x[::3] = ME
            out.append(x)
        else:
            out.append(np.zeros(n, np.float32))
    return np.concatenate(out)


def record(engine: FakeEngine, path: str, wav: np.ndarray, when: date | None = date(2020, 5, 1),
           narrowband: bool = False) -> FileRecord:
    win, emb = engine.analyze_wave(wav)
    return FileRecord(path, len(wav) / SR, when, "filename" if when else "unknown", win, emb, narrowband)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()
