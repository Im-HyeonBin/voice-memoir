"""Builds recording conditions (noise, reverberation) for training and testing.

Sounds for training and testing are separated by source, so that testing on trained sounds does not inflate scores.
- Training: simulated room responses (simulated_rirs) and point-source noises (pointsource_noises) from OpenSLR 28,
  and babble made by overlaying several Zeroth training speakers
- Testing: measured room responses from OpenSLR 28 (RWCP, AIR and REVERB 2014 in real_rirs_isotropic_noises),
  real DEMAND noise (cafe, restaurant, living room, square, bus), and speech from another corpus (Pansori TEDx) played as TV sound

Downloaded archives are placed under data/ and unpacked on first use.
"""
from __future__ import annotations

import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SR = 16000
DEMAND_ENVS = {"카페": "PCAFETER", "식당": "PRESTO", "거실": "DLIVING", "광장": "SPSQUARE", "버스": "TBUS"}


def _unzip(zpath: Path, dest: Path, marker: str) -> Path:
    if not (dest / marker).exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
    return dest / marker


def _mono(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, (path, sr)
    return x[:, 0]


# -- Room reverberation ------------------------------------

@lru_cache(maxsize=1)
def rir_paths(split: str) -> tuple[Path, ...]:
    base = _unzip(DATA / "rirs" / "rirs_noises.zip", DATA / "rirs", "RIRS_NOISES")
    if split == "train":
        return tuple(sorted((base / "simulated_rirs").rglob("*.wav")))
    real = base / "real_rirs_isotropic_noises"
    # 325 measured responses: 36 from REVERB 2014, 182 from RWCP, 107 from AIR
    return tuple(sorted(p for p in real.glob("*.wav")
                        if ("_rir_" in p.name or p.name.startswith("air_")) and "noise" not in p.name))


def load_rir(path: Path) -> np.ndarray:
    h = _mono(path)
    peak = int(np.argmax(np.abs(h)))
    h = h[max(0, peak - int(0.002 * SR)):]  # From just before the direct sound: the speech onset time stays the same even with reverberation applied
    return (h / (np.sqrt(np.sum(h ** 2)) + 1e-9)).astype(np.float32)


def apply_rir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    y = fftconvolve(x, h)[: len(x)]
    return (y * np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9)).astype(np.float32)


# -- Noise -------------------------------------------------

@lru_cache(maxsize=1)
def train_noise_paths() -> tuple[Path, ...]:
    base = _unzip(DATA / "rirs" / "rirs_noises.zip", DATA / "rirs", "RIRS_NOISES")
    return tuple(sorted((base / "pointsource_noises").glob("*.wav")))


@lru_cache(maxsize=8)
def demand(env: str) -> tuple[np.ndarray, ...]:
    """A 16-channel recording (5 minutes each) of one DEMAND environment. Microphone positions differ per channel, so each is used as a different noise."""
    name = DEMAND_ENVS.get(env, env)
    base = _unzip(DATA / "demand" / f"{name}_16k.zip", DATA / "demand", name)
    return tuple(_mono(p) for p in sorted(base.glob("ch*.wav")))


def crop_noise(n: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    if len(n) < length:
        n = np.tile(n, length // max(1, len(n)) + 1)
    a = int(rng.integers(0, len(n) - length + 1))
    return n[a:a + length]


def add_noise(x: np.ndarray, n: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mixes in noise that is snr_db quieter than the speech level."""
    n = crop_noise(n, len(x), rng)
    px = np.mean(x ** 2) + 1e-12
    pn = np.mean(n ** 2) + 1e-12
    return (x + n * np.sqrt(px / pn * 10 ** (-snr_db / 10))).astype(np.float32)


def level(x: np.ndarray, rms: float = 0.05) -> np.ndarray:
    return (x * rms / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)
