"""Dereverberation (WPE).

When recorded from far away, sound reflected off walls follows late and covers the speech. WPE predicts the late reverberation of the
current frame from the past few frames and subtracts it, and needs no training (nara_wpe, MIT).
"""
from __future__ import annotations

import numpy as np

SIZE, SHIFT = 512, 128


def dereverb(x: np.ndarray, taps: int = 10, delay: int = 3, iterations: int = 3) -> np.ndarray:
    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe
    if len(x) < SIZE * 4:
        return x
    Y = stft(x[None].astype(np.float64), size=SIZE, shift=SHIFT).transpose(2, 0, 1)  # (frequency, channel, frame)
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations).transpose(1, 2, 0)
    z = istft(Z, size=SIZE, shift=SHIFT)[0][: len(x)]
    out = np.zeros(len(x), np.float32)
    out[: len(z)] = z
    return out
