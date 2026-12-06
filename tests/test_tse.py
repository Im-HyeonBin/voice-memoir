"""Target speaker extraction wrapper (vm/tse.py): loading weights, output shape, not re-extracting the same segment.

Uses randomly initialized weights saved to disk in place of trained ones (only the shape and cache behavior are checked).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vm.audio import SR
from vm.tse import TDSpeakerBeam, Extractor


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    torch.manual_seed(0)
    net = TDSpeakerBeam()
    state = {**net.state_dict(), "loss.weight": torch.zeros(1)}  # Other keys are allowed to be mixed in, as in an ESPnet checkpoint
    path = tmp_path_factory.mktemp("tse") / "random.pth"
    torch.save(state, path)
    return path


def test_output_shape_and_level(weights):
    ext = Extractor(weights, "cpu")
    rng = np.random.default_rng(0)
    mix = rng.standard_normal(SR).astype(np.float32) * 0.1
    out = ext(mix, rng.standard_normal(SR // 2).astype(np.float32) * 0.1)
    assert out.shape == mix.shape and out.dtype == np.float32
    assert np.abs(out).max() == pytest.approx(0.9, abs=1e-4)  # Scale so the final value is 0.9


def test_cache_hits_and_lru(weights, monkeypatch):
    ext = Extractor(weights, "cpu")
    monkeypatch.setattr(Extractor, "CACHE", 2)
    runs = []
    real = ext._run
    ext._run = lambda m, e: runs.append(1) or real(m, e)
    rng = np.random.default_rng(1)
    mix = rng.standard_normal(SR // 2).astype(np.float32) * 0.1
    enroll = rng.standard_normal(SR // 2).astype(np.float32) * 0.1
    first = ext(mix, enroll, key=("a.wav", 1.0, 1.5))
    again = ext(mix, enroll, key=("a.wav", 1.0, 1.5))
    assert len(runs) == 1 and ext.hits == 1
    assert np.allclose(first, again, atol=1e-3)  # Keep half precision

    ext(mix, enroll * 0.5, key=("a.wav", 1.0, 1.5))  # Re-extract when the reference voice changes
    assert len(runs) == 2
    ext(mix, enroll, key=("b.wav", 0.0, 0.5))
    ext(mix, enroll, key=("c.wav", 0.0, 0.5))  # The oldest entry is evicted
    ext(mix, enroll, key=("a.wav", 1.0, 1.5))
    assert len(runs) == 5
    ext(mix, enroll)  # Nothing is stored without a key
    assert len(ext._cache) == 2
