"""Tests that run with the real model. They are skipped when the weights or the test sets are missing (the repository includes neither).

- That accuracy on the hard set (bench/hard, built by tools/make_hard_benchmark.py) does not fall far below the record
- That clicking through the interface (app.py) from start to end causes no errors
On the Mac only inference is run (training happens only on the server).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from conftest import ROOT, needs_ffmpeg

KO_WEIGHTS = ROOT / "models" / "alt" / "voxblink2_samresnet34_ko" / "avg_model.pt"
HARD = ROOT / "bench" / "hard"
REF = ROOT / "demo_sources" / "참고음성_본인_7초.wav"
TRAPS = ("2023 뉴스 녹화.m4a", "통화녹음 2025-03-02.mp3")  # Recordings without the target (TV news, another person's call)

pytestmark = [
    needs_ffmpeg,
    pytest.mark.skipif(not KO_WEIGHTS.exists(), reason="한국어 학습 모델 가중치가 없어요"),
    pytest.mark.skipif(not HARD.exists() or not REF.exists(), reason="어려운 세트가 없어요(tools/make_hard_benchmark.py)"),
]


@pytest.fixture(scope="module")
def hard():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from evaluate import Scorer

    from vm import audio
    from vm.engine import KO_MODEL, VoiceEngine
    from vm.library import Library
    from vm.speakers import discover_speakers, target_from_reference
    eng = VoiceEngine(ROOT / "models", "auto", KO_MODEL)
    records = Library(eng, ROOT / ".cache").scan(HARD)
    cache = audio.AudioCache(max_files=16)
    clusters = discover_speakers(records, eng, cache)
    target = target_from_reference(eng, audio.decode(REF), clusters)
    scorer = Scorer(records, json.loads((ROOT / "bench" / "hard_truth.json").read_text()))
    return eng, records, cache, target, scorer


def test_hard_set_accuracy_and_traps(hard):
    from vm.speakers import find_clips
    eng, records, cache, target, scorer = hard
    s = scorer.score(find_clips(records, target, eng, cache))
    # Record (bench/server/eval_hard_ko_l3.txt, default threshold): about 70% of speech found, about 2 s wrongly included
    assert s["found_speech"] >= 0.60, s["found_speech"]
    assert s["wrong_sec"] <= 3.0, s["wrong_sec"]
    for trap in TRAPS:
        assert s["per_file"][trap]["wrong"] == 0, trap  # Nothing is included in recordings without the target


def test_stricter_level_never_finds_more(hard):
    from vm.speakers import find_clips
    eng, records, cache, target, scorer = hard
    found = [scorer.score(find_clips(records, target, eng, cache, t))["wrong_sec"] for t in eng.cal.levels]
    assert all(a >= b - 1e-6 for a, b in zip(found, found[1:]))  # Stricter settings do not increase the wrongly included time


def test_app_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception
    next(t for t in at.text_input if t.label == "녹음 폴더 위치").set_value(str(HARD))  # The order of the input fields differs by environment, so find them by name
    next(b for b in at.button if b.label == "불러오기").click().run()
    assert not at.exception
    assert {Path(r.path).parent for r in at.session_state["records"]} == {HARD}  # Whether that folder was really loaded
    clusters = at.session_state["clusters"]
    assert clusters, "목소리를 하나도 못 찾았어요"
    biggest = max(clusters, key=lambda c: c.seconds)
    next(cb for cb in at.checkbox if cb.key == f"pick_{biggest.index}").check()
    at.run()
    next(b for b in at.button if b.label == "고른 목소리로 찾기").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert re.search(r"\d+개 해에서 모두 [\d.]+초", text), "결과 요약 문구가 없어요"
    at.select_slider[0].set_value(at.select_slider[0].options[-1]).run()  # Strictest
    assert not at.exception


ECAPA_DIR = ROOT / "models" / "ecapa"


@pytest.mark.skipif(not (ECAPA_DIR / "embedding_model.ckpt").exists(), reason="ECAPA 가중치가 없어요")
def test_worker_processes_do_not_rerun_main(tmp_path, monkeypatch):
    """Streamlit runs app.py as __main__. When a scan worker (spawn) re-ran that file it died and the scan failed."""
    import sys
    import types

    from vm import audio
    from vm.engine import VoiceEngine
    from vm.library import Library

    from conftest import compose
    bomb = tmp_path / "bomb_app.py"
    bomb.write_text("raise RuntimeError('작업자가 화면 파일을 다시 실행했다')\n")
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = str(bomb)
    monkeypatch.setitem(sys.modules, "__main__", fake_main)
    folder = tmp_path / "녹음"
    folder.mkdir()
    for i in range(3):
        audio.write_wav(folder / f"{i}.wav", compose(("me", 2)) * 0.1)
    eng = VoiceEngine(ROOT / "models", "cpu", "ecapa")
    in_parent = []
    real = eng.analyze_wave
    eng.analyze_wave = lambda wav: in_parent.append(1) or real(wav)
    progress = []
    records = Library(eng, tmp_path / "cache").scan(folder, devices=["cpu", "cpu"],
                                                    progress=lambda i, n, name: progress.append(i))
    assert len(records) == 3 and not any(r.error for r in records)
    assert in_parent == [], "작업자가 죽어 이 프로세스가 대신 계산했어요"
    assert progress[-1] == 3
    assert sys.modules["__main__"] is fake_main  # Restore afterwards
