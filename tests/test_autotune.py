"""Decisions of the auto-improvement loop (tools/autotune.py): target score, constraints, reaching the target, applying the knobs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import autotune as at  # noqa: E402
import expdriver  # noqa: E402

CFG = json.loads((ROOT / "bench" / "autotune" / "config.json").read_text(encoding="utf-8"))
BASE = {"ami": {"참고": {"찾은 비율": 62, "다른 사람": 1.3}, "자동1": {"찾은 비율": 62, "다른 사람": 1.4},
                "참고+확인": {"찾은 비율": 66}},
        "ami_dev": {"참고": {"찾은 비율": 60, "다른 사람": 2.5}, "자동1": {"찾은 비율": 60, "다른 사람": 1.0}},
        "msdwild": {"참고": {"찾은 비율": 81, "다른 사람": 25.4}, "자동": {"찾은 비율": 80, "다른 사람": 15.3}},
        "hard": {"참고": {"찾은 비율": 65, "잘못 담음(초)": 1.7}}}


def test_objective_counts_progress_to_targets():
    assert at.objective(BASE, CFG) < 0.1
    s = json.loads(json.dumps(BASE))
    s["ami"]["참고"]["찾은 비율"] = s["ami_dev"]["참고"]["찾은 비율"] = 70
    s["msdwild"]["참고"]["다른 사람"], s["msdwild"]["자동"]["다른 사람"] = 10, 8
    assert abs(at.objective(s, CFG) - 3.0) < 1e-9 and at.targets_met(s, CFG)
    assert not at.targets_met(BASE, CFG)
    assert at.objective({"ami": BASE["ami"]}, CFG) is None  # Nothing is decided when a stage-1 set is missing


def test_violations_guard_other_sets_and_limits():
    s = json.loads(json.dumps(BASE))
    s["ami"]["참고"]["다른 사람"] = 2.5
    s["msdwild"]["참고"]["찾은 비율"] = 70
    why = at.violations(s, CFG, BASE, 1)
    assert any("ami.참고.다른 사람" in w for w in why) and any("msdwild.참고.찾은 비율" in w for w in why)
    s = json.loads(json.dumps(BASE))
    s["ami_dev"]["자동1"]["다른 사람"] = 1.8  # Up 0.8 from a reference of 1.0
    assert any("ami_dev.자동1.다른 사람" in w for w in at.violations(s, CFG, BASE, 1))
    cfg = dict(CFG, stage2=["hard"])
    s = json.loads(json.dumps(BASE))
    s["hard"]["참고"]["잘못 담음(초)"] = 3.0
    assert any("hard.참고" in w for w in at.violations(s, cfg, BASE, 2))
    assert at.violations(BASE, cfg, BASE, 2) == []


def test_knob_application(tmp_path):
    knob = {"name": "vm.speakers.CHAIN_MIN_SEC", "kind": "const", "default": 8.0}
    spec = at.with_knob({"const": {}}, knob, 12.0)
    assert at.current(spec, knob) == 12.0 and at.current({}, knob) == 8.0
    assert at.spec_id(spec) != at.spec_id({"const": {}})
    import vm.engine as E
    import vm.library as L
    import vm.speakers as S
    old = (S.CHAIN_MIN_SEC, E.VAD_THRESHOLD, L.default_devices, L.Library.__init__)
    try:
        expdriver.apply({"const": {"vm.speakers.CHAIN_MIN_SEC": 12.0, "vm.engine.VAD_THRESHOLD": 0.4},
                         "cache_root": str(tmp_path)})
        assert S.CHAIN_MIN_SEC == 12.0 and L.scan_signature() != ""
        assert len(L.default_devices("x")) == 1
    finally:
        S.CHAIN_MIN_SEC, E.VAD_THRESHOLD, L.default_devices, L.Library.__init__ = old


def test_measure_keeps_finished_sets_after_crash(tmp_path, monkeypatch):
    """Save right after each set, so that after a stop in the middle a rerun skips the sets that are done."""
    calls = []

    def fake_run(sid, sets, python, spec, folder):
        calls.append(sets)
        if sets == ["ami"]:
            raise SystemExit("서버 꺼짐")
        return {sets[0]: {"참고": {"찾은 비율": 60}}}

    monkeypatch.setattr(at.sb, "run", fake_run)
    args = type("A", (), {"work": str(tmp_path), "cache_root": str(tmp_path), "python": "py", "rest": 0,
                          "max_temp": 99, "config": ""})()
    t = at.Tuner(args)
    monkeypatch.setattr(t, "cooldown", lambda: None)
    try:
        t.measure({"const": {}}, ["ami_dev", "ami", "msdwild"], "기준")
    except SystemExit:
        pass
    monkeypatch.setattr(at.sb, "run", lambda sid, sets, *a: calls.append(sets) or {sets[0]: {"참고": {}}})
    got = t.measure({"const": {}}, ["ami_dev", "ami", "msdwild"], "기준")
    assert calls == [["ami_dev"], ["ami"], ["ami"], ["msdwild"]]
    assert set(got) == {"ami_dev", "ami", "msdwild"}
