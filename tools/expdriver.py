"""Runs one evaluation tool with an experiment configuration (JSON). The code stays as it is and only the knob values change.

    python tools/expdriver.py config.json tools/evaluate_ami.py --data data_ami_check

Configuration example:
    {"const": {"vm.engine.VAD_THRESHOLD": 0.4, "vm.speakers.CHAIN_MIN_SEC": 10},
     "cal": {"cluster_distance": 0.5},
     "cache_root": "/home/docker/vad_eval/caches"}

- const: module constants (module.name = value)
- cal: changes some of the model thresholds (Calibration in vm/engine.py)
- cache_root: where to keep the scan cache. With the same speech detection and window settings, the same folder (scan_<signature>) is shared
"""
from __future__ import annotations

import hashlib
import importlib
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def apply(spec: dict) -> None:
    for name, value in spec.get("const", {}).items():
        mod, attr = name.rsplit(".", 1)
        m = importlib.import_module(mod)
        if not hasattr(m, attr):
            raise SystemExit(f"없는 손잡이: {name}")
        setattr(m, attr, value)
    cal = spec.get("cal", {})
    if cal:
        import vm.engine as E
        orig = E.VoiceEngine.__init__

        def init(self, *a, **k):
            orig(self, *a, **k)
            self.cal = replace(self.cal, **cal)

        E.VoiceEngine.__init__ = init
    import vm.library as L
    one = L.default_devices
    # If several workers are started, new processes lack the changed knobs and scan with default settings → run in a single process only
    L.default_devices = lambda model: one(model)[:1]
    root = spec.get("cache_root")
    if root:
        sig = L.scan_signature()
        folder = Path(root) / ("scan_base" if not sig else "scan_" + hashlib.sha1(sig.encode()).hexdigest()[:10])
        folder.mkdir(parents=True, exist_ok=True)
        orig_lib = L.Library.__init__

        def lib_init(self, engine, cache_dir):
            orig_lib(self, engine, folder)

        L.Library.__init__ = lib_init


def main() -> None:
    spec_path, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    apply(spec)
    print("[실험 설정] " + json.dumps({k: v for k, v in spec.items() if k != "cache_root"}, ensure_ascii=False), flush=True)
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
