"""평가 도구 하나를 실험 설정(JSON)으로 바꿔 돌린다. 코드는 그대로 두고 손잡이 값만 바꾼다.

    python tools/expdriver.py 설정.json tools/evaluate_ami.py --data data_ami_check

설정 예:
    {"const": {"vm.engine.VAD_THRESHOLD": 0.4, "vm.speakers.CHAIN_MIN_SEC": 10},
     "cal": {"cluster_distance": 0.5},
     "cache_root": "/home/docker/vad_eval/caches"}

- const: 모듈 상수(모듈.이름 = 값)
- cal: 모델 기준값(vm/engine.py Calibration) 일부를 바꾼다
- cache_root: 스캔 캐시를 둘 곳. 말소리 찾기·창 설정이 같으면 같은 폴더(scan_<서명>)를 함께 쓴다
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
    # 작업자를 여러 개 띄우면 새 프로세스에는 바꾼 손잡이가 없어 기본 설정으로 스캔한다 → 한 프로세스에서만 돌린다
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
