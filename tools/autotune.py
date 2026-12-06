"""Automatic improvement loop: with targets set in advance, change one knob at a time, run the scoreboard, and accept only settings that improve (runs unattended on the server).

    python tools/autotune.py --config bench/autotune/config.json --work ~/vad_eval/autotune \\
        --cache-root ~/vad_eval/caches [--python python]

Flow
1. Measure the whole test set once with the baseline (base in config); this gives the reference for the lines to protect.
2. For each knob, change the value and measure only the stage-1 sets (real recordings that carry targets) first. If the target score rises and the constraints hold,
   measure up to the stage-2 sets (everything else), and accept only if no cell is worse than the baseline (this becomes the new baseline).
3. If a full pass over the knobs accepts nothing, leave TARGETS_MET if the targets were achieved and STUCK otherwise,
   then wait until config changes (a new knob) and run again. Every trial is kept in trials/, and a ranking is written to status.md.
The verification set (ami_heldout) is never used in this loop.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import scoreboard as sb  # noqa: E402

EPS = 0.02  # The target score must rise by at least this much to be accepted (so noise in small sets is not mistaken for improvement)


def get(summary: dict, path: str, default=None):
    cur = summary
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def objective(summary: dict, cfg: dict) -> float | None:
    """For each target, add up how far it has come from the starting value to the target value (0 to 1, up to 1.5 if exceeded)."""
    total = 0.0
    for goal in cfg["goals"]:
        vals = [get(summary, m) for m in goal["metrics"]]
        if any(v is None for v in vals):
            return None
        v = sum(vals) / len(vals)
        start, target = goal["start"], goal["target"]
        total += min(1.5, (v - start) / (target - start)) * goal.get("weight", 1.0)
    return total


def violations(summary: dict, cfg: dict, base: dict, stage: int) -> list[str]:
    out = []
    for c in cfg["constraints"]:
        v = get(summary, c["metric"])
        if v is None:
            if c["metric"].split(".")[0] in cfg["stage1" if stage == 1 else "stage2"]:
                out.append(f"{c['metric']} 없음")
            continue
        if "max" in c and v > c["max"]:
            out.append(f"{c['metric']} {v} > {c['max']}")
        if "min" in c and v < c["min"]:
            out.append(f"{c['metric']} {v} < {c['min']}")
        if "max_rise" in c:
            b = get(base, c["metric"])
            if b is not None and v > b + c["max_rise"]:
                out.append(f"{c['metric']} {v} (기준 {b}에서 {v - b:.1f} 늘어남)")
        if "max_drop" in c:
            b = get(base, c["metric"])
            if b is not None and v < b - c["max_drop"]:
                out.append(f"{c['metric']} {v} (기준 {b}에서 {b - v:.1f} 떨어짐)")
    if stage == 2:  # A set with no target must not get worse in even a single cell by scoreboard standards
        for name in cfg["stage2"]:
            for mode, metrics in base.get(name, {}).items():
                for key, b in metrics.items():
                    v = get(summary, f"{name}.{mode}.{key}")
                    if v is None:
                        out.append(f"{name}.{mode}.{key} 없음")
                    elif sb.worse(key, b, v):
                        out.append(f"{name}.{mode}.{key} {b}→{v}")
    return out


def targets_met(summary: dict, cfg: dict) -> bool:
    for goal in cfg["goals"]:
        for m in goal["metrics"]:
            v = get(summary, m)
            if v is None:
                return False
            if (goal["target"] > goal["start"] and v < goal["target"]) or \
               (goal["target"] < goal["start"] and v > goal["target"]):
                return False
    return True


def with_knob(spec: dict, knob: dict, value) -> dict:
    s = copy.deepcopy(spec)
    s.setdefault(knob["kind"], {})[knob["name"]] = value
    return s


def current(spec: dict, knob: dict):
    return spec.get(knob["kind"], {}).get(knob["name"], knob.get("default"))


def spec_id(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


class Tuner:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.work).expanduser()
        (self.work / "trials").mkdir(parents=True, exist_ok=True)
        self.state_f = self.work / "state.json"
        self.state = json.loads(self.state_f.read_text()) if self.state_f.exists() else {}

    def cfg(self) -> dict:
        return json.loads(Path(self.args.config).read_text(encoding="utf-8"))

    def save(self) -> None:
        tmp = self.state_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1))
        tmp.replace(self.state_f)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.work / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def measure(self, spec: dict, sets: list[str], label: str) -> dict:
        """The same setting and set are not measured again (kept per set under trials/<setting id>/)."""
        sid = spec_id(spec)
        folder = self.work / "trials" / sid
        folder.mkdir(parents=True, exist_ok=True)
        full = dict(spec, cache_root=str(Path(self.args.cache_root).expanduser()))
        (folder / "spec.json").write_text(json.dumps(full, ensure_ascii=False, indent=1))
        done = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
        todo = [s for s in sets if s not in done]
        if todo:
            self.log(f"재는 중 {label} [{sid}] {', '.join(todo)}")
            self.cooldown()
            for name in todo:  # Save right after each set: even if the server shuts down midway, finished sets are not measured again
                got = sb.run(sid, [name], self.args.python, str(folder / "spec.json"), folder)
                if name in got:
                    done[name] = got[name]
                    (folder / "summary.json").write_text(json.dumps(done, ensure_ascii=False, indent=1))
            time.sleep(self.args.rest)
        return done

    def cooldown(self) -> None:
        """If the GPU is hot, rest until it cools (the home server once halted during heavy work)."""
        for _ in range(60):
            try:
                t = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=20).stdout.split()[0])
            except Exception:
                return
            if t < self.args.max_temp:
                return
            time.sleep(30)

    def record(self, row: dict) -> None:
        with open(self.work / "leaderboard.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.write_status()

    def write_status(self) -> None:
        cfg = self.cfg()
        rows = []
        lb = self.work / "leaderboard.jsonl"
        if lb.exists():
            rows = [json.loads(x) for x in lb.read_text(encoding="utf-8").splitlines() if x.strip()]
        best = self.state.get("best", {})
        lines = ["# 자동 개선 현황", "", f"갱신 {time.strftime('%Y-%m-%d %H:%M:%S')} · 상태 **{self.state.get('phase', '-')}**", "",
                 "## 지금 가장 좋은 설정", "```json", json.dumps(best.get("spec", {}), ensure_ascii=False, indent=1), "```",
                 f"목표 점수 {best.get('obj', 0):.3f} (기준 {self.state.get('base_obj', 0):.3f}, 목표를 모두 이루면 {len(cfg['goals'])}.000)", "",
                 "| 목표 | 기준 | 지금 | 목표값 |", "|---|---|---|---|"]
        base = self.state.get("base_summary", {})
        for goal in cfg["goals"]:
            for m in goal["metrics"]:
                lines.append(f"| {m} | {get(base, m)} | {get(best.get('summary', {}), m)} | {goal['target']} |")
        lines += ["", "## 시도 (목표 점수 순)", "", "| 시도 | 바꾼 손잡이 | 값 | 1단계 점수 | 결과 | 까닭 |", "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -(r.get("obj") or -99)):
            lines.append(f"| {r['id']} | {r.get('knob', '-')} | {r.get('value', '-')} | "
                         f"{(r.get('obj') if r.get('obj') is not None else float('nan')):.3f} | {r['result']} | "
                         f"{'; '.join(r.get('why', []))[:120]} |")
        (self.work / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self) -> None:
        cfg = self.cfg()
        all_sets = cfg["stage1"] + cfg["stage2"]
        if "base_summary" not in self.state:
            self.state["phase"] = "기준 재는 중"
            self.save()
            base = self.measure(cfg["base"], all_sets, "기준")
            self.state.update(base_summary=base, base_obj=objective(base, cfg),
                              best={"spec": cfg["base"], "summary": base, "obj": objective(base, cfg)})
            self.save()
            self.log(f"기준 목표 점수 {self.state['base_obj']:.3f}")
        while True:
            cfg = self.cfg()
            cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
            accepted = False
            for knob in cfg["knobs"]:
                for value in knob["values"]:
                    best = self.state["best"]
                    if value == current(best["spec"], knob):
                        continue
                    spec = with_knob(best["spec"], knob, value)
                    sid = spec_id(spec)
                    if sid in self.state.setdefault("tried", {}):
                        continue
                    self.state["phase"] = f"시도 중: {knob['name']}={value}"
                    self.save()
                    s1 = self.measure(spec, cfg["stage1"], f"{knob['name']}={value}")
                    obj = objective(s1, cfg)
                    why = violations(s1, cfg, self.state["base_summary"], 1)
                    result = "기각"
                    if obj is None:
                        why.append("측정 실패")
                    elif obj <= best["obj"] + EPS:
                        why.append(f"점수 {obj:.3f} ≤ 지금 {best['obj']:.3f}+{EPS}")
                    elif not why:
                        s2 = self.measure(spec, cfg["stage2"], f"{knob['name']}={value} 2단계")
                        why = violations({**s1, **s2}, cfg, self.state["base_summary"], 2)
                        if not why:
                            result = "채택"
                            self.state["best"] = {"spec": spec, "summary": {**s1, **s2}, "obj": obj}
                            accepted = True
                            self.log(f"채택 {knob['name']}={value} 점수 {obj:.3f}")
                    self.state["tried"][sid] = result
                    self.save()
                    self.record({"id": sid, "knob": knob["name"], "value": value, "obj": obj, "result": result,
                                 "why": why, "time": time.strftime("%m-%d %H:%M")})
                    if result == "채택":
                        break  # From the changed baseline to the next knob
            if accepted:
                continue
            met = targets_met(self.state["best"]["summary"], cfg)
            self.state["phase"] = "목표 달성(확인용 세트로 마지막 확인 필요)" if met else "막힘: 새 손잡이를 기다리는 중"
            self.save()
            self.write_status()
            (self.work / ("TARGETS_MET" if met else "STUCK")).write_text(time.strftime("%F %T"))
            self.log(self.state["phase"])
            while hashlib.sha1(json.dumps(self.cfg(), sort_keys=True).encode()).hexdigest() == cfg_hash:
                time.sleep(300)
            for f in ("TARGETS_MET", "STUCK"):
                (self.work / f).unlink(missing_ok=True)
            self.log("설정이 바뀌어 다시 돕니다")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--rest", type=float, default=120, help="한 번 잴 때마다 쉬는 시간(초)")
    ap.add_argument("--max-temp", type=int, default=70, help="GPU가 이 온도(℃) 이상이면 식을 때까지 기다린다")
    Tuner(ap.parse_args()).run()


if __name__ == "__main__":
    main()
