"""자동 개선 루프: 목표를 정해 두고, 손잡이를 하나씩 바꿔 가며 점수판을 돌려 좋아진 설정만 받아들인다(서버에서 혼자 돈다).

    python tools/autotune.py --config bench/autotune/config.json --work ~/vad_eval/autotune \\
        --cache-root ~/vad_eval/caches [--python 파이썬]

흐름
1. 기준(config의 base)으로 시험 세트 전체를 한 번 잰다(지킬 선의 기준).
2. 손잡이마다 값을 바꿔 1단계 세트(목표가 걸린 실제 녹음)만 먼저 잰다. 목표 점수가 오르고 제약을 지키면
   2단계 세트(나머지 전부)까지 재서, 기준보다 나빠진 칸이 없을 때만 받아들인다(새 기준이 된다).
3. 손잡이를 한 바퀴 돌았는데 받아들인 것이 없으면, 목표를 이뤘으면 TARGETS_MET, 아니면 STUCK를 남기고
   config가 바뀔 때까지(새 손잡이) 기다렸다가 다시 돈다. 매 시도는 trials/에 남고 status.md에 순위표를 쓴다.
확인용 세트(ami_heldout)는 이 루프에서 절대 쓰지 않는다.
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

EPS = 0.02  # 목표 점수가 이만큼은 올라야 받아들인다(작은 세트의 흔들림을 개선으로 잘못 보지 않게)


def get(summary: dict, path: str, default=None):
    cur = summary
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def objective(summary: dict, cfg: dict) -> float | None:
    """목표마다 '시작값에서 목표값까지 얼마나 왔나'(0~1, 넘으면 최대 1.5)를 더한다."""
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
    if stage == 2:  # 목표가 걸리지 않은 세트는 점수판 기준으로 한 칸도 나빠지면 안 된다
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
        """같은 설정·세트는 다시 재지 않는다(trials/<설정id>/에 세트별로 남는다)."""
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
            got = sb.run(sid, todo, self.args.python, str(folder / "spec.json"), folder)
            done.update({k: v for k, v in got.items() if k in todo})
            (folder / "summary.json").write_text(json.dumps(done, ensure_ascii=False, indent=1))
            time.sleep(self.args.rest)  # 집 서버가 무거운 작업을 오래 이어 하다 멈춘 적이 있어 사이사이 쉰다
        return done

    def cooldown(self) -> None:
        """GPU가 뜨거우면 식을 때까지 쉰다(집 서버가 무거운 작업 중 멈춘 적이 있다)."""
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
                        break  # 바뀐 기준에서 다음 손잡이로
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
