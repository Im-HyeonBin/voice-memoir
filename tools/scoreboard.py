"""Scoreboard: measures all seven test sets at once and compares two runs side by side.

Whatever is changed, everything is measured again, and a change is discarded if even one set gets much worse (this is how silero-vad 6.3 was screened out).
Run it where the model weights and test materials (bench/, data_ami_check/, data_msdwild/, deploy/demo) are, which is the server.

    python tools/scoreboard.py run baseline [--sets demo hard ami]   # output and summary (summary.json) in bench/scores/baseline/
    python tools/scoreboard.py compare baseline new                  # side-by-side comparison, ▼ on cells that got worse
    python tools/scoreboard.py parse folder                          # rebuild only the summary from existing output (out_<set>*.txt)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "bench" / "scores"

SETS = {
    "demo": ["tools/evaluate.py", "--set", "demo"],
    "hard": ["tools/evaluate.py", "--set", "hard"],
    "cond": ["tools/evaluate_cond.py", "voxblink2_samresnet34_ko"],
    "overlap": ["tools/evaluate_overlap.py", "--tse", "models/tse/td_speakerbeam_ko.pth"],
    "public": ["tools/evaluate_public_demo.py"],
    "ami": ["tools/evaluate_ami.py", "--data", "data_ami_check"],
    "msdwild": ["tools/evaluate_msdwild.py", "--data", "data_msdwild"],
    "ami_dev": ["tools/evaluate_ami.py", "--data", "data_ami_check", "--groups", "ES2011", "IS1008", "TS3004"],
    # For verification: measured only once after tuning is done. Not in the default list.
    "ami_heldout": ["tools/evaluate_ami.py", "--data", "data_ami_check", "--groups", "EN2002"],
}
DEFAULT_SETS = [s for s in SETS if s != "ami_heldout"]
NAMES = {"demo": "예시 녹음", "hard": "어려운 세트", "cond": "시끄러운 곳", "overlap": "겹쳐 말하기",
         "public": "공개 예시", "ami": "실제 회의(AMI)", "msdwild": "한국어 실제 영상",
         "ami_dev": "실제 회의 개발용", "ami_heldout": "실제 회의 확인용"}

PCT = r"(\d+(?:\.\d+)?)%"
SEC = r"(\d+(?:\.\d+)?)초"


def _num(x: str) -> float:
    return float(x)


def parse_demo_hard(text: str) -> dict:
    """Share found, speech-only share and wrongly included time of the default baseline row (reference recording, auto discovery)."""
    m = re.search(r"기본 기준 (\d\.\d+)", text)
    base = float(m.group(1)) if m else None
    out: dict = {}
    for line in text.splitlines():
        m = re.match(r"(참고 녹음 \S+|자동 발견\(.*?\))\s+(\d\.\d+)\s+" + PCT + r"\s+" + PCT + r"\s+" + SEC, line.strip())
        if not m:
            continue
        mode = "참고" if m.group(1).startswith("참고") else "자동"
        thr = float(m.group(2))
        if base is not None and abs(thr - base) > 0.006:
            continue
        out[mode] = {"찾은 비율": _num(m.group(3)), "말소리만": _num(m.group(4)), "잘못 담음(초)": _num(m.group(5))}
    return out


def parse_cond(text: str) -> dict:
    out, mode = {}, None
    for line in text.splitlines():
        m = re.match(r"### (\S+) 방식", line)
        if m:
            mode = m.group(1)
        m = re.match(r"합계\s+" + PCT + r"\s+" + SEC, line.strip())
        if m and mode:
            out[mode] = {"찾은 비율": _num(m.group(1)), "잘못 담음(초)": _num(m.group(2))}
    return out


def parse_overlap(text: str) -> dict:
    """The same 'extraction + confirmation' cell as in the app: share found for the overlapping and softly overlapping conversations, and the sum of wrongly included time over the four recordings."""
    out, mode = {}, None
    cell = r"\s+(-|\d+%)\s+" + SEC
    for line in text.splitlines():
        m = re.match(r"### (\S+) 방식", line)
        if m:
            mode = m.group(1)
            out[mode] = {"잘못 담음(초)": 0.0}
            continue
        m = re.match(r"(\d) (.+?)" + cell * 3 + r"\s*$", line)
        if m and mode:
            found, wrong = m.group(7), _num(m.group(8))
            name = m.group(2).strip()
            if name in ("겹친 대화", "작게 겹친 대화"):
                out[mode][name] = _num(found.rstrip("%"))
            out[mode]["잘못 담음(초)"] = round(out[mode]["잘못 담음(초)"] + wrong, 1)
    return out


def parse_public(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"(참고 녹음|목소리 하나 고르기): 찾은 비율\(말소리\) " + PCT + " 잘못 담음 " + SEC, line)
        if m:
            out["참고" if m.group(1) == "참고 녹음" else "자동"] = {"찾은 비율": _num(m.group(2)),
                                                                "잘못 담음(초)": _num(m.group(3))}
    return out


def parse_ami(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"합계 (\S+): \d+명, 찾은 비율 " + PCT + r", 잘못 담은 시간 (\d+(?:\.\d+)?)분, 담은 것 중 다른 사람 " + PCT,
                     line)
        if m:
            out[m.group(1)] = {"찾은 비율": _num(m.group(2)), "잘못 담음(분)": _num(m.group(3)),
                               "다른 사람": _num(m.group(4))}
    return out


def parse_msdwild(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"(참고|자동\(카드 1개\)): \d+명, 찾은 비율 " + PCT + r" \(사람별 가운데값 " + PCT
                     + r"\), 잘못 담은 시간 (\d+(?:\.\d+)?)분, 담은 것 중 다른 사람 " + PCT, line)
        if m:
            out["참고" if m.group(1) == "참고" else "자동"] = {
                "찾은 비율": _num(m.group(2)), "사람별 가운데값": _num(m.group(3)),
                "잘못 담음(분)": _num(m.group(4)), "다른 사람": _num(m.group(5))}
    return out


PARSERS = {"demo": parse_demo_hard, "hard": parse_demo_hard, "cond": parse_cond, "overlap": parse_overlap,
           "public": parse_public, "ami": parse_ami, "msdwild": parse_msdwild, "ami_dev": parse_ami,
           "ami_heldout": parse_ami}


def summarize(folder: Path) -> dict:
    summary = {}
    for name, parse in PARSERS.items():
        files = sorted(folder.glob(f"out_{name}_*.txt")) or sorted(folder.glob(f"{name}.txt"))
        if files:
            summary[name] = parse(files[0].read_text(encoding="utf-8"))
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def run(tag: str, sets: list[str], python: str, spec: str | None = None, out: Path | None = None) -> dict:
    """Runs the evaluation tool for each set and keeps the output (set.txt) and the summary. If a spec is given, the knobs are changed through tools/expdriver.py."""
    folder = out or SCORES / tag
    folder.mkdir(parents=True, exist_ok=True)
    wrap = ["tools/expdriver.py", str(Path(spec).resolve())] if spec else []
    failed = []
    for name in sets:
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {NAMES[name]} …", flush=True)
        with open(folder / f"{name}.txt", "w", encoding="utf-8") as f:
            res = subprocess.run([python, *wrap, *SETS[name]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if res.returncode:
            failed.append(name)
        print(f"   {'끝' if res.returncode == 0 else f'실패({res.returncode})'} {time.time() - t0:.0f}초", flush=True)
    summary = summarize(folder)
    for name in failed:
        summary.pop(name, None)
    return summary


def worse(key: str, a: float, b: float) -> bool:
    """A drop of more than 1 percentage point in share found, or a clearly visible rise in wrongly included time or in other people, counts as worse."""
    if key in ("찾은 비율", "말소리만", "사람별 가운데값", "겹친 대화", "작게 겹친 대화"):
        return b < a - 1.0
    if key == "잘못 담음(초)":
        return b > a + max(0.5, 0.2 * a)
    if key == "잘못 담음(분)":
        return b > a + max(0.2, 0.2 * a)
    if key == "다른 사람":
        return b > a + max(0.3, 0.2 * a)
    return False


def better(key: str, a: float, b: float) -> bool:
    return worse(key, b, a)


def compare(tag_a: str, tag_b: str) -> int:
    def load(tag):
        p = Path(tag)
        p = p if p.is_dir() else SCORES / tag
        return summarize(p) if not (p / "summary.json").exists() else json.loads((p / "summary.json").read_text())

    a, b = load(tag_a), load(tag_b)
    n_worse = 0
    name_a, name_b = Path(tag_a).name, Path(tag_b).name
    print(f"{'세트':14s} {'방식':8s} {'지표':12s} {name_a:>10s} {name_b:>10s}")
    for name in SETS:
        if name not in a or name not in b:
            continue
        for mode in a[name]:
            for key, va in a[name][mode].items():
                vb = b[name].get(mode, {}).get(key)
                if vb is None:
                    continue
                mark = "▼" if worse(key, va, vb) else "▲" if better(key, va, vb) else ""
                n_worse += mark == "▼"
                print(f"{NAMES[name]:14s} {mode:8s} {key:12s} {va:>10g} {vb:>10g} {mark}")
    print(f"\n나빠진 칸 {n_worse}개")
    return n_worse


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("tag")
    r.add_argument("--sets", nargs="+", default=DEFAULT_SETS, choices=list(SETS))
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--spec", help="tools/expdriver.py 실험 설정(JSON)")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    p = sub.add_parser("parse")
    p.add_argument("folder")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.tag, args.sets, args.python, args.spec)
    elif args.cmd == "compare":
        compare(args.a, args.b)
    else:
        print(json.dumps(summarize(Path(args.folder)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
