"""Measures accuracy on real recordings. Use it on genuine recordings such as family videos and phone calls, not the synthetic test set.

Preparation: put a ground-truth file with the same name next to each recording. Either of the two works.
- Audacity labels (.txt): open the recording in Audacity, select the places where the target person speaks by dragging, add a label with Ctrl+B,
  then 'File → Export → Export Labels'. One line per label: 'start<tab>end<tab>name'. Only the names chosen with --label (default: all labels) are treated as the target.
- RTTM (.rttm): a format used in speaker diarization research. Give the target person's name with --speaker.
For a recording in which the target person never appears, leave an empty ground-truth file (a trap recording). A recording without a ground-truth file is not scored.

    python tools/evaluate_real.py ~/family_recordings --reference ~/father_reference.m4a
    python tools/evaluate_real.py ~/family_recordings --auto            # auto discovery: pick the voice that overlaps the ground truth most

Scoring is in 10 ms units, excluding 0.25 s before and after each ground-truth boundary (a convention in diarization evaluation, since people cannot mark boundaries exactly).
- Share found: of the time the target person spoke, the time that was included
- Wrongly included time: time included where the target person was not speaking (other people, pauses, noise)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FPS = 100
COLLAR = 0.25


def read_labels(path: Path, label: str | None = None, speaker: str | None = None) -> list[tuple[float, float]]:
    """Reads the target person's segments from the ground-truth file. An empty file gives an empty list (a recording without the target person)."""
    spans = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if not parts or line.startswith(("\\", "#")):  # Skip Audacity frequency lines ('\t...') and comments
            continue
        if path.suffix == ".rttm":
            if parts[0] != "SPEAKER" or (speaker and parts[7] != speaker):
                continue
            s, d = float(parts[3]), float(parts[4])
            spans.append((s, s + d))
        else:
            s, e = float(parts[0]), float(parts[1])
            name = " ".join(parts[2:])
            if label is None or name == label:
                spans.append((s, e))
    return sorted(spans)


def truth_file(audio: Path) -> Path | None:
    for ext in (".rttm", ".txt"):
        p = audio.with_suffix(ext)
        if p.exists():
            return p
    return None


def score(spans, picked, duration: float, collar: float = COLLAR) -> dict:
    n = int(duration * FPS) + 1
    truth = np.zeros(n, bool)
    got = np.zeros(n, bool)
    care = np.ones(n, bool)
    for s, e in spans:
        truth[int(s * FPS):int(e * FPS)] = True
        for b in (s, e):
            care[max(0, int((b - collar) * FPS)):int((b + collar) * FPS)] = False
    for s, e in picked:
        got[int(s * FPS):int(e * FPS)] = True
    return {"target": (truth & care).sum() / FPS, "found": (truth & got & care).sum() / FPS,
            "wrong": (~truth & got & care).sum() / FPS}


def main() -> None:
    from vm import audio
    from vm.engine import DEFAULT_MODEL, VoiceEngine
    from vm.library import Library
    from vm.speakers import discover_speakers, search, target_from_clusters, target_from_reference

    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--reference", help="찾을 사람 참고 녹음")
    ap.add_argument("--auto", action="store_true", help="자동 발견에서 정답과 가장 많이 겹치는 목소리를 고른다")
    ap.add_argument("--label", help="Audacity 레이블 중 찾을 사람 이름(기본: 모든 레이블)")
    ap.add_argument("--speaker", help="RTTM의 찾을 사람 이름")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if not (args.reference or args.auto):
        ap.error("--reference 또는 --auto 중 하나를 고르세요")

    eng = VoiceEngine(ROOT / "models", "auto", args.model)
    records = [r for r in Library(eng, ROOT / ".cache").scan(args.folder) if not r.error]
    truth = {r.path: read_labels(t, args.label, args.speaker) for r in records if (t := truth_file(Path(r.path)))}
    if not truth:
        sys.exit("정답 파일(.txt 또는 .rttm)이 있는 녹음이 없어요. 맨 위 설명을 보세요.")
    cache = audio.AudioCache(max_files=8)
    clusters = discover_speakers(records, eng, cache)
    if args.reference:
        target = target_from_reference(eng, audio.decode(args.reference), clusters)
    else:
        def overlap_with_truth(c):
            return sum(min(e, te) - max(s, ts) for p, s, e in c.members if p in truth
                       for ts, te in truth[p] if min(e, te) > max(s, ts))
        best = max(clusters, key=overlap_with_truth)
        target = target_from_clusters([best], clusters, eng, cache)
        print(f"자동 발견: 목소리 {best.index}를 골랐어요(약 {best.seconds:.0f}초)")

    by_path = {r.path: r for r in records}
    print(f"모델 {eng.model}, 정답이 있는 녹음 {len(truth)}개, 경계 앞뒤 {COLLAR}초 제외\n")
    print(f"{'기준':>6s} {'찾은 비율':>8s} {'잘못 담은 시간':>12s}")
    for thr in eng.cal.levels:
        res = search(records, target, eng, cache, thr)
        tot = {"target": 0.0, "found": 0.0, "wrong": 0.0}
        for path, spans in truth.items():
            row = score(spans, [(c.start, c.end) for c in res.clips if c.path == path], by_path[path].duration)
            for k in tot:
                tot[k] += row[k]
        mark = "  ← 기본" if thr == eng.cal.threshold else ""
        rate = f"{tot['found'] / tot['target']:.0%}" if tot["target"] else "-"
        print(f"{thr:6.3f} {rate:>8s} {tot['wrong']:10.1f}초{mark}")

    res = search(records, target, eng, cache)
    print("\n녹음별(기본 기준)")
    for path, spans in sorted(truth.items()):
        row = score(spans, [(c.start, c.end) for c in res.clips if c.path == path], by_path[path].duration)
        rate = f"{row['found'] / row['target']:.0%}" if row["target"] else "  -"
        print(f"  {Path(path).name:40s} 찾을 사람 {row['target']:6.1f}초 중 {rate:>4s} · 잘못 담음 {row['wrong']:5.1f}초")


if __name__ == "__main__":
    main()
