"""Counts missed voices and wrongly included sounds by type (AMI meetings, for diagnosis).

Time when the target person spoke but was not captured is put into exactly one of the following, in this order.
  not detected as speech (outside speech segments) → overlapping speech (others speaking too) → short utterance (under 1 s) → spoke alone but missed
Wrongly included time is split into 'next to a segment overlapping the target' / 'another person alone' / 'nobody speaking (per the ground truth)'.

    python tools/diag_miss.py --data data_ami_check [--groups ES2004] [--mode reference|auto1]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_ami import reference_clip, solo_spans, speakers_of  # noqa: E402
from evaluate_real import read_labels  # noqa: E402
from fetch_data import AMI_GROUPS  # noqa: E402

FPS = 100
COLLAR = 0.25
SHORT = 1.0


def mask(spans, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for s, e in spans:
        m[max(0, int(s * FPS)):max(0, int(e * FPS))] = True
    return m


def main() -> None:
    from vm import audio
    from vm.engine import DEFAULT_MODEL, VoiceEngine
    from vm.library import Library
    from vm.speakers import discover_speakers, search, target_from_clusters, target_from_reference

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--groups", nargs="+", default=list(AMI_GROUPS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default=str(ROOT / "data" / "ami"))
    ap.add_argument("--mode", default="참고", choices=["참고", "자동1"])
    args = ap.parse_args()
    eng = VoiceEngine(ROOT / "models", args.device, args.model)
    miss_kinds = ("말소리로 안 잡힘", "겹쳐 말함", "짧은 말", "혼자 말했는데 놓침")
    wrong_kinds = ("찾을 사람과 겹친 구간 옆", "다른 사람 혼자", "아무도 안 말함")
    total = defaultdict(float)
    per = []
    for g in args.groups:
        folder = Path(args.data).resolve() / g
        records = Library(eng, ROOT / ".cache").scan(folder)
        cache = audio.AudioCache(max_files=4)
        clusters = discover_speakers(records, eng, cache)
        meetings = sorted(records, key=lambda r: r.path)
        first, rest = meetings[0], meetings[1:]
        people = speakers_of(Path(first.path).with_suffix(".rttm"))
        for who in people:
            if args.mode == "참고":
                ref = reference_clip(cache.get(first.path), solo_spans(Path(first.path).with_suffix(".rttm"), who),
                                     audio.SR)
                tgt = target_from_reference(eng, ref, clusters)
            else:
                truth_all = {r.path: read_labels(Path(r.path).with_suffix(".rttm"), speaker=who) for r in meetings}
                chosen = [c for c in clusters
                          if sum(max(0.0, min(e, te) - max(s, ts)) for p, s, e in c.members for ts, te in truth_all[p])
                          > 0.5 * sum(e - s for _, s, e in c.members)]
                if not chosen:
                    continue
                tgt = target_from_clusters([max(chosen, key=lambda c: c.seconds)], clusters, eng, cache)
            res = search(records, tgt, eng, cache)
            row = defaultdict(float)
            for r in rest:
                n = int(r.duration * FPS) + 1
                rttm = Path(r.path).with_suffix(".rttm")
                mine_spans = read_labels(rttm, speaker=who)
                mine = mask(mine_spans, n)
                others = np.zeros(n, bool)
                for sp in people:
                    if sp != who:
                        others |= mask(read_labels(rttm, speaker=sp), n)
                short = mask([(s, e) for s, e in mine_spans if e - s < SHORT], n)
                vad = mask([(float(s), float(e)) for s, e in r.windows], n)
                found = mask([(c.start, c.end) for c in res.clips if c.path == r.path], n)
                edges = mask([(t - COLLAR, t + COLLAR) for s, e in mine_spans for t in (s, e)], n)
                keep = ~edges
                row["말한 시간"] += (mine & keep).sum() / FPS
                row["찾음"] += (mine & found & keep).sum() / FPS
                missed = mine & ~found & keep
                left = missed.copy()
                for kind, m in zip(miss_kinds, (~vad, others, short, np.ones(n, bool))):
                    hit = left & m
                    row[kind] += hit.sum() / FPS
                    left &= ~hit
                wrong = found & ~mine & keep
                near = mask([(s - 1.0, e + 1.0) for s, e in mine_spans], n)
                for kind, m in zip(wrong_kinds, (near & others, others, np.ones(n, bool))):
                    hit = wrong & m
                    row[kind] += hit.sum() / FPS
                    wrong &= ~hit
            per.append((g, who, row))
            for k, v in row.items():
                total[k] += v
            print(f"{g} {who} 끝", file=sys.stderr, flush=True)

    def line(name, row):
        t = row["말한 시간"] or 1.0
        parts = " · ".join(f"{k} {row[k] / t:.0%}" for k in miss_kinds)
        w = " · ".join(f"{k} {row[k]:.0f}초" for k in wrong_kinds)
        return f"{name:18s} 찾음 {row['찾음'] / t:.0%} | 놓침: {parts} | 잘못 담음: {w}"

    print(f"방식 {args.mode}, 놓친 시간은 찾을 사람이 말한 시간에 대한 비율(경계 앞뒤 {COLLAR}초 제외)\n")
    for g, who, row in per:
        print(line(f"{g} {who}", row))
    print()
    print(line("합계", total))


if __name__ == "__main__":
    main()
