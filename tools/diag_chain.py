"""Shows, one by one, the voice clusters regarded as 'the same person' in the reference-recording mode (AMI meetings, for diagnosis).

For each cluster it lists why it was regarded as the same person (directly similar to the reference · closest cluster · followed from another cluster),
the similarity to the reference, and whose voice it actually is (by the representative piece). A cluster of someone else is marked ✗ at the end of the line.

    python tools/diag_chain.py --data data_ami_check [--groups ES2004] [--who FEE016] [--detail]
    python tools/diag_chain.py --data data_ami_check --min-sec 0 10 20   # compare by the length of the cluster that starts the chase
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_ami import reference_clip, solo_spans, speakers_of  # noqa: E402
from evaluate_real import read_labels  # noqa: E402
from fetch_data import AMI_GROUPS  # noqa: E402


def overlap(spans, s, e) -> float:
    return sum(max(0.0, min(e, te) - max(s, ts)) for ts, te in spans)


def main() -> None:
    from vm import audio
    from vm.engine import DEFAULT_MODEL, VoiceEngine
    from vm.library import Library
    import vm.speakers as S
    from vm.speakers import discover_speakers, target_from_reference

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--groups", nargs="+", default=list(AMI_GROUPS))
    ap.add_argument("--who", nargs="*", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default=str(ROOT / "data" / "ami"))
    ap.add_argument("--min-sec", nargs="+", type=float, default=[S.CHAIN_MIN_SEC], help="CHAIN_MIN_SEC 값들")
    ap.add_argument("--detail", action="store_true", help="같은 사람으로 본 묶음을 하나씩 보인다")
    args = ap.parse_args()
    eng = VoiceEngine(ROOT / "models", args.device, args.model)
    cal = eng.cal
    print(f"기준: 같은 사람 {cal.same_person:.3f}, 확실히 같은 사람 {cal.same_person_sure:.3f}")
    for g in args.groups:
        folder = Path(args.data).resolve() / g
        records = Library(eng, ROOT / ".cache").scan(folder)
        cache = audio.AudioCache(max_files=4)
        clusters = discover_speakers(records, eng, cache)
        meetings = sorted(records, key=lambda r: r.path)
        first = meetings[0]
        people = speakers_of(Path(first.path).with_suffix(".rttm"))
        labels = {w: {r.path: read_labels(Path(r.path).with_suffix(".rttm"), speaker=w) for r in meetings} for w in people}
        comp = {}
        for c in clusters:
            secs = {w: sum(overlap(labels[w][p], s, e) for p, s, e in c.members) for w in people}
            tot = sum(e - s for _, s, e in c.members) or 1.0
            comp[c.index] = (max(secs, key=secs.get), {w: v / tot for w, v in secs.items()})
        by_index = {c.index: c for c in clusters}
        own_total = {w: sum(c.seconds for c in clusters if comp[c.index][0] == w) for w in people}
        print(f"\n== {g}: 목소리 묶음 {len(clusters)}개")
        for who in people:
            if args.who and who not in args.who:
                continue
            ref = reference_clip(cache.get(first.path), solo_spans(Path(first.path).with_suffix(".rttm"), who), audio.SR)
            for min_sec in args.min_sec:
                S.CHAIN_MIN_SEC = min_sec
                t = target_from_reference(eng, ref, clusters)
                sure, ref_sims = t.info["sure"], t.info["ref_sims"]
                mine = sum(by_index[i].seconds for i in sure if comp[i][0] == who)
                wrong = sum(by_index[i].seconds for i in sure if comp[i][0] != who)
                print(f"[{who}] 시작 묶음 {min_sec:g}초 이상: 같은 사람으로 본 묶음 {len(sure)}개, 그 사람 묶음 {mine:.0f}초"
                      f" / 그 사람 전체 {own_total[who]:.0f}초, 남의 묶음 {wrong:.0f}초 · 물어볼 묶음 {len(t.info['unsure'])}개",
                      flush=True)
            if not args.detail:
                continue
            best = sorted(ref_sims, key=lambda i: -ref_sims[i])[:3]
            print("   가장 닮은 묶음: " + ", ".join(f"#{i} {ref_sims[i]:.3f}({comp[i][0]} {comp[i][1][comp[i][0]]:.0%}"
                                            f", {by_index[i].seconds:.0f}초)" for i in best))
            for i, (why, sim) in sure.items():
                c = by_index[i]
                owner, share = comp[i]
                why_txt = {"ref": "참고와 닮음", "top": "가장 닮음"}.get(why, f"#{why}에서 따라감")
                print(f"   #{i:<4} {c.seconds:6.1f}초  {why_txt:14s} 닮음 {sim:.3f} · 참고와 {ref_sims[i]:.3f} · "
                      f"{owner} {share[owner]:.0%}" + ("" if owner == who else f"  ✗({who} {share[who]:.0%})"))


if __name__ == "__main__":
    main()
