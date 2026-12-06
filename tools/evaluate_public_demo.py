"""Public voice example (deploy/demo, the 'Try an example' button of the online service): share found and wrongly included time with a reference recording and a single voice pick.

    python tools/evaluate_public_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from evaluate import Scorer  # noqa: E402


def main() -> None:
    from vm import audio
    from vm.engine import VoiceEngine
    from vm.library import Library
    from vm.speakers import discover_speakers, search, target_from_clusters, target_from_reference
    from vm.tse import Extractor

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--demo", default=str(ROOT / "deploy" / "demo"))
    args = ap.parse_args()
    demo = Path(args.demo)
    eng = VoiceEngine(ROOT / "models", args.device)
    ext = Extractor(ROOT / "models" / "tse" / "td_speakerbeam_ko.pth", "cpu")  # CPU, same as the service
    recs = Library(eng, ROOT / ".cache").scan(demo / "library")
    cache = audio.AudioCache(8)
    clusters = discover_speakers(recs, eng, cache)
    truth = json.loads((demo / "ground_truth.json").read_text())
    scorer = Scorer(recs, truth)
    print("목소리 묶음 수", len(clusters), "말소리 창", sum(len(r.windows) for r in recs))
    t = target_from_reference(eng, audio.decode(demo / "reference.wav"), clusters)
    s = scorer.score(search(recs, t, eng, cache, None, ext).clips)
    print(f"참고 녹음: 찾은 비율(말소리) {s['found_speech']:.1%} 잘못 담음 {s['wrong_sec']:.1f}초")

    def share(c) -> float:
        tot = hit = 0.0
        for p, a, b in c.members:
            tot += b - a
            hit += sum(max(0, min(b, x["end"]) - max(a, x["start"]))
                       for x in truth[Path(p).name] if x["speaker"] == "찾을사람")
        return hit / tot if tot else 0.0

    best = max(clusters, key=share)
    s2 = scorer.score(search(recs, target_from_clusters([best], clusters, eng, cache), eng, cache, None, ext).clips)
    print(f"목소리 하나 고르기: 찾은 비율(말소리) {s2['found_speech']:.1%} 잘못 담음 {s2['wrong_sec']:.1f}초")


if __name__ == "__main__":
    main()
