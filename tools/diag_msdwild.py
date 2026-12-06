"""Looks at where other people's voices get mixed in on real Korean videos (MSDWild), for diagnosis.

For each video it lists the voice clusters (the actual speaker composition over the whole window, cohesion), whose sounds were wrongly included for each target person,
and whether that person had a cluster of their own (a competitor).

    python tools/diag_msdwild.py --data data_msdwild [--clips 02180 00646] [--mode reference|auto]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from evaluate_msdwild import FPS, languages, read_rttm, reference, solo  # noqa: E402

WORST = ["02180", "00646", "03118", "01118", "02443", "00229"]


def overlap(spans, s, e) -> float:
    return sum(max(0.0, min(e, te) - max(s, ts)) for ts, te in spans)


def main() -> None:
    from vm import audio
    from vm.engine import DEFAULT_MODEL, VoiceEngine
    from vm.library import Library
    from vm.speakers import discover_speakers, search, target_from_clusters, target_from_reference

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=str(ROOT / "data" / "msdwild"))
    ap.add_argument("--clips", nargs="*", default=WORST)
    ap.add_argument("--mode", default="참고", choices=["참고", "자동"])
    args = ap.parse_args()
    data = Path(args.data).resolve()
    wav_dir = data / "wav"
    langs = languages(wav_dir, ROOT / "bench" / "msdwild_lang.json")
    rttm = read_rttm(data / "rttms" / "all.rttm")
    eng = VoiceEngine(ROOT / "models", "auto", args.model)
    for clip in args.clips:
        spans = rttm.get(clip)
        if not spans or clip not in langs:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / f"{clip}.wav"
            link.symlink_to(wav_dir / f"{clip}.wav")
            rec = Library(eng, ROOT / ".cache").scan(tmp)[0]
            cache = audio.AudioCache(max_files=2)
            clusters = discover_speakers([rec], eng, cache)
            wav = cache.get(rec.path)
            # For each window, the actual speaker (the one overlapping the window most) and the nearest cluster
            who_win = []
            for s, e in rec.windows:
                best = max(spans, key=lambda w: overlap(spans[w], s, e))
                who_win.append(best if overlap(spans[best], s, e) > 0.3 * (e - s) else "-")
            cents = np.stack([c.centroid for c in clusters])
            near = (rec.embeddings @ cents.T).argmax(1)
            talk = {w: sum(e - s for s, e in v) for w, v in spans.items()}
            print(f"\n=== 영상 {clip}: 화자 {len(spans)}명 "
                  f"({', '.join(f'{w} {t:.0f}초' for w, t in sorted(talk.items(), key=lambda x: -x[1]))}), "
                  f"묶음 {len(clusters)}개, 창 {len(rec.windows)}개")
            for k, c in enumerate(clusters):
                comp = defaultdict(int)
                for i in np.where(near == k)[0]:
                    comp[who_win[i]] += 1
                tot = sum(comp.values()) or 1
                print(f"  묶음 #{c.index} {c.seconds:5.1f}초 cohesion {c.cohesion:.3f} | "
                      + ", ".join(f"{w} {n / tot:.0%}" for w, n in sorted(comp.items(), key=lambda x: -x[1])))
            owner = {}
            for k, c in enumerate(clusters):
                comp = defaultdict(int)
                for i in np.where(near == k)[0]:
                    comp[who_win[i]] += 1
                if comp:
                    owner[c.index] = max(comp, key=comp.get)
            people = [w for w in spans if talk[w] >= 20 and sum(e - s for s, e in solo(spans, w)) >= 8]
            for who in people:
                ref, used = reference(wav, solo(spans, who), audio.SR)
                if args.mode == "참고":
                    t = target_from_reference(eng, ref, clusters)
                    sure = t.info.get("sure", {})
                    why = ", ".join(f"#{i}({owner.get(i)}) {'참고' if v == 'ref' else '가장닮음' if v == 'top' else f'#{v}에서'} {s:.3f}"
                                    for i, (v, s) in sure.items())
                    sims = ", ".join(f"#{i} {s:.3f}" for i, s in sorted(t.info["ref_sims"].items(), key=lambda x: -x[1]))
                    head = f"같은 사람으로 본 묶음 [{why}] 참고와 닮음 [{sims}], 물어볼 {t.info['unsure']}"
                else:
                    mine = spans[who]
                    chosen = [c for c in clusters
                              if sum(overlap(mine, s, e) for _, s, e in c.members) > 0.5 * sum(e - s for _, s, e in c.members)]
                    if not chosen:
                        continue
                    t = target_from_clusters([max(chosen, key=lambda c: c.seconds)], clusters, eng, cache)
                    head = f"고른 묶음 {t.info['clusters']} 따라감 {t.info['followed']}"
                res = search([rec], t, eng, cache)
                n = int(rec.duration * FPS) + 1
                got = np.zeros(n, bool)
                for c in res.clips:
                    got[int(c.start * FPS):int(c.end * FPS)] = True
                for s, e in used:
                    got[int(s * FPS):int(e * FPS)] = False
                mine_m = np.zeros(n, bool)
                for s, e in spans[who]:
                    mine_m[int(s * FPS):int(e * FPS)] = True
                wrong_by = {}
                for w, v in spans.items():
                    if w == who:
                        continue
                    m = np.zeros(n, bool)
                    for s, e in v:
                        m[int(s * FPS):int(e * FPS)] = True
                    sec = (got & m & ~mine_m).sum() / FPS
                    if sec >= 0.5:
                        has = any(o == w for o in owner.values())
                        wrong_by[w] = f"{sec:.1f}초({'자기 묶음 있음' if has else '자기 묶음 없음'})"
                silence = (got & ~mine_m).sum() / FPS - sum(float(x.split('초')[0]) for x in wrong_by.values())
                found = (got & mine_m).sum() / FPS
                print(f"  [{who}] {head} | 찾음 {found:.1f}/{talk[who]:.1f}초 | 잘못 담음: "
                      + (", ".join(f"{w} {v}" for w, v in wrong_by.items()) or "없음")
                      + f", 아무도 안 말한 곳 {max(0.0, silence):.1f}초")


if __name__ == "__main__":
    main()
