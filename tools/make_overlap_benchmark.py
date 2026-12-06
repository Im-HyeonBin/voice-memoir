"""Overlapping-speech test set (bench/overlap): how much of the target person's voice overlapped with another person the whole app finds.

Each of the 10 Zeroth-Korean test speakers (not used in speaker fingerprint training or target speaker extraction training) takes a turn as the target person,
and 4 recordings are made in one folder per person.
- 1 Quiet conversation: the target person and two others speak in turns without overlapping (clean speech from which the voices in the folder are clustered)
- 2 Overlapping conversation: each time the target person speaks, another person overlaps about halfway or speaks fully at the same time (same level)
- 3 Softly overlapping conversation: the same as 2 but the target person is 5 dB quieter
- 4 Trap overlap: two other people speak over each other without the target person
The reference recording (personNN_reference.wav) is a different sentence from the recordings in the folder. Ground truth is bench/overlap_truth.json.

    python tools/make_overlap_benchmark.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import conditions as C  # noqa: E402
from korean_sv import load  # noqa: E402
from make_cond_benchmark import encode  # noqa: E402
from vm import audio  # noqa: E402

SR = audio.SR
OUT = ROOT / "bench" / "overlap"
TARGET = "찾을사람"
FILES = ["1 조용한 대화.m4a", "2 겹친 대화.m4a", "3 작게 겹친 대화.m4a", "4 함정 겹침.m4a"]


def scene(events: list[tuple[str, np.ndarray, float, float]]) -> tuple[np.ndarray, list[dict]]:
    """events: (who, sound, start second, level dB)."""
    end = max(t + len(x) / SR for _, x, t, _ in events) + 0.5
    out = np.zeros(int(end * SR), np.float32)
    spans = []
    for who, x, t, g in events:
        x = C.level(x, 0.05 * 10 ** (g / 20))
        a = int(t * SR)
        out[a:a + len(x)] += x
        spans.append({"speaker": who, "start": round(t, 3), "end": round(t + len(x) / SR, 3)})
    return out, spans


def main() -> None:
    utts, spk = load()
    speakers = sorted(set(spk.tolist()))
    by = {s: [utts[i] for i in np.where(spk == s)[0]] for s in speakers}
    if OUT.exists():
        shutil.rmtree(OUT)
    truth = {}
    for k, s in enumerate(speakers):
        rng = np.random.default_rng(500 + k)
        a, b = speakers[(k + 3) % len(speakers)], speakers[(k + 4) % len(speakers)]
        pools = {TARGET: list(by[s]), "A": list(by[a]), "B": list(by[b])}
        for v in pools.values():
            rng.shuffle(v)
        take = lambda who: pools[who].pop() if pools[who] else by[{"A": a, "B": b, TARGET: s}[who]][0]  # noqa: E731
        folder = OUT / f"사람{k + 1:02d}"
        folder.mkdir(parents=True)
        ref = []
        while sum(len(x) for x in ref) < 7 * SR:
            ref.append(take(TARGET))
        audio.write_wav(OUT / f"사람{k + 1:02d}_참고.wav", C.level(np.concatenate(ref)))
        truth[folder.name] = {}

        # 1 Quiet conversation: speaking in turns
        ev, t = [], 0.5
        for who in (TARGET, "A", TARGET, "B", TARGET, "A"):
            x = take(who)
            ev.append((who, x, t, rng.uniform(-2, 2)))
            t += len(x) / SR + rng.uniform(0.3, 0.8)
        files = {FILES[0]: scene(ev)}

        # 2 and 3 Overlapping conversation: the target person cuts in while another person speaks, or both speak at exactly the same time
        for name, gain in ((FILES[1], 0.0), (FILES[2], -5.0)):
            ev, t = [], 0.5
            for j, other in enumerate(("A", "B", "A", "B")):
                o, x = take(other), take(TARGET)
                ev.append((other, o, t, 0.0))
                start = t if j % 2 else t + 0.5 * len(o) / SR  # Odd-numbered ones fully at the same time, even-numbered ones overlapping about halfway
                ev.append((TARGET, x, start, gain))
                t = max(t + len(o) / SR, start + len(x) / SR) + rng.uniform(0.3, 0.8)
            files[name] = scene(ev)

        # 4 Trap: two people overlap without the target person
        ev, t = [], 0.5
        for _ in range(3):
            o1, o2 = take("A"), take("B")
            ev += [("A", o1, t, 0.0), ("B", o2, t + 0.5 * len(o1) / SR, 0.0)]
            t += max(len(o1) / SR, 0.5 * len(o1) / SR + len(o2) / SR) + 0.6
        files[FILES[3]] = scene(ev)

        for name, (x, spans) in files.items():
            encode(x, folder / name)
            truth[folder.name][name] = spans
        print(f"{folder.name}: 찾을 사람 {s}, 다른 사람 {a}·{b}", flush=True)
    (ROOT / "bench" / "overlap_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
