"""Overlapping-speech test: how much of the target person's voice target speaker extraction (TSE) recovers, and how much it wrongly makes up.

Builds 4-second mixtures from the 10 Zeroth-Korean test speakers (not used in speaker fingerprint training or TSE training).
- Overlap: a sentence of the target person plus a sentence of another person at the same time. The target's level is +5 / 0 / −5 dB relative to the other person
- Trap: only two other people at the same time, without the target person
The middle 2 seconds of each mixture (the length the app judges) are judged by the same criteria as the app, either as they are or after TSE extracts only
the target person's voice: similarity to the target person ≥ threshold, and more similar than the co-speaker by at least a margin.
- Recovered share: share of overlaps that passed (higher is better)
- Wrongly made share: share of traps that passed (lower is better)
With --env room, measured room reverberation is applied to each person in the mixture and DEMAND cafe noise (10 dB) is laid underneath (sounds not used in training).
The reference recording (7 seconds) is a different sentence by the target person. The co-speaker's fingerprint is taken from a different sentence of that person (a situation where they were picked up as a competitor in the app).

Run the TSE test in an environment with ESPnet installed (server ~/tse_env).
    python tools/overlap_bench.py --tse ~/tse_models/td_speakerbeam/exp/enh_train_raw
    python tools/overlap_bench.py --tse <folder> --ckpt <further-trained weights.pth>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import conditions as C  # noqa: E402
from korean_sv import load  # noqa: E402
from vm.audio import SR  # noqa: E402
from vm.engine import VoiceEngine  # noqa: E402
from vm.speakers import _sim, target_from_reference  # noqa: E402

SEG = 4 * SR
SIRS = (5, 0, -5)
PER = 12  # Number of mixtures per condition for each target person


def norm(x: np.ndarray, rms: float = 0.05) -> np.ndarray:
    return (x * rms / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)


def crop(x: np.ndarray, n: int, rng) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    a = int(rng.integers(0, len(x) - n + 1))
    return x[a:a + n]


def build(seed: int = 0, env: str = "clean"):
    """Per target person: the reference recording and the overlap and trap mixtures."""
    utts, spk = load()
    rng = np.random.default_rng(seed)
    rirs = C.rir_paths("test") if env == "room" else ()
    room = (lambda x: C.apply_rir(x, C.load_rir(rirs[int(rng.integers(len(rirs)))]))) if env == "room" else (lambda x: x)  # noqa: E731
    cafe = C.demand("카페") if env == "room" else ()
    bed = (lambda x: C.add_noise(x, cafe[int(rng.integers(len(cafe)))], 10, rng)) if env == "room" else (lambda x: x)  # noqa: E731
    speakers = sorted(set(spk.tolist()))
    by = {s: [utts[i] for i in np.where(spk == s)[0]] for s in speakers}
    cases = []
    for s in speakers:
        mine = list(by[s])
        rng.shuffle(mine)
        ref = []
        while sum(len(x) for x in ref) < 7 * SR:
            ref.append(mine.pop())
        enroll = norm(np.concatenate(ref))
        others = [o for o in speakers if o != s]
        for sir in SIRS:
            for _ in range(PER):
                o = others[int(rng.integers(len(others)))]
                t = room(norm(crop(mine[int(rng.integers(len(mine)))], SEG, rng)))
                i = room(norm(crop(by[o][int(rng.integers(len(by[o])))], SEG, rng), 0.05 * 10 ** (-sir / 20)))
                rival = norm(by[o][int(rng.integers(len(by[o])))])
                cases.append(("겹침", sir, s, enroll, bed(t + i), t, rival))
        for _ in range(PER):
            a, b = rng.choice(others, 2, replace=False)
            x = bed(room(norm(crop(by[a][int(rng.integers(len(by[a])))], SEG, rng))) +
                    room(norm(crop(by[b][int(rng.integers(len(by[b])))], SEG, rng))))
            rival = norm(by[a][int(rng.integers(len(by[a])))])
            cases.append(("함정", None, s, enroll, x, None, rival))
    return cases


def si_snr(est: np.ndarray, ref: np.ndarray) -> float:
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + 1e-9) * ref
    return float(10 * np.log10((proj @ proj) / ((est - proj) @ (est - proj)) + 1e-9))


class Extractor:
    """ESPnet TD-SpeakerBeam. If ckpt is given, it is swapped for the further-trained weights."""

    def __init__(self, folder: str, ckpt: str | None, device: str):
        import torch
        from espnet2.bin.enh_tse_inference import SeparateSpeech
        folder = Path(folder).expanduser()
        self.sep = SeparateSpeech(train_config=str(folder / "config.yaml"), model_file=str(folder / "99epoch.pth"),
                                  normalize_output_wav=True, device=device)
        if ckpt:
            self.sep.enh_model.load_state_dict(torch.load(ckpt, map_location=device))

    def __call__(self, mix: np.ndarray, enroll: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self.sep(mix[None, :], fs=SR, enroll_ref1=enroll[None, :])
        return np.asarray(out[0]).reshape(-1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="voxblink2_samresnet34_ko")
    ap.add_argument("--tse", help="ESPnet TD-SpeakerBeam 폴더(config.yaml, 99epoch.pth)")
    ap.add_argument("--ckpt", help="추가 학습한 TSE 가중치")
    ap.add_argument("--device", default="cpu", help="화자 지문 모델 장치")
    ap.add_argument("--env", choices=("clean", "room"), default="clean")
    args = ap.parse_args()
    eng = VoiceEngine(ROOT / "models", args.device, args.model)
    thr, margin = eng.cal.threshold, eng.cal.rival_margin
    ext = Extractor(args.tse, args.ckpt, "cuda") if args.tse else None
    mid = np.array([[1.0, 3.0]], np.float32)  # The middle 2 seconds of 4
    protos = {}
    rows = {}
    for kind, sir, s, enroll, mix, clean, rival in build(env=args.env):
        if s not in protos:
            protos[s] = target_from_reference(eng, enroll).wide
        r = eng.embed(rival, np.array([[0, len(rival) / SR]], np.float32))
        variants = {"원본": mix}
        if ext:
            variants["추출"] = ext(norm(mix), enroll)
        for name, x in variants.items():
            e = eng.embed(norm(x), mid)
            sim = float(_sim(e, protos[s])[0])
            ok = sim >= thr and sim - float((e @ r.T).max()) >= margin
            key = (name, kind, sir)
            rows.setdefault(key, []).append(ok)
            if name == "추출" and clean is not None:
                rows.setdefault(("SI-SNR 향상", kind, sir), []).append(si_snr(x, clean) - si_snr(mix, clean))
    print(f"조건 {args.env}, 모델 {args.model}, 기준 {thr}, 여유 {margin}" + (f", TSE {Path(args.ckpt).name if args.ckpt else '공개 가중치'}" if ext else ""))
    for name in ("원본", "추출"):
        if not any(k[0] == name for k in rows):
            continue
        cells = [f"겹침 {sir:+d}dB 살림 {np.mean(rows[(name, '겹침', sir)]):5.1%}" for sir in SIRS]
        cells.append(f"함정 잘못 만듦 {np.mean(rows[(name, '함정', None)]):5.1%}")
        print(f"{name}: " + " | ".join(cells))
    if ext:
        print("추출 음질(SI-SNR 향상, dB): " + " | ".join(f"{sir:+d}dB {np.mean(rows[('SI-SNR 향상', '겹침', sir)]):5.1f}" for sir in SIRS))


if __name__ == "__main__":
    main()
