"""Further trains the speaker fingerprint model (SimAM-ResNet34, the VoxBlink2 fine-tuned version) on Korean speech.

What it teaches
1. Staying steady under noise and reverberation: the fingerprint that the original model (teacher) extracts from a clean 2-second piece is
   what the student model must also extract when the same piece has noise, babble, room reverberation or telephone quality applied.
   Because the teacher fingerprint is the target, the fingerprint space does not drift far from the original model.
2. Telling Korean voices apart: a little training (AAM-softmax) is added to distinguish the 95 training speakers of Zeroth-Korean from one another.

--train-from chooses which layers to train. The default (layer3) freezes the early layers (conv1 to layer2) and trains from layer3,
so it runs even on a Mac with 8 GB of memory (M1). With plenty of GPU memory (such as a GTX 1070 with 8 GB), use stem to train everything.
Batch normalization statistics are frozen. 10 of the training speakers are held out and validated at the end of every epoch.
The only noise and reverberation used for training is the training set of tools/conditions.py (simulated reverberation, freesound noise).

    python tools/prep_zeroth.py      # once
    python tools/finetune.py --epochs 3
    python tools/finetune.py --epochs 3 --train-from stem --batch 32   # train everything on the GPU server
    python tools/finetune.py --base ecapa --out ecapa_ko --epochs 4 --batch 32   # based on ECAPA, which can be used commercially

--base ecapa trains SpeechBrain ECAPA-TDNN (Apache-2.0, trained on VoxCeleb) in the same way. The aim is a Korean model that can be used
in a commercial service, in place of the VoxBlink2-based model that carries a non-commercial condition. ECAPA is small, so everything is trained.
"""
from __future__ import annotations

import argparse
import copy
import queue
import shutil
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import conditions as C  # noqa: E402
from korean_sv import eer  # noqa: E402
from vm.audio import SR, telephone_band  # noqa: E402
from vm.engine import _fbank  # noqa: E402
from vm.samresnet import SimAM_ResNet34_ASP  # noqa: E402

SRC = ROOT / "models" / "alt" / "voxblink2_samresnet34_ft"
OUT = ROOT / "models" / "alt" / "voxblink2_samresnet34_ko"
ZEROTH = ROOT / "data" / "zeroth"
CROP = int(2.0 * SR)
VAL_SPEAKERS = 10
STAGES = ["stem", "layer1", "layer2", "layer3", "layer4"]
KINDS = ["깨끗함", "소음", "웅성거림", "울림", "울림+소음", "울림+웅성거림", "전화"]
KIND_P = [0.15, 0.20, 0.15, 0.20, 0.15, 0.10, 0.05]


class Data:
    snr_noise = (0.0, 15.0)   # Noise level: this many dB quieter than the speech
    snr_babble = (0.0, 10.0)  # Babble level

    def __init__(self):
        idx = np.load(ZEROTH / "train_index.npz")
        self.audio = np.memmap(ZEROTH / "train_audio.int16", np.int16, "r")
        self.off, self.len, self.spk = idx["offsets"], idx["lengths"], idx["speakers"]
        speakers = np.array(sorted(set(self.spk.tolist())))
        val = set(np.random.default_rng(0).choice(speakers, VAL_SPEAKERS, replace=False).tolist())
        self.val_idx = np.where(np.isin(self.spk, list(val)))[0]
        self.train_idx = np.where(~np.isin(self.spk, list(val)))[0]
        self.labels = {s: i for i, s in enumerate(sorted(set(speakers.tolist()) - val))}
        self.rirs = C.rir_paths("train")
        self.noises = C.train_noise_paths()

    def crop(self, u: int, rng: np.random.Generator, center: bool = False) -> np.ndarray:
        a = (self.len[u] - CROP) // 2 if center else int(rng.integers(0, self.len[u] - CROP + 1))
        s = self.off[u] + a
        return self.audio[s:s + CROP].astype(np.float32) / 32768

    @lru_cache(maxsize=1024)
    def noise(self, i: int) -> np.ndarray:
        return C._mono(self.noises[i])

    def babble(self, rng: np.random.Generator, exclude: int) -> np.ndarray:
        out = np.zeros(CROP, np.float32)
        for u in rng.choice(self.train_idx, int(rng.integers(3, 7))):
            if self.spk[u] != exclude:
                out += C.level(self.crop(int(u), rng))
        return out

    def augment(self, x: np.ndarray, spk: int, rng: np.random.Generator, kind: str | None = None) -> np.ndarray:
        kind = kind or str(rng.choice(KINDS, p=KIND_P))
        y = x
        if "울림" in kind:
            y = C.apply_rir(y, C.load_rir(self.rirs[int(rng.integers(len(self.rirs)))]))
        if "소음" in kind:
            y = C.add_noise(y, self.noise(int(rng.integers(len(self.noises)))), rng.uniform(*self.snr_noise), rng)
        if "웅성거림" in kind:
            y = C.add_noise(y, self.babble(rng, spk), rng.uniform(*self.snr_babble), rng)
        if kind == "전화":
            y = telephone_band(y)
            if rng.random() < 0.5:
                y = C.add_noise(y, self.noise(int(rng.integers(len(self.noises)))), rng.uniform(5, 20), rng)
        return y.astype(np.float32)


def batches(data: Data, batch: int, steps: int, seed: int):
    """Prepares batches in advance on another thread (so the GPU never idles)."""
    q: queue.Queue = queue.Queue(maxsize=6)

    def work():
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            us = rng.choice(data.train_idx, batch)
            clean, inp, lab = [], [], []
            for u in us:
                x = data.crop(int(u), rng)
                clean.append(x)
                inp.append(data.augment(x, int(data.spk[u]), rng))
                lab.append(data.labels[int(data.spk[u])])
            q.put((torch.from_numpy(np.stack(clean)), torch.from_numpy(np.stack(inp)), torch.tensor(lab)))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


class Model:
    """The frozen early layers (trunk) are shared by teacher and student; the part after it (head) is trained by the student alone."""

    def __init__(self, device: str, train_from: str = "layer3"):
        cfg = yaml.safe_load((SRC / "config.yaml").read_text())
        self.teacher = SimAM_ResNet34_ASP(**cfg["model_args"])
        self.teacher.load_state_dict(torch.load(SRC / "avg_model.pt", map_location="cpu"))
        self.teacher.eval().to(device)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.student = copy.deepcopy(self.teacher).eval()  # eval: freeze batch normalization statistics
        self.k = STAGES.index(train_from)
        f = self.student.front
        mods = {"stem": [f.conv1, f.bn1], "layer1": [f.layer1], "layer2": [f.layer2],
                "layer3": [f.layer3], "layer4": [f.layer4]}
        self.head_params = []
        for name in STAGES[self.k:]:
            for m in mods[name]:
                self.head_params += list(m.parameters())
        self.head_params += list(self.student.pooling.parameters()) + list(self.student.bottleneck.parameters())
        for p in self.head_params:
            p.requires_grad_(True)
        self.device = device

    @staticmethod
    def stage(net, name: str, x: torch.Tensor) -> torch.Tensor:
        f = net.front
        return f.relu(f.bn1(f.conv1(x))) if name == "stem" else getattr(f, name)(x)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = x.to(self.device).permute(0, 2, 1).unsqueeze(1)
            for name in STAGES[:self.k]:
                x = self.stage(self.teacher, name, x)
            return x

    def head(self, net, h: torch.Tensor) -> torch.Tensor:
        for name in STAGES[self.k:]:
            h = self.stage(net, name, h)
        return net.bottleneck(net.pooling(h))

    def embed(self, net, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return F.normalize(self.head(net, self.trunk(x)), dim=1)

    @staticmethod
    def feats(wav: torch.Tensor) -> torch.Tensor:
        """Audio (batch, samples) → 80-dimensional fbank (batch, frames, 80)."""
        return torch.stack([_fbank(x) for x in wav.numpy()])

    @property
    def dim(self) -> int:
        return self.teacher.bottleneck.out_features


class EcapaModel:
    """Uses SpeechBrain ECAPA-TDNN as both teacher and student. Feature extraction and normalization are not trained."""

    def __init__(self, device: str):
        from speechbrain.inference.speaker import EncoderClassifier
        enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                             savedir=str(ROOT / "models" / "ecapa"), run_opts={"device": "cpu"})
        self.compute = enc.mods.compute_features.to(device)
        self.norm = enc.mods.mean_var_norm.to(device)
        self.teacher = enc.mods.embedding_model.eval().to(device)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.student = copy.deepcopy(self.teacher).eval()  # eval: freeze batch normalization statistics
        self.head_params = list(self.student.parameters())
        for p in self.head_params:
            p.requires_grad_(True)
        self.device = device

    def feats(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            wav = wav.to(self.device)
            f = self.compute(wav)
            return self.norm(f, torch.ones(wav.shape[0], device=self.device))

    @staticmethod
    def trunk(x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def head(net, x: torch.Tensor) -> torch.Tensor:
        return net(x).squeeze(1)

    def embed(self, net, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return F.normalize(self.head(net, x), dim=1)

    @property
    def dim(self) -> int:
        return self.teacher.fc.conv.out_channels


def aam_logits(e: torch.Tensor, w: torch.Tensor, y: torch.Tensor, m: float = 0.2, s: float = 30.0) -> torch.Tensor:
    cos = e @ F.normalize(w, dim=1).T
    sin = torch.sqrt((1 - cos ** 2).clamp(min=1e-7))
    phi = cos * np.cos(m) - sin * np.sin(m)
    phi = torch.where(cos > np.cos(np.pi - m), phi, cos - np.sin(np.pi - m) * m)
    onehot = F.one_hot(y, cos.shape[1]).to(cos.dtype)
    return s * (onehot * phi + (1 - onehot) * cos)


def validate(model: Model, net, data: Data) -> dict:
    """The 10 held-out speakers: clean piece vs. clean piece, and clean piece vs. a piece with a training condition applied."""
    rng = np.random.default_rng(7)
    pools = [data.val_idx[data.spk[data.val_idx] == s] for s in sorted(set(data.spk[data.val_idx].tolist()))]
    us = np.concatenate([rng.choice(p, min(20, len(p)), replace=False) for p in pools])
    spk = data.spk[us]
    clean_x = [data.crop(int(u), rng, center=True) for u in us]
    feats = lambda xs: model.feats(torch.from_numpy(np.stack(xs)))  # noqa: E731
    emb = lambda xs: torch.cat([model.embed(net, feats(xs[i:i + 32])) for i in range(0, len(xs), 32)]).cpu().numpy()  # noqa: E731
    clean = emb(clean_x)
    same, triu, off = spk[:, None] == spk[None, :], np.triu(np.ones((len(us),) * 2, bool), 1), ~np.eye(len(us), dtype=bool)
    out = {"깨끗함": eer((clean @ clean.T)[same & triu], (clean @ clean.T)[~same & triu])}
    saved = Data.snr_noise, Data.snr_babble
    Data.snr_noise, Data.snr_babble = (0.0, 15.0), (0.0, 10.0)  # Measure under the same conditions even if the training settings differ
    for kind in ("소음", "웅성거림", "울림", "울림+소음"):
        r = np.random.default_rng(11)
        deg = emb([data.augment(x, int(s), r, kind) for x, s in zip(clean_x, spk)])
        out[kind] = eer((clean @ deg.T)[same & off], (clean @ deg.T)[~same & off])
    Data.snr_noise, Data.snr_babble = saved
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--aam", type=float, default=0.2, help="화자 구분 학습의 비중")
    ap.add_argument("--steps", type=int, default=0, help="회차당 걸음 수(0이면 학습 문장 수 / 배치)")
    ap.add_argument("--train-from", choices=STAGES, default="layer3", help="이 층부터 끝까지 학습")
    ap.add_argument("--out", default=OUT.name, help="결과를 둘 models/alt/ 아래 폴더 이름")
    ap.add_argument("--resume", action="store_true", help="중간에 끊겼으면 마지막으로 끝난 회차 다음부터 잇는다")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="이 회차까지만 하고 멈춘다(서버를 쉬어 가며 돌릴 때 --resume과 함께). 학습률 일정은 --epochs 기준")
    ap.add_argument("--snr-noise", default="0,15", help="소음 세기 범위(dB, 낮을수록 시끄러움)")
    ap.add_argument("--snr-babble", default="0,10", help="웅성거림 세기 범위(dB)")
    ap.add_argument("--threads", type=int, default=2, help="CPU 스레드 수(서버 부담 줄이기)")
    ap.add_argument("--base", choices=("samresnet", "ecapa"), default="samresnet",
                    help="바탕 모델. ecapa는 상업적으로 쓸 수 있는 라이선스")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    out = OUT.parent / args.out
    Data.snr_noise = tuple(float(v) for v in args.snr_noise.split(","))
    Data.snr_babble = tuple(float(v) for v in args.snr_babble.split(","))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    data = Data()
    model = EcapaModel(device) if args.base == "ecapa" else Model(device, args.train_from)
    steps = args.steps or len(data.train_idx) // args.batch
    print(f"학습 문장 {len(data.train_idx)}개(화자 {len(data.labels)}명), 검증 화자 {VAL_SPEAKERS}명, "
          f"회차당 {steps}걸음 × {args.epochs}회차, 배치 {args.batch}, "
          f"{'ECAPA 전체' if args.base == 'ecapa' else args.train_from + '부터'} 학습, 장치 {device}, "
          f"소음 {Data.snr_noise}dB 웅성거림 {Data.snr_babble}dB", flush=True)

    # The speaker-classification layer starts from the per-speaker mean of the teacher fingerprints
    rng = np.random.default_rng(1)
    w = torch.zeros(len(data.labels), model.dim)
    for s, i in data.labels.items():
        pool = data.train_idx[data.spk[data.train_idx] == s]
        us = rng.choice(pool, min(8, len(pool)), replace=False)
        crops = torch.from_numpy(np.stack([data.crop(int(u), rng) for u in us]))
        w[i] = model.embed(model.teacher, model.feats(crops)).mean(0).cpu()
    w = torch.nn.Parameter(w.to(device))

    opt = torch.optim.AdamW([{"params": model.head_params, "lr": args.lr}, {"params": [w], "lr": 1e-3}],
                            weight_decay=1e-4)
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(k, total) / total)))

    out.mkdir(parents=True, exist_ok=True)
    if args.base == "samresnet":
        shutil.copy(SRC / "config.yaml", out / "config.yaml")
    weights = "embedding_model.ckpt" if args.base == "ecapa" else "avg_model.pt"  # The name the app (vm/engine.py) reads
    state_file, start = out / "state.pt", 1
    if args.resume and state_file.exists():  # Even if the server stops, the epochs already finished are kept
        st = torch.load(state_file, map_location=device, weights_only=False)  # Files created by this script
        model.student.load_state_dict(st["student"])
        w.data.copy_(st["w"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, best = st["epoch"] + 1, st["best"]
        print(f"회차 {st['epoch']}까지 끝난 상태에서 이어서 학습", flush=True)
    else:
        base = validate(model, model.teacher, data)
        print("검증(학습 전): " + ", ".join(f"{k} {v:.2%}" for k, v in base.items()), flush=True)
        best = sum(base.values())
    last = args.stop_after or args.epochs
    for ep in range(start, min(last, args.epochs) + 1):
        t0, k, run = time.time(), 0, np.zeros(3)
        for clean, inp, lab in batches(data, args.batch, steps, seed=ep):
            clean, inp = model.feats(clean), model.feats(inp)
            hc = model.trunk(clean)
            with torch.no_grad():
                target = F.normalize(model.head(model.teacher, hc), dim=1)
            e = F.normalize(model.head(model.student, model.trunk(inp)), dim=1)
            l_dist = (1 - (e * target).sum(1)).mean()
            l_aam = F.cross_entropy(aam_logits(e, w, lab.to(device)), lab.to(device))
            loss = l_dist + args.aam * l_aam
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += [loss.item(), l_dist.item(), l_aam.item()]
            k += 1
            if k % 100 == 0:
                print(f"  회차 {ep} {k}/{steps}  손실 {run[0] / 100:.3f} (지문 {run[1] / 100:.3f}, 구분 {run[2] / 100:.2f})"
                      f"  {k * args.batch / (time.time() - t0):.1f}개/초", flush=True)
                run[:] = 0
        res = validate(model, model.student, data)
        score = sum(res.values())
        torch.save(model.student.state_dict(), out / f"epoch{ep}.pt")
        mark = ""
        if score < best:
            best = score
            torch.save(model.student.state_dict(), out / weights)
            mark = "  ← 지금까지 가장 좋음, 저장"
        torch.save({"student": model.student.state_dict(), "w": w.detach(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": float(best)}, state_file)
        print(f"검증(회차 {ep}, {(time.time() - t0) / 60:.0f}분): " + ", ".join(f"{k} {v:.2%}" for k, v in res.items()) + mark,
              flush=True)


if __name__ == "__main__":
    main()
