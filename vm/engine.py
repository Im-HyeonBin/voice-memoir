"""Speech-segment detection (Silero VAD) and speaker fingerprint extraction.

Because one long speech segment may contain several people, a fingerprint is extracted per 1.5-second window
slid by 0.75 seconds, not for the whole segment. This follows the points where the speaker changes
in 0.75-second steps.

The speaker fingerprint model can be swapped. The default is SimAM-ResNet34 trained on VoxBlink2
(the fine-tuned version), which did better than ECAPA on the Korean sentence test and the hard set
(bench/korean_sv_round1.txt, bench/compare_models_round1.txt). These weights were
trained on data with a non-commercial license (VoxBlink2, CC BY-NC-SA 4.0), so for commercial use
switch to VM_MODEL=ecapa (Apache-2.0).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from .audio import SR


@dataclass(frozen=True)
class Calibration:
    """Thresholds matched to the numeric scale of the 'similarity' score, which differs per model.

    The ECAPA values were set by evaluating on the demo and hard sets (bench/tune_round1.txt). The values for other models are
    converted by tools/calibrate.py: on 2-second Korean pieces, the score at which 'the share of different-speaker pairs at or above this score'
    equals that of the ECAPA value.
    """
    levels: tuple[float, ...]  # Inclusion threshold: lenient … strict. The middle is the default
    cluster_distance: float    # Threshold for clustering piece fingerprints (cosine distance)
    link: float                # Threshold for linking a call-recording cluster with a regular-recording cluster as the same person
    same_person: float         # A cluster that is less similar than this to the reference recording is treated as another person (a competitor)
    candidate_margin: float    # Candidates are taken generously, this much below the threshold
    candidate_floor: float     # Lower bound of the candidate threshold
    maybe_band: float          # Down to this much below the threshold, segments are shown for a person to check
    rival_margin: float        # Must be more similar than the competitor by at least this much to be included
    same_person_sure: float | None = None  # This similar means clearly the same person. Between this and same_person, a person is asked
    # The two below were added because, in real meeting recordings (AMI), one person is split into dozens of clusters. They are turned on only for the default model,
    # which was checked on both real recordings and the synthetic set (with the Korean ECAPA model they chained different people together, README 'Real-recording validation').
    merge: bool = False  # Merge the split clusters of the same person using same_person_sure (_merge_fragments in vm/speakers.py)
    chain: bool = False  # In the reference recording, follow what is 'clearly the same voice' and also what is clearly the same voice as that, treating them as the same person

    def __post_init__(self):
        if self.same_person_sure is None:
            object.__setattr__(self, "same_person_sure", self.same_person)

    @property
    def threshold(self) -> float:
        return self.levels[len(self.levels) // 2]


# same_person_sure: set slightly above the maximum similarity to the reference recording of another person's cluster in the test sets
# (10 people per condition, demo, hard set) (bench/server/same_person_ko.txt). Below it, a person is asked whether it is the same person.
ECAPA_CAL = Calibration(levels=(0.35, 0.40, 0.45, 0.50, 0.55), cluster_distance=0.55, link=0.60,
                        same_person=0.50, candidate_margin=0.15, candidate_floor=0.20,
                        maybe_band=0.10, rival_margin=0.05, same_person_sure=0.56)

KO_MODEL = "voxblink2_samresnet34_ko"

# Models the app can use: name → (format, weights file, where to download, thresholds)
# If the format is speechbrain, it goes in models/ecapa/; the others go in models/alt/<name>/.
MODELS = {
    "voxblink2_samresnet34_ft": ("samresnet", "avg_model.pt",
                                 ("gaunernst/wespeaker-voxblink2-samresnet34-ft",
                                  "0bfae5ffe2cc3e29379bb0f07511bac878b8c25b"),
                                 Calibration(levels=(0.476, 0.528, 0.578, 0.628, 0.685), cluster_distance=0.422,
                                             link=0.712, same_person=0.628, candidate_margin=0.154,
                                             candidate_floor=0.307, maybe_band=0.102, rival_margin=0.05,
                                             same_person_sure=0.74)),
    "ecapa": ("speechbrain", None, ("speechbrain/spkrec-ecapa-voxceleb", None), ECAPA_CAL),
    # ECAPA trained on Korean in the same way (tools/finetune.py --base ecapa). Both the base (Apache-2.0) and the training data
    # (Zeroth CC BY 4.0, RIRS_NOISES Apache-2.0) can be used commercially, so this is used for the service.
    # Thresholds are in models/alt/ecapa_ko/calibration.json (tools/calibrate.py, tools/same_person_stats.py).
    "ecapa_ko": ("speechbrain", "embedding_model.ckpt", ("speechbrain/spkrec-ecapa-voxceleb", None), None),
    # The model above, further trained on Korean speech (tools/finetune.py). There is nowhere to download it from, so it is placed directly under models/alt/.
    # The thresholds move the five levels one step toward the strict side from the values converted by tools/calibrate.py (equivalent to ECAPA 0.40 to 0.60).
    # On the per-condition test sets, the amount found is almost the same and the wrongly included time dropped to 1/3 to 1/5
    # (bench/server/eval_cond_ko_l3_final.txt → eval_cond_ko_l3_level3.txt).
    KO_MODEL: ("samresnet", "avg_model.pt", (None, None),
               Calibration(levels=(0.575, 0.623, 0.674, 0.738, 0.784), cluster_distance=0.377, link=0.784,
                           same_person=0.674, candidate_margin=0.146, candidate_floor=0.345, maybe_band=0.096,
                           rival_margin=0.048, same_person_sure=0.76, merge=True, chain=True)),
}


def _default_model() -> str:
    """Follows VM_MODEL; if unset, the Korean-trained model; if that is missing too, the VoxBlink2 fine-tuned version."""
    if os.environ.get("VM_MODEL"):
        return os.environ["VM_MODEL"]
    here = Path(__file__).resolve().parents[1] / "models" / "alt" / KO_MODEL / "avg_model.pt"
    return KO_MODEL if here.exists() else "voxblink2_samresnet34_ft"


DEFAULT_MODEL = _default_model()

# Models used only for comparison tests (tools/korean_sv.py). Download the weights yourself and place them in models/alt/<name>/.
BENCH_MODELS = {
    "wespeaker_vox_resnet34": ("onnx", "voxceleb_resnet34_LM.onnx"),
    "wespeaker_vox_resnet293": ("onnx", "voxceleb_resnet293_LM.onnx"),
    "wespeaker_vox_campplus": ("onnx", "voxceleb_CAM++.onnx"),
    "wespeaker_cnceleb_resnet34": ("onnx", "cnceleb_resnet34_LM.onnx"),
    "campplus_zh200k": ("onnx", "campplus_zh_cn_common_200k.onnx"),
    "campplus_cnen200k": ("onnx", "campplus_cn_en_common_200k.onnx"),
    "voxblink2_samresnet34": ("samresnet", "avg_model.pt"),
    # Further trained on Korean with tools/finetune.py (later layers only / all layers)
    "voxblink2_samresnet34_ko_l3": ("samresnet", "avg_model.pt"),
    "voxblink2_samresnet34_ko_all": ("samresnet", "avg_model.pt"),
    "voxblink2_samresnet34_ko_all_hard": ("samresnet", "avg_model.pt"),  # All layers + noisier conditions
    "voxblink2_samresnet34_ko_l3_hard": ("samresnet", "avg_model.pt"),   # Later layers + noisier conditions
}

WIN = 1.5      # Window length for extracting fingerprints (seconds)
HOP = 0.75     # Window step (seconds)
MIN_WIN = 0.8  # Speech pieces shorter than this are discarded because their fingerprints are unstable
# Speech-segment detection (silero-vad) settings. Changing them changes the scan cache key (scan_signature in vm/library.py).
VAD_THRESHOLD = 0.5         # Probability to count as speech
VAD_MIN_SPEECH_MS = 300
VAD_MIN_SILENCE_MS = 200
VAD_PAD_MS = 60
VAD_GAIN_DBFS: float | None = None  # If set, the loudness is adjusted to this maximum (dBFS) only before speech detection (speech recorded quietly from far away)
EMB_DIM = 192  # ECAPA fingerprint length


def _fbank(x: np.ndarray) -> torch.Tensor:
    """The same 80-dimensional Kaldi fbank + mean subtraction as used in WeSpeaker and 3D-Speaker training."""
    import torchaudio.compliance.kaldi as kaldi
    f = kaldi.fbank(torch.from_numpy(x).unsqueeze(0) * 32768, num_mel_bins=80, frame_length=25,
                    frame_shift=10, dither=0.0, sample_frequency=SR, window_type="hamming")
    return f - f.mean(0, keepdim=True)


class _FbankModel:
    """A speaker fingerprint model that takes fbank as input (ONNX or SimAM-ResNet)."""

    def __init__(self, kind: str, path: Path, device: str):
        self.batch = 8 if device == "cpu" else 64  # On CPU, a larger batch did not make it faster (bench/speed_round2.txt)
        if kind == "onnx":
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            self._run = lambda feats: sess.run(None, {name: feats.numpy()})[0]
            return
        import yaml

        from .samresnet import SimAM_ResNet34_ASP
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text())
        net = SimAM_ResNet34_ASP(**cfg["model_args"])
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net.eval().to(device)

        def run(feats: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                return net(feats.to(device)).cpu().numpy()
        self._run = run

    def embed(self, segs: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(segs), 0), np.float32)
        feats = [_fbank(x) for x in segs]
        by_len: dict[int, list[int]] = {}
        for i, f in enumerate(feats):
            by_len.setdefault(f.shape[0], []).append(i)  # Group items of the same length and compute without padding
        for same in by_len.values():
            for k in range(0, len(same), self.batch):  # A long recording has thousands of windows, so compute in parts
                idx = same[k:k + self.batch]
                e = self._run(torch.stack([feats[i] for i in idx]))
                if out.shape[1] == 0:
                    out = np.zeros((len(segs), e.shape[1]), np.float32)
                out[idx] = e
        return out


def _load_cal(path: Path) -> Calibration:
    """Thresholds saved by tools/calibrate.py and tools/same_person_stats.py."""
    import json
    if not path.exists():
        raise FileNotFoundError(f"기준값 파일이 없어요: {path}. tools/calibrate.py로 만들어 주세요.")
    d = json.loads(path.read_text())
    return Calibration(**{**d, "levels": tuple(d["levels"])})


def _fetch(repo: str, revision: str | None, dest: Path, fname: str) -> None:
    """If the weights are missing, they are downloaded once, the first time."""
    if (dest / fname).exists():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo, revision=revision, local_dir=dest)


class VoiceEngine:
    """Keeps each model's weights under models_dir (downloaded on first use if missing)."""

    def __init__(self, models_dir: str | Path, device: str = "cpu", model: str = DEFAULT_MODEL,
                 require_cal: bool = True):
        """require_cal=False is for the tool that builds thresholds (tools/calibrate.py). It loads even without a thresholds file, and cal is None."""
        self.models_dir = Path(models_dir)
        self.model = model
        self.alt = None
        if device == "auto":
            device = ("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
        self.vad = load_silero_vad()
        if model in MODELS:
            kind, fname, (repo, revision), self.cal = MODELS[model]
            cal_file = self.models_dir / "alt" / model / "calibration.json"
            if self.cal is None and (require_cal or cal_file.exists()):  # Trained model: the file saved by tools/calibrate.py
                self.cal = _load_cal(cal_file)
        else:
            kind, fname = BENCH_MODELS[model]
            repo = revision = self.cal = None  # Without thresholds, it is used only for comparison tests
            cal_file = self.models_dir / "alt" / model / "calibration.json"
            if cal_file.exists():
                self.cal = _load_cal(cal_file)
        if kind == "speechbrain":
            from speechbrain.inference.speaker import EncoderClassifier
            self.model_dir = self.models_dir / "ecapa"
            self.dim = EMB_DIM
            # SpeechBrain 1.1 errors when loaded directly onto mps, so load on the CPU and then move it.
            self.encoder = EncoderClassifier.from_hparams(
                source=repo, savedir=str(self.model_dir), run_opts={"device": "cpu"})
            if fname:  # Swap in only the further-trained fingerprint part
                tuned = self.models_dir / "alt" / model / fname
                if not tuned.exists():
                    raise FileNotFoundError(f"{tuned}가 없어요. tools/finetune.py --base ecapa로 학습하세요.")
                self.encoder.mods.embedding_model.load_state_dict(torch.load(tuned, map_location="cpu"))
            if device != "cpu":
                self.encoder.mods.to(device)
                self.encoder.device = device
            self.device = device
            return
        self.model_dir = self.models_dir / "alt" / model
        if repo:
            _fetch(repo, revision, self.model_dir, fname)
        elif not (self.model_dir / fname).exists():
            raise FileNotFoundError(f"{self.model_dir / fname}가 없어요. tools/finetune.py로 학습하거나 "
                                    f"VM_MODEL=voxblink2_samresnet34_ft로 기존 모델을 쓰세요.")
        self.device = device if kind == "samresnet" else "cpu"
        self.alt = _FbankModel(kind, self.model_dir / fname, self.device)
        self.dim = int(self.alt.embed([np.zeros(SR, np.float32)]).shape[1])

    def speech_regions(self, wav: np.ndarray) -> list[tuple[float, float]]:
        if len(wav) < SR * MIN_WIN:
            return []
        x = wav
        if VAD_GAIN_DBFS is not None:
            peak = float(np.abs(wav).max())
            if peak > 0:
                x = (wav * (10 ** (VAD_GAIN_DBFS / 20) / peak)).astype(np.float32)
        stamps = get_speech_timestamps(
            torch.from_numpy(x), self.vad, sampling_rate=SR, threshold=VAD_THRESHOLD,
            min_speech_duration_ms=VAD_MIN_SPEECH_MS, min_silence_duration_ms=VAD_MIN_SILENCE_MS,
            speech_pad_ms=VAD_PAD_MS, return_seconds=True,
        )
        return [(float(t["start"]), float(t["end"])) for t in stamps]

    @staticmethod
    def windows(regions: list[tuple[float, float]]) -> np.ndarray:
        out: list[tuple[float, float]] = []
        for s, e in regions:
            length = e - s
            if length < MIN_WIN:
                continue
            if length <= WIN:
                out.append((s, e))
                continue
            t = s
            while t + WIN <= e + 1e-6:
                out.append((t, t + WIN))
                t += HOP
            if out[-1][1] < e - 0.25:  # Cover the tail part as well
                out.append((e - WIN, e))
        return np.asarray(out, dtype=np.float32).reshape(-1, 2)

    def embed(self, wav: np.ndarray, windows: np.ndarray, batch_size: int = 8) -> np.ndarray:
        """Extracts a speaker fingerprint per window, normalized to length 1.

        The batch is set to 8. On torch 2.12 CPU, it was measured that raising the batch to 16 or more makes the same amount of work
        over 100 times slower (normal up to 12).
        """
        if len(windows) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.alt is not None:
            emb = self.alt.embed([wav[int(s * SR):int(e * SR)] for s, e in windows]).astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
            return emb
        chunks = []
        for i in range(0, len(windows), batch_size):
            segs = [wav[int(s * SR):int(e * SR)] for s, e in windows[i:i + batch_size]]
            longest = max(len(x) for x in segs)
            batch = np.zeros((len(segs), longest), dtype=np.float32)
            rel = np.zeros(len(segs), dtype=np.float32)
            for j, x in enumerate(segs):
                batch[j, :len(x)] = x
                rel[j] = len(x) / longest
            with torch.no_grad():
                e = self.encoder.encode_batch(
                    torch.from_numpy(batch).to(self.device),
                    wav_lens=torch.from_numpy(rel).to(self.device),
                )
            chunks.append(e.squeeze(1).cpu().numpy())
        emb = np.concatenate(chunks).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        return emb

    def analyze_wave(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        win = self.windows(self.speech_regions(wav))
        return win, self.embed(wav, win)
