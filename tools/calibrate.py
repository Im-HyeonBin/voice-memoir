"""Converts the thresholds of a new speaker fingerprint model from the ECAPA thresholds.

The scale of the similarity score differs per model, so ECAPA thresholds (such as 0.45) cannot be used as they are.
Using 2-second Korean sentence pieces (clean vs. clean, and clean vs. poor quality), find the share of different-speaker pairs
that reach t or higher under ECAPA, and take the score giving the same share in the new model as the counterpart of t.

    python tools/calibrate.py voxblink2_samresnet34_ft   # prints values to paste into MODELS in vm/engine.py
    python tools/calibrate.py voxblink2_samresnet34_ko_l3   # for a trained model, also saved to models/alt/<name>/calibration.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from korean_sv import CROP, degrade, load  # noqa: E402
from vm.audio import SR  # noqa: E402
from vm.engine import ECAPA_CAL, Calibration, VoiceEngine  # noqa: E402


def korean_crops() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    utts, spk = load()
    crops = [x[(len(x) - int(CROP * SR)) // 2:][: int(CROP * SR)] for x in utts]
    return crops, [degrade(c, i) for i, c in enumerate(crops)], spk


def negatives(eng: VoiceEngine, crops, bad, spk) -> np.ndarray:
    """Similarity scores between different speakers."""
    a = np.concatenate([eng.embed(x, np.array([[0, CROP]], np.float32)) for x in crops])
    b = np.concatenate([eng.embed(x, np.array([[0, CROP]], np.float32)) for x in bad])
    diff = spk[:, None] != spk[None, :]
    return np.concatenate([(a @ a.T)[diff], (a @ b.T)[diff]])


def mapper(neg_ref: np.ndarray, neg_model: np.ndarray):
    """ECAPA score t → the model score at which the share of different-speaker pairs at or above it is the same."""
    def m(t: float) -> float:
        rate = float((neg_ref >= t).mean())
        return float(np.quantile(neg_model, 1 - rate)) if rate > 0 else float(neg_model.max())
    return m


def calibrate(m) -> Calibration:
    c, thr = ECAPA_CAL, ECAPA_CAL.threshold
    return Calibration(
        levels=tuple(round(m(t), 3) for t in c.levels),
        cluster_distance=round(1 - m(1 - c.cluster_distance), 3),
        link=round(m(c.link), 3),
        same_person=round(m(c.same_person), 3),
        candidate_margin=round(m(thr) - m(thr - c.candidate_margin), 3),
        candidate_floor=round(m(c.candidate_floor), 3),
        maybe_band=round(m(thr) - m(thr - c.maybe_band), 3),
        rival_margin=round(m(thr) - m(thr - c.rival_margin), 3),
    )


def main() -> None:
    import json
    from dataclasses import asdict, replace
    crops, bad, spk = korean_crops()
    neg_ref = negatives(VoiceEngine(ROOT / "models", "auto", "ecapa"), crops, bad, spk)
    for name in sys.argv[1:]:
        eng = VoiceEngine(ROOT / "models", "auto", name, require_cal=False)  # Compute the thresholds now
        cal = calibrate(mapper(neg_ref, negatives(eng, crops, bad, spk)))
        if name.startswith("ecapa"):
            # For ECAPA-family models, turning on cluster merging and chasing sure same-person clusters made different people chain together in the synthetic set
            # (bench/server/ecapa_ko_merge_chain_on_*.txt). Turned on only for the default model.
            cal = replace(cal, merge=False, chain=False)
        print(name, cal, flush=True)
        folder = ROOT / "models" / "alt" / name
        if folder.exists():  # Read when the app and test tools use this model
            (folder / "calibration.json").write_text(json.dumps(asdict(cal), indent=1))


if __name__ == "__main__":
    main()
