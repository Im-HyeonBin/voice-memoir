"""Builds a demo 'family recordings folder'.

Pieces of the target person (the author's own voice, 33.8 seconds) are mixed with other people into recordings across several years.
- Other people: 4 real Korean speakers from Zeroth-Korean (CC BY 4.0), and English speakers from LibriSpeech and VOiCES.
  Zeroth has no speaker information, so utterances are grouped per person with this project's speaker fingerprints and then chosen.
  Someone whose voice resembles the target person (the uncle role) is added on purpose, and the same people appear repeatedly across years,
  so the auto-discovery feature is tested as well
- Ground truth of who spoke at which second is kept in demo_sources/ground_truth.json and used to measure accuracy
- Dates: all three cases are included: recording information (metadata), file name, and file timestamp
- Recording environment: indoor noise and telephone quality (300 to 3400 Hz, 8 kHz) are applied on purpose
- Years in which the target person does not appear at all are included, to check that unrelated segments are not picked

For testing the reference-voice mode, the first 7 seconds of the author's voice are kept out of the library and set aside.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import io
import json
import shutil

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.cluster import AgglomerativeClustering

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vm import audio  # noqa: E402
from vm.engine import VoiceEngine  # noqa: E402

SR = audio.SR
SRC = ROOT / "demo_sources"
LIB = ROOT / "demo_library"
TARGET_SRC = SRC / "찾을사람_전체_33초.wav"  # The author's own voice, 33.8 seconds (July experiment recording)
VOICES_SRC = SRC / "others" / "VOiCES_sp0307.wav"  # VOiCES English speakers (CC BY 4.0)
LIBRI = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/{}"
rng = np.random.default_rng(7)


def target_voice() -> tuple[np.ndarray, str]:
    """About 34 seconds of the target person's voice.

    If the author's recording (demo_sources/target_person_full_33s.wav) exists, it is used. Being a personal voice it is not put in the repository,
    so if it is missing, sentences from one Zeroth-Korean test speaker (public, CC BY 4.0) are joined together instead.
    The test results in the README are for the set built from the author's recording.
    """
    if TARGET_SRC.exists():
        return audio.decode(TARGET_SRC), "본인 녹음"
    rows = pq.read_table(SRC / "others" / "zeroth_ko_test_with_speakers.parquet",
                         columns=["speaker_id", "audio"]).to_pylist()
    spk = sorted({r["speaker_id"] for r in rows})[0]
    parts, total = [], 0
    for r in rows:
        if r["speaker_id"] != spk:
            continue
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        x = resample_poly(x, SR, sr).astype(np.float32) if sr != SR else x
        parts.append(x)
        total += len(x)
        if total >= 34 * SR:
            break
    return np.concatenate(parts)[: int(34 * SR)], f"Zeroth 테스트 화자 {spk}"


def fetch(name: str) -> np.ndarray:
    dst = SRC / "others" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LIBRI.format(name), dst)
    return audio.decode(dst)


def korean_speakers(engine: VoiceEngine, target: np.ndarray, n: int = 4,
                    per: int = 4) -> list[tuple[float, list[np.ndarray]]]:
    """Groups Zeroth-Korean utterances by speaker fingerprint and picks n different people.

    People whose voices are similar to the target person are deliberately not filtered out (real family members have similar voices).
    Returns: [(similarity to the target person, utterances)], in order of similarity.
    """
    out_dir = SRC / "others" / "ko_speakers"
    meta = out_dir / "speakers.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        return [(g["similarity"], [audio.decode(out_dir / f) for f in g["files"]]) for g in info]

    rows = pq.read_table(SRC / "others" / "zeroth_ko_test.parquet", columns=["audio"]).to_pylist()
    utts = []
    for r in rows:
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if sr != SR:
            x = resample_poly(x, SR, sr).astype(np.float32)
        if len(x) >= 3 * SR:
            utts.append(x)
    emb = np.concatenate([engine.embed(x, np.array([[0, len(x) / SR]], np.float32)) for x in utts])
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=0.45).fit_predict(emb)
    chosen: list[tuple[float, list[np.ndarray]]] = []
    centroids: list[np.ndarray] = []
    for k in np.argsort(-np.bincount(labels)):
        idx = np.where(labels == k)[0]
        if len(idx) < per:
            break
        c = emb[idx].mean(0)
        c /= np.linalg.norm(c)
        if c @ target > 0.6 or any(c @ o > 0.5 for o in centroids):
            continue  # Remove only the cases that look practically like the same person
        best = idx[np.argsort(-(emb[idx] @ c))][:per]
        chosen.append((float(c @ target), [utts[i] for i in best]))
        centroids.append(c)
        if len(chosen) == n:
            break
    chosen.sort(key=lambda g: -g[0])

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    info = []
    for g, (sim, xs) in enumerate(chosen):
        files = []
        for i, x in enumerate(xs):
            f = f"spk{g}_{i}.wav"
            audio.write_wav(out_dir / f, x)
            files.append(f)
        info.append({"similarity": round(sim, 3), "files": files})
    meta.write_text(json.dumps(info, indent=2))
    return chosen


def seconds(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return x[int(a * SR):int(b * SR)]


def compose(*parts: tuple[str, np.ndarray], gap: float = 0.35) -> tuple[np.ndarray, list[dict]]:
    """Joins speaker pieces with pauses between them and also returns the ground truth of who spoke at which second."""
    pause = np.zeros(int(gap * SR), np.float32)
    out, spans, t = [pause], [], gap
    for who, p in parts:
        p = (p / (np.sqrt(np.mean(p ** 2)) + 1e-9) * 0.08).astype(np.float32)  # Make the levels similar
        spans.append({"speaker": who, "start": round(t, 3), "end": round(t + len(p) / SR, 3)})
        out += [p, pause]
        t += (len(p) + len(pause)) / SR
    return np.concatenate(out), spans


def room_noise(x: np.ndarray, level: float) -> np.ndarray:
    pink = np.cumsum(rng.standard_normal(len(x))).astype(np.float32)
    pink -= np.convolve(pink, np.ones(400) / 400, mode="same")  # Keep only the low rumble
    pink /= np.abs(pink).max() + 1e-9
    return x + level * pink + 0.002 * rng.standard_normal(len(x)).astype(np.float32)


def phone(x: np.ndarray) -> np.ndarray:
    sos = butter(6, [300, 3400], btype="band", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    y = resample_poly(resample_poly(y, 1, 2), 2, 1)  # Drop to 8 kHz and then return
    return np.clip(y * 1.6, -0.6, 0.6).astype(np.float32)


def save_m4a(name: str, wav: np.ndarray, created: str | None = None) -> Path:
    path = LIB / name
    meta = {"creation_time": created} if created else None
    audio.encode_m4a(wav, path, metadata=meta)
    return path


def save_video(name: str, wav: np.ndarray) -> Path:
    path = LIB / name
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "a.wav"
        audio.write_wav(src, wav)
        subprocess.run([audio.FFMPEG, "-nostdin", "-v", "error", "-y",
                        "-f", "lavfi", "-i", "color=c=0x202020:s=320x240:r=10",
                        "-i", str(src), "-shortest", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", str(path)],
                       check=True)
    return path


def main() -> None:
    SRC.mkdir(exist_ok=True)
    LIB.mkdir(exist_ok=True)
    for f in LIB.iterdir():
        f.unlink()

    me, who = target_voice()
    print(f"찾을 사람 목소리: {who}")
    audio.write_wav(SRC / "참고음성_본인_7초.wav", seconds(me, 0, 7))  # Not put in the library

    libri = {n: fetch(n) for n in ["1.flac", "2.flac", "3.flac", "4.flac", "mlk.flac"]}
    voices = audio.decode(VOICES_SRC)

    engine = VoiceEngine(ROOT / "models", model="ecapa")  # The same model used to build the ground-truth set
    me_emb = engine.embed(me, np.array([[0, len(me) / SR]], np.float32))[0]
    (s_uncle, uncle), (s_cousin, cousin), (s_mom, mom), (s_friend, friend) = korean_speakers(engine, me_emb)
    print(f"찾을 사람과의 닮은 정도(문장 단위): 삼촌 {s_uncle:.2f} · 사촌 {s_cousin:.2f} · "
          f"엄마 {s_mom:.2f} · 친구 {s_friend:.2f}")

    made, truth = [], {}

    def add(path: Path, spans: list[dict]) -> None:
        made.append(path)
        truth[path.name] = spans

    # 2019: a Chuseok video with the date in the recording information, indoor noise. The uncle with a similar voice speaks right next to the target
    x, spans = compose(("삼촌", uncle[0]), ("찾을사람", seconds(me, 7, 14)), ("엄마", mom[0]),
                       ("영어화자1", seconds(libri["1.flac"], 0, 6)),
                       ("찾을사람", seconds(me, 14, 19)), ("삼촌", uncle[1]))
    add(save_m4a("2019 추석 가족모임.m4a", room_noise(x, 0.012), "2019-09-13T15:20:00Z"), spans)

    # 2021: a KakaoTalk video. The date is only in the file name
    x, spans = compose(("사촌", cousin[0]), ("찾을사람", seconds(me, 19, 26)),
                       ("영어화자2", seconds(libri["2.flac"], 0, 5)), ("사촌", cousin[1]))
    add(save_video("KakaoTalk_Video_2021-05-08-19-22-10.mp4", room_noise(x, 0.006)), spans)

    # 2023: a phone call recording with Mom. Telephone quality, date in the file name
    x, spans = compose(("엄마", mom[1]), ("찾을사람", seconds(me, 26, 33.8)), ("엄마", mom[2]))
    add(save_m4a("통화녹음 2023.03.02.m4a", phone(x)), spans)

    # 2024: an alumni gathering recording without the target person. Only the uncle, a friend, a cousin and English speakers appear
    x, spans = compose(("친구", friend[0]), ("삼촌", uncle[2]), ("사촌", cousin[2]),
                       ("영어화자3", voices), ("친구", friend[1]))
    add(save_m4a("2024 동창회.m4a", room_noise(x, 0.01), "2024-02-10T19:00:00Z"), spans)

    # A voice memo whose only date clue is the file timestamp, no target person
    x, spans = compose(("영어화자4", seconds(libri["4.flac"], 0, 7)),
                       ("영어화자5", seconds(libri["mlk.flac"], 0, 8)))
    memo = save_m4a("음성메모 001.m4a", room_noise(x, 0.004))
    t = time.mktime(datetime(2022, 6, 1, 10, 0).timetuple())
    os.utime(memo, (t, t))
    add(memo, spans)

    (SRC / "ground_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
    for p in made:
        info = audio.probe(p)
        d = audio.recorded_date(p, info)
        who = sorted({sp["speaker"] for sp in truth[p.name]})
        print(f"{p.name:42s} {audio.duration_of(info):5.1f}초  {d.value} ({d.label})  {', '.join(who)}")


if __name__ == "__main__":
    main()
