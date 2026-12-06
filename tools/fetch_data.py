"""Downloads the public data used for testing and training from its original source. No data is put in the repository.

    python tools/fetch_data.py demo    # Korean test speakers etc. for the demo and test sets (about 120 MB)
    python tools/fetch_data.py train   # Zeroth training set and room responses / noise for additional Korean training (about 4.1 GB, on the GPU server)
    python tools/fetch_data.py test    # noise not used in training (DEMAND) and real talks (Pansori) for testing (about 0.7 GB)
    python tools/fetch_data.py tse     # starting point for target speaker extraction (public ESPnet TD-SpeakerBeam weights, about 65 MB)
    python tools/fetch_data.py ami     # 12 AMI meetings and ground truth for real-recording validation (about 0.7 GB)
    python tools/fetch_data.py ami_dev      # 12 AMI development meetings measured while tuning (about 0.7 GB)
    python tools/fetch_data.py ami_heldout  # 4 AMI verification meetings measured only once after tuning is done (about 0.3 GB)

Licenses are listed under 'Data sources' in the README. Pansori is non-commercial and no-derivatives, so it is used for testing only.
"""
from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets"
AMI_GROUPS = ("ES2004", "IS1009", "TS3003")
# Development groups measured while tuning (the AMI development split), and the verification group measured only once after tuning (the unused one of the test split)
AMI_DEV_GROUPS = ("ES2011", "IS1008", "TS3004")
AMI_HELDOUT_GROUPS = ("EN2002",)


def _ami(groups, split):
    return [*[(f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Array1-01.wav",
               f"data/ami/{m[:-1]}/{m}.wav") for g in groups for m in (g + s for s in "abcd")],
            *[("https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/"
               f"{split}/{m}.rttm", f"data/ami/{m[:-1]}/{m}.rttm") for g in groups for m in (g + s for s in "abcd")]]


GROUPS = {
    "demo": [
        (f"{HF}/Bingsu/zeroth-korean/resolve/main/data/test-00000-of-00001-a41b955a631e582e.parquet",
         "demo_sources/others/zeroth_ko_test.parquet"),
        (f"{HF}/kresnik/zeroth_korean/resolve/main/data/test-00000-of-00001.parquet",
         "demo_sources/others/zeroth_ko_test_with_speakers.parquet"),
    ],
    "train": [
        *[(f"{HF}/kresnik/zeroth_korean/resolve/main/data/train-0000{i}-of-00006.parquet",
           f"data/zeroth/train-0000{i}-of-00006.parquet") for i in range(6)],
        # Same files as OpenSLR 28 (RIRS_NOISES). The original address (openslr.org/resources/28) is slow, so a Hugging Face copy is used
        (f"{HF}/EaseZh/rirs_noises/resolve/main/rirs_noises.zip", "data/rirs/rirs_noises.zip"),
    ],
    "test": [
        *[(f"https://zenodo.org/records/1227121/files/{e}_16k.zip?download=1", f"data/demand/{e}_16k.zip")
          for e in ("PCAFETER", "PRESTO", "DLIVING", "SPSQUARE", "TBUS")],
        ("https://openslr.elda.org/resources/58/pansori-tedxkr-corpus-1.0.tar.gz",
         "data/pansori/pansori-tedxkr-corpus-1.0.tar.gz"),
    ],
    # Real-recording validation: three groups from the test split of the AMI meeting corpus (CC BY 4.0). The same four people met four times on different days,
    # recorded with a single microphone in the middle of the room (Array1-01). Who spoke when comes from the RTTM of pyannote AMI-diarization-setup (word-alignment based).
    "ami": _ami(AMI_GROUPS, "test"),
    "ami_dev": _ami(AMI_DEV_GROUPS, "dev"),        # Three development groups (12 meetings)
    "ami_heldout": _ami(AMI_HELDOUT_GROUPS, "test"),  # One verification group (4 meetings), measured only once after tuning is done
    "tse": [
        ("https://huggingface.co/espnet/Wangyou_Zhang_librimix_train_enh_tse_td_speakerbeam_raw/resolve/main/"
         "exp/enh_train_raw/99epoch.pth", "models/tse/td_speakerbeam_librimix.pth"),
    ],
}


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"있음  {dst.relative_to(ROOT)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r받는 중 {dst.name} {done / total:5.1%}", end="", flush=True)
    tmp.replace(dst)  # Renamed to its final name only after the download is complete (so a half-written file is not left if it is interrupted)
    print(f"\r받음  {dst.relative_to(ROOT)} ({done / 1e6:.0f}MB)")


def main() -> None:
    groups = sys.argv[1:] or ["demo"]
    for g in groups:
        if g not in GROUPS:
            sys.exit(f"알 수 없는 묶음: {g} (가능: {', '.join(GROUPS)})")
        for url, rel in GROUPS[g]:
            fetch(url, ROOT / rel)
    pansori = ROOT / "data" / "pansori" / "pansori-tedxkr-corpus-1.0.tar.gz"
    if "test" in groups and not (pansori.parent / "pansori-tedxkr-corpus-1.0").exists():
        with tarfile.open(pansori) as t:
            t.extractall(pansori.parent, filter="data")
    if "train" in groups:
        print("다음: python tools/prep_zeroth.py  (학습용 파일로 풀기)")


if __name__ == "__main__":
    main()
