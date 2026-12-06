"""Audio input/output and recording-date estimation.

Reads any format (including video) as 16 kHz mono float32, and estimates the recording date from
metadata, file name and file timestamp, in that order.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from collections import OrderedDict

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

SR = 16000
MEDIA_EXTS = {
    ".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".opus", ".amr", ".3gp",
    ".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi",
}
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
# Filled in only by the online service that opens files uploaded by others (web/service.py). Left empty, it behaves exactly as before.
# Restricts input formats and protocols to recording formats and local files, so that a file such as a playlist cannot be used to read other files.
INPUT_OPTS: list[str] = []
SAFE_INPUT_OPTS = ["-protocol_whitelist", "file",
                   "-format_whitelist", "mov,mp3,wav,ogg,flac,matroska,aac,amr,amrnb,amrwb,avi"]
TIMEOUT: float | None = None  # Maximum time (seconds) for one ffmpeg or ffprobe call
MAX_SEC: float | None = None  # Maximum length (seconds) when decoding one file. Stops a file that misreports its length from filling memory

DATE_SOURCE_LABEL = {
    "metadata": "녹음 정보",
    "filename": "파일 이름",
    "file": "파일 시각(부정확할 수 있음)",
    "unknown": "알 수 없음",
    "user": "직접 고침",
}


def decode(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decodes a file and returns a float32 mono array. For a video, only the audio track is read."""
    limit = ["-t", f"{MAX_SEC:.0f}"] if MAX_SEC else []
    cmd = [FFMPEG, "-nostdin", "-v", "error", *INPUT_OPTS, "-i", str(path), *limit,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True, timeout=TIMEOUT).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def probe(path: str | Path) -> dict:
    cmd = [FFPROBE, "-v", "error", *INPUT_OPTS, "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {}
    if res.returncode != 0:
        return {}
    return json.loads(res.stdout or "{}")


def duration_of(info: dict) -> float:
    try:
        return float(info.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        return 0.0


@dataclass
class RecordedDate:
    value: date | None
    source: str  # metadata | filename | file | unknown

    @property
    def label(self) -> str:
        return DATE_SOURCE_LABEL[self.source]


_META_KEYS = ("com.apple.quicktime.creationdate", "creation_time", "date")
_FILENAME_DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[-_. ]?(0[1-9]|1[0-2])[-_. ]?(0[1-9]|[12]\d|3[01])(?!\d)"
)


def _plausible(d: date) -> bool:
    return 1990 <= d.year <= datetime.now().year + 1


def _parse_meta_date(text: str) -> date | None:
    text = text.strip()
    for candidate in (text.replace("Z", "+00:00"), text[:19], text[:10]):
        try:
            return datetime.fromisoformat(candidate).date()
        except ValueError:
            continue
    return None


def recorded_date(path: str | Path, info: dict) -> RecordedDate:
    """Recording-date estimation: metadata > file name > file timestamp."""
    tag_sets = [info.get("format", {}).get("tags", {})]
    tag_sets += [s.get("tags", {}) for s in info.get("streams", [])]
    for tags in tag_sets:
        lowered = {k.lower(): v for k, v in tags.items()}
        for key in _META_KEYS:
            if key in lowered:
                d = _parse_meta_date(str(lowered[key]))
                if d and _plausible(d):
                    return RecordedDate(d, "metadata")

    m = _FILENAME_DATE.search(Path(path).stem)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if _plausible(d):
                return RecordedDate(d, "filename")
        except ValueError:
            pass

    # Copying or transferring changes the timestamp, so the earliest known time is used.
    st = os.stat(path)
    stamps = [st.st_mtime] + ([st.st_birthtime] if hasattr(st, "st_birthtime") else [])
    d = datetime.fromtimestamp(min(stamps)).date()
    if _plausible(d):
        return RecordedDate(d, "file")
    return RecordedDate(None, "unknown")


def telephone_band(wav: np.ndarray) -> np.ndarray:
    """Converts to telephone quality (300 to 3400 Hz, 8 kHz). Used to build reference fingerprints to compare against call recordings."""
    sos = butter(6, [300, 3400], btype="band", fs=SR, output="sos")
    y = sosfiltfilt(sos, wav)
    return resample_poly(resample_poly(y, 1, 2), 2, 1)[: len(wav)].astype(np.float32)


def high_band_ratio(wav: np.ndarray) -> float:
    """Energy above 4 kHz / energy in the speech band. Close to 0 for telephone quality."""
    if len(wav) < SR:
        return 1.0
    f, p = welch(wav, fs=SR, nperseg=1024)
    band = p[(f >= 300) & (f <= 3400)].sum()
    high = p[(f >= 4000) & (f <= 7500)].sum()
    return float(high / band) if band > 0 else 1.0


NARROWBAND_RATIO = 0.002  # Set by measurement


def is_narrowband(wav: np.ndarray) -> bool:
    return high_band_ratio(wav) < NARROWBAND_RATIO


class AudioCache:
    """Keeps a few recent files in memory so the same file is not decoded many times."""

    def __init__(self, max_files: int = 8):
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self.max_files = max_files

    def get(self, path: str) -> np.ndarray:
        if path in self._items:
            self._items.move_to_end(path)
            return self._items[path]
        wav = decode(path)
        self._items[path] = wav
        if len(self._items) > self.max_files:
            self._items.popitem(last=False)
        return wav

    def slice(self, path: str, start: float, end: float) -> np.ndarray:
        return self.get(path)[int(start * SR):int(end * SR)]


def wav_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def write_wav(path: str | Path, wav: np.ndarray, sr: int = SR) -> None:
    sf.write(str(path), wav, sr, subtype="PCM_16")


def encode_m4a(wav: np.ndarray, out_path: str | Path, sr: int = SR,
               metadata: dict[str, str] | None = None) -> None:
    """Saves as AAC (m4a). Much smaller than WAV, for sharing."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.wav"
        write_wav(src, wav, sr)
        cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(src),
               "-c:a", "aac", "-b:a", "96k"]
        for k, v in (metadata or {}).items():
            cmd += ["-metadata", f"{k}={v}"]
        cmd.append(str(out_path))
        subprocess.run(cmd, check=True)
