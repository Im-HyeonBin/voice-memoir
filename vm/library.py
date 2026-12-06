"""Recording library scan.

For each file in the folder, computes the date, speech windows and speaker fingerprints and caches them on disk.
From the second scan, only changed files are recomputed. The cache stays only on this computer.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio
from .engine import HOP, WIN, VoiceEngine

CACHE_VERSION = f"v3-win{WIN}-hop{HOP}"


def scan_signature() -> str:
    """If the speech detection or window settings differ from the defaults, those values are appended to the cache key (with the defaults it is an empty string, so existing caches are used as they are)."""
    from vm import engine as E
    now = (E.MIN_WIN, E.VAD_THRESHOLD, E.VAD_MIN_SPEECH_MS, E.VAD_MIN_SILENCE_MS, E.VAD_PAD_MS, E.VAD_GAIN_DBFS)
    return "" if now == _SCAN_DEFAULTS else "|scan" + repr(now)


_SCAN_DEFAULTS = (0.8, 0.5, 300, 200, 60, None)  # Defaults of vm/engine.py (kept as values so keys do not get mixed up even if an experiment tool changes them)


@dataclass
class FileRecord:
    path: str
    duration: float
    date: date | None
    date_source: str
    windows: np.ndarray      # (N, 2) in seconds [start, end]
    embeddings: np.ndarray   # (N, fingerprint length)
    narrowband: bool = False  # Whether it is a telephone-quality recording
    error: str | None = None

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def date_label(self) -> str:
        return audio.DATE_SOURCE_LABEL[self.date_source]

    @property
    def speech_seconds(self) -> float:
        if len(self.windows) == 0:
            return 0.0
        return float(len(self.windows) * HOP + (WIN - HOP))


_WORKER: dict = {}


def _init_worker(models_dir: str, cache_dir: str, devices: list[str], counter, model: str) -> None:
    import torch
    torch.set_num_threads(1)
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _WORKER["lib"] = Library(VoiceEngine(models_dir, devices[i % len(devices)], model), cache_dir)


def _analyze_in_worker(path: str) -> str:
    _WORKER["lib"].analyze(path)
    return path


@contextmanager
def _workers_skip_main():
    """While worker processes are started, replaces __main__ with an empty module.

    A spawn-style worker re-runs the __main__ file when it starts. Streamlit runs the screen file (app.py) as __main__,
    so if left as it is, each worker runs the screen code from the top and dies, and the scan fails. The functions the workers use
    are in this module, so __main__ is not needed.
    """
    main = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        if main is not None:
            sys.modules["__main__"] = main


def default_devices(model: str) -> list[str]:
    """Device to use for each worker.

    Measured on 83 minutes of audio (relative to real time)
    - ECAPA (bench/speed_round1.txt): 1 CPU 25 to 37x, 4 CPU workers 69x, 2 Mac GPU workers 79 to 82x.
      Mixing GPU and CPU or adding more workers made it slower instead.
    - SimAM-ResNet34 (bench/speed_round2.txt): 1 Mac GPU worker 33x; 2 collide with each other and give 13x.
    """
    import torch
    if torch.cuda.is_available():
        return ["cuda"]
    if torch.backends.mps.is_available():
        return ["mps", "mps"] if model.startswith("ecapa") else ["mps"]
    return ["cpu"] * max(1, min(4, (os.cpu_count() or 2) // 2))


def find_media(folder: str | Path) -> list[Path]:
    root = Path(folder).expanduser()
    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in audio.MEDIA_EXTS
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    return sorted(files)


class Library:
    def __init__(self, engine: VoiceEngine, cache_dir: str | Path):
        self.engine = engine
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def is_cached(self, path: Path) -> bool:
        key = self._key(path)
        meta_f, arr_f = self.cache_dir / f"{key}.json", self.cache_dir / f"{key}.npz"
        try:  # If an empty file was left because writing was interrupted, treat it as having no cache
            return meta_f.stat().st_size > 0 and arr_f.stat().st_size > 0
        except OSError:
            return False

    @staticmethod
    def _read_cache(path: Path, meta_f: Path, arr_f: Path) -> FileRecord | None:
        """Reads the cache. If an error occurs while reading (such as a file cut off while being written), returns None so it is computed again."""
        try:
            meta = json.loads(meta_f.read_text())
            with np.load(arr_f) as arrs:
                windows, emb = arrs["windows"], arrs["embeddings"]
            return FileRecord(
                path=str(path), duration=meta["duration"],
                date=date.fromisoformat(meta["date"]) if meta["date"] else None,
                date_source=meta["date_source"],
                windows=windows, embeddings=emb,
                narrowband=meta.get("narrowband", False),
            )
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def _key(self, path: Path) -> str:
        st = path.stat()
        model = "" if self.engine.model == "ecapa" else f"|{self.engine.model}"  # Existing caches are used as they are
        raw = f"{CACHE_VERSION}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}{model}{scan_signature()}"
        return hashlib.sha1(raw.encode()).hexdigest()

    def analyze(self, path: str | Path) -> FileRecord:
        path = Path(path)
        key = self._key(path)
        meta_f = self.cache_dir / f"{key}.json"
        arr_f = self.cache_dir / f"{key}.npz"
        if meta_f.exists() and arr_f.exists():
            rec = self._read_cache(path, meta_f, arr_f)
            if rec is not None:
                return rec
            meta_f.unlink(missing_ok=True)  # A broken cache is deleted and computed again
            arr_f.unlink(missing_ok=True)

        info = audio.probe(path)
        rec_date = audio.recorded_date(path, info)
        try:
            wav = audio.decode(path)
        except Exception as exc:  # Damaged or unsupported files are skipped and only marked
            return FileRecord(str(path), 0.0, rec_date.value, rec_date.source,
                              np.zeros((0, 2), np.float32), np.zeros((0, self.engine.dim), np.float32),
                              error=str(exc)[:200])
        windows, emb = self.engine.analyze_wave(wav)
        rec = FileRecord(
            path=str(path), duration=len(wav) / audio.SR,
            date=rec_date.value, date_source=rec_date.source,
            windows=windows, embeddings=emb,
            narrowband=audio.is_narrowband(wav),
        )
        # Write to a temporary file and then swap it in. Even if interrupted midway, a half-written file does not remain as the cache.
        # The json is swapped in last, so if the json exists, the arrays are regarded as fully there as well.
        tmp_arr, tmp_meta = arr_f.with_name(arr_f.name + ".tmp"), meta_f.with_name(meta_f.name + ".tmp")
        with open(tmp_arr, "wb") as f:
            np.savez(f, windows=windows, embeddings=emb)
        tmp_meta.write_text(json.dumps({
            "duration": rec.duration,
            "date": rec.date.isoformat() if rec.date else None,
            "date_source": rec.date_source,
            "narrowband": rec.narrowband,
        }))
        os.replace(tmp_arr, arr_f)
        os.replace(tmp_meta, meta_f)
        return rec

    def scan(self, folder: str | Path, progress: Callable[[int, int, str], None] | None = None,
             devices: list[str] | None = None) -> list[FileRecord]:
        """Looks at the folder. If there are several files not seen before, they are divided among several processes."""
        files = find_media(folder)
        todo = [f for f in files if not self.is_cached(f)]
        devices = default_devices(self.engine.model) if devices is None else devices
        done = len(files) - len(todo)
        if progress:
            progress(done, len(files), "")
        if len(devices) > 1 and len(todo) >= 3:
            # Pin each worker's math-library threads to one so they do not take cores from each other.
            for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[var] = "1"
            ctx = get_context("spawn")
            try:
                with ProcessPoolExecutor(min(len(devices), len(todo)), mp_context=ctx,
                                         initializer=_init_worker,
                                         initargs=(str(self.engine.models_dir), str(self.cache_dir), devices,
                                                   ctx.Value("i", 0), self.engine.model)) as ex:
                    with _workers_skip_main():  # Workers start when submit is called
                        futures = [ex.submit(_analyze_in_worker, str(f)) for f in todo]
                    for fut in as_completed(futures):
                        name = Path(fut.result()).name
                        done += 1
                        if progress:
                            progress(done, len(files), name)
            except BrokenProcessPool:
                pass  # If a worker dies, this process continues computing the remaining files below
            todo = [f for f in todo if not self.is_cached(f)]
        for f in todo:
            self.analyze(f)
            done += 1
            if progress:
                progress(done, len(files), f.name)
        return [self.analyze(f) for f in files]  # Everything is in the cache, so it is read right away
