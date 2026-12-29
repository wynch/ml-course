"""Shared helpers for module 36: paths, results I/O, the laptop guard, the model.

MLX has no memory cap like torch's MPS watermark, so the guard only measures:
wall time, peak process RSS and MLX's peak Metal memory.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import resource
import secrets
import sys
import time
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2]          # modules/36-proofs-a-machine-can-check
FIGURES = MODULE / "figures"
RESULTS = MODULE / "results"
RUNS = RESULTS / "runs"
DATA = MODULE / "data"
LEAN = MODULE / "lean"

GPU_LOCK = Path.home() / "Perso" / ".gpu-lock"       # one model job at a time on this Mac
LOCK_ID = MODULE / "python" / ".lock-id"            # a copy of our line; git-ignored

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MODEL_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_results(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def write_results(name: str, data: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(MODULE)}")
    return path


class Guard:
    """Wall time and peak memory for one script."""

    def __init__(self, name: str):
        self.name = name
        self.t0 = time.perf_counter()

    def minutes(self) -> float:
        return (time.perf_counter() - self.t0) / 60

    def report(self) -> dict:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = r if sys.platform == "darwin" else r * 1024
        metal = 0
        if "mlx.core" in sys.modules:
            metal = sys.modules["mlx.core"].get_peak_memory()
        out = {
            "script": self.name,
            "minutes": round(self.minutes(), 2),
            "peak_rss_gb": round(rss / 2**30, 2),
            "peak_metal_gb": round(metal / 2**30, 2),
            "machine": f"{platform.machine()} {platform.mac_ver()[0] or platform.system()}",
        }
        print(f"[guard] {self.name}: {out['minutes']} min, peak RSS {out['peak_rss_gb']} GB, "
              f"peak Metal {out['peak_metal_gb']} GB")
        return out


@contextlib.contextmanager
def gpu_lock(job: str):
    """Hold the shared GPU lock for one model job; refuse to start if someone else holds it.

    The lock is one line in ~/Perso/.gpu-lock, made with an exclusive create.
    It is removed at the end only if the line is still ours. Where the
    folder ~/Perso does not exist (another machine), there is nothing to
    share and no lock is taken.
    """
    if not GPU_LOCK.parent.is_dir():
        yield None
        return
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"session {secrets.token_hex(4)} (ml course module 36) | job: {job} | start {stamp}\n"
    try:
        fd = os.open(GPU_LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise SystemExit(f"GPU lock held by someone else: {GPU_LOCK.read_text().strip()!r}. No model run.")
    with os.fdopen(fd, "w") as f:
        f.write(line)
    LOCK_ID.write_text(line)
    try:
        yield line
    finally:
        try:
            if GPU_LOCK.read_text() == line:
                GPU_LOCK.unlink()
        except FileNotFoundError:
            pass
