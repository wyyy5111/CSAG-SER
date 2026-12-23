"""Shared utilities: hashing, atomic IO, cache locks, logging, config loading."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

SOURCE = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("CSAG_WORK", SOURCE / "work")).expanduser().resolve()


# ----------------------------------------------------------------------------- config
def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def load_configs() -> dict:
    cfg = {}
    for name in ["protocol", "concepts"]:
        p = SOURCE / "configs" / f"{name}.yaml"
        cfg[name] = load_yaml(p) if p.exists() else {}
    settings = PROJECT_ROOT / "manifests" / "models.json"
    if settings.is_file():
        cfg["paths"] = json.loads(settings.read_text())
    return cfg


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()[:32]


def stable_hash(obj: Any, n: int = 16) -> str:
    s = json.dumps(obj, sort_keys=True, default=_json_default, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not serializable: {type(o)}")


# ----------------------------------------------------------------------------- atomic IO
def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex[:8]}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=_json_default).encode())


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode())


def atomic_write_npz(path: str | Path, **arrays) -> None:
    import io

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        with open(path, "r") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


# ----------------------------------------------------------------------------- locks
@contextlib.contextmanager
def cache_lock(lock_path: str | Path, exclusive: bool = False, timeout: float = 3600.0) -> Iterator[None]:
    """Advisory read/write lock via flock on a sidecar file.

    Readers share (LOCK_SH); writers take LOCK_EX so that a cache entry is either
    fully committed or absent. Atomic commit itself is done by os.replace.
    """
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flag = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    t0 = time.time()
    try:
        while True:
            try:
                fcntl.flock(fd, flag | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"lock timeout on {lock_path}")
                time.sleep(0.05)
        yield
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ----------------------------------------------------------------------------- logging
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


@contextlib.contextmanager
def log_to_file(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        tee = Tee(sys.stdout, fh)
        old = sys.stdout
        sys.stdout = tee
        try:
            yield
        finally:
            sys.stdout = old


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ----------------------------------------------------------------------------- misc
def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def peak_rss_mb() -> float:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    except Exception:
        return float("nan")


def dir_size_bytes(path: str | Path) -> int:
    total = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dp, f))
    return total


def timer():
    return time.perf_counter()


def fmt_s(x: float) -> str:
    return f"{x:.1f}s"
