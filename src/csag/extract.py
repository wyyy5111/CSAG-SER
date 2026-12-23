"""Phase 2 encoder caching.

Frozen encoders, eval mode, no gradients, audio representations only. Deterministic
extraction: one cache entry per (audio content, checkpoint fingerprint, preprocessing,
layer choice, validity rule, code version). Seeds never re-extract.

Cache layout: cache/encoder/<adapter>/<fingerprint>/{pooled.npz,index.json,meta.json}
committed atomically under a writer lock; readers take a shared lock.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .util import (PROJECT_ROOT, atomic_write_json, atomic_write_npz, cache_lock, dir_size_bytes,
                   load_configs, log, sha256_array)

CODE_VERSION = "enc-v1"


def _adapter(name: str, cfg: dict, device: str, dtype: str | None):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters"))
    if name == "whisper":
        from whisper_local import WhisperLocalAdapter

        return WhisperLocalAdapter(cfg["paths"]["models"]["whisper"]["local_path"],
                                   device=device, dtype=dtype)
    if name == "second_model":
        from second_model_local import SecondModelLocalAdapter

        return SecondModelLocalAdapter(cfg["paths"]["models"]["second_model"]["local_path"],
                                       device=device, dtype=dtype)
    raise ValueError(name)


def cache_dir(name: str, fingerprint: str) -> Path:
    return PROJECT_ROOT / "cache" / "encoder" / name / fingerprint


def load_cache(name: str, fingerprint: str) -> dict | None:
    d = cache_dir(name, fingerprint)
    idx = d / "index.json"
    if not (idx.exists() and (d / "pooled.npz").exists()):
        return None
    with cache_lock(d / ".lock", exclusive=False):
        meta = json.loads(idx.read_text())
        npz = np.load(d / "pooled.npz")
        return {"meta": meta, "pooled": {u: npz[u] for u in npz.files}}


def build_cache(name: str = "whisper", device: str = "mps", dtype: str | None = None,
                batch: int = 4, limit: int = 0, chunk_commit: int = 250,
                tasks: tuple[str, ...] = ("emodb", "casia")) -> dict:
    cfg = load_configs()
    df = pd.read_parquet(PROJECT_ROOT / "manifests" / "utterances.parquet")
    df = df[df.dataset_id.isin(tasks)].sort_values("duration").reset_index(drop=True)
    if limit:
        df = df.head(limit)
    log(f"encoder[{name}]: {len(df)} utterances to consider")
    t0 = time.perf_counter()
    adapter = _adapter(name, cfg, device, dtype)
    log(f"encoder[{name}]: loaded in {time.perf_counter()-t0:.1f}s "
        f"fingerprint={adapter.fingerprint} device={device} dtype={adapter.dtype}")

    d = cache_dir(name, adapter.fingerprint)
    d.mkdir(parents=True, exist_ok=True)
    existing = load_cache(name, adapter.fingerprint) or {"meta": {}, "pooled": {}}
    done: dict[str, dict] = dict(existing["meta"].get("entries", {}))
    pooled: dict[str, np.ndarray] = dict(existing["pooled"])

    todo = [(r.utterance_id, r.path, r.decoded_audio_sha256, r.duration) for r in df.itertuples()
            if done.get(r.utterance_id, {}).get("audio_sha256") != r.decoded_audio_sha256]
    log(f"encoder[{name}]: {len(done)} cached, {len(todo)} to compute")

    def commit(status: str) -> None:
        meta = {"adapter": name, "fingerprint": adapter.fingerprint, "code_version": CODE_VERSION,
                "device": device, "dtype": str(adapter.dtype), "status": status,
                "provenance": adapter.provenance(), "entries": done,
                "n_entries": len(done), "wallclock_s": time.perf_counter() - t0,
                "batch": batch}
        atomic_write_npz(d / "pooled.npz", **{k: v for k, v in sorted(pooled.items())})
        atomic_write_json(d / "index.json", meta)

    try:
        with cache_lock(d / ".lock", exclusive=True, timeout=60):
            i = 0
            while i < len(todo):
                bs = batch if name == "second_model" else 1
                grp = todo[i:i + bs]
                waves = [sf.read(p, dtype="float32")[0] for _, p, _, _ in grp]
                try:
                    if len(grp) > 1 and hasattr(adapter, "_prep"):
                        iv, am = adapter._prep(waves)
                        import torch

                        with torch.no_grad():
                            out = adapter.model(input_values=iv, attention_mask=am)
                        hs = out.last_hidden_state.float().cpu().numpy()
                        for j, (utt, p, sha, dur) in enumerate(grp):
                            n = len(waves[j])
                            t = hs.shape[1]
                            times = (np.arange(t) + 0.5) / adapter.frame_rate
                            valid = times < (n / adapter.sr)
                            if valid.sum() == 0:
                                valid[0] = True
                            fv = hs[j][valid]
                            pooled_vec = np.concatenate([fv.mean(axis=0), fv.std(axis=0)]).astype(np.float32)
                            done[utt] = {"audio_sha256": sha, "n_valid_frames": int(valid.sum()),
                                         "n_frames": int(t), "duration": float(dur)}
                            pooled[utt] = pooled_vec
                    else:
                        for (utt, p, sha, dur), w in zip(grp, waves):
                            r = adapter.encode(w)
                            done[utt] = {"audio_sha256": sha, "n_valid_frames": r["n_valid_frames"],
                                         "n_frames": r["n_frames"], "duration": float(dur)}
                            pooled[utt] = r["pooled"].astype(np.float32)
                    i += len(grp)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() or "MPS" in str(exc):
                        log(f"encoder[{name}]: OOM at batch {bs} -> reducing (item {i})")
                        import torch

                        torch.mps.empty_cache()
                        if bs > 1:
                            batch = max(1, bs // 2)
                            continue
                        raise
                    raise
                if i % chunk_commit < bs or i >= len(todo):
                    commit("partial")
                    log(f"encoder[{name}]: {i}/{len(todo)} committed "
                        f"({time.perf_counter()-t0:.0f}s, {dir_size_bytes(d)/1e6:.1f} MB)")
            commit("complete")
    except BaseException as exc:
        commit(f"failed:{type(exc).__name__}")
        raise
    log(f"encoder[{name}]: complete, {len(done)} entries, "
        f"{dir_size_bytes(d)/1e6:.1f} MB, {time.perf_counter()-t0:.0f}s")
    return {"n": len(done), "fingerprint": adapter.fingerprint, "dir": str(d),
            "wallclock_s": time.perf_counter() - t0, "bytes": dir_size_bytes(d)}


def verify_batch_invariance(name: str = "second_model", n: int = 6, device: str = "mps") -> dict:
    """Necessary check: batched padding must not change the pooled representation."""
    cfg = load_configs()
    df = pd.read_parquet(PROJECT_ROOT / "manifests" / "utterances.parquet")
    sub = df[df.dataset_id == "emodb"].sort_values("duration").iloc[np.linspace(0, len(df[df.dataset_id == 'emodb']) - 1, n).astype(int)]
    adapter = _adapter(name, cfg, device, None)
    waves = [sf.read(p, dtype="float32")[0] for p in sub.path]
    singles = np.array([adapter.encode(w)["pooled"] for w in waves])
    import torch

    iv, am = adapter._prep(waves)
    with torch.no_grad():
        out = adapter.model(input_values=iv, attention_mask=am)
    hs = out.last_hidden_state.float().cpu().numpy()
    batch = []
    for j, w in enumerate(waves):
        t = hs.shape[1]
        times = (np.arange(t) + 0.5) / adapter.frame_rate
        valid = times < (len(w) / adapter.sr)
        fv = hs[j][valid]
        batch.append(np.concatenate([fv.mean(axis=0), fv.std(axis=0)]))
    batch = np.array(batch)
    cos = [float(singles[i] @ batch[i] / (np.linalg.norm(singles[i]) * np.linalg.norm(batch[i]) + 1e-12))
           for i in range(len(waves))]
    res = {"adapter": name, "n": n, "cosine_mean": float(np.mean(cos)), "cosine_min": float(np.min(cos)),
           "max_rel_diff": float(np.max(np.abs(singles - batch) / (np.abs(singles) + 1e-6))),
           "passed": bool(np.min(cos) > 0.999)}
    atomic_write_json(PROJECT_ROOT / "reports" / f"check_batch_invariance_{name}.json", res)
    log(f"batch invariance {name}: min cosine {res['cosine_min']:.6f} passed={res['passed']}")
    return res


if __name__ == "__main__":
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("whisper", "both"):
        build_cache("whisper", batch=1)
    if which in ("second_model", "both"):
        build_cache("second_model", batch=4)
