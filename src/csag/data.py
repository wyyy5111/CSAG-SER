"""Recorded partitions, acoustic measurements, standardization and pooled feature transforms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .util import PROJECT_ROOT, atomic_write_json, load_configs, log, stable_hash

CONCEPT_GROUPS = {
    "G1": ["f0_semitone_median", "f0_semitone_iqr", "f0_semitone_p90_p10", "f0_semitone_absdiff_median"],
    "G2": ["rms_dbfs_mean", "rms_dbfs_std", "rms_dbfs_p90_p10", "rms_absdiff_median"],
    "G3": ["spec_centroid_mean", "spec_centroid_std", "spec_rolloff85_mean", "spec_low_high_logratio_mean"],
    "G4": ["hnr_median", "hnr_iqr", "spec_flatness_mean", "spec_flatness_std"],
    "G5": ["active_frame_ratio", "voiced_over_active_ratio", "voiced_segment_dur_median",
           "voiced_segments_per_sec"],
}
GROUP_ORDER = ["G1", "G2", "G3", "G4", "G5"]
ITEMS = [it for g in GROUP_ORDER for it in CONCEPT_GROUPS[g]]
GROUP_OF_ITEM = {it: g for g in GROUP_ORDER for it in CONCEPT_GROUPS[g]}


def load_manifest() -> pd.DataFrame:
    return pd.read_parquet(PROJECT_ROOT / "manifests" / "utterances.parquet")


def load_acoustic() -> tuple[pd.DataFrame, dict]:
    """Load the newest deterministic acoustic cache for all utterances."""
    root = PROJECT_ROOT / "cache" / "acoustic"
    cands = sorted([p for p in root.iterdir() if (p / "concepts.jsonl").exists()],
                   key=lambda p: (p / "concepts.jsonl").stat().st_mtime)
    if not cands:
        raise FileNotFoundError("no acoustic cache found; run scripts/extract_acoustics.py first")
    d = cands[-1]
    recs = {}
    for line in (d / "concepts.jsonl").open():
        r = json.loads(line)
        if r.get("ok"):
            recs[r["utterance_id"]] = r
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    log(f"acoustic cache: {d.name} with {len(recs)} entries")
    return recs, {"dir": str(d), "fingerprint": d.name, "meta": meta, "n": len(recs)}


def acoustic_matrices(recs: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    n, k = len(df), len(ITEMS)
    vals = np.full((n, k), np.nan, dtype=np.float64)
    valid = np.zeros((n, k), dtype=bool)
    reasons = [""] * n
    for i, utt in enumerate(df.utterance_id):
        r = recs.get(utt)
        if r is None:
            reasons[i] = "missing_cache_entry"
            continue
        rs = {c: v["reason"] for c, v in r["concepts"].items() if not v["valid"]}
        reasons[i] = "|".join(f"{c}:{x}" for c, x in sorted(rs.items())) if rs else "ok"
        for j, it in enumerate(ITEMS):
            cv = r["concepts"][it]
            if cv["valid"] and cv["value"] is not None:
                vals[i, j] = cv["value"]
                valid[i, j] = True
    return vals, valid, reasons


def load_encoder_pooled(name: str) -> tuple[dict, dict]:
    root = PROJECT_ROOT / "cache" / "encoder" / name
    cands = [p for p in root.iterdir() if (p / "index.json").exists()]
    if not cands:
        raise FileNotFoundError(f"no encoder cache for {name}")
    d = cands[0]
    idx = json.loads((d / "index.json").read_text())
    npz = np.load(d / "pooled.npz")
    return {u: npz[u] for u in npz.files}, idx


def standardizer_fit(vals: np.ndarray, valid: np.ndarray, min_valid: int = 20) -> dict:
    """Per-concept Train-fit centre/scale. Constants are recorded, not faked."""
    k = vals.shape[1]
    centre = np.zeros(k)
    scale = np.ones(k)
    n_valid = np.zeros(k, dtype=int)
    constant = np.zeros(k, dtype=bool)
    fittable = np.zeros(k, dtype=bool)
    for j in range(k):
        col = vals[valid[:, j], j]
        n_valid[j] = len(col)
        if len(col) == 0:
            centre[j], scale[j], constant[j] = 0.0, 1.0, True
            continue
        centre[j] = float(np.median(col))
        s = float(np.std(col, ddof=0))
        if s <= 1e-12:
            scale[j] = 1.0
            constant[j] = True
        else:
            scale[j] = s
        fittable[j] = (not constant[j]) and len(col) >= min_valid
    return {"centre": centre, "scale": scale, "n_valid": n_valid, "constant": constant,
            "fittable": fittable, "median": [float(np.median(vals[valid[:, j], j]))
                                             if valid[:, j].any() else None for j in range(k)]}


def standardize(vals: np.ndarray, valid: np.ndarray, st: dict) -> np.ndarray:
    z = np.zeros_like(vals, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        z[valid] = (vals[valid] - st["centre"][np.where(valid)[1]]) / st["scale"][np.where(valid)[1]]
    return z


def quantize(z: np.ndarray, step: float = 0.25, clip: float = 4.0) -> np.ndarray:
    return step * np.round(np.clip(z, -clip, clip) / step)


def group_tensor(z: np.ndarray, valid: np.ndarray, quantize_first: bool = True,
                 step: float = 0.25, clip: float = 4.0) -> np.ndarray:
    """[N,5,8] = [quantized concept values (4), validity mask (4)] per group."""
    q = quantize(z, step, clip) if quantize_first else z
    n = z.shape[0]
    x = np.zeros((n, len(GROUP_ORDER), 8), dtype=np.float32)
    for gi, g in enumerate(GROUP_ORDER):
        idx = [ITEMS.index(it) for it in CONCEPT_GROUPS[g]]
        x[:, gi, :4] = q[:, idx]
        x[:, gi, 4:] = valid[:, idx].astype(np.float32)
    return x


def fit_pca(train_pooled: np.ndarray, max_dim: int = 128) -> dict:
    from sklearn.decomposition import PCA

    mu = train_pooled.mean(axis=0)
    sd = train_pooled.std(axis=0)
    sd[sd <= 1e-12] = 1.0
    X = (train_pooled - mu) / sd
    n_comp = int(min(max_dim, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=n_comp, svd_solver="full", random_state=0)
    Z = pca.fit_transform(X)
    real_rank = int(np.sum(pca.explained_variance_ > 1e-12))
    return {"mean": mu, "scale": sd, "components": pca.components_, "explained_variance": pca.explained_variance_,
            "n_components": n_comp, "real_rank": real_rank, "max_dim": max_dim,
            "rank_shortfall_padded": bool(real_rank < max_dim)}


def apply_pca(pooled: np.ndarray, p: dict) -> np.ndarray:
    X = (pooled - p["mean"]) / p["scale"]
    Z = X @ p["components"].T
    if Z.shape[1] < p["max_dim"]:
        Z = np.concatenate([Z, np.zeros((Z.shape[0], p["max_dim"] - Z.shape[1]))], axis=1)
    return Z.astype(np.float32)


def fit_predictor(phi: np.ndarray, z: np.ndarray, valid: np.ndarray, lam_per_sample: float = 0.01,
                  min_valid: int = 20, fittable: np.ndarray | None = None) -> dict:
    """Deterministic closed-form weighted ridge, one scalar solve per concept.

    Minimises, per concept j:
        (1/N_j) * sum_i m_ij (x_i.w_j + d_j - z_ij)^2 + lam_per_sample * ||w_j||^2
    with an unpenalised intercept; equivalently lambda_j = lam_per_sample * N_j.
    Returns coefficients, per-concept counts and the number of scalar solves performed.
    """
    n, k = z.shape
    X = np.concatenate([phi, np.ones((n, 1), dtype=phi.dtype)], axis=1)
    W = np.zeros((X.shape[1], k), dtype=np.float64)
    n_solves = 0
    per = []
    for j in range(k):
        m = valid[:, j]
        if fittable is not None and not fittable[j]:
            per.append({"concept": ITEMS[j], "used": False, "reason": "not_fittable_or_constant",
                        "n_valid": int(m.sum())})
            continue
        nj = int(m.sum())
        if nj < min_valid:
            per.append({"concept": ITEMS[j], "used": False, "reason": "insufficient_valid_train_samples",
                        "n_valid": nj})
            continue
        Xj, yj = X[m], z[m, j]
        A = Xj.T @ Xj
        reg = lam_per_sample * nj * np.eye(A.shape[0])
        reg[-1, -1] = 0.0                                    # intercept unpenalised
        W[:, j] = np.linalg.solve(A + reg, Xj.T @ yj)
        n_solves += 1
        per.append({"concept": ITEMS[j], "used": True, "n_valid": nj})
    return {"W": W[:-1], "d": W[-1], "n_scalar_solves": n_solves, "per_concept": per}


def apply_predictor(phi: np.ndarray, pred: dict) -> np.ndarray:
    return (phi @ pred["W"] + pred["d"]).astype(np.float64)


def assemble(task: str, cfg: dict | None = None, acoustic_recs: dict | None = None) -> dict:
    """Return all model inputs for one task, with Train-only fitted statistics.

    Note: this returns *measured* standardised concepts and the raw frames needed to fit
    the predictor. Predicted concepts are produced by csag.concepts once the predictor is frozen.
    """
    cfg = cfg or load_configs()
    df = load_manifest()
    sub = df[df.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
    recs = acoustic_recs if acoustic_recs is not None else load_acoustic()[0]
    vals, valid, reasons = acoustic_matrices(recs, sub)
    tr = (sub.split == "train").to_numpy()
    st = standardizer_fit(vals[tr], valid[tr])
    z = standardize(vals, valid, st)

    out = {
        "task": task, "df": sub, "raw": vals, "valid": valid, "reasons": reasons,
        "z": z, "std_params": st, "split_hash": (PROJECT_ROOT / "manifests" / "split.sha256").read_text().strip(),
    }
    return out
