"""Training-fitted PCA and acoustic recovery diagnostics."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .util import (PROJECT_ROOT, atomic_write_json, atomic_write_npz, log, read_json,
                   stable_hash)

PRED_CODE_VERSION = "concept-predictor-v1"


def _task_pipeline(task: str, cfg: dict, acoustic_recs: dict, pooled: dict) -> dict:
    d = D.assemble(task, cfg, acoustic_recs)
    sub = d["df"]
    tr = (sub.split == "train").to_numpy()
    va = (sub.split == "val").to_numpy()
    ids = sub.utterance_id.tolist()

    branches = {}
    for name in ("whisper", "second_model"):
        P = np.stack([pooled[name][u] for u in ids]).astype(np.float32)
        pca = D.fit_pca(P[tr], max_dim=cfg["concepts"]["predictor"]["pca_max_dim"])
        Z = D.apply_pca(P, pca)
        branches[name] = {"pca": pca, "Z": Z, "raw_dim": P.shape[1]}
    phi = np.concatenate([branches["whisper"]["Z"], branches["second_model"]["Z"]], axis=1)

    pred = D.fit_predictor(phi[tr], d["z"][tr], d["valid"][tr],
                           lam_per_sample=cfg["concepts"]["predictor"]["ridge_lambda_per_sample"],
                           min_valid=cfg["concepts"]["predictor"]["min_valid_train_samples"],
                           fittable=d["std_params"]["fittable"])
    zh = D.apply_predictor(phi, pred)
    z_hat = zh.copy()
    z_hat[~d["valid"]] = 0.0                        # missing outputs are set to 0, mask retained

    # ---- Val reliability ----
    rows = []
    for j, it in enumerate(D.ITEMS):
        m = va & d["valid"][:, j]
        base_mae = float(np.abs(d["z"][m, j]).mean()) if m.any() else float("nan")
        if m.any() and pred["per_concept"][j]["used"]:
            mae = float(np.abs(z_hat[m, j] - d["z"][m, j]).mean())
        else:
            mae = float("nan")
        rows.append({"concept": it, "group": D.GROUP_OF_ITEM[it], "n_val": int(m.sum()),
                     "std_mae": mae, "baseline_train_median_std_mae": base_mae,
                     "rel_improvement": (1 - mae / base_mae) if (base_mae and np.isfinite(mae)
                                                                 and base_mae > 0) else float("nan"),
                     "used": pred["per_concept"][j]["used"],
                     "not_used_reason": pred["per_concept"][j].get("reason", ""),
                     "n_train_valid": pred["per_concept"][j]["n_valid"]})
    rel = pd.DataFrame(rows)
    grp = rel.groupby("group").agg(std_mae=("std_mae", "mean"),
                                   baseline=("baseline_train_median_std_mae", "mean"),
                                   n_val=("n_val", "sum")).reset_index()
    grp["rel_improvement"] = 1 - grp.std_mae / grp.baseline
    overall = float(rel.std_mae.mean())
    gate = {
        "task": task,
        "overall_std_mae": overall,
        "overall_ok": bool(overall <= cfg["protocol"]["paths"]["selection_gate"]["overall_std_mae_max"]),
        "per_group": grp.to_dict(orient="records"),
        "per_group_ok": bool((grp.std_mae <=
                              cfg["protocol"]["paths"]["selection_gate"]["per_group_std_mae_max"]).all()),
        "per_group_improvement_ok": bool((grp.rel_improvement >=
                                         cfg["protocol"]["paths"]["selection_gate"]
                                         ["min_relative_improvement_over_train_median"]).all()),
        "n_scalar_solves": pred["n_scalar_solves"],
        "constant_concepts": [D.ITEMS[j] for j in range(len(D.ITEMS)) if d["std_params"]["constant"][j]],
        "unfittable_concepts": [c["concept"] for c in pred["per_concept"] if not c["used"]],
        "rank_shortfall": {"whisper": branches["whisper"]["pca"]["rank_shortfall_padded"],
                           "second_model": branches["second_model"]["pca"]["rank_shortfall_padded"]},
        "branch_dims": {"whisper_raw": branches["whisper"]["raw_dim"],
                        "second_model_raw": branches["second_model"]["raw_dim"],
                        "phi_dim": phi.shape[1]},
    }
    gate["passes_concept_gate"] = bool(gate["overall_ok"] and gate["per_group_ok"]
                                       and gate["per_group_improvement_ok"])
    return {"task": task, "data": d, "branches": branches, "phi": phi, "pred": pred,
            "z_hat": z_hat, "reliability": rel, "group_reliability": grp, "gate": gate}


def persist_measured_fallback(task: str, cfg: dict, acoustic_recs: dict, ameta: dict) -> dict:
    """Measured-concept path artefacts: Train-fitted standardisation always exists, whether or
    not the frozen-encoder path could be built. Recorded so the fallback is fully reproducible."""
    d = D.assemble(task, cfg, acoustic_recs)
    outd = PROJECT_ROOT / "artifacts" / task / "preprocess"
    outd.mkdir(parents=True, exist_ok=True)
    atomic_write_json(outd / "standardizer.json",
                      {"centre": d["std_params"]["centre"].tolist(),
                       "scale": d["std_params"]["scale"].tolist(),
                       "n_valid": d["std_params"]["n_valid"].tolist(),
                       "constant": d["std_params"]["constant"].tolist(),
                       "fittable": d["std_params"]["fittable"].tolist(),
                       "split_hash": d["split_hash"], "fit_on": "train_only",
                       "acoustic_fingerprint": ameta.get("fingerprint"),
                       "concept_order": D.ITEMS,
                       "notes": ("median/std fitted on Train valid values only; missing -> 0 with mask "
                                 "retained; constants recorded rather than faked")})
    df = d["df"]
    atomic_write_npz(outd / "concepts_measured.npz",
                     ids=np.array(df.utterance_id.tolist()),
                     z=d["z"], raw=d["raw"], valid=d["valid"].astype(np.int8),
                     X=D.group_tensor(d["z"], d["valid"]))
    return {"task": task, "n": len(df), "split_hash": d["split_hash"]}
