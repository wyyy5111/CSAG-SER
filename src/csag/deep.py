"""Prepare aligned dual-encoder features for the pooled controls."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .model import GROUP_ORDER, StabilityObjective, low_evidence_fraction
from .train import _macro_f1, _uar, balanced_ce
from .util import PROJECT_ROOT, atomic_write_json, log, stable_hash

N_BRANCH = {"whisper": 128, "second_model": 128}


# ------------------------------------------------------------------------------ alignment
def align_phi(phi: np.ndarray, train_mask: np.ndarray, branches: tuple[str, ...] = ("whisper", "second_model"),
              l2: bool = True) -> tuple[np.ndarray, dict]:
    """Per-branch Train standardisation, optional per-branch L2 normalisation, concatenate.

    Measured on Val: L2 normalisation adds +1.3 pp (EMO-DB) and +2.0 pp (CASIA) over plain
    concatenation, because it stops the branch with the larger norm from dominating.
    """
    off = 0
    out, info = [], {}
    for name in branches:
        w = N_BRANCH[name]
        B = phi[:, off:off + w]
        off += w
        mu = B[train_mask].mean(0)
        sd = B[train_mask].std(0)
        sd[sd <= 1e-12] = 1.0
        Z = (B - mu) / sd
        if l2:
            n = np.linalg.norm(Z, axis=1, keepdims=True)
            n[n < 1e-9] = 1.0
            Z = Z / n
        out.append(Z.astype(np.float32))
        info[name] = {"dim": w, "l2": bool(l2),
                      "mean_norm_after_std": float(np.linalg.norm(((B - mu) / sd), axis=1).mean())}
    return np.concatenate(out, axis=1), info


def concept_aligned_groups(phi_al: np.ndarray, z: np.ndarray, valid: np.ndarray,
                           train_mask: np.ndarray) -> tuple[dict, dict]:
    """Assign every aligned feature dimension to the concept group it correlates with most (Train)."""
    G = len(GROUP_ORDER)
    item_group = np.array([GROUP_ORDER.index(D.GROUP_OF_ITEM[it]) for it in D.ITEMS])
    C = np.zeros((phi_al.shape[1], len(D.ITEMS)))
    Xtr = phi_al[train_mask]
    Xtr = Xtr - Xtr.mean(0)
    vmask = valid[train_mask]
    ztr = z[train_mask]
    for j, it in enumerate(D.ITEMS):
        m = vmask[:, j]
        if m.sum() < 20:
            continue
        Xj = Xtr[m]
        yv = ztr[m, j]
        yv = yv - yv.mean()
        num = Xj.T @ yv
        den = np.linalg.norm(Xj, axis=0) * (np.linalg.norm(yv) + 1e-12) + 1e-12
        C[:, j] = num / den
    per_group = np.zeros((phi_al.shape[1], G))
    for j in range(len(D.ITEMS)):
        per_group[:, item_group[j]] = np.maximum(per_group[:, item_group[j]], np.abs(C[:, j]))
    assign = per_group.argmax(axis=1)
    # a group must have usable width; unassigned groups fall back to their top-|corr| dims
    groups, sizes = {}, {}
    for g in range(G):
        idx = np.flatnonzero(assign == g)
        if len(idx) == 0:
            idx = np.argsort(-per_group[:, g])[:8]
        groups[GROUP_ORDER[g]] = idx.astype(int).tolist()
        sizes[GROUP_ORDER[g]] = len(idx)
    detail = {"group_sizes": sizes,
              "mean_abs_corr_of_assigned": float(np.mean([per_group[i, assign[i]] for i in range(len(assign))])),
              "max_corr_to_group": per_group.max(axis=1).mean().tolist(),
              "note": ("dimensions are assigned deterministically by Train-only |correlation| with the "
                       "20 measured concepts; the assignment itself is a Train-fitted statistic")}
    return groups, detail


# ------------------------------------------------------------------------------ model
def prepare_deep(task: str, cfg: dict, split_scheme: str = "frozen") -> dict:
    import numpy as np

    d = D.assemble(task, cfg)
    sub = d["df"]
    n_cls = cfg["protocol"]["tasks"][task]["n_classes"]
    y = np.array([cfg["protocol"]["tasks"][task]["class_order"].index(c)
                  for c in sub.canonical_label])
    if split_scheme == "random" and task == "casia":
        rs = pd.read_csv(PROJECT_ROOT / "manifests" / "casia_random_split.csv")
        m = dict(zip(rs.utterance_id, rs.split_random))
        split = sub.utterance_id.map(m).to_numpy()
    else:
        split = sub.split.to_numpy()
    phi = np.load(PROJECT_ROOT / f"artifacts/{task}/preprocess/phi.npz", allow_pickle=False)
    ids = [str(x) for x in phi["ids"]]
    assert ids == list(sub.utterance_id), "phi / manifest order mismatch"
    tr = split == "train"
    phi_al, align_info = align_phi(phi["phi"], tr)
    groups, gdetail = concept_aligned_groups(phi_al, d["z"], d["valid"], tr)
    xs = [phi_al[:, groups[g]] for g in GROUP_ORDER]
    refs = [x[tr].mean(axis=0) for x in xs]
    gv = np.ones((len(sub), len(GROUP_ORDER)), dtype=bool)   # deep dims are always defined
    return {"task": task, "df": sub, "y": y, "n_classes": n_cls, "split": split,
            "train_mask": tr, "val_mask": split == "val", "test_mask": split == "test",
            "phi_al": phi_al, "groups": groups, "group_detail": gdetail,
            "xs": xs, "refs": refs, "group_valid": gv,
            "align_info": align_info, "speakers": sub.raw_speaker_id.to_numpy(),
            "split_scheme": split_scheme}


# ------------------------------------------------------------------------------ training
