"""Preparation, neural heads and training-only ranking for the measured controls."""
import numpy as np
import torch
from . import data as D
from .model import GROUP_ORDER
from .train import TrainSpec, _uar
from .util import load_configs


def prepare(task: str, concept_source: str = "measured", cfg: dict | None = None,
            acoustic_recs: dict | None = None) -> dict:
    cfg = cfg or load_configs()
    d = D.assemble(task, cfg, acoustic_recs)
    sub = d["df"]
    if concept_source != "measured":
        raise ValueError("This experiment uses measured acoustic features.")
    z, valid = d["z"], d["valid"]
    src_note = "measured acoustic quantities, Train-standardised"
    X = D.group_tensor(z, valid, quantize_first=True)
    # group validity: a group is usable if any of its concepts is valid
    gv = np.zeros((len(sub), len(GROUP_ORDER)), dtype=bool)
    for gi, g in enumerate(GROUP_ORDER):
        idx = [D.ITEMS.index(it) for it in D.CONCEPT_GROUPS[g]]
        gv[:, gi] = valid[:, idx].any(axis=1)
    tr = (sub.split == "train").to_numpy()
    # reference point x_g0: Train median concept (0 after median centring) + Train mode mask
    x0 = np.zeros((len(GROUP_ORDER), 8), dtype=np.float32)
    for gi, g in enumerate(GROUP_ORDER):
        idx = [D.ITEMS.index(it) for it in D.CONCEPT_GROUPS[g]]
        mode_mask = [(valid[tr, j].mean() >= 0.5) for j in idx]
        x0[gi, :4] = D.quantize(np.zeros(4))
        x0[gi, 4:] = np.array(mode_mask, dtype=np.float32)
    y = np.array([cfg["protocol"]["tasks"][task]["class_order"].index(c)
                  for c in sub.canonical_label])
    return {"task": task, "concept_source": concept_source, "df": sub, "X": X, "group_valid": gv,
            "y": y, "speakers": sub.raw_speaker_id.to_numpy(), "train_mask": tr,
            "val_mask": (sub.split == "val").to_numpy(),
            "test_mask": (sub.split == "test").to_numpy(),
            "x0": x0, "measured": d, "src_note": src_note,
            "split_hash": d["split_hash"],
            "quantized_concepts": D.quantize(z), "standardised_concepts": z, "valid": valid}


def make_spec(task: str, variant: str, seed: int, concept_source: str, cfg: dict, n_classes: int,
              overrides: dict | None = None) -> TrainSpec:
    t = cfg["protocol"]["training"]
    l = cfg["protocol"]["loss"]
    g = cfg["protocol"]["gate"]
    spec = TrainSpec(
        task=task, variant=variant, seed=seed, n_classes=n_classes,
        concept_source=concept_source, lambda_stab=l["lambda_stab"], lambda_gate=l["lambda_gate"],
        lr=t["lr"], weight_decay=t["weight_decay"], grad_clip=t["grad_clip"],
        max_epochs=t["max_epochs"], harden_epoch=g["hard_select_epoch"],
        stab_ramp=(l["stab_ramp"]["start_epoch"], l["stab_ramp"]["end_epoch"]),
        early_stop_after=t["early_stop_after_epoch"], patience=t["early_stop_patience"],
        gate_sum=g["sum_constraint"], keep_groups=g["keep"],
        device="cpu", notes={"min_cell": cfg["protocol"]["stability"]["cell_min_utterances"]})
    if overrides:
        for k, v in overrides.items():
            setattr(spec, k, v)
    return spec


def predict_split(head, data: dict, variant: str, split: str, phi=None, return_parts=True):
    mask_key = {"train": "train_mask", "val": "val_mask", "test": "test_mask"}[split]
    m = data[mask_key]
    X = torch.as_tensor(data["X"][m], dtype=torch.float32)
    gv = torch.as_tensor(data["group_valid"][m], dtype=torch.bool)
    with torch.no_grad():
        if variant == "FUS":
            inp = torch.cat([torch.as_tensor(phi[m], dtype=torch.float32),
                             X.reshape(X.shape[0], -1)], dim=1)
            logits, t = head(inp), None
        elif variant == "FS":
            inp = X[:, list(head.fs_groups), :].reshape(X.shape[0], -1)
            logits, t = head(inp), None
        else:
            logits, t = head(X, gv, return_parts=True)
    prob = torch.softmax(logits, dim=-1).numpy()
    return {"idx": np.flatnonzero(m), "prob": prob, "logits": logits.numpy(),
            "t": None if t is None else t.numpy(), "pred": prob.argmax(axis=1)}


def fs_rank_groups(task: str, seed: int, cfg: dict, g0: dict) -> dict:
    """Train-only fixed background SHAP (exact interventional for an additive model) and
    group-wise permutation importance; ranks are combined and greedily selected with a
    redundancy penalty."""
    data = g0["data"]
    head = g0["head"]
    tr = data["train_mask"]
    n_bg = min(64, int(tr.sum()))
    y = data["y"][tr]
    rng = np.random.RandomState(20261006 + seed)
    # deterministic class-balanced background
    order = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        take = rng.permutation(idx)[:max(1, n_bg // len(np.unique(y)))]
        order.extend(take.tolist())
    bg_local = np.array(sorted(order))[:n_bg]
    X_all = torch.as_tensor(data["X"], dtype=torch.float32)
    gv_all = torch.as_tensor(data["group_valid"], dtype=torch.bool)
    tr_idx = np.flatnonzero(tr)
    with torch.no_grad():
        _, t_tr = head(X_all, gv_all, return_parts=True)
    t_tr = t_tr.numpy()
    t_bg = t_tr[bg_local].mean(axis=0)                       # [G,K]
    phi_g = t_tr[tr_idx] - t_bg[None, :, :]                  # exact interventional SHAP values
    imp_shap = np.abs(phi_g).mean(axis=(0, 2))               # [G]
    # permutation importance: permute the whole group (values+mask) 10 times, Train UAR drop
    base_uar = _uar(y, head(X_all[tr], gv_all[tr]).argmax(dim=-1).numpy(), data["n_classes"])
    imp_perm = np.zeros(len(GROUP_ORDER))
    perm_indices = {}
    for g in range(len(GROUP_ORDER)):
        drops = []
        for rep in range(cfg["protocol"]["controls"]["fs"]["permutation_reps"]):
            perm = np.random.RandomState(1000 * g + rep).permutation(len(tr_idx))
            Xp = data["X"][tr_idx].copy()
            Xp[:, g, :] = Xp[perm, g, :]
            gvp = data["group_valid"][tr_idx].copy()
            gvp[:, g] = gvp[perm, g]
            with torch.no_grad():
                pred_p = head(torch.as_tensor(Xp, dtype=torch.float32),
                              torch.as_tensor(gvp, dtype=torch.bool)).argmax(dim=-1).numpy()
            drops.append(base_uar - _uar(y, pred_p, data["n_classes"]))
        imp_perm[g] = float(np.mean(drops))
        perm_indices[str(g)] = [int(x) for x in np.random.RandomState(1000 * g).permutation(len(tr_idx))[:10]]
    # ranks: 1 = most important; normalise to [0,1]; smaller is better
    def norm_rank(imp):
        order = np.argsort(-imp, kind="stable")
        r = np.empty(len(imp))
        for pos, g in enumerate(order):
            r[g] = pos / max(1, len(imp) - 1)
        return r
    combined = norm_rank(imp_shap) + norm_rank(imp_perm)
    # concept values for redundancy (Train, standardised, missing -> 0)
    Z = data["standardised_concepts"][tr].copy()
    Z[~data["valid"][tr]] = 0.0
    group_items = {g: [D.ITEMS.index(it) for it in D.CONCEPT_GROUPS[gn]]
                   for g, gn in enumerate(GROUP_ORDER)}
    selected, detail = [], []
    cand = list(range(len(GROUP_ORDER)))
    while len(selected) < cfg["protocol"]["controls"]["fs"]["select"] and cand:
        best, best_score = None, None
        for g in cand:
            R = 0.0
            for s in selected:
                for i in group_items[g]:
                    for j in group_items[s]:
                        c = np.corrcoef(Z[:, i], Z[:, j])[0, 1]
                        if np.isfinite(c):
                            R = max(R, abs(c))
            score = combined[g] + cfg["protocol"]["controls"]["fs"]["redundancy_weight"] * R
            if best_score is None or score < best_score:
                best, best_score = g, score
            detail.append({"candidate": GROUP_ORDER[g], "combined_rank": float(combined[g]),
                           "redundancy_R": float(R), "score": float(score),
                           "already_selected": [GROUP_ORDER[s] for s in selected]})
        selected.append(best)
        cand.remove(best)
    return {"selected_groups": selected, "selected_names": [GROUP_ORDER[g] for g in selected],
            "imp_shap": imp_shap.tolist(), "imp_perm": imp_perm.tolist(),
            "combined_rank": combined.tolist(), "base_train_uar": base_uar,
            "background_idx": bg_local.tolist(), "perm_indices": perm_indices,
            "greedy_detail": detail}
