"""Training loop for all CSAG variants (FULL / G0 / FUS / FS / NO_STAB / NO_SPARSE).

Full-Train single gradient step per epoch (the head is tiny); stability loss computed on the
complete Train set every epoch, never estimated from random batch class proportions.
Checkpoint selection uses Train/Val only; Test is never touched here.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import GROUP_ORDER, CSAGHead, StabilityObjective, low_evidence_fraction
from .util import PROJECT_ROOT, atomic_write_json, log, stable_hash

VARIANTS = ["FULL", "G0", "FUS", "FS", "NO_STAB", "NO_SPARSE"]


@dataclass
class TrainSpec:
    task: str
    variant: str
    seed: int
    n_classes: int
    concept_source: str = "measured"          # measured | predicted
    lambda_stab: float = 0.05
    lambda_gate: float = 0.02
    lr: float = 0.003
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    max_epochs: int = 250
    harden_epoch: int = 40
    min_post_hardening: int = 40
    stab_ramp: tuple[int, int] = (11, 30)
    early_stop_after: int = 80
    patience: int = 30
    hidden: int = 16
    dropout: float = 0.05
    fus_hidden: int = 64
    fus_dropout: float = 0.10
    fs_groups: tuple[int, ...] = ()
    forced_groups: tuple[int, ...] = ()      # e.g. NO_STAB must use FULL's three groups
    fs_hidden: int = 64
    fs_dropout: float = 0.10
    u_scale: float = 2.0
    gate_sum: float = 3.0
    keep_groups: int = 3
    device: str = "cpu"
    notes: dict = field(default_factory=dict)


class FUSHead(nn.Module):
    """Performance reference: free deep path over phi plus the concepts/mask; no interpretability claim."""

    def __init__(self, phi_dim: int, n_concepts: int = 20, hidden: int = 64, n_classes: int = 7,
                 dropout: float = 0.10):
        super().__init__()
        # The concept block that is concatenated to phi is the [5 groups x 8] tensor, which
        # already carries both the quantised values and the validity masks, so the input width
        # is phi_dim + n_concepts (an earlier revision used 2*n_concepts and could never run).
        self.net = nn.Sequential(nn.Linear(phi_dim + n_concepts, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class FSHead(nn.Module):
    """Group-level uniform re-writing of the BEL-2026 SHAP/permutation FS pipeline."""

    def __init__(self, in_dim: int, hidden: int = 64, n_classes: int = 7, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def balanced_ce(logits: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Classes equal weight, samples averaged within class, then averaged over classes."""
    logp = torch.log_softmax(logits, dim=-1)
    per_sample = -logp[torch.arange(len(y)), y]
    total, used = 0.0, 0
    for c in range(n_classes):
        m = y == c
        if m.any():
            total = total + per_sample[m].mean()
            used += 1
    return total / max(1, used)


def _macro_f1(y: np.ndarray, p: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else float("nan")


def _uar(y: np.ndarray, p: np.ndarray, n_classes: int) -> float:
    recs = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            recs.append(float((p[m] == c).mean()))
    return float(np.mean(recs)) if recs else float("nan")


def evaluate_head(head, X, group_valid, phi=None, variant="FULL", return_parts=False):
    with torch.no_grad():
        if variant == "FUS":
            inp = torch.cat([torch.as_tensor(phi, dtype=torch.float32), X.reshape(X.shape[0], -1)], dim=1)
            logits = head(inp)
            t = None
        elif variant == "FS":
            inp = X[:, list(head.fs_groups), :].reshape(X.shape[0], -1)
            logits = head(inp)
            t = None
        else:
            out = head(X, group_valid, return_parts=True)
            logits, t = out
    if return_parts:
        return logits, t
    return logits


def run_training(spec: TrainSpec, data: dict, phi: np.ndarray | None = None,
                 fs_groups: tuple[int, ...] | None = None, log_prefix: str = "") -> dict:
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    dev = spec.device

    X = torch.as_tensor(data["X"], dtype=torch.float32, device=dev)          # [N,5,8]
    group_valid = torch.as_tensor(data["group_valid"], dtype=torch.bool, device=dev)  # [N,5]
    y = torch.as_tensor(data["y"], dtype=torch.long, device=dev)
    tr = torch.as_tensor(data["train_mask"], dtype=torch.bool, device=dev)
    va = torch.as_tensor(data["val_mask"], dtype=torch.bool, device=dev)
    y_np = data["y"]
    spk_np = data["speakers"]

    if spec.variant == "FUS":
        phi_t = torch.as_tensor(phi, dtype=torch.float32, device=dev)
        head = FUSHead(phi_dim=phi.shape[1], n_concepts=X.shape[2] * len(GROUP_ORDER),
                       hidden=spec.fus_hidden, n_classes=spec.n_classes,
                       dropout=spec.fus_dropout).to(dev)
    elif spec.variant == "FS":
        if fs_groups is None:
            fs_groups = spec.fs_groups or tuple(range(len(GROUP_ORDER)))
        head = FSHead(in_dim=len(fs_groups) * X.shape[2], hidden=spec.fs_hidden,
                      n_classes=spec.n_classes, dropout=spec.fs_dropout).to(dev)
        head.fs_groups = tuple(fs_groups)
    else:
        head = CSAGHead(n_groups=len(GROUP_ORDER), per_group_dim=X.shape[2], hidden=spec.hidden,
                        n_classes=spec.n_classes, dropout=spec.dropout, u_scale=spec.u_scale).to(dev)
        head.x0 = torch.as_tensor(data["x0"], dtype=torch.float32, device=dev)
        if spec.variant in ("G0", "NO_SPARSE"):
            head.freeze_gates_to(1.0)
        elif spec.variant == "NO_STAB":
            head.project_gates_()

    stab_on = spec.variant in ("FULL", "NO_SPARSE")
    gate_on = spec.variant in ("FULL", "NO_STAB")
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)

    stab_obj = None
    if stab_on:
        tr_np = data["train_mask"]
        stab_obj = StabilityObjective(y_np[tr_np], spk_np[tr_np], spec.n_classes,
                                      min_cell=spec.notes.get("min_cell", 3))

    def forward_all(training: bool):
        if spec.variant == "FUS":
            inp = torch.cat([phi_t, X.reshape(X.shape[0], -1)], dim=1)
            return head(inp), None
        if spec.variant == "FS":
            inp = X[:, list(head.fs_groups), :].reshape(X.shape[0], -1)
            return head(inp), None
        return head(X, group_valid, return_parts=True)

    history = []
    best = {"val_uar": -1.0, "val_macro_f1": -1.0, "epoch": -1, "state": None}
    bad_epochs = 0
    gate_sel = None
    t_start = time.perf_counter()

    for epoch in range(1, spec.max_epochs + 1):
        head.train()
        if stab_on or gate_on:
            logits, t = forward_all(training=True)
        else:
            logits, _ = forward_all(training=True)
        # NOTE: logits are computed for every utterance; the classifier loss must use the
        # Apply the same mask to the logits and target labels.
        ce = balanced_ce(logits[tr], y[tr], spec.n_classes)
        loss = ce
        parts = {"ce": float(ce.detach())}
        ramp_lo, ramp_hi = spec.stab_ramp
        if stab_on and stab_obj is not None:
            w = 0.0 if epoch < ramp_lo else spec.lambda_stab * min(
                1.0, (epoch - ramp_lo) / max(1, ramp_hi - ramp_lo))
            if w > 0:
                sl, sl_diag = stab_obj(t[tr])
                if sl is not None:
                    loss = loss + w * sl
                    parts["stab"] = float(sl.detach())
                    parts["stab_classes_used"] = sl_diag["n_classes_used"]
            parts["stab_w"] = w
        if gate_on and not head.gate_frozen:
            a = head.gates()
            lgate = (a * (1 - a)).sum()
            loss = loss + spec.lambda_gate * lgate
            parts["gate"] = float(lgate.detach())
        parts["loss"] = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, spec.grad_clip)
        opt.step()
        if isinstance(head, CSAGHead) and not head.gate_frozen:
            head.project_gates_(spec.gate_sum)

        # ---- evaluation (Train/Val only) ----
        head.eval()
        with torch.no_grad():
            if spec.variant in ("FUS", "FS"):
                logits_va, _ = forward_all(training=False)
            else:
                logits_va, t_va = forward_all(training=False)
        pv = logits_va[va].argmax(dim=-1).cpu().numpy()
        yv = y_np[data["val_mask"]]
        uar = _uar(yv, pv, spec.n_classes)
        f1 = _macro_f1(yv, pv, spec.n_classes)
        rec = {"epoch": epoch, "val_uar": uar, "val_macro_f1": f1, **parts}
        if stab_on or gate_on:
            with torch.no_grad():
                E = t_va[va].cpu().numpy()
                Eabs = np.abs(E - E.mean(axis=2, keepdims=True)).sum(axis=(1, 2))
            rec["val_low_evidence_frac"] = low_evidence_fraction(Eabs)
        if isinstance(head, CSAGHead):
            rec["gates"] = head.gates().detach().cpu().numpy().tolist()
        history.append(rec)

        better = (uar > best["val_uar"] + 1e-12) or (
            abs(uar - best["val_uar"]) <= 1e-12 and f1 > best["val_macro_f1"] + 1e-12)
        # Variants that harden gates must deliver a model with exactly three groups, so
        # candidates are restricted to epochs >= harden_epoch + min_post_hardening (the
        # protocol's mandatory 40 post-reset epochs, i.e. epoch 80). All other variants may
        # select any epoch; early stopping is still only allowed after epoch 80.
        selectable = True
        if isinstance(head, CSAGHead) and not head.gate_frozen:
            selectable = epoch >= spec.harden_epoch + spec.min_post_hardening
        if better and selectable:
            best = {"val_uar": uar, "val_macro_f1": f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    "gate_frozen": bool(head.gate_frozen) if isinstance(head, CSAGHead) else None,
                    "a_fixed": (head.a_fixed.detach().cpu().clone()
                                if isinstance(head, CSAGHead) else None),
                    "gates": (head.gates().detach().cpu().numpy().tolist() if isinstance(head, CSAGHead) else None)}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch == spec.harden_epoch and isinstance(head, CSAGHead) and not head.gate_frozen:
            if spec.forced_groups:
                # NO_STAB uses FULL's three groups so that the ablation isolates the stability term
                sel = list(spec.forced_groups)
                fixed = torch.zeros(head.n_groups, dtype=head.a_fixed.dtype)
                fixed[sel] = 1.0
                head.a_fixed = fixed
                head.gate_frozen = True
                gate_sel = sel
                log(f"{log_prefix} epoch {epoch}: gates forced to FULL's groups {sel}")
            else:
                gate_sel = head.harden_gates_(spec.keep_groups)
                log(f"{log_prefix} epoch {epoch}: gates hardened to {gate_sel} "
                    f"(values were {[round(float(x),3) for x in history[-1].get('gates', [])]})")
            opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
                                    lr=spec.lr, weight_decay=spec.weight_decay)
            parts["hardened"] = True

        if epoch >= spec.early_stop_after and bad_epochs >= spec.patience:
            log(f"{log_prefix} early stop at epoch {epoch} (best {best['epoch']})")
            break

    wall = time.perf_counter() - t_start
    if best["state"] is None:
        raise RuntimeError(f"{spec.variant}: no checkpoint met the selection rule "
                           f"(hardening at {spec.harden_epoch}, min_post_hardening "
                           f"{spec.min_post_hardening}, max_epochs {spec.max_epochs})")
    head.load_state_dict(best["state"])
    if isinstance(head, CSAGHead) and best.get("gate_frozen") is not None:
        head.a_fixed = best["a_fixed"].to(next(head.parameters()).device)
        head.gate_frozen = bool(best["gate_frozen"])
    head.eval()
    return {"head": head, "best": best, "history": history, "wallclock_s": wall,
            "gate_selection": gate_sel, "spec": spec}
