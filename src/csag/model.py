"""CSAG: class-conditional stability of acoustic group contributions.

Additive group model (no free deep residual bypass from the encoder representation):

    x_ig      = [Q(c_ig), m_ig]                       (4 quantised concepts + 4 validity flags)
    u_igk     = 2*tanh(h_gk(x_ig)) - 2*tanh(h_gk(x_g0))     x_g0 = frozen Train reference
    v_igk     = u_igk - mean_k(u_ig)                        (sum over classes == 0)
    t_igk     = a_g * v_igk                                 (0 if the group is fully missing)
    f_ik      = b_k + sum_g t_igk
    p_i       = softmax(f_i)

Exact additive contributions: removing group g shifts the logits by exactly t_ig, and a
full-missing group contributes exactly 0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP_ORDER = ["G1", "G2", "G3", "G4", "G5"]


class CSAGHead(nn.Module):
    def __init__(self, n_groups: int = 5, per_group_dim: int = 8, hidden: int = 16,
                 n_classes: int = 7, dropout: float = 0.05, u_scale: float = 2.0):
        super().__init__()
        self.n_groups = n_groups
        self.per_group_dim = per_group_dim
        self.n_classes = n_classes
        self.u_scale = u_scale
        self.dropout_p = dropout
        self.lin1 = nn.ModuleList([nn.Linear(per_group_dim, hidden) for _ in range(n_groups)])
        self.lin2 = nn.ModuleList([nn.Linear(hidden, n_classes) for _ in range(n_groups)])
        self.b = nn.Parameter(torch.zeros(n_classes))
        self.a_raw = nn.Parameter(torch.full((n_groups,), 0.6))
        self.register_buffer("x0", torch.zeros(n_groups, per_group_dim))
        self.gate_frozen = False
        self.register_buffer("a_fixed", torch.full((n_groups,), -1.0))

    # ---------------------------------------------------------------- subnets
    def _h(self, g: int, x: torch.Tensor, training: bool) -> torch.Tensor:
        h = F.gelu(self.lin1[g](x))
        if self.dropout_p > 0:
            h = F.dropout(h, p=self.dropout_p, training=training)
        return self.lin2[g](h)

    def _raw(self, g: int, x: torch.Tensor, training: bool) -> torch.Tensor:
        return self.u_scale * torch.tanh(self._h(g, x, training))

    def ref_terms(self, dtype, device) -> torch.Tensor:
        """2*tanh(h_gk(x_g0)) with dropout disabled: the frozen reference must be deterministic."""
        out = []
        for g in range(self.n_groups):
            xg = self.x0[g].to(device=device, dtype=dtype).unsqueeze(0)
            out.append(self._raw(g, xg, training=False)[0])
        return torch.stack(out, dim=0)                      # [G,K]

    def gates(self) -> torch.Tensor:
        return self.a_fixed if self.gate_frozen else self.a_raw

    def project_gates_(self, free_sum: float = 3.0) -> None:
        """Euclidean projection onto {0 <= a <= 1, sum a = free_sum}."""
        if self.gate_frozen:
            return
        with torch.no_grad():
            a = self.a_raw.detach().cpu().numpy().astype(np.float64)
            lo, hi = float(a.min() - 1.0), float(a.max() + 1e-9)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if np.clip(a - mid, 0.0, 1.0).sum() > free_sum:
                    lo = mid
                else:
                    hi = mid
            self.a_raw.data = torch.tensor(np.clip(a - 0.5 * (lo + hi), 0.0, 1.0),
                                           dtype=self.a_raw.dtype)

    def harden_gates_(self, keep: int = 3) -> list[int]:
        """Fix exactly `keep` gates to 1, the rest to 0. Ties break in group order G1..G5."""
        with torch.no_grad():
            a = self.a_raw.detach().cpu().numpy()
            order = sorted(range(self.n_groups), key=lambda g: (-a[g], g))
            sel = order[:keep]
            fixed = torch.zeros(self.n_groups, dtype=self.a_fixed.dtype)
            fixed[sel] = 1.0
            self.a_fixed = fixed
            self.gate_frozen = True
        return sel

    def freeze_gates_to(self, value: float) -> None:
        with torch.no_grad():
            self.a_fixed = torch.full((self.n_groups,), float(value))
            self.gate_frozen = True

    # ---------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, group_valid: torch.Tensor, return_parts: bool = False):
        """x: [B,G,8]; group_valid: [B,G]; a fully missing group contributes exactly 0."""
        a = self.gates()
        b = x.shape[0]
        ref = self.ref_terms(x.dtype, x.device)                       # [G,K]
        t = torch.zeros(b, self.n_groups, self.n_classes, dtype=x.dtype, device=x.device)
        for g in range(self.n_groups):
            u = self._raw(g, x[:, g, :], self.training) - ref[g].unsqueeze(0)
            v = u - u.mean(dim=-1, keepdim=True)
            t[:, g, :] = a[g] * v * group_valid[:, g].unsqueeze(-1).to(t.dtype)
        f = self.b.unsqueeze(0) + t.sum(dim=1)
        if return_parts:
            return f, t
        return f


class StabilityObjective:
    """Class-conditional relative group-contribution stability (differentiable, Train only).

    q_ig^y = t_igy - mean_{k != y} t_igk
    E_i^y  = sum_g |q_ig^y|
    r_ig^y = q_ig^y / (E_i^y + eps)
    L_stab = mean_c [ mean over valid speaker pairs (s,t) of ||mu_sy - mu_ty||^2 ]

    Speaker x class cells with fewer than `min_cell` utterances are excluded and reported.
    """

    def __init__(self, y: np.ndarray, speakers: np.ndarray, n_classes: int, min_cell: int = 3,
                 eps: float = 1e-6, evidence_floor: float = 1e-4):
        self.n_classes = n_classes
        self.eps = eps
        # Gradient-stabilisation only: the *value* of r stays q/(E+eps) exactly as specified.
        # The denominator is treated as a constant and floored at the same 1e-4 threshold the
        # protocol uses to define "low evidence". Without this, d r / d q ~ 1/E explodes while
        # E is still small early in training, and the objective destroys the classifier.
        self.evidence_floor = evidence_floor
        self.min_cell = min_cell
        self.y_idx = torch.as_tensor(y, dtype=torch.long).unsqueeze(1).unsqueeze(2)
        cells: dict[int, list[torch.Tensor]] = {c: [] for c in range(n_classes)}
        counts: dict[str, int] = {}
        excluded: dict[str, int] = {}
        for s in np.unique(speakers):
            for c in range(n_classes):
                idx = np.flatnonzero((speakers == s) & (y == c))
                key = f"{s}|{c}"
                counts[key] = int(len(idx))
                if len(idx) >= min_cell:
                    cells[c].append(torch.as_tensor(idx, dtype=torch.long))
                else:
                    excluded[key] = int(len(idx))
        self.cells = {c: v for c, v in cells.items() if v}
        self.counts = counts
        self.excluded = excluded
        self.n_classes_used = len(self.cells)

    def __call__(self, t: torch.Tensor, device=None):
        K = self.n_classes
        # q for the true class only: q_i = t_i[y_i] - mean_{k != y_i} t_ik
        tot = t.sum(dim=2)
        yi = self.y_idx.to(t.device).expand(t.shape[0], t.shape[1], 1)
        yy = t.gather(2, yi).squeeze(2)                          # [N,G]
        others_mean = (tot - yy) / (K - 1)
        q = yy - others_mean
        E = q.abs().sum(dim=1)
        denom = E.detach().clamp_min(self.evidence_floor) + self.eps
        r = q / denom.unsqueeze(1)
        per_class = {}
        for c, idxs in self.cells.items():
            mus = []
            for idx in idxs:
                mus.append(r[idx.to(r.device)].mean(dim=0))
            if len(mus) < 2:
                continue
            M = torch.stack(mus)
            d = 0.0
            npair = 0
            for i in range(len(M)):
                for j in range(i + 1, len(M)):
                    d = d + ((M[i] - M[j]) ** 2).sum()
                    npair += 1
            per_class[c] = d / max(1, npair)
        if not per_class:
            return None, {"loss": None, "per_class": {}, "n_classes_used": 0}
        loss = torch.stack(list(per_class.values())).mean()
        diag = {"per_class": {int(k): float(v.detach()) for k, v in per_class.items()},
                "n_classes_used": len(per_class),
                "E": E.detach().cpu().numpy(),
                "q": q.detach().cpu().numpy(),
                "r": r.detach().cpu().numpy(),
                "excluded_cells": self.excluded, "n_excluded_cells": len(self.excluded)}
        return loss, diag


def low_evidence_fraction(E: np.ndarray, thr: float = 1e-4) -> float:
    return float((E < thr).mean()) if len(E) else float("nan")


def class_conditioned_difference(t: np.ndarray, y: np.ndarray, speakers: np.ndarray,
                                 n_classes: int, min_cell: int = 3, eps: float = 1e-6) -> dict:
    """Report-only (non-differentiable) class-conditioned relative contribution difference.

    This is the quantity H2 is stated on: mean over true classes of the mean over valid
    speaker pairs of ||mu_sy - mu_ty||^2, where mu_sy is the class-conditioned relative
    contribution centre. Cells below `min_cell` utterances are excluded and counted; zero
    evidence is reported as NA rather than scored as perfectly stable.
    """
    n, g, k = t.shape
    q = np.zeros((n, g))
    E = np.zeros(n)
    r = np.zeros((n, g))
    for i in range(n):
        yi = int(y[i])
        others = [c for c in range(k) if c != yi]
        q[i] = t[i][:, yi] - t[i][:, others].mean(axis=1)
        E[i] = np.abs(q[i]).sum()
        r[i] = q[i] / (E[i] + eps)
    cells, excluded = {}, {}
    for s in np.unique(speakers):
        for c in range(k):
            m = (speakers == s) & (y == c)
            if m.sum() >= min_cell:
                cells[(str(s), int(c))] = r[m].mean(axis=0)
            else:
                excluded[f"{s}|{c}"] = int(m.sum())
    per_class, pairs = {}, {}
    for c in range(k):
        mus = [v for (s, cc), v in cells.items() if cc == c]
        if len(mus) < 2:
            continue
        M = np.stack(mus)
        d, npair = 0.0, 0
        for i in range(len(M)):
            for j in range(i + 1, len(M)):
                d += float(((M[i] - M[j]) ** 2).sum())
                npair += 1
        per_class[int(c)] = d / max(1, npair)
        pairs[int(c)] = npair
    vals = [v for v in per_class.values()]
    return {"mean": float(np.mean(vals)) if vals else float("nan"),
            "per_class": per_class, "pairs": pairs, "n_classes_used": len(vals),
            "n_valid_cells": len(cells), "excluded_cells": excluded,
            "low_evidence_frac": float((E < 1e-4).mean()) if n else float("nan"),
            "n": int(n), "median_E": float(np.median(E)) if n else float("nan")}
