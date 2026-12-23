"""Group assignment, additive neural head and validation ablations."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .model import GROUP_ORDER, StabilityObjective, low_evidence_fraction
from .train import _macro_f1, _uar, balanced_ce
from .util import PROJECT_ROOT, atomic_write_json, log, stable_hash

BASELINE = dict(
    align="l2",              # none | std | l2
    grouping="concept5",     # concept5 | random5 | equal5 | equal8 | equal3
    hidden=16, nonlinearity="tanh", u_scale=2.0, ref_mode="before",
    dropout=0.05, reference="train_mean",  # train_mean | zeros
    center_over_classes=True, per_group_norm=False,
    lambda_stab=0.05, lambda_gate=0.02,
    gate="hard3",            # hard3 | soft | free5
    lr=3e-3, weight_decay=1e-4, augment="none",  # none | drop0.1 | noise0.05
    head="group_additive",   # group_additive | free_mlp | linear_per_group
)

# ---- one-factor-at-a-time grid: baseline + each alternative ----
GRID: list[tuple[str, dict]] = [("baseline", {})]
for name, opts in [
    ("align", ["none", "std"]),
    ("grouping", ["random5", "equal5", "equal8", "equal3"]),
    ("hidden", [8, 32, 64]),
    ("nonlinearity", ["identity", "gelu"]),
    ("ref_mode", ["after"]),
    ("u_scale", [1.0, 4.0]),
    ("dropout", [0.0, 0.15, 0.30]),
    ("reference", ["zeros"]),
    ("center_over_classes", [False]),
    ("per_group_norm", [True]),
    ("lambda_stab", [0.0, 0.01, 0.20]),
    ("gate", ["free5", "soft"]),
    ("lr", [1e-3, 1e-2]),
    ("weight_decay", [0.0, 1e-3]),
    ("augment", ["drop0.1", "noise0.05"]),
    ("head", ["free_mlp", "linear_per_group"]),
]:
    for v in opts:
        GRID.append((name, {name: v}))


# ------------------------------------------------------------------------------ alignment
def align(phi: np.ndarray, tr: np.ndarray, mode: str, blocks=None) -> np.ndarray:
    """Per-block alignment, then concatenate.

    The default representation is the 2-branch PCA concat (128 + 128). Multi-layer feature files
    are 2560-d per layer, so blocks are derived from the width: `phi.shape[1] // 2560` equal
    blocks when it divides exactly, otherwise the legacy 2 x 128 split. An earlier revision
    hard-coded the 2 x 128 split and silently used only the first 256 columns of a multi-layer
    file, which made every layer combination look identical.
    """
    parts = []
    if blocks is None:
        w2560 = phi.shape[1] // 2560
        blocks = ([(i * 2560, 2560) for i in range(w2560)]
                  if w2560 >= 1 and phi.shape[1] % 2560 == 0 else [(0, 128), (128, 128)])
    for off, w in blocks:
        B = phi[:, off:off + w]
        if mode == "none":
            Z = B.astype(np.float32)
        else:
            mu, sd = B[tr].mean(0), B[tr].std(0)
            sd = np.where(sd <= 1e-12, 1.0, sd)
            Z = (B - mu) / sd
            if mode == "l2":
                n = np.linalg.norm(Z, axis=1, keepdims=True)
                n[n < 1e-9] = 1.0
                Z = Z / n
        parts.append(Z.astype(np.float32))
    return np.concatenate(parts, 1)


# ------------------------------------------------------------------------------ grouping
def make_groups(phi_al: np.ndarray, z: np.ndarray, valid: np.ndarray, tr: np.ndarray,
                scheme: str, n_groups: int) -> list[np.ndarray]:
    d = phi_al.shape[1]
    if scheme == "concept5":
        item_group = np.array([GROUP_ORDER.index(D.GROUP_OF_ITEM[it]) for it in D.ITEMS])
        Xtr = phi_al[tr] - phi_al[tr].mean(0)
        vmask, ztr = valid[tr], z[tr]
        C = np.zeros((d, len(D.ITEMS)))
        for j in range(len(D.ITEMS)):
            m = vmask[:, j]
            if m.sum() < 20:
                continue
            Xj = Xtr[m]
            yv = ztr[m, j] - ztr[m, j].mean()
            C[:, j] = (Xj.T @ yv) / (np.linalg.norm(Xj, axis=0) * (np.linalg.norm(yv) + 1e-12) + 1e-12)
        for j in range(len(D.ITEMS)):
            col = np.abs(C[:, j])
            if col.max() <= 0:
                continue
        per = np.zeros((d, n_groups))
        for j, it in enumerate(D.ITEMS):
            per[:, item_group[j]] = np.maximum(per[:, item_group[j]], np.abs(C[:, j]))
        assign = per.argmax(1)
        groups = []
        for g in range(n_groups):
            idx = np.flatnonzero(assign == g)
            if len(idx) == 0:
                idx = np.argsort(-per[:, g])[:8]
            groups.append(idx)
        return groups
    if scheme == "random5":
        rng = np.random.RandomState(20261006)
        assign = rng.permutation(d) % n_groups
        return [np.flatnonzero(assign == g) for g in range(n_groups)]
    if scheme.startswith("equal"):
        g = int(scheme[5:])
        bounds = np.linspace(0, d, g + 1).astype(int)
        return [np.arange(bounds[i], bounds[i + 1]) for i in range(g)]
    if scheme.startswith("kmeans"):
        # data-driven partition: cluster feature dims by their Train-only |correlation| profile
        # against the 20 measured concepts, so each cluster is still describable by concepts
        g = int(scheme[6:])
        item_group = np.array([GROUP_ORDER.index(D.GROUP_OF_ITEM[it]) for it in D.ITEMS])
        Xtr = phi_al[tr] - phi_al[tr].mean(0)
        vmask, ztr = valid[tr], z[tr]
        C = np.zeros((d, len(D.ITEMS)))
        for j in range(len(D.ITEMS)):
            m = vmask[:, j]
            if m.sum() < 20:
                continue
            Xj = Xtr[m]
            yv = ztr[m, j] - ztr[m, j].mean()
            C[:, j] = (Xj.T @ yv) / (np.linalg.norm(Xj, axis=0) * (np.linalg.norm(yv) + 1e-12) + 1e-12)
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=g, n_init=10, random_state=20261006).fit(C)
        return [np.flatnonzero(km.labels_ == i) for i in range(g)]
    if scheme.startswith("concept"):
        # concept-aligned but merged down to g groups: assign each dim to the merged concept
        # group whose member concepts it correlates with most
        g = int(scheme[7:])
        MERGE = {3: [[0], [1, 4], [2, 3]],      # G1 | G2+G5 | G3+G4  (F0 | energy-rhythm | spectrum-quality)
                 2: [[0, 3], [1, 2, 4]]}
        groups_map = MERGE[g]
        item_group = np.array([GROUP_ORDER.index(D.GROUP_OF_ITEM[it]) for it in D.ITEMS])
        Xtr = phi_al[tr] - phi_al[tr].mean(0)
        vmask, ztr = valid[tr], z[tr]
        C = np.zeros((d, len(D.ITEMS)))
        for j in range(len(D.ITEMS)):
            m = vmask[:, j]
            if m.sum() < 20:
                continue
            Xj = Xtr[m]
            yv = ztr[m, j] - ztr[m, j].mean()
            C[:, j] = (Xj.T @ yv) / (np.linalg.norm(Xj, axis=0) * (np.linalg.norm(yv) + 1e-12) + 1e-12)
        per = np.zeros((d, g))
        for j, it in enumerate(D.ITEMS):
            gi = item_group[j]
            for k, members in enumerate(groups_map):
                if gi in members:
                    per[:, k] = np.maximum(per[:, k], np.abs(C[:, j]))
        assign = per.argmax(1)
        return [np.flatnonzero(assign == i) if (assign == i).any() else np.argsort(-per[:, i])[:8]
                for i in range(g)]
    raise ValueError(scheme)


# ------------------------------------------------------------------------------ head
class AblationHead(nn.Module):
    def __init__(self, dims: list[int], n_classes: int, spec: dict):
        super().__init__()
        self.spec = spec
        self.G, self.K = len(dims), n_classes
        dropout = spec["dropout"]
        hid = spec["hidden"]
        kind = spec["head"]
        if kind == "free_mlp":
            self.net = nn.Sequential(nn.Linear(sum(dims), 64), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(64, n_classes))
        elif kind == "linear_per_group":
            self.lin = nn.ModuleList([nn.Linear(d, n_classes) for d in dims])
            self.b = nn.Parameter(torch.zeros(n_classes))
        else:
            self.lin1 = nn.ModuleList([nn.Linear(d, hid) for d in dims])
            self.lin2 = nn.ModuleList([nn.Linear(hid, n_classes) for _ in dims])
            self.b = nn.Parameter(torch.zeros(n_classes))
        self.drop = nn.Dropout(dropout)
        self.a_raw = nn.Parameter(torch.full((self.G,), 0.6))
        self.register_buffer("a_fixed", torch.full((self.G,), -1.0))
        self.gate_frozen = False
        self.refs: list[torch.Tensor] = []
        self.pg_norm = spec["per_group_norm"]

    def set_refs(self, refs):
        self.refs = [torch.as_tensor(r, dtype=torch.float32) for r in refs]

    def gates(self):
        return self.a_fixed if self.gate_frozen else self.a_raw

    def project_gates_(self, s=3.0):
        if self.gate_frozen:
            return
        with torch.no_grad():
            a = self.a_raw.detach().cpu().numpy().astype(np.float64)
            lo, hi = float(a.min() - 1.0), float(a.max() + 1e-9)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if np.clip(a - mid, 0, 1).sum() > s:
                    lo = mid
                else:
                    hi = mid
            self.a_raw.data = torch.tensor(np.clip(a - 0.5 * (lo + hi), 0, 1), dtype=self.a_raw.dtype)

    def harden_(self, keep=3):
        with torch.no_grad():
            a = self.a_raw.detach().cpu().numpy()
            sel = sorted(range(self.G), key=lambda g: (-a[g], g))[:keep]
            f = torch.zeros(self.G, dtype=self.a_fixed.dtype)
            for g in sel:
                f[g] = 1.0
            self.a_fixed, self.gate_frozen = f, True
        return sel

    def freeze_all(self, value=1.0):
        with torch.no_grad():
            self.a_fixed = torch.full((self.G,), float(value))
            self.gate_frozen = True

    def _g(self, g, x, ref, training):
        """Returns the *pre-activation* difference; the nonlinearity is applied by the caller.

        ref_mode='before' reproduces the frozen specification  u = s*tanh(h(x)) - s*tanh(h(x0));
        ref_mode='after'  computes                            u = s*tanh(h(x) - h(x0)).
        Both keep exact additivity and exact group removal; they differ only in where the
        nonlinearity sits relative to the reference subtraction.
        """
        before = self.spec.get("ref_mode", "before") == "before"
        if self.spec["head"] == "linear_per_group":
            out = self.lin[g](x)
            with torch.no_grad():
                ref_out = self.lin[g](ref.unsqueeze(0))
            # linear head has no nonlinearity, so returning the difference with ru=None keeps the
            # shared code path below valid (nl is applied to `out` only)
            return out - ref_out, None
        h = F.gelu(self.lin1[g](x))
        h = self.drop(h) if training else h
        out = self.lin2[g](h)
        with torch.no_grad():
            hr = F.gelu(self.lin1[g](ref.unsqueeze(0)))
            ref_out = self.lin2[g](hr)
        if before:
            return out, ref_out          # caller applies tanh to each, then subtracts
        return out - ref_out, None

    def forward(self, xs, return_parts=False):
        if self.spec["head"] == "free_mlp":
            f = self.net(torch.cat(xs, 1))
            return (f, None) if return_parts else f
        a = self.gates()
        b = xs[0].shape[0]
        # NOTE: the accumulator must live on the input's device (an earlier revision left it on
        # CPU, which only surfaced once the head was moved to MPS for partial fine-tuning)
        t = torch.zeros(b, self.G, self.K, dtype=xs[0].dtype, device=xs[0].device)
        nl = self.spec["nonlinearity"]
        s = self.spec["u_scale"]
        for g in range(self.G):
            x, ref = xs[g], self.refs[g]
            if self.pg_norm:
                mu, sd = ref.mean(), ref.std().clamp_min(1e-6)
                x, ref = (x - mu) / sd, (ref - mu) / sd
            u, ru = self._g(g, x, ref, self.training)
            if nl == "tanh":
                u = s * torch.tanh(u)
                if ru is not None:
                    u = u - s * torch.tanh(ru)
            elif nl == "gelu":
                u = F.gelu(u)
                if ru is not None:
                    u = u - F.gelu(ru)
            if self.spec["center_over_classes"]:
                u = u - u.mean(dim=-1, keepdim=True)
            t[:, g, :] = a[g] * u
        f = self.b.unsqueeze(0) + t.sum(1)
        return (f, t) if return_parts else f


# ------------------------------------------------------------------------------ data
def prepare(task: str, scheme: str, spec: dict, cache={}, phi_override=None,
            phi_blocks=None) -> dict:
    """Assemble head inputs. `phi_override` supplies an alternative feature representation
    (used by the dimension search); otherwise the standard per-branch PCA-128 concat is aligned."""
    if phi_override is not None:
        base = cache.get(("_base", task, scheme))
        if base is None:
            ac = D.assemble(task)
            sub = ac["df"]
            order = D.load_configs()["protocol"]["tasks"][task]["class_order"]
            split = sub["split_random" if scheme == "random" else "split"].to_numpy()
            base = dict(task=task, df=sub, y=np.array([order.index(c) for c in sub.canonical_label]),
                        n_classes=len(order), split=split, speakers=sub.raw_speaker_id.to_numpy(),
                        train_mask=split=="train", val_mask=split=="val", test_mask=split=="test",
                        z=ac["z"], valid=ac["valid"], split_scheme=scheme,
                        group_valid=np.ones((len(sub),5), dtype=bool))
            cache[("_base", task, scheme)] = base
        phi_al = align(phi_override, base["train_mask"], spec["align"], blocks=phi_blocks)
        ng = {"concept3": 3}.get(spec["grouping"], 3)
        groups = make_groups(phi_al, base["z"], base["valid"], base["train_mask"],
                             spec["grouping"], ng)
        xs = [phi_al[:, g] for g in groups]
        tr = base["train_mask"]
        refs = [(np.zeros(x.shape[1], np.float32) if spec["reference"] == "zeros"
                 else x[tr].mean(0)) for x in xs]
        return dict(base, phi_al=phi_al, groups=groups, xs=xs, refs=refs)
    key = (task, scheme, spec["align"])
    if key in cache:
        base = cache[key]
    else:
        from .deep import prepare_deep

        cfg = D.load_configs()
        d = prepare_deep(task, cfg, scheme)
        ac = D.assemble(task)                     # measured concepts, Train-fitted standardisation
        phi = np.load(PROJECT_ROOT / f"artifacts/{task}/preprocess/phi.npz", allow_pickle=False)["phi"]
        phi_al = align(phi, d["train_mask"], spec["align"])
        base = dict(d, phi_al=phi_al, z=ac["z"], valid=ac["valid"])
        cache[key] = base
    gkey = (task, scheme, spec["align"], spec["grouping"])
    if gkey in cache:
        groups = cache[gkey]
    else:
        gname = spec["grouping"]
        ng = (5 if gname in ("concept5", "random5", "equal5", "kmeans5") else
              8 if gname in ("equal8", "kmeans8") else
              6 if gname == "kmeans6" else
              4 if gname == "kmeans4" else
              3 if gname in ("equal3", "kmeans3", "concept3") else
              2 if gname == "concept2" else int(gname[5:]) if gname.startswith("equal") else 5)
        groups = make_groups(base["phi_al"], base["z"], base["valid"], base["train_mask"],
                             spec["grouping"], ng)
        cache[gkey] = groups
    xs = [base["phi_al"][:, g] for g in groups]
    tr = base["train_mask"]
    refs = [(np.zeros(x.shape[1], np.float32) if spec["reference"] == "zeros" else x[tr].mean(0))
            for x in xs]
    return dict(base, groups=groups, xs=xs, refs=refs)


# ------------------------------------------------------------------------------ train/eval
def run_config(spec: dict, seed: int, task: str, scheme: str, cache={}, max_epochs: int = 250,
               harden_epoch: int = 40, min_post: int = 40, early_after: int = 80,
               patience: int = 30, ramps=(11, 30), phi_override=None,
               phi_blocks=None, mixup: float = 0.0, input_drop: float = 0.0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = prepare(task, scheme, spec, cache, phi_override=phi_override, phi_blocks=phi_blocks)
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
    y = torch.as_tensor(d["y"], dtype=torch.long)
    tr = torch.as_tensor(d["train_mask"], dtype=torch.bool)
    va = torch.as_tensor(d["val_mask"], dtype=torch.bool)
    y_np, spk = d["y"], d["speakers"]
    k = d["n_classes"]

    head = AblationHead([x.shape[1] for x in xs], k, spec)
    head.set_refs(d["refs"])
    if spec["head"] == "group_additive":
        if spec["gate"] == "free5":
            head.freeze_all(1.0)
        else:
            head.project_gates_()
    stab_on = spec["lambda_stab"] > 0 and spec["head"] == "group_additive"
    gate_on = spec["gate"] == "hard3" and spec["head"] == "group_additive"
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=spec["weight_decay"])
    stab_obj = StabilityObjective(y_np[d["train_mask"]], spk[d["train_mask"]], k, min_cell=3) if stab_on else None

    def fwd(training, X=None):
        if X is None:
            return head(xs, return_parts=True)
        return head(X, return_parts=True)

    best = {"val_uar": -1.0, "val_macro_f1": -1.0, "epoch": -1, "state": None}
    bad = 0
    for ep in range(1, max_epochs + 1):
        head.train()
        Xa = xs
        if spec["augment"] != "none" or input_drop > 0:
            Xa = []
            for x in xs:
                z = x.clone()
                if spec["augment"] == "drop0.1":
                    z = z * (torch.rand_like(z) > 0.1).float()
                elif spec["augment"].startswith("noise"):
                    sig = float(spec["augment"][5:]) if spec["augment"] != "noise0.05" else 0.05
                    z = z + sig * torch.randn_like(z)
                if input_drop > 0:
                    z = z * (torch.rand_like(z) > input_drop).float() / (1.0 - input_drop)
                Xa.append(z)
        if mixup > 0:
            # Mix within the training partition.
            lam = float(np.random.beta(mixup, mixup))
            tr_idx = torch.nonzero(tr).squeeze(1)
            perm_local = torch.randperm(len(tr_idx))
            perm = tr_idx[perm_local]
            Xtr = [z[tr_idx] for z in Xa]
            Xm = [lam * z + (1 - lam) * z[perm_local] for z in Xtr]
            logits, _ = head(Xm, return_parts=True)
            loss = (lam * balanced_ce(logits, y[tr_idx], k)
                    + (1 - lam) * balanced_ce(logits, y[perm], k))
            with torch.no_grad():
                _, t = head(Xa, return_parts=True)
        else:
            logits, t = head(Xa, return_parts=True) if Xa is not xs else fwd(True)
            loss = balanced_ce(logits[tr], y[tr], k)
        lo, hi = ramps
        if stab_on and stab_obj is not None:
            w = 0.0 if ep < lo else spec["lambda_stab"] * min(1.0, (ep - lo) / max(1, hi - lo))
            if w > 0:
                sl, _ = stab_obj(t[tr])
                if sl is not None:
                    loss = loss + w * sl
        if gate_on and not head.gate_frozen:
            a = head.gates()
            loss = loss + spec["lambda_gate"] * (a * (1 - a)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if spec["head"] == "group_additive" and spec["gate"] == "hard3" and not head.gate_frozen:
            head.project_gates_()
        head.eval()
        with torch.no_grad():
            lv, _ = fwd(False)
        pv = lv[va].argmax(-1).numpy()
        u, f1 = _uar(y_np[d["val_mask"]], pv, k), _macro_f1(y_np[d["val_mask"]], pv, k)
        sel = True
        if spec["head"] == "group_additive" and spec["gate"] == "hard3" and not head.gate_frozen:
            sel = ep >= harden_epoch + min_post
        if (u > best["val_uar"] + 1e-12 or (abs(u - best["val_uar"]) <= 1e-12 and f1 > best["val_macro_f1"])) and sel:
            best = {"val_uar": u, "val_macro_f1": f1, "epoch": ep,
                    "state": {kk: v.detach().clone() for kk, v in head.state_dict().items()},
                    "gate_frozen": bool(head.gate_frozen), "a_fixed": head.a_fixed.detach().clone()}
            bad = 0
        else:
            bad += 1
        if ep == harden_epoch and spec["head"] == "group_additive" and spec["gate"] == "hard3" \
                and not head.gate_frozen:
            head.harden_(3)
            opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=spec["weight_decay"])
        if ep >= early_after and bad >= patience:
            break
    if best["state"] is None:
        return {"ok": False, "reason": "no selectable checkpoint"}
    head.load_state_dict(best["state"])
    if spec["head"] == "group_additive":
        head.a_fixed = best["a_fixed"]
        head.gate_frozen = bool(best["gate_frozen"])
    head.eval()
    with torch.no_grad():
        lv, tv = fwd(False)
    pv = lv[va].argmax(-1).numpy()
    out = {"ok": True, "task": task, "split_scheme": scheme, "seed": seed,
           "val_uar": _uar(y_np[d["val_mask"]], pv, k),
           "val_macro_f1": _macro_f1(y_np[d["val_mask"]], pv, k),
           "train_uar": _uar(y_np[d["train_mask"]], lv[tr].argmax(-1).numpy(), k),
           "best_epoch": best["epoch"],
           "gates": (head.gates().detach().numpy().tolist() if spec["head"] == "group_additive" else None),
           "n_params": int(sum(p.numel() for p in head.parameters()))}
    if tv is not None:
        tt = tv[va].numpy()
        tot = tt.sum(2)
        yv = y_np[d["val_mask"]].astype(int)
        yy = np.stack([tt[i][:, yv[i]] for i in range(len(yv))])
        q = yy - (tot - yy) / (k - 1)
        E = np.abs(q).sum(1)
        out["low_evidence_frac"] = low_evidence_fraction(E)
        out["median_E"] = float(np.median(E))
    return out


def run_suite(tasks=("emodb", "casia"), seeds=(13, 37, 73), extra: list | None = None) -> pd.DataFrame:
    grid = list(GRID) + list(extra or [])
    schemes = {"emodb": "frozen", "casia": "random"}
    rows, cache = [], {}
    t0 = time.perf_counter()
    for label, override in grid:
        spec = dict(BASELINE, **override)
        for task in tasks:
            for seed in seeds:
                r = run_config(spec, seed, task, schemes[task], cache)
                r["config"] = label + (":" + json.dumps(override, sort_keys=True) if override else "")
                r["override"] = json.dumps(override)
                r["spec"] = json.dumps(spec, sort_keys=True)
                rows.append(r)
        sub = pd.DataFrame([r for r in rows if r["config"] == rows[-1]["config"] and r.get("ok")])
        if len(sub):
            e = sub[sub.task == "emodb"].val_uar.mean()
            c = sub[sub.task == "casia"].val_uar.mean()
            log(f"ablation {label:18s} EMO val UAR {e:.4f}  CASIA val UAR {c:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(PROJECT_ROOT / "results" / "ablation_runs.csv", index=False)
    agg = (df[df.ok == True].groupby(["config", "task"])
           .agg(val_uar_mean=("val_uar", "mean"), val_uar_sd=("val_uar", "std"),
                val_f1_mean=("val_macro_f1", "mean"), train_uar_mean=("train_uar", "mean"),
                n_seeds=("seed", "nunique")).reset_index())
    agg.to_csv(PROJECT_ROOT / "results" / "ablation_summary.csv", index=False)
    return agg
