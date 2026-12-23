#!/usr/bin/env python
"""Separate EMO-DB transductive diagnostic. Entropy adaptation uses unlabeled test features."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch, torch.nn.functional as F

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, atomic_write_json, log

task = sys.argv[1]; STEPS = int(sys.argv[2]); LR = float(sys.argv[3])
seeds = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["13", "37", "73"])]
scheme = {"emodb": "frozen", "casia": "random"}[task]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")

man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
feature_file = "phi_layers_all16.npz" if task == "casia" else "phi.npz"
bank = np.load(PROJECT_ROOT / "artifacts" / task / "preprocess" / feature_file, allow_pickle=False)
np.testing.assert_array_equal(bank["ids"], man.utterance_id)

if task == "casia":
    LAYERS = [4, 8, 16, 24]
    phi = np.concatenate([bank[f"layer{i}"] for i in LAYERS], 1).astype(np.float32)
    blocks = [(i * 2560, 2560) for i in range(len(LAYERS))]
    EPOCHS = 500
else:
    phi = bank["phi"].astype(np.float32); blocks = [(0, 128), (128, 128)]; EPOCHS = 250
spk = man.raw_speaker_id.to_numpy(); sp = man.split.to_numpy()
if scheme == "random":
    rs = pd.read_csv(PROJECT_ROOT / "manifests/casia_random_split.csv")
    sp = man.utterance_id.map(dict(zip(rs.utterance_id, rs.split_random))).to_numpy()
class_order = D.load_configs()["protocol"]["tasks"][task]["class_order"]
y = np.array([class_order.index(c)
              for c in man.canonical_label]); K = len(np.unique(y))
if task == "casia":
    mu_g, sd_g = phi[sp == "train"].mean(0), phi[sp == "train"].std(0)
    sd_g = np.where(sd_g <= 1e-12, 1.0, sd_g)
    pn = phi.copy()
    for s in np.unique(spk):
        m = (spk == s) & (sp != "test")
        if m.sum() >= 20:
            mu_s, sd_s = phi[m].mean(0), phi[m].std(0)
            sd_s = np.where(sd_s <= 1e-12, 1.0, sd_s)
            pn[spk == s] = (phi[spk == s] - mu_s) / sd_s
    phi = pn
train_all = (sp == "train") | (sp == "val")
te_idx = np.flatnonzero(sp == "test")
spk_te = spk[te_idx]
log(f"transductive_tta {task}: steps={STEPS} lr={LR} test speakers={sorted(set(spk_te))}")

rows, probs_raw, probs_tt = [], [], []
for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    d = A.prepare(task, scheme, SPEC, {}, phi_override=phi, phi_blocks=blocks)
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
    yt = torch.as_tensor(y, dtype=torch.long)
    tr = torch.as_tensor(train_all, dtype=torch.bool)
    head = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
    head.set_refs(d["refs"]); head.freeze_all(1.0)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    so = StabilityObjective(y[train_all], spk[train_all], K, min_cell=3)
    for ep in range(1, EPOCHS + 1):
        head.train()
        Xa = [x + 0.05 * torch.randn_like(x) for x in xs]
        logits, t = head(Xa, return_parts=True)
        loss = balanced_ce(logits[tr], yt[tr], K)
        if ep >= 11:
            w = SPEC["lambda_stab"] * min(1.0, (ep - 11) / 19)
            sl, _ = so(t[tr])
            if sl is not None: loss = loss + w * sl
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    head.eval()
    with torch.no_grad():
        lo, _ = head(xs, return_parts=True)
        raw = torch.softmax(lo, -1).numpy()
    probs_raw.append(raw[te_idx])
    u_raw = _uar(y[te_idx], raw[te_idx].argmax(1), K)
    # ---- entropy adaptation per test speaker, no labels used ----
    adapted = raw[te_idx].copy()   # test rows only (idx into the 127-row test matrix)
    for s in np.unique(spk_te):
        rows_s = np.flatnonzero(spk_te == s)   # positions INSIDE the test matrix
        head_adapt = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
        head_adapt.set_refs(d["refs"])          # refs is a plain list; load_state_dict does not carry it
        head_adapt.load_state_dict(head.state_dict())
        head_adapt.a_fixed = head.a_fixed.clone()
        head_adapt.gate_frozen = True
        p2 = [p for p in head_adapt.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(p2, lr=LR)
        Xs = [x[te_idx[rows_s]] for x in xs]   # global utterance indices for the forward pass
        n_cls0 = None
        for step in range(STEPS):
            head_adapt.train()
            lo_s, _ = head_adapt(Xs, return_parts=True)
            logp = torch.log_softmax(lo_s, -1)
            ent = -(logp.exp() * logp).sum(1).mean()
            opt2.zero_grad(set_to_none=True); ent.backward()
            torch.nn.utils.clip_grad_norm_(p2, 1.0)
            opt2.step()
        head_adapt.eval()
        with torch.no_grad():
            lo_a, _ = head_adapt(Xs, return_parts=True)
            p_new = torch.softmax(lo_a, -1).numpy()
        # collapse guard: reject if the adapted predictions lose any class present before
        before = set(np.unique(adapted[rows_s].argmax(1)))
        after = set(np.unique(p_new.argmax(1)))
        if not before.issubset(after):
            log(f"    speaker {s}: adaptation rejected (class collapse)")
        else:
            adapted[rows_s] = p_new
    probs_tt.append(adapted)
    u_tt = _uar(y[te_idx], adapted.argmax(1), K)
    rows.append({"task": task, "seed": seed, "steps": STEPS, "lr": LR,
                 "test_uar_raw": u_raw, "test_uar_tta": u_tt})
    log(f"  s{seed}: raw {u_raw:.4f} -> entropy-adapted {u_tt:.4f}")
R = np.mean(probs_raw, 0); T = np.mean(probs_tt, 0)
uR = _uar(y[te_idx], R.argmax(1), K); uT = _uar(y[te_idx], T.argmax(1), K)
log(f"  ENSEMBLE raw {uR:.4f} -> adapted {uT:.4f}")
df = pd.DataFrame(rows); df.to_csv(PROJECT_ROOT / f"results/transductive_tta_{task}.csv", index=False)
np.savez_compressed(PROJECT_ROOT / f"predictions/tta_{task}.npz", y=y[te_idx], raw=R, adapted=T,
                    **{f"raw_s{s}": p for s, p in zip(seeds, probs_raw)},
                    **{f"tt_s{s}": p for s, p in zip(seeds, probs_tt)})
print(df.round(4).to_string(index=False))
