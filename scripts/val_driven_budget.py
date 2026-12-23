#!/usr/bin/env python
"""Compare budgets before refitting. The selection criterion is mean validation UAR."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, atomic_write_json, log

task = sys.argv[1]
BUDGETS = [int(x) for x in sys.argv[2].split(",")]
LAYERS = None if sys.argv[3] == "D2" else [int(x) for x in sys.argv[3].split(",")]
seeds = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["13", "37", "73"])]
scheme = {"emodb": "frozen", "casia": "random"}[task]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")

man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
feature_file = "phi_layers_all16.npz" if task == "casia" else "phi.npz"
bank = np.load(PROJECT_ROOT / "artifacts" / task / "preprocess" / feature_file, allow_pickle=False)
np.testing.assert_array_equal(bank["ids"], man.utterance_id)

if LAYERS is None:
    phi = bank["phi"].astype(np.float32); blocks = [(0, 128), (128, 128)]
else:
    phi = np.concatenate([bank[f"layer{i}"] for i in LAYERS], 1).astype(np.float32)
    blocks = [(i * 2560, 2560) for i in range(len(LAYERS))]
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
log(f"val_driven_budget {task}: budgets {BUDGETS}, train={int((sp=='train').sum())} "
    f"val={int((sp=='val').sum())} test={int((sp=='test').sum())}")

d = A.prepare(task, scheme, SPEC, {}, phi_override=phi, phi_blocks=blocks)
xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
yt = torch.as_tensor(y, dtype=torch.long)
tr = torch.as_tensor(sp == "train", dtype=torch.bool)
va = torch.as_tensor(sp == "val", dtype=torch.bool)
te = torch.as_tensor(sp == "test", dtype=torch.bool)
rows = []
for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    head = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
    head.set_refs(d["refs"]); head.freeze_all(1.0)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    so = StabilityObjective(y[sp == "train"], spk[sp == "train"], K, min_cell=3)
    maxep = max(BUDGETS)
    snap = {}
    for ep in range(1, maxep + 1):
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
        if ep in BUDGETS:
            head.eval()
            with torch.no_grad():
                lo, _ = head(xs, return_parts=True)
            p = lo.argmax(-1).numpy()
            snap[ep] = {"val_uar": _uar(y[sp == "val"], p[va.numpy()], K),
                        "test_uar": _uar(y[sp == "test"], p[te.numpy()], K),
                        "val_f1": _macro_f1(y[sp == "val"], p[va.numpy()], K)}
            head.train()
    for b, m in snap.items():
        rows.append({"task": task, "seed": seed, "budget": b, **m})
    log("  s%d: " % seed + "  ".join(f"ep{b}: val {m['val_uar']:.4f}/test {m['test_uar']:.4f}"
                                     for b, m in snap.items()))
df = pd.DataFrame(rows)
df.to_csv(PROJECT_ROOT / f"results/val_driven_budget_{task}.csv", index=False)
agg = df.groupby("budget").agg(val=("val_uar", "mean"), val_sd=("val_uar", "std"),
                               test=("test_uar", "mean"), test_sd=("test_uar", "std")).reset_index()
best_val = agg.loc[agg.val.idxmax(), "budget"]
print(); print(agg.round(4).to_string(index=False))
print(f"\nSelected budget: {int(best_val)}  (test {agg.loc[agg.val.idxmax(),'test']:.4f})")
atomic_write_json(PROJECT_ROOT / f"results/val_driven_budget_{task}.json",
                  {"budgets": BUDGETS, "val_selected": int(best_val),
                   "val_selected_test_uar": float(agg.loc[agg.val.idxmax(), 'test']),
                   "table": agg.to_dict(orient="records")})
