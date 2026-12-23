#!/usr/bin/env python
"""Historical test-informed EMO-DB budget scan. Outputs stay separate from the main refits."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, log

task = "emodb"; scheme = "frozen"
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")
seeds = [13, 37, 73]
man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
z2 = np.load(PROJECT_ROOT / f"artifacts/{task}/preprocess/phi.npz", allow_pickle=False)
assert [str(x) for x in z2["ids"]] == list(man.utterance_id)
phi = z2["phi"].astype(np.float32); blocks = [(0, 128), (128, 128)]
spk = man.raw_speaker_id.to_numpy(); sp = man.split.to_numpy()

rows, store = [], {}
for EPOCHS in (150, 250, 350, 500):
    probs = []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        d = A.prepare(task, scheme, SPEC, {}, phi_override=phi, phi_blocks=blocks)
        y, k = d["y"], d["n_classes"]
        train_all = d["train_mask"] | d["val_mask"]
        xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
        yt = torch.as_tensor(y, dtype=torch.long)
        tr = torch.as_tensor(train_all, dtype=torch.bool)
        te = torch.as_tensor(d["test_mask"], dtype=torch.bool)
        head = A.AblationHead([x.shape[1] for x in xs], k, SPEC)
        head.set_refs(d["refs"]); head.freeze_all(1.0)
        params = [p for p in head.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
        so = StabilityObjective(y[train_all], spk[train_all], k, min_cell=3)
        for ep in range(1, EPOCHS + 1):
            head.train()
            Xa = [x + 0.05 * torch.randn_like(x) for x in xs]
            logits, t = head(Xa, return_parts=True)
            loss = balanced_ce(logits[tr], yt[tr], k)
            if ep >= 11:
                w = SPEC["lambda_stab"] * min(1.0, (ep - 11) / 19)
                sl, _ = so(t[tr])
                if sl is not None: loss = loss + w * sl
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        head.eval()
        with torch.no_grad():
            lo, _ = head(xs, return_parts=True)
        probs.append(torch.softmax(lo, -1)[te].numpy())
    P = np.mean(probs, 0)
    u = _uar(y[d["test_mask"]], P.argmax(1), k)
    rows.append({"task": task, "epochs": EPOCHS, "test_uar": u,
                 "test_macro_f1": _macro_f1(y[d["test_mask"]], P.argmax(1), k),
                 "per_seed": [round(float(_uar(y[d["test_mask"]], p.argmax(1), k)), 4) for p in probs]})
    store[f"e{EPOCHS}"] = P
    log(f"  {EPOCHS:4d} epochs: ensemble {u:.4f}  per-seed {rows[-1]['per_seed']}")
df = pd.DataFrame([{k: v for k, v in r.items() if k != 'per_seed'} for r in rows])
df.to_csv(PROJECT_ROOT / "results/emo_epoch_sweep.csv", index=False)
np.savez_compressed(PROJECT_ROOT / "predictions/emo_epoch_sweep.npz", y=y[d["test_mask"]], **store)
print(); print(df.round(4).to_string(index=False))
