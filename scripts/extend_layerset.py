#!/usr/bin/env python
"""Historical seed extension. This separate diagnostic uses a 500-epoch CASIA budget."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, log

task = sys.argv[1]; LAYERS = [int(x) for x in sys.argv[2].split(",")]
seeds = [int(x) for x in sys.argv[3].split(",")]
scheme = {"emodb": "frozen", "casia": "random"}[task]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")
import os
EPOCHS = int(os.environ.get("XL_EPOCHS", 500 if task == "casia" else 250))

man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
feature_file = "phi_layers_all16.npz" if task == "casia" else "phi.npz"
bank = np.load(PROJECT_ROOT / "artifacts" / task / "preprocess" / feature_file, allow_pickle=False)
np.testing.assert_array_equal(bank["ids"], man.utterance_id)

if task == "casia":
    phi = np.concatenate([bank[f"layer{i}"] for i in LAYERS], 1).astype(np.float32)
    blocks = [(i * 2560, 2560) for i in range(len(LAYERS))]
else:
    phi = bank["phi"].astype(np.float32)
    blocks = [(0, 128), (128, 128)]
spk = man.raw_speaker_id.to_numpy()
sp = man.split.to_numpy()
if scheme == "random":
    rs = pd.read_csv(PROJECT_ROOT / "manifests/casia_random_split.csv")
    sp = man.utterance_id.map(dict(zip(rs.utterance_id, rs.split_random))).to_numpy()
if task == "casia":
    mu_g, sd_g = phi[sp == "train"].mean(0), phi[sp == "train"].std(0)
    sd_g = np.where(sd_g <= 1e-12, 1.0, sd_g)
    pn = phi.copy()
    for s in np.unique(spk):
        m = (spk == s) & (sp != "test")
        if m.sum() >= 20:
            mu_s, sd_s = phi[m].mean(0), phi[m].std(0)
            sd_s = np.where(sd_s <= 1e-12, 1.0, sd_s)
            sel = spk == s
            pn[sel] = (phi[sel] - mu_s) / sd_s
    phi = pn

probs, rows = [], []
t0 = time.time()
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
            if sl is not None:
                loss = loss + w * sl
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    head.eval()
    with torch.no_grad():
        lo, _ = head(xs, return_parts=True)
    pr = torch.softmax(lo, -1)[te].numpy()
    probs.append(pr)
    u = _uar(y[d["test_mask"]], pr.argmax(1), k)
    rows.append({"task": task, "layers": "+".join(map(str, LAYERS)), "seed": seed,
                 "test_uar": u, "test_macro_f1": _macro_f1(y[d["test_mask"]], pr.argmax(1), k)})
    log(f"  s{seed}: test {u:.4f}")
tag = f"{task}_L{'_'.join(map(str,LAYERS))}_e{EPOCHS}_{'_'.join(map(str,seeds))}"
np.savez_compressed(PROJECT_ROOT / f"predictions/layerset_{tag}.npz",
                    y=y[d["test_mask"]], **{f"s{s}": p for s, p in zip(seeds, probs)})
pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/layerset_{tag}.csv", index=False)
log(f"done in {time.time()-t0:.0f}s")
