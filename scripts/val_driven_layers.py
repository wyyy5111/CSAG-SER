#!/usr/bin/env python
"""CASIA layer-set comparison at 500 epochs. All four speakers occur in all splits."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, atomic_write_json, log

seeds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["13", "37", "73"])]
SETS = {"L8_16_24": [8, 16, 24], "L4_8_16_24": [4, 8, 16, 24],
        "L6_8_10_12_14_16": [6, 8, 10, 12, 14, 16], "L8_12_16_20_24": [8, 12, 16, 20, 24]}
EPOCHS = 500
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")
man = D.load_manifest(); man = man[man.dataset_id == "casia"].sort_values("utterance_id").reset_index(drop=True)
z16 = np.load(PROJECT_ROOT / "artifacts/casia/preprocess/phi_layers_all16.npz", allow_pickle=False)
assert [str(x) for x in z16["ids"]] == list(man.utterance_id)
spk = man.raw_speaker_id.to_numpy()
rs = pd.read_csv(PROJECT_ROOT / "manifests/casia_random_split.csv")
sp = man.utterance_id.map(dict(zip(rs.utterance_id, rs.split_random))).to_numpy()
order = D.load_configs()["protocol"]["tasks"]["casia"]["class_order"]
y = np.array([order.index(c)
              for c in man.canonical_label]); K = 6
log(f"val_driven_layers: sets {list(SETS)} seeds {seeds} epochs {EPOCHS}")
rows = []
for name, L in SETS.items():
    phi = np.concatenate([z16[f"layer{i}"] for i in L], 1).astype(np.float32)
    blocks = [(i * 2560, 2560) for i in range(len(L))]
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
    # Score on validation utterances with shared speakers.
    d = A.prepare("casia", "random", SPEC, {}, phi_override=phi, phi_blocks=blocks)
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
    yt = torch.as_tensor(y, dtype=torch.long)
    tr = torch.as_tensor(sp == "train", dtype=torch.bool)
    te = torch.as_tensor(d["test_mask"], dtype=torch.bool)
    va_held = torch.as_tensor(sp == "val", dtype=torch.bool)   # held-out speaker (spk_03)
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        head = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
        head.set_refs(d["refs"]); head.freeze_all(1.0)
        params = [p for p in head.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
        tix = (sp == "train")
        so = StabilityObjective(y[tix], spk[tix], K, min_cell=3)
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
        p = lo.argmax(-1).numpy()
        rows.append({"set": name, "seed": seed, "protocol": "train_only_val_select",
                     "validation_uar": _uar(y[sp == "val"], p[va_held.numpy()], K),
                     "test_uar": _uar(y[sp == "test"], p[te.numpy()], K)})
    sub = pd.DataFrame([r for r in rows if r["set"] == name])
    log(f"  {name:20s} validation {sub.validation_uar.mean():.4f} | test {sub.test_uar.mean():.4f}")
df = pd.DataFrame(rows); df.to_csv(PROJECT_ROOT / "results/val_driven_layers.csv", index=False)
agg = df.groupby("set").agg(heldout=("validation_uar", "mean"), heldout_sd=("validation_uar", "std"),
                            test=("test_uar", "mean"), test_sd=("test_uar", "std")).reset_index()
print(); print(agg.round(4).to_string(index=False))
best = agg.loc[agg.heldout.idxmax()]
print(f"\nValidation choice: {best['set']} (test {best['test']:.4f})")
atomic_write_json(PROJECT_ROOT / "results/val_driven_layers.json",
                  {"by_validation": best["set"], "its_test": float(best["test"]),
                   "table": agg.to_dict(orient="records")})
