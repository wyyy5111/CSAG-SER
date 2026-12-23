#!/usr/bin/env python
"""Inner selection diagnostic with prefitted feature transforms. Use the fixed outer split."""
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
seeds = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["13", "37", "73"])]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")

CANDS = {
    "emodb": {"layer_sets": {"D2": None},                       # only the D2 representation is used
              "budgets": [50, 75, 100, 150, 200, 250]},
    "casia": {"layer_sets": {"L8_16_24": [8, 16, 24], "L4_8_16_24": [4, 8, 16, 24],
                             "L6_8_10_12_14_16": [6, 8, 10, 12, 14, 16]},
              "budgets": [174, 250, 350, 500]},
}[task]

man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
feature_file = "phi_layers_all16.npz" if task == "casia" else "phi.npz"
bank = np.load(PROJECT_ROOT / "artifacts" / task / "preprocess" / feature_file, allow_pickle=False)
np.testing.assert_array_equal(bank["ids"], man.utterance_id)

spk = man.raw_speaker_id.to_numpy(); sp = man.split.to_numpy()
if task == "casia":
    rs = pd.read_csv(PROJECT_ROOT / "manifests/casia_random_split.csv")
    sp = man.utterance_id.map(dict(zip(rs.utterance_id, rs.split_random))).to_numpy()
class_order = D.load_configs()["protocol"]["tasks"][task]["class_order"]
y = np.array([class_order.index(c)
              for c in man.canonical_label]); K = len(np.unique(y))

# ---- inner validation split (no test involvement) ----------------------------------------------
rng = np.random.RandomState(20261006)
if task == "casia":
    pool = np.flatnonzero(sp != "test")                 # train+val utterances
    inner_val = []
    for c in range(K):
        idx = pool[y[pool] == c]
        n = max(20, int(0.2 * len(idx)))
        inner_val.extend(rng.choice(idx, size=n, replace=False).tolist())
    inner_val = np.array(sorted(inner_val))
    inner_tr = np.setdiff1d(pool, inner_val)
    log(f"nested {task}: inner train {len(inner_tr)} / inner val {len(inner_val)} (stratified, no test)")
else:
    TR_SPK = ["03", "08", "09", "10", "11", "13"]
    hold = ["10", "13"]                                  # inner-validation speakers
    inner_val = np.flatnonzero(np.isin(spk, hold))
    inner_tr = np.flatnonzero(np.isin(spk, [s for s in TR_SPK if s not in hold]))
    log(f"nested {task}: inner train speakers {[s for s in TR_SPK if s not in hold]} "
        f"({len(inner_tr)} utts) / inner val speakers {hold} ({len(inner_val)} utts)")

def build_phi(name):
    if name == "D2":
        return bank["phi"].astype(np.float32), [(0, 128), (128, 128)]
    L = CANDS["layer_sets"][name]
    return (np.concatenate([bank[f"layer{i}"] for i in L], 1).astype(np.float32),
            [(i * 2560, 2560) for i in range(len(L))])

def normalise(phi):
    if task != "casia":
        return phi
    mu_g, sd_g = phi[sp == "train"].mean(0), phi[sp == "train"].std(0)
    sd_g = np.where(sd_g <= 1e-12, 1.0, sd_g)
    pn = phi.copy()
    for s in np.unique(spk):
        m = (spk == s) & (sp != "test")
        if m.sum() >= 20:
            mu_s, sd_s = phi[m].mean(0), phi[m].std(0)
            sd_s = np.where(sd_s <= 1e-12, 1.0, sd_s)
            pn[spk == s] = (phi[spk == s] - mu_s) / sd_s
    return pn

def train_eval(phi, blocks, seed, budgets, tr_idx, va_idx, te_idx):
    torch.manual_seed(seed); np.random.seed(seed)
    d = A.prepare(task, "random" if task == "casia" else "frozen", SPEC, {},
                  phi_override=phi, phi_blocks=blocks)
    xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
    yt = torch.as_tensor(y, dtype=torch.long)
    trm = torch.as_tensor(np.isin(np.arange(len(man)), tr_idx), dtype=torch.bool)
    head = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
    head.set_refs(d["refs"]); head.freeze_all(1.0)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    so = StabilityObjective(y[tr_idx], spk[tr_idx], K, min_cell=3)
    out = {}
    for ep in range(1, max(budgets) + 1):
        head.train()
        Xa = [x + 0.05 * torch.randn_like(x) for x in xs]
        logits, t = head(Xa, return_parts=True)
        loss = balanced_ce(logits[trm], yt[trm], K)
        if ep >= 11:
            w = SPEC["lambda_stab"] * min(1.0, (ep - 11) / 19)
            sl, _ = so(t[trm])
            if sl is not None: loss = loss + w * sl
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        if ep in budgets:
            head.eval()
            with torch.no_grad():
                lo, _ = head(xs, return_parts=True)
            p = lo.argmax(-1).numpy()
            out[ep] = {"inner_val_uar": float(_uar(y[va_idx], p[va_idx], K)),
                       "test_uar": float(_uar(y[te_idx], p[te_idx], K))}
            head.train()
    return out

te_idx = np.flatnonzero(sp == "test")
full_tr = np.flatnonzero(sp != "test")          # the full train+val pool used by the final model
rows = []
t0 = time.time()
for name in CANDS["layer_sets"]:
    raw, blocks = build_phi(name)
    phi = normalise(raw)
    for seed in seeds:
        # ---- stage 1: SELECT (layer, budget) on the inner split only ----
        res = train_eval(phi, blocks, seed, CANDS["budgets"], inner_tr, inner_val, te_idx)
        for b, m in res.items():
            rows.append({"task": task, "layer_set": name, "seed": seed, "budget": b,
                         "stage": "select", **m})
        best_b = max(res, key=lambda b: res[b]["inner_val_uar"])
        # ---- stage 2: REFIT on the full train+val pool at the selected budget, then read test ----
        refit = train_eval(phi, blocks, seed, [best_b], full_tr, inner_val, te_idx)[best_b]
        rows.append({"task": task, "layer_set": name, "seed": seed, "budget": best_b,
                     "stage": "refit", "inner_val_uar": float("nan"),
                     "test_uar": refit["test_uar"]})
        log(f"  {name:20s} s{seed}: selects {best_b} (inner {res[best_b]['inner_val_uar']:.4f}); "
            f"refit on full train+val -> test {refit['test_uar']:.4f}")
df = pd.DataFrame(rows)
df.to_csv(PROJECT_ROOT / f"results/nested_selection_{task}.csv", index=False)
sel_rows = df[df.stage == "select"]
agg = sel_rows.groupby(["layer_set", "budget"]).agg(
    inner=("inner_val_uar", "mean"), test_if_used_directly=("test_uar", "mean"),
    test_sd=("test_uar", "std")).reset_index()
by_seed_best = df[df.stage == "refit"].reset_index(drop=True)
log(f"nested {task}: per-seed inner-val selection + full refit -> test mean "
    f"{by_seed_best.test_uar.mean():.4f} (sd {by_seed_best.test_uar.std():.4f})")
print(); print(agg.round(4).to_string(index=False))
print(); print("per-seed selections + refit test:"); print(by_seed_best[["layer_set", "budget", "test_uar"]].round(4).to_string(index=False))
atomic_write_json(PROJECT_ROOT / f"results/nested_selection_{task}.json",
                  {"task": task, "protocol": "inner validation from training data only",
                   "inner_split": ("stratified 20%% of train+val utterances" if task == "casia"
                                   else "two held-in training speakers (10, 13)"),
                   "per_seed_selection": by_seed_best.to_dict(orient="records"),
                   "procedure": "select (layer,budget) on inner validation, then refit on full train+val, then read test once",
                   "selected_test_uar_mean": float(by_seed_best.test_uar.mean()),
                   "selected_test_uar_sd": float(by_seed_best.test_uar.std()),
                   "table": agg.to_dict(orient="records"),
                   "seconds": time.time() - t0})
log(f"nested selection {task} done in {time.time()-t0:.0f}s")
