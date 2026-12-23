"""Refit the paper's fixed three-member ensembles, saving test probabilities and contributions."""
import argparse
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.model import StabilityObjective
from csag.train import _macro_f1, _uar, balanced_ce
from csag.util import PROJECT_ROOT, atomic_write_json, log

from csag.util import SOURCE
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["emodb", "casia"])
parser.add_argument("--six-layer", action="store_true", help="separate CASIA diagnostic only")
args = parser.parse_args()
task = args.task
if args.six_layer and task != "casia":
    parser.error("--six-layer is only defined for CASIA")
config = json.loads((SOURCE / "configs/refit.json").read_text())
seeds = config["seeds"]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")
EPOCHS = int(config[task]["epochs"])
NAME = "L6_8_10_12_14_16" if args.six_layer else config[task]["layer_set"]
SETS = {"L8_16_24": [8, 16, 24], "L4_8_16_24": [4, 8, 16, 24],
        "L6_8_10_12_14_16": [6, 8, 10, 12, 14, 16], "L8_12_16_20_24": [8, 12, 16, 20, 24],
        "D2": None}
L = SETS[NAME]
log(f"{task}: fixed layer set {NAME} and budget {EPOCHS} epochs")

man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
if L is None:
    z = np.load(PROJECT_ROOT / f"artifacts/{task}/preprocess/phi.npz", allow_pickle=False)
    phi = z["phi"].astype(np.float32); blocks = [(0, 128), (128, 128)]
else:
    z = np.load(PROJECT_ROOT / f"artifacts/{task}/preprocess/phi_layers_all16.npz", allow_pickle=False)
    phi = np.concatenate([z[f"layer{i}"] for i in L], 1).astype(np.float32)
    blocks = [(i * 2560, 2560) for i in range(len(L))]
assert [str(x) for x in z["ids"]] == list(man.utterance_id)
spk = man.raw_speaker_id.to_numpy(); sp = man.split.to_numpy()
if task == "casia":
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

d = A.prepare(task, "random" if task == "casia" else "frozen", SPEC, {},
              phi_override=phi, phi_blocks=blocks)
xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
yt = torch.as_tensor(y, dtype=torch.long)
tix = (sp == "train") | (sp == "val")          # full train+val refit
trm = torch.as_tensor(tix, dtype=torch.bool)
te = torch.as_tensor(sp == "test", dtype=torch.bool)
tag = f"valselect_refit_{task}" + (f"_{NAME}" if args.six_layer else "")
np.testing.assert_array_equal(y, d["y"])
np.testing.assert_array_equal(sp, d["split"])
np.testing.assert_array_equal(np.sort(np.concatenate(d["groups"])), np.arange(phi.shape[1]))
print("Group widths", [len(g) for g in d["groups"]])
probs, rows = [], []
parts = {"ids": np.array(man.utterance_id[sp == "test"].tolist()),
         **{f"group{g}": v for g,v in enumerate(d["groups"])}}

for seed in seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    head = A.AblationHead([x.shape[1] for x in xs], K, SPEC)
    head.set_refs(d["refs"]); head.freeze_all(1.0)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
    so = StabilityObjective(y[tix], spk[tix], K, min_cell=3)
    for ep in range(1, EPOCHS + 1):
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
    head.eval()
    with torch.no_grad():
        lo, terms = head(xs, return_parts=True)
        torch.testing.assert_close(lo, head.b + terms.sum(1))
        parts[f"terms{seed}"] = terms[te].numpy()
        parts[f"bias{seed}"] = head.b.detach().numpy()
        parts[f"logits{seed}"] = lo[te].numpy()
    pr = torch.softmax(lo, -1)[te].numpy()
    probs.append(pr)
    u = _uar(y[sp == "test"], pr.argmax(1), K)
    rows.append({"task": task, "seed": seed, "layer_set": NAME, "epochs": EPOCHS, "test_uar": u})
    log(f"  s{seed}: {u:.4f}")
np.savez_compressed(PROJECT_ROOT / f"predictions/{tag}_parts.npz", **parts)
P = np.mean(probs, 0)
u = _uar(y[sp == "test"], P.argmax(1), K); f1 = _macro_f1(y[sp == "test"], P.argmax(1), K)
log(f"  ENSEMBLE {u:.4f} F1 {f1:.4f}")
np.savez_compressed(PROJECT_ROOT / f"predictions/{tag}.npz", y=y[sp == "test"],
                    **{f"s{s}": p for s, p in zip(seeds, probs)})
pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/{tag}.csv", index=False)
atomic_write_json(PROJECT_ROOT / f"results/{tag}.json",
                  {"task": task, "layer_set": NAME, "epochs": EPOCHS,
                   "ensemble_test_uar": float(u), "ensemble_test_macro_f1": float(f1),
                   "per_seed": [r["test_uar"] for r in rows],
                   "note": "Fixed representation and budget; fit on train + validation. Test is for scoring."})
