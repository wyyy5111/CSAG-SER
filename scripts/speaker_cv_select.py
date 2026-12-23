#!/usr/bin/env python
"""Representation diagnostic on two disjoint groups of EMO-DB training speakers."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch

from csag import ablation as A
from csag import data as D
from csag.train import _macro_f1, _uar
from csag.util import PROJECT_ROOT, atomic_write_json, log

task = "emodb"
seeds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["13", "37", "73"])]
SPEC = dict(A.BASELINE, gate="free5", dropout=0.30, augment="noise0.05", grouping="concept3")
man = D.load_manifest(); man = man[man.dataset_id == task].sort_values("utterance_id").reset_index(drop=True)
z2 = np.load(PROJECT_ROOT / "artifacts/emodb/preprocess/phi.npz", allow_pickle=False)
z16 = np.load(PROJECT_ROOT / "artifacts/emodb/preprocess/phi_layers_all16.npz", allow_pickle=False)
assert [str(x) for x in z2["ids"]] == list(man.utterance_id)
train_spk = ["03", "08", "09", "10", "11", "13"]
foldA, foldB = train_spk[:3], train_spk[3:]
CAND = {
    "D2_lastlayer_dual": (z2["phi"].astype(np.float32), [(0, 128), (128, 128)]),
    "L12_L14_midlayer": (np.concatenate([z16["layer12"], z16["layer14"]], 1).astype(np.float32),
                         [(0, 2560), (2560, 2560)]),
    "L8_L16_L24_midlayer": (np.concatenate([z16[f"layer{i}"] for i in (8, 16, 24)], 1).astype(np.float32),
                            [(i * 2560, 2560) for i in range(3)]),
}
ac = D.assemble(task)
rows = []
t0 = time.time()
for name, (phi, blocks) in CAND.items():
    for direction, (tr_spk, va_spk) in (("A->B", (foldA, foldB)), ("B->A", (foldB, foldA))):
        cache = {}
        d = A.prepare(task, "frozen", SPEC, cache, phi_override=phi, phi_blocks=blocks)
        # rebuild masks: train = tr_spk, val = va_spk (both inside the official training speakers)
        spk = man.raw_speaker_id.to_numpy()
        tr = np.isin(spk, tr_spk); va = np.isin(spk, va_spk)
        for s in seeds:
            torch.manual_seed(s); np.random.seed(s)
            xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
            y, k = d["y"], d["n_classes"]
            yt = torch.as_tensor(y, dtype=torch.long)
            trt = torch.as_tensor(tr, dtype=torch.bool); vat = torch.as_tensor(va, dtype=torch.bool)
            head = A.AblationHead([x.shape[1] for x in xs], k, SPEC)
            head.set_refs(d["refs"]); head.freeze_all(1.0)
            params = [p for p in head.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=SPEC["lr"], weight_decay=SPEC["weight_decay"])
            from csag.model import StabilityObjective
            from csag.train import balanced_ce
            so = StabilityObjective(y[tr], spk[tr], k, min_cell=3)
            best = {"u": -1, "st": None, "ep": -1}; bad = 0
            for ep in range(1, 251):
                head.train()
                Xa = [x + 0.05 * torch.randn_like(x) for x in xs]
                logits, t = head(Xa, return_parts=True)
                loss = balanced_ce(logits[trt], yt[trt], k)
                if ep >= 11:
                    w = SPEC["lambda_stab"] * min(1.0, (ep - 11) / 19)
                    sl, _ = so(t[tr])
                    if sl is not None:
                        loss = loss + w * sl
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
                head.eval()
                with torch.no_grad():
                    lv, _ = head(xs, return_parts=True)
                u = _uar(y[va], lv[vat].argmax(-1).numpy(), k)
                if u > best["u"]:
                    best = {"u": u, "st": {kk: v.detach().clone() for kk, v in head.state_dict().items()}, "ep": ep}
                    bad = 0
                else:
                    bad += 1
                if ep >= 80 and bad >= 30:
                    break
            rows.append({"representation": name, "direction": direction, "seed": s,
                         "heldout_speakers": "-".join(va_spk), "uar": best["u"], "best_epoch": best["ep"]})
            log(f"  {name:22s} {direction} s{s}: held-out UAR {best['u']:.4f} (ep {best['ep']})")
df = pd.DataFrame(rows)
df.to_csv(PROJECT_ROOT / "results/speaker_cv_selection.csv", index=False)
agg = df.groupby("representation").agg(mean_uar=("uar", "mean"), sd=("uar", "std"),
                                       n=("uar", "size")).sort_values("mean_uar", ascending=False)
agg.to_csv(PROJECT_ROOT / "results/speaker_cv_selection_summary.csv")
print(); print(agg.round(4).to_string())
log(f"speaker CV done in {time.time()-t0:.0f}s")
