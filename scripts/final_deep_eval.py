#!/usr/bin/env python
"""Final evaluation of the ablation-selected architecture. ONE Test pass.

Selected architecture (by mean Val UAR over 3 seeds, both protocols):
    group-additive head, 3 concept-merged groups {G1} | {G2+G5} | {G3+G4},
    per-branch L2 alignment, tanh group nonlinearity, dropout 0.30,
    feature noise augmentation (sigma 0.05), class-conditional stability lambda 0.05.

Comparison rows trained with the SAME loop and seeds:
  * no_stability  : identical minus the stability term (mechanism ablation)
  * concept5_hard3: the original design (5 concept groups, hard top-3 gate)
  * free_mlp      : unconstrained MLP reference on the same features
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch
from csag import ablation as A
from csag.model import class_conditioned_difference
from csag.train import _uar, _macro_f1
from csag.util import PROJECT_ROOT, atomic_write_json, log

WINNER = dict(A.BASELINE, grouping="concept3", gate="free5", dropout=0.30, augment="noise0.05")
ROWS = {
    "FINAL3":        WINNER,
    "FINAL3_NO_STAB": dict(WINNER, lambda_stab=0.0),
    "ORIGINAL5_HARD3": dict(A.BASELINE),
    "FREE_MLP":      dict(A.BASELINE, head="free_mlp"),
}
cache = {}
pred_rows, met_rows, contr_rows = [], [], []

def forward_all(head, xs, mask):
    head.eval()
    with torch.no_grad():
        return head(xs, return_parts=True)

if len(sys.argv) != 2 or sys.argv[1] not in ("emodb", "casia"):
    raise SystemExit("Usage: python scripts/final_deep_eval.py emodb|casia")
for task, scheme in [(sys.argv[1], {"emodb": "frozen", "casia": "random"}[sys.argv[1]])]:
    for name, spec in ROWS.items():
        for seed in (13, 37, 73):
            torch.manual_seed(seed); np.random.seed(seed)
            d = A.prepare(task, scheme, spec, cache)
            xs = [torch.as_tensor(x, dtype=torch.float32) for x in d["xs"]]
            y, k = d["y"], d["n_classes"]
            yt = torch.as_tensor(y, dtype=torch.long)
            tr = torch.as_tensor(d["train_mask"], dtype=torch.bool)
            from csag.model import StabilityObjective
            from csag.train import balanced_ce
            head = A.AblationHead([x.shape[1] for x in xs], k, spec)
            head.set_refs(d["refs"])
            if spec["head"] == "group_additive":
                (head.freeze_all(1.0) if spec["gate"] == "free5" else head.project_gates_())
            stab_on = spec["lambda_stab"] > 0 and spec["head"] == "group_additive"
            gate_on = spec["gate"] == "hard3" and spec["head"] == "group_additive"
            params = [p for p in head.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=spec["weight_decay"])
            so = StabilityObjective(y[d["train_mask"]], d["speakers"][d["train_mask"]], k, min_cell=3) if stab_on else None
            best = {"u": -1, "f": -1, "ep": -1, "st": None, "gf": None, "af": None}; bad = 0
            for ep in range(1, 251):
                head.train()
                if spec["augment"] != "none":
                    Xa = [(x + 0.05 * torch.randn_like(x)) if spec["augment"] == "noise0.05"
                          else x * (torch.rand_like(x) > 0.1).float() for x in xs]
                    logits, t = head(Xa, return_parts=True)
                else:
                    logits, t = head(xs, return_parts=True)
                loss = balanced_ce(logits[tr], yt[tr], k)
                if stab_on and so is not None and ep >= 11:
                    w = spec["lambda_stab"] * min(1.0, (ep - 11) / 19)
                    sl, _ = so(t[tr])
                    if sl is not None: loss = loss + w * sl
                if gate_on and not head.gate_frozen:
                    a = head.gates(); loss = loss + spec["lambda_gate"] * (a * (1 - a)).sum()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
                if gate_on and not head.gate_frozen: head.project_gates_()
                head.eval()
                with torch.no_grad(): lv, _ = head(xs, return_parts=True)
                pv = lv[torch.as_tensor(d["val_mask"])].argmax(-1).numpy()
                u = _uar(y[d["val_mask"]], pv, k); f = _macro_f1(y[d["val_mask"]], pv, k)
                sel = (ep >= 80) if (gate_on and not head.gate_frozen) else True
                if (u > best["u"] + 1e-12 or (abs(u - best["u"]) <= 1e-12 and f > best["f"])) and sel:
                    best = {"u": u, "f": f, "ep": ep, "st": {kk: v.detach().clone() for kk, v in head.state_dict().items()},
                            "gf": bool(head.gate_frozen), "af": head.a_fixed.detach().clone()}; bad = 0
                else: bad += 1
                if ep == 40 and gate_on and not head.gate_frozen:
                    head.harden_(3)
                    opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=spec["weight_decay"])
                if ep >= 80 and bad >= 30: break
            head.load_state_dict(best["st"])
            if spec["head"] == "group_additive":
                head.a_fixed = best["af"]; head.gate_frozen = bool(best["gf"])
            head.eval()
            with torch.no_grad(): lo, to = head(xs, return_parts=True)
            te = d["test_mask"]
            pred = lo[torch.as_tensor(te)].argmax(-1).numpy()
            yte = y[te]
            met_rows.append({"task": task, "split_scheme": scheme, "variant": name, "seed": seed,
                             "val_uar": best["u"], "test_uar": _uar(yte, pred, k),
                             "test_macro_f1": _macro_f1(yte, pred, k), "best_epoch": best["ep"]})
            ids = d["df"].utterance_id.to_numpy()[te]
            spk = d["speakers"][te]
            if to is not None:
                tt = to[torch.as_tensor(te)].numpy()
                cd = class_conditioned_difference(tt, yte, spk, k)
                contr_rows.append({"task": task, "variant": name, "seed": seed,
                                   "class_conditioned_mean": cd["mean"],
                                   "low_evidence_frac": cd["low_evidence_frac"], "median_E": cd["median_E"],
                                   "n_classes_used": cd["n_classes_used"]})
                for i in range(len(ids)):
                    pred_rows.append({"dataset": task, "split_scheme": scheme, "utterance": ids[i],
                                      "speaker": spk[i], "true_label": int(yte[i]),
                                      "prediction": int(pred[i]), "seed": seed, "variant": name,
                                      "group_contributions": json.dumps(np.round(tt[i], 6).tolist())})
            log(f"{name:16s} {task:6s} s{seed}: val {best['u']:.4f} test "
                f"{_uar(yte, pred, k):.4f}/{_macro_f1(yte, pred, k):.4f}")
            del head

m = pd.DataFrame(met_rows)
m.to_csv(PROJECT_ROOT / "results" / f"final3_metrics_all_{task}.csv", index=False)
if pred_rows: pd.DataFrame(pred_rows).to_parquet(PROJECT_ROOT / "predictions" / f"pooled_{task}.parquet", index=False)
if contr_rows: pd.DataFrame(contr_rows).to_csv(PROJECT_ROOT / "results" / f"final3_contribution_summary_{task}.csv", index=False)
agg = m.groupby(["split_scheme", "task", "variant"]).agg(
    val_uar=("val_uar", "mean"), test_uar=("test_uar", "mean"), test_uar_sd=("test_uar", "std"),
    test_f1=("test_macro_f1", "mean"), test_f1_sd=("test_macro_f1", "std")).reset_index()
agg.to_csv(PROJECT_ROOT / "results" / f"final3_metrics_aggregated_{task}.csv", index=False)
print(); print(agg.round(4).to_string(index=False))
