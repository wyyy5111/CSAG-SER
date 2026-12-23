#!/usr/bin/env python
"""Second round of architecture comparisons on the validation partitions."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag import ablation as A
from csag.util import PROJECT_ROOT, atomic_write_json
import pandas as pd, time

BASE3 = dict(A.BASELINE, grouping="concept3", gate="free5")

ROUND2 = [
    ("r2_concept3_base",            dict(grouping="concept3", gate="free5")),
    ("r2_kmeans3_base",             dict(grouping="kmeans3", gate="free5")),
    ("r2_equal3_base",              dict(grouping="equal3", gate="free5")),
    # component attribution on the concept3 architecture
    ("r2_no_stability",             dict(grouping="concept3", gate="free5", lambda_stab=0.0)),
    ("r2_stability_strong",         dict(grouping="concept3", gate="free5", lambda_stab=0.2)),
    ("r2_and_not_or_nonlinear",     dict(grouping="concept3", gate="free5", nonlinearity="identity")),
    ("r2_gelu",                     dict(grouping="concept3", gate="free5", nonlinearity="gelu")),
    ("r2_pergroup_linear",          dict(grouping="concept3", gate="free5", head="linear_per_group")),
    ("r2_dropout0_15",              dict(grouping="concept3", gate="free5", dropout=0.15)),
    ("r2_dropout0_30",              dict(grouping="concept3", gate="free5", dropout=0.30)),
    ("r2_hidden32",                 dict(grouping="concept3", gate="free5", hidden=32)),
    ("r2_hidden64",                 dict(grouping="concept3", gate="free5", hidden=64)),
    ("r2_augment_noise",            dict(grouping="concept3", gate="free5", augment="noise0.05")),
    ("r2_augment_drop",             dict(grouping="concept3", gate="free5", augment="drop0.1")),
    ("r2_align_std",                dict(grouping="concept3", gate="free5", align="std")),
    ("r2_align_none",               dict(grouping="concept3", gate="free5", align="none")),
    # 5-group variants that keep the sparse-gate mechanism meaningful
    ("r2_concept5_soft",            dict(grouping="concept5", gate="soft")),
    ("r2_concept5_free",            dict(grouping="concept5", gate="free5")),
    ("r2_kmeans5_soft",             dict(grouping="kmeans5", gate="soft")),
    ("r2_kmeans6_hard3",            dict(grouping="kmeans6", gate="hard3")),
    ("r2_kmeans8_hard3",            dict(grouping="kmeans8", gate="hard3")),
    # combination of the round-1 winners
    ("r2_concept3_gelu_noise",      dict(grouping="concept3", gate="free5", nonlinearity="gelu", augment="noise0.05")),
    ("r2_concept3_drop_noise",      dict(grouping="concept3", gate="free5", dropout=0.3, augment="noise0.05")),
]

t0 = time.time()
rows, cache = [], {}
for label, ov in ROUND2:
    spec = dict(A.BASELINE, **ov)
    for task, scheme in (("emodb", "frozen"), ("casia", "random")):
        for seed in (13, 37, 73):
            r = A.run_config(spec, seed, task, scheme, cache)
            r["config"] = label; r["round"] = 2
            r["spec"] = json.dumps(spec, sort_keys=True)
            rows.append(r)
    sub = pd.DataFrame([r for r in rows if r["config"] == label and r.get("ok")])
    if len(sub):
        print(f"{label:28s} EMO {sub[sub.task=='emodb'].val_uar.mean():.4f} "
              f"(sd {sub[sub.task=='emodb'].val_uar.std():.4f})  "
              f"CASIA {sub[sub.task=='casia'].val_uar.mean():.4f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(PROJECT_ROOT / "results" / "ablation_round2_runs.csv", index=False)
agg = (df[df.ok == True].groupby(["config", "task"])
       .agg(val_uar_mean=("val_uar", "mean"), val_uar_sd=("val_uar", "std"),
            val_f1=("val_macro_f1", "mean"), train_uar=("train_uar", "mean")).reset_index())
agg.to_csv(PROJECT_ROOT / "results" / "ablation_round2_summary.csv", index=False)
piv = agg.pivot(index="config", columns="task", values="val_uar_mean")
sdv = agg.pivot(index="config", columns="task", values="val_uar_sd")
piv["sd_emo"] = sdv["emodb"]; piv["sd_casia"] = sdv["casia"]
piv = piv.sort_values("emodb", ascending=False)
print(); print(piv.round(4).to_string())
piv.to_csv(PROJECT_ROOT / "results" / "ablation_round2_pivot.csv")
print(f"\ntotal {time.time()-t0:.0f}s")
