"""Five-group acoustic controls for Tables S3 and S7–S8. Always use speaker holdouts."""
from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag import acoustic_controls as C
from csag.train import run_training
from csag.util import PROJECT_ROOT as W, load_configs


def run(task, fused):
    cfg = load_configs()
    d = C.prepare(task, cfg=cfg)
    k = d["n_classes"] = cfg["protocol"]["tasks"][task]["n_classes"]
    phi = None
    if fused:
        with np.load(W / "artifacts" / task / "preprocess/phi.npz") as z:
            np.testing.assert_array_equal(z["ids"], d["df"].utterance_id)
            phi = z["phi"]
    rows = []
    for seed in cfg["protocol"]["seeds"]:
        g0 = chosen = None
        variants = ["FUS"] if fused else ["FULL", "G0", "FS"]
        if task == "emodb" and not fused:
            variants.extend(["NO_STAB", "NO_SPARSE"])
        for name in variants:
            settings = {"lambda_stab": 0.2 if name in ("FULL", "NO_SPARSE") else 0.0}
            if name == "FS":
                if g0 is None:
                    raise RuntimeError("G0 must run before FS")
                groups = C.fs_rank_groups(task, seed, cfg, g0)["selected_groups"]
                settings.update(fs_groups=groups, fs_hidden=64, fs_dropout=0.10)
            if name == "NO_STAB":
                if chosen is None:
                    raise RuntimeError("FULL must run before NO_STAB")
                settings["forced_groups"] = tuple(chosen)
            spec = C.make_spec(task, name, seed, "measured", cfg, k, settings)
            fit = run_training(spec, d, phi=phi)
            if name == "FULL":
                chosen = fit["gate_selection"]
            if name == "G0":
                g0 = dict(head=fit["head"], data=d)
            test = C.predict_split(fit["head"], d, name, "test", phi=phi)
            if test["t"] is not None:
                np.savez_compressed(W / f"predictions/terms_{task}_{name}_{seed}.npz",
                                    terms=test["t"], bias=fit["head"].b.detach().numpy(),
                                    y=d["y"][test["idx"]], speaker=d["speakers"][test["idx"]].astype(str))
            for i, pred in zip(test["idx"], test["pred"]):
                rows.append(dict(dataset=task, variant=name, seed=seed,
                                 utterance=d["df"].utterance_id.iloc[i], true_label=d["y"][i],
                                 speaker=d["speakers"][i], prediction=int(pred)))
    stem = "fusion" if fused else "measured"
    pd.DataFrame(rows).to_parquet(W / f"predictions/{stem}_{task}.parquet", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["emodb", "casia"])
    p.add_argument("--fusion", action="store_true")
    args = p.parse_args()
    run(args.task, args.fusion)
