"""Recompute recognition scores and conditional bootstrap intervals from the local refits."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("CSAG_WORK", SOURCE / "work")).expanduser().resolve()
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def scores(counts):
    matrix = np.asarray(counts, dtype=float)
    tp = matrix.diagonal()
    rows, cols = matrix.sum(1), matrix.sum(0)
    precision = np.divide(tp, cols, out=np.zeros_like(tp), where=cols > 0)
    recall = tp / rows
    return np.array([tp.sum()/matrix.sum(), precision.mean(), recall.mean(),
                     (2*tp/(rows+cols)).mean()])


def evaluate(task, reference):
    labels = reference["labels"]
    with (SOURCE / "data_splits/protocol.csv").open() as f:
        test = sorted((r for r in csv.DictReader(f) if r["dataset_id"] == task
                       and r["split_random"] == "test"), key=lambda r: r["utterance_id"])
    sp = np.array([r["speaker_id"] for r in test])
    base = WORK / "predictions" / f"valselect_refit_{task}"
    with np.load(str(base)+"_parts.npz") as parts:
        np.testing.assert_array_equal(parts["ids"], [r["utterance_id"] for r in test])
    with np.load(str(base)+".npz") as x:
        y = x["y"]
        np.testing.assert_array_equal(y, [labels.index(r["canonical_label"]) for r in test])
        probs = np.stack([x[f"s{s}"] for s in (13, 37, 73)])
    k = len(labels)
    if probs.shape != (3,len(y),k) or not np.isfinite(probs).all() or np.min(probs) < 0:
        raise ValueError("Invalid member probabilities")
    np.testing.assert_allclose(probs.sum(2), 1, rtol=0, atol=2e-6)
    def cm(a,b):
        return np.bincount(k*a+b,minlength=k*k).reshape(k,k)
    member = np.stack([scores(cm(y,p.argmax(1))) for p in probs])
    pred = probs.mean(0).argmax(1)
    matrix = cm(y,pred)
    strata = [np.flatnonzero((sp==s)&(y==c)) for s in np.unique(sp) for c in range(k)]
    rng = np.random.default_rng(20261006)
    draws = []
    for _ in range(2000):
        ix = np.concatenate([rng.choice(cell,len(cell),replace=True) for cell in strata if len(cell)])
        draws.append(scores(cm(y[ix],pred[ix])))
    return dict(order=METRICS, labels=labels, counts=matrix.tolist(), ensemble=scores(matrix).tolist(),
                member_scores=member.tolist(), member_mean=member.mean(0).tolist(),
                member_sd=member.std(0,ddof=1).tolist(), ci95=np.percentile(draws,[2.5,97.5],axis=0).tolist(),
                matches_reference_counts=bool(np.array_equal(matrix,reference["counts"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Score the two aggregate matrices only")
    args = parser.parse_args()
    refs = json.loads((SOURCE/"results/confusion.json").read_text())
    for task, ref in refs.items():
        if args.reference:
            values = scores(ref["counts"])
        else:
            report = evaluate(task, ref)
            values = report["ensemble"]
            (WORK/f"results/recognition_{task}.json").write_text(json.dumps(report, indent=2)+"\n")
            print(task, "matches archived ensemble counts:", report["matches_reference_counts"])
        print(task, " ".join(f"{name}={100*v:.2f}%" for name,v in zip(METRICS,values)))
