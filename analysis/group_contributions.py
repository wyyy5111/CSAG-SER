"""Explain each fitted head with a signed class contrast and verify additive reconstruction."""
from pathlib import Path
import os
import numpy as np
import csv

work = Path(os.environ.get("CSAG_WORK", Path(__file__).resolve().parents[1]/"work")).expanduser()
for task in ("emodb","casia"):
    stem = work / "predictions" / f"valselect_refit_{task}"
    with np.load(str(stem)+"_parts.npz") as parts, np.load(str(stem)+".npz") as predictions, \
         (work/f"results/margins_{task}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","seed","truth","winner","runner_up","bias","pitch","energy_rhythm",
                    "spectrum_voice_quality","margin"])
        for seed in (13,37,73):
            t,b = parts[f"terms{seed}"],parts[f"bias{seed}"]
            logit = b + t.sum(1)
            np.testing.assert_allclose(logit,parts[f"logits{seed}"],atol=2e-6)
            np.testing.assert_array_equal(logit.argmax(1),predictions[f"s{seed}"].argmax(1))
            for i,uid in enumerate(parts["ids"]):
                j,k = np.argsort(-logit[i],kind="stable")[:2]
                w.writerow([uid, seed, predictions["y"][i], j, k, b[j]-b[k],
                            *(t[i,:,j]-t[i,:,k]), logit[i,j]-logit[i,k]])
