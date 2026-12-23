"""Build acoustic measurements and, optionally, the pooled control/PCA representation."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag import data as D, concepts as C
from csag.util import PROJECT_ROOT as W, atomic_write_npz, atomic_write_json


def prepare(task, pooled):
    recs, meta = D.load_acoustic()
    cfg = D.load_configs()
    man = D.load_manifest()
    if set(recs) != set(man.utterance_id):
        raise ValueError("Incomplete measurements. Check the acoustic extraction log.")
    C.persist_measured_fallback(task, cfg, recs, meta)
    if not pooled:
        return
    bank = {}
    for encoder in ("whisper", "second_model"):
        bank[encoder], info = D.load_encoder_pooled(encoder)
        for row in man[man.dataset_id == task].itertuples():
            if info["entries"][row.utterance_id]["audio_sha256"] != row.decoded_audio_sha256:
                raise ValueError("Mismatched audio cache")
    r = C._task_pipeline(task, cfg, recs, bank)
    out = W / "artifacts" / task / "preprocess"
    atomic_write_npz(out / "phi.npz", ids=np.array(r["data"]["df"].utterance_id.tolist()), phi=r["phi"])
    for name, b in r["branches"].items():
        atomic_write_npz(out / f"pca_{name}.npz", **{k: b["pca"][k] for k in
                         ("mean", "scale", "components", "explained_variance")})
    atomic_write_json(W / "results" / f"recovery_{task}.json", r["gate"])
    print(task, "pooled", r["phi"].shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["emodb", "casia"])
    p.add_argument("--pooled", action="store_true")
    a = p.parse_args()
    prepare(a.task, a.pooled)
