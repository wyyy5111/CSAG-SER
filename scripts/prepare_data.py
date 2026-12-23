"""Resolve files by content, preserving the recorded row order even for duration ties."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag.util import PROJECT_ROOT as W, SOURCE, sha256_file, atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emodb", "casia", "whisper", "xlsr"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    path = SOURCE / "data_splits/protocol.csv"
    m = pd.read_csv(path, dtype=str)
    if not m.file_sha256.is_unique or not m.utterance_id.is_unique or len(m) != 1735:
        raise ValueError("Invalid protocol")
    # The authors' Zenodo v1.3 archive has four rewrapped files.
    # Only accept these exact alternative digests and verify decoded samples too.
    aliases = json.loads((SOURCE / "data_splits/emodb_containers.json").read_text())
    files = {}
    alternate = {}
    for task, n in [("emodb", 535), ("casia", 1200)]:
        needed = set(m.loc[m.dataset_id == task, "file_sha256"])
        directory = getattr(args, task).expanduser().resolve()
        if len(needed) != n or not directory.is_dir():
            raise ValueError(f"Invalid {task} input")
        for f in sorted(directory.rglob("*")):
            if f.is_file() and f.suffix.lower() == ".wav" and not f.name.startswith("."):
                digest = sha256_file(f)
                if task == "emodb" and digest in aliases:
                    record = aliases[digest]
                    digest = record["original"]
                    alternate[digest] = record["samples"]
                if digest in needed:
                    files.setdefault(digest, str(f))
        missing = needed - files.keys()
        if missing:
            raise ValueError(f"{task}: {len(missing)} missing or altered WAV files, e.g. {min(missing)}")
        print(f"{task}: {n} matched recordings", flush=True)
    m["path"] = m.file_sha256.map(files)
    audio, durations = [], []
    for f in m.path:
        x, rate = sf.read(f, dtype="float32")
        if rate != 16000 or x.ndim != 1:
            raise ValueError("Expected 16 kHz mono WAV")
        audio.append(hashlib.sha256(x.tobytes()).hexdigest())
        durations.append(len(x) / rate)
    for digest, samples in zip(m.file_sha256, audio):
        if digest in alternate and samples != alternate[digest]:
            raise ValueError("EMO-DB sample mismatch")
    m["decoded_audio_sha256"], m["duration"] = audio, durations
    models = {}
    info = json.loads((SOURCE / "configs/model_files.json").read_text())
    for key, directory in [("whisper", args.whisper), ("second_model", args.xlsr)]:
        directory = directory.expanduser().resolve()
        for file, digest in info[key].items():
            if sha256_file(directory / file) != digest:
                raise ValueError(f"Unmatched file {key}/{file}")
        models[key] = {"local_path": str(directory)}
        print(key, "configuration, preprocessing and weights verified", flush=True)
    p = W / "manifests"
    for folder in ["manifests", "results", "reports", "predictions", "logs",
                   "artifacts/casia/preprocess", "artifacts/emodb/preprocess", "cache/acoustic/praat"]:
        (W / folder).mkdir(parents=True, exist_ok=True)
    atomic_write_json(p / "models.json", {"models": models})
    m.to_parquet(p / "utterances.parquet", index=False)
    m[m.dataset_id == "casia"].sort_values("utterance_id")[
        ["utterance_id", "speaker_id", "canonical_label", "split", "split_random"]
    ].to_csv(p / "casia_random_split.csv", index=False)
    (p / "split.sha256").write_text(sha256_file(path) + "\n")
    m[["utterance_id", "path", "decoded_audio_sha256", "dataset_id"]].rename(
        columns={"decoded_audio_sha256": "audio_sha256", "dataset_id": "dataset"}
    ).to_csv(p / "acoustic.csv", index=False)


if __name__ == "__main__":
    main()
