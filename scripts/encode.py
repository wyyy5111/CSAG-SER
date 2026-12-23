"""Regenerate last-layer pooled features. Preserve XLS-R batch composition."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag.extract import build_cache

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=["whisper", "second_model"])
    parser.add_argument("--emodb-only", action="store_true")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    a = parser.parse_args()
    if a.emodb_only and a.encoder != "whisper":
        parser.error("XLS-R uses both corpora to preserve the original batches.")
    build_cache(a.encoder, device=a.device, dtype="float16" if a.device == "mps" else "float32",
                batch=1 if a.encoder == "whisper" else 4, chunk_commit=40,
                tasks=("emodb",) if a.emodb_only else ("emodb", "casia"))
