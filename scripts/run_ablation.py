"""First round of training-only architecture ablations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csag.ablation import run_suite

if __name__ == "__main__":
    run_suite()
