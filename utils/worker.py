"""Worker process of utils.inference.run_models: `python -m utils.worker <model>` (all GPUs, freed on exit)."""
import os
import sys

from .inference import run_model

if __name__ == "__main__":
    run_model(sys.argv[1], int(os.environ.get("HW4_TP", "1")))
