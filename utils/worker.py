"""Worker process of utils.inference.run_models: `python -m utils.worker <model>` (one GPU, freed on exit)."""
import sys

from .inference import run_model

if __name__ == "__main__":
    run_model(sys.argv[1])
