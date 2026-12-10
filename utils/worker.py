"""Worker process, freed with its GPU memory on exit: `python -m utils.worker <model>` (notebook 02, both GPUs),
`python -m utils.worker teacher|train|eval <shard or variant>` (notebook 03) or `predict <variant>` (notebook 04)."""
import sys

from .finetune import evaluate, generate_teacher, train
from .inference import run_model
from .submission import predict

if __name__ == "__main__":
    job, *args = sys.argv[1:]
    if job == "teacher":
        generate_teacher(int(args[0]))
    elif job == "train":
        train(args[0])
    elif job == "eval":
        evaluate(args[0])
    elif job == "predict":
        predict(args[0])
    else:
        run_model(job)
