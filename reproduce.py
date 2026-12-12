"""Reproduce all results from scratch: runs notebooks 01-04 in order (data and split, prompting, fine-tuning, test
answers and submission files) into a fresh artifacts folder, then prints the validation accuracies.

    git clone git@github.com:BohdanZasymovych/ai-hw4-llm.git && cd ai-hw4-llm
    pip install -r requirements.txt unsloth
    python reproduce.py                  # all steps
    python reproduce.py --steps 03 04    # only some steps
    python reproduce.py --dry-run        # only check the setup

Needs two GPUs with 16 GB (Kaggle: GPU T4 x2, internet on), Hugging Face access to the three gated models and the
competition data (Kaggle API login with accepted rules, or attached as a Kaggle input). Everything runs in about 20 GPU
hours (steps 02, 03, 04: about 2, 5 and 13 hours); a Kaggle session stops after 12 hours, so run the steps in
separate sessions. Every long step is cached in the artifacts folder: after any failure or a stopped session, fix the
cause and run the same command again, it continues where it stopped. Progress: `tail -f <artifacts>/logs/*.log`.
Nothing is uploaded to Hugging Face or Kaggle unless --upload is given, and no submission is sent to the competition.
"""
import argparse
import contextlib
import importlib.util
import io
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {"01": "01_data", "02": "02_prompting", "03": "03_finetuning", "04": "04_submission"}
PACKAGES = ["torch", "transformers", "peft", "accelerate", "pandas", "matplotlib", "huggingface_hub", "nbclient"]
MODELS_NEEDED = {"02": ["gemma", "mamay"], "03": ["mamay"], "04": ["mamay"]}  # keys of utils.config.MODELS; Qwen3 for 03

# (pattern in the error text, what to do), checked in this order
HINTS = [
    (r"No access to|\b403\b|gated repo|Cannot access gated", "Accept the licence of the model on its Hugging Face page with the account of your token "
     "(google/gemma-3-4b-it, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), log in with `hf auth login` (a fine-grained token "
     "needs the gated-repos permission) and run the same command again."),
    (r"incompatible version of torchao", 'The installed PEFT is too old for this torchao: `pip install -U "peft>=0.22"`.'),
    (r"No module named 'unsloth'", "Install Unsloth for the training step: `pip install unsloth`, restart, run again."),
    (r"Attach the competition data|kaggle.*(401|403|credentials)|Could not find kaggle.json", "The competition data is missing: accept the competition rules on kaggle.com, "
     "put your API token in ~/.kaggle/kaggle.json (or attach the data as a Kaggle input), run again."),
    (r"Found \d GPU|GPU\(s\)", "The float32 model needs two GPUs with 16 GB (Kaggle: GPU T4 x2)."),
    (r"out of memory|OutOfMemory", "GPU out of memory: stop other processes on the GPUs (`nvidia-smi`) and run again, or lower BATCH_SIZE "
     "(and TEACHER_BATCH) in utils/config.py; finished results are cached."),
    (r"looks broken|Smoke test failed|garbled|not finite", "The model output is empty or garbled (float16 overflow of Gemma 3 gives this). "
     "Keep DTYPE = 'float32' in utils/config.py, check that the GPUs are free, and run the step again."),
    (r"Timeout|timed out|DeadKernel|Kernel died", "The session or kernel stopped (Kaggle sessions last at most 12 hours). Run the same command "
     "again, it continues from the cached results."),
    (r"ConnectionError|Max retries|Network is unreachable|Temporary failure in name resolution", "No network: model downloads need internet access (on Kaggle, switch Internet on)."),
]
GENERIC = ("Read the failing job's log in <artifacts>/logs/ (the root cause is often above the last traceback), fix it, and run "
           "the same command again: finished steps are cached.")


def hints(text: str) -> list[str]:
    return [advice for pattern, advice in HINTS if re.search(pattern, text, re.IGNORECASE)] or [GENERIC]


def preflight(steps: list[str]) -> list[str]:
    """Everything that can be checked in seconds; returns the problems found, each with its fix."""
    problems = [f"Missing package `{p}`: `pip install -r requirements.txt`" for p in PACKAGES if importlib.util.find_spec(p) is None]
    if problems:  # the checks below need these packages
        return problems
    if "03" in steps and importlib.util.find_spec("unsloth") is None:
        problems.append("Missing package `unsloth` (training): `pip install unsloth`")
    from utils.config import MODELS, TEACHER
    from utils.data import data_present
    from utils.inference import check_access, gpu_count
    from utils.paths import ENV

    if set(steps) & {"02", "03", "04"} and gpu_count() < 2:
        problems.append(f"Found {gpu_count()} GPU(s), need 2 with 16 GB each (Kaggle: GPU T4 x2): " + hints("Found 1 GPU")[0])
    if shutil.disk_usage(ROOT).free < 60e9:
        problems.append("Less than 60 GB of free disk: the three models and the adapters need about that much.")
    kaggle_login = (Path.home() / ".kaggle").exists() or "KAGGLE_USERNAME" in os.environ or "KAGGLE_API_TOKEN" in os.environ
    if not data_present() and ENV != "kaggle" and not kaggle_login:
        problems.append("No competition data and no Kaggle login: " + hints("Attach the competition data")[0])
    models = {MODELS[m] for s in steps for m in MODELS_NEEDED.get(s, [])} | ({TEACHER} if "03" in steps else set())
    try:
        check_access(sorted(models))
    except Exception as e:
        problems.append(f"{e}\n    -> {hints(str(e))[0]}")
    return problems


def run_step(key: str, out_dir: Path) -> None:
    """Execute one notebook headless; the executed copy (with outputs) is saved, the committed notebook is untouched."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(ROOT / "notebooks" / f"{STEPS[key]}.ipynb", as_version=4)
    for cell in nb.cells:  # a reproduction never submits to the competition
        cell.source = cell.source.replace("SUBMIT = True", "SUBMIT = False")
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    finally:
        nbformat.write(nb, out_dir / f"{STEPS[key]}.ipynb")


def summary() -> None:
    """Validation accuracy of everything that was computed, from the cached results."""
    import pandas as pd
    from utils import get_split, load_train
    from utils.analysis import vote
    from utils.answers import accuracy
    from utils.config import FINAL, MODEL_LABELS, MODELS, STRATEGY_LABELS, STRATEGIES, VARIANT_LABELS, VARIANTS
    from utils.finetune import load_ft_result
    from utils.inference import load_result

    def load(fn, *args):
        try:
            return fn(*args)
        except FileNotFoundError:  # the step was not run
            return None

    with contextlib.redirect_stdout(io.StringIO()):  # the cache prints a line per loaded result
        split, train = get_split(), load_train()
        gold = train.iloc[split["val"]].set_index("id")["answer"]
        prompts = {(m, s): load(load_result, m, s) for m in MODELS for s in STRATEGIES}
        adapters = {v: load(load_ft_result, v) for v in VARIANTS}

    def acc(df): return round(100 * accuracy(df.set_index("id")["pred"].loc[gold.index], gold), 1)

    rows = {f"{MODEL_LABELS[m]} / {STRATEGY_LABELS[s]}": acc(df) for (m, s), df in prompts.items() if df is not None}
    rows |= {f"MamayLM-4B / {VARIANT_LABELS[v]}": acc(df) for v, df in adapters.items() if df is not None}
    if all(df is not None for df in adapters.values()):
        voted = vote(pd.DataFrame({v: df.set_index("id")["pred"] for v, df in adapters.items()}), FINAL)
        rows["MamayLM-4B / vote of 5 adapters"] = acc(voted.rename("pred").reset_index())
    if rows:
        print("\nValidation accuracy, % (GPU nondeterminism can change a few answers)\n" + pd.Series(rows).to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="If a step fails:\n" + "\n".join(f"  - {a}" for _, a in HINTS) + f"\n  - {GENERIC}")
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS), help="steps to run (default: all)")
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts" / "repro"), help="fresh folder for all results")
    parser.add_argument("--upload", action="store_true", help="also sync with Hugging Face and publish the models")
    parser.add_argument("--dry-run", action="store_true", help="check the setup and list the steps, run nothing")
    parser.add_argument("--skip-checks", action="store_true", help="do not stop on setup problems")
    args = parser.parse_args()

    os.environ["HW4_ARTIFACTS_DIR"] = str(Path(args.artifacts).resolve())  # before any utils import
    if not args.upload:
        os.environ["HW4_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT))
    out_dir = Path(args.artifacts) / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)

    problems = preflight(args.steps)
    print("Setup check: " + ("ok" if not problems else f"{len(problems)} problem(s)"))
    for p in problems:
        print(f"  - {p}")
    print(f"Steps: {', '.join(STEPS[s] for s in args.steps)}; results in {args.artifacts}")
    if args.dry_run or (problems and not args.skip_checks):
        return 1 if problems else 0

    for key in args.steps:
        print(f"\n=== {STEPS[key]} ===", flush=True)
        start = time.time()
        try:
            run_step(key, out_dir)
        except Exception as e:
            logs = sorted((Path(args.artifacts) / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
            tail = logs[-1].read_text(errors="replace")[-3000:] if logs and logs[-1].stat().st_mtime > start else ""
            error = re.sub(r"\x1b\[[0-9;]*m", "", str(e))  # no terminal colour codes
            shown = "\n".join([line for line in error.splitlines() if line.strip()][-6:])
            print(f"\n{STEPS[key]} FAILED after {(time.time() - start) / 60:.0f} min, last lines of the error:\n{shown}\n\nWhat to do:")
            for advice in hints(f"{error}\n{tail}"):
                print(f"  - {advice}")
            rerun = f"python reproduce.py --steps {' '.join(args.steps[args.steps.index(key):])} --artifacts {args.artifacts}"
            print(f"Then run again (finished steps are cached): {rerun}{' --upload' if args.upload else ''}")
            return 1
        print(f"{STEPS[key]} done in {(time.time() - start) / 60:.0f} min; executed notebook: {out_dir / (STEPS[key] + '.ipynb')}")
    summary()
    submissions = sorted((Path(args.artifacts) / "submissions").glob("*.csv"))
    if submissions:
        print("\nSubmission files (send them with `kaggle competitions submit`):\n  " + "\n  ".join(map(str, submissions)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
