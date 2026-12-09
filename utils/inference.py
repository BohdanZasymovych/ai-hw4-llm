"""Batched generation with vLLM. Each model runs in its own worker process using all GPUs (tensor parallel, float32
does not fit on one T4), and the GPU memory is freed when the worker exits."""
import os
import re
import subprocess
import sys
import time

import pandas as pd
from huggingface_hub import auth_check

from .answers import extract_answer
from .cache import cached, is_cached
from .config import DTYPE, MAX_TOKENS, MODELS, N_SHOTS, STRATEGIES
from .data import load_train
from .hub import _token, sync_up
from .paths import ARTIFACTS_DIR, REPO_ROOT
from .prompts import build_messages, few_shots
from .split import get_split
from .tools import extract_code, run_code

SMOKE_PROMPT = [{"role": "user", "content": "Скільки буде 2+2? Відповідь одним числом."}]


class LazyEngine:
    """vLLM model loaded on first use, so cached strategies never load it."""

    def __init__(self, model_id: str, tp: int = 1):
        self.model_id, self.tp, self.llm = model_id, tp, None

    def _load(self):
        from vllm import LLM, SamplingParams
        # Eager mode skips CUDA graph capture and the custom all-reduce needs NVLink: both common startup failures on 2xT4.
        llm = LLM(self.model_id, dtype=DTYPE, tensor_parallel_size=self.tp, max_model_len=4096, gpu_memory_utilization=0.85,
                  limit_mm_per_prompt={"image": 0}, enforce_eager=True, disable_custom_all_reduce=True)
        texts = [o.outputs[0].text for o in llm.chat([SMOKE_PROMPT] * 4, SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)]
        if not all("4" in t for t in texts):
            raise RuntimeError(f"Smoke test failed, the model output looks garbled (float16 overflow?): {texts}")
        return llm

    def chat(self, conversations: list, max_tokens: int):
        from vllm import SamplingParams
        self.llm = self.llm or self._load()
        outputs = self.llm.chat(conversations, SamplingParams(temperature=0, max_tokens=max_tokens), use_tqdm=False)
        return [o.outputs[0].text for o in outputs], [o.outputs[0].finish_reason == "length" for o in outputs]


def _check(df: pd.DataFrame, val: pd.DataFrame, strategy: str) -> None:
    """Fail before caching if the outputs are unusable, so a broken run is never saved."""
    assert df["id"].tolist() == val["id"].tolist(), "ids are not aligned with the validation split"
    empty, unparsed = (df["raw"].str.strip().str.len() < 2).mean(), (~df["ok"]).mean()
    if empty > 0.05 or unparsed > 0.5:
        raise ValueError(f"{strategy}: {empty:.0%} empty and {unparsed:.0%} unparsed outputs, the generation looks broken")


def run_strategy(engine: LazyEngine, strategy: str, val: pd.DataFrame, fit: pd.DataFrame) -> pd.DataFrame:
    """Greedy answers of one strategy: id, raw output, truncated flag, canonical prediction and whether one was found."""
    shots = few_shots(fit) if strategy == "few_shot" else {}
    conversations = [build_messages(strategy, row.statement, shots.get(row.skill)) for row in val.itertuples()]
    raw, truncated = engine.chat(conversations, MAX_TOKENS[strategy])
    if strategy == "tool":
        results = [run_code(extract_code(text)) for text in raw]
        pred, ok = [r[0] for r in results], [r[1] for r in results]
    else:
        pred, ok = [extract_answer(text) for text in raw], ["Відповідь:" in text for text in raw]
    df = pd.DataFrame({"id": val["id"].values, "raw": raw, "truncated": truncated, "pred": pred, "ok": ok})
    _check(df, val, strategy)
    return df


def _cache_args(model: str, strategy: str) -> dict:
    key = {"model": MODELS[model], "strategy": strategy, "split": "val", "shots": N_SHOTS, "dtype": DTYPE, "v": 1}
    return {"name": f"val_{model}_{strategy}", "key": key, "kind": "jsonl"}


def run_model(model: str, tp: int = 1) -> None:
    """All strategies of one model on the validation split; cached ones are skipped (the worker's job)."""
    train, split = load_train(), get_split()
    fit, val = train.iloc[split["train"]], train.iloc[split["val"]]
    engine = LazyEngine(MODELS[model], tp)
    for strategy in STRATEGIES:
        cached(fn=lambda: run_strategy(engine, strategy, val, fit), **_cache_args(model, strategy))


def load_result(model: str, strategy: str) -> pd.DataFrame:
    def missing():
        raise FileNotFoundError(f"{model}/{strategy} is not cached: run run_models() first")
    return cached(fn=missing, **_cache_args(model, strategy))


def gpu_count() -> int:
    run = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return run.stdout.count("GPU ") if run.returncode == 0 else 0


def run_models() -> None:
    """Run the models that are not fully cached, one after another, each in its own process on all GPUs."""
    names = [m for m in MODELS if not all(is_cached(**_cache_args(m, s)) for s in STRATEGIES)]
    if not names:
        print("all results are cached")
        return
    n_gpu = gpu_count()
    if n_gpu < 2:
        raise RuntimeError(f"Found {n_gpu} GPU(s): float32 needs both T4s, switch the accelerator to GPU T4 x2")
    token = _token()
    for model in names:  # fail now, not after the install and the download
        try:
            auth_check(MODELS[model], token=token)
        except Exception as e:
            raise RuntimeError(f"No access to {MODELS[model]}: accept its licence on Hugging Face with the account of "
                               f"the HF_TOKEN secret (a fine-grained token also needs the gated-repos permission): {e}")
    env = {**os.environ, "HW4_TP": str(n_gpu), **({"HF_TOKEN": token} if token else {})}
    (ARTIFACTS_DIR / "logs").mkdir(parents=True, exist_ok=True)
    for model in names:
        start, log_path = time.time(), ARTIFACTS_DIR / "logs" / f"{model}.log"
        with open(log_path, "w") as log:
            code = subprocess.run([sys.executable, "-m", "utils.worker", model], cwd=REPO_ROOT, stdout=log,
                                  stderr=subprocess.STDOUT, env=env).returncode
        print(f"{model}: {'done' if code == 0 else 'FAILED'} after {(time.time() - start) / 60:.1f} min")
        if code:  # stop: the next model would most likely fail the same way
            print(f"--- {model}: errors in the log ---\n" + "\n".join(_error_lines(log_path)))
            sync_up()  # the full log goes to the HF repo (logs/) for debugging
            raise RuntimeError(f"{model} failed, full log: {log_path}; finished steps are cached, fix the cause and rerun")


def _error_lines(path, n: int = 25) -> list[str]:
    """The lines that explain a failure (vLLM prints the root cause far above the final traceback)."""
    pattern = re.compile(r"error|exception|out of memory|not supported|unsupported|failed", re.IGNORECASE)
    lines = path.read_text(errors="replace").splitlines()
    return [line for line in lines if pattern.search(line)][-n:] or lines[-n:]
