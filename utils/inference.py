"""Batched greedy generation with Hugging Face transformers in float32 (Gemma 3 overflows in float16, the T4 has no
bfloat16). The weights are split over both T4s; each model runs in its own worker process, so the GPU memory is
freed when the worker exits."""
import os
import re
import subprocess
import sys
import time

import pandas as pd
from huggingface_hub import auth_check

from .answers import extract_answer
from .cache import cached, is_cached
from .config import BATCH_SIZE, DTYPE, MAX_TOKENS, MODELS, N_SHOTS, SEED, STRATEGIES
from .data import load_train
from .hub import _token, sync_up
from .paths import ARTIFACTS_DIR, REPO_ROOT
from .prompts import build_messages, few_shots
from .split import get_split
from .tools import extract_code, run_code

SMOKE_PROMPT = [{"role": "user", "content": "Скільки буде 2+2? Відповідь одним числом."}]


class LazyEngine:
    """Model loaded on first use, so cached strategies never load it. Greedy by default; `sampling` holds generate()
    arguments for sampling. `adapter` is a LoRA adapter folder merged into the weights after loading."""

    def __init__(self, model_id: str, smoke_test: bool = True, dtype: str = DTYPE, sampling: dict | None = None,
                 adapter: str | None = None, batch_size: int = BATCH_SIZE):
        self.model_id, self.smoke_test, self.dtype, self.adapter, self.batch_size = model_id, smoke_test, dtype, adapter, batch_size
        self.sampling = sampling or {"do_sample": False, "top_p": None, "top_k": None}
        self.model = None

    def _load(self) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        torch.manual_seed(SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        # Gemma 3 4B is a vision-language model; the teacher (Qwen3) is text-only
        cls = AutoModelForImageTextToText if hasattr(AutoConfig.from_pretrained(self.model_id), "vision_config") else AutoModelForCausalLM
        self.model = cls.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype), device_map="balanced" if torch.cuda.is_available() else None).eval()
        if self.adapter:
            self.model = _merge_adapter(self.model, self.adapter)
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        if self.smoke_test:
            texts, _ = self._generate([SMOKE_PROMPT] * 4, 16, len(SMOKE_PROMPT))
            if not all("4" in t for t in texts):
                raise RuntimeError(f"Smoke test failed, the model output looks garbled: {texts}")

    def _generate(self, conversations: list, max_tokens: int, batch_size: int) -> tuple[list, list]:
        """Generate in batches of similar length (less padding); halve the batch on out-of-memory and retry."""
        import torch
        prompts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        texts, truncated, start = [None] * len(prompts), [None] * len(prompts), 0
        while start < len(order):
            idx = order[start:start + batch_size]
            batch = self.tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                                   add_special_tokens=False).to(self.model.device)  # the chat template adds <bos>
            try:
                with torch.inference_mode():
                    out = self.model.generate(**batch, max_new_tokens=max_tokens, **self.sampling)
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                print(f"out of memory, batch size -> {batch_size}", flush=True)
                continue
            for j, i in enumerate(idx):
                new = out[j, batch["input_ids"].shape[1]:].tolist()
                texts[i] = self.tokenizer.decode(new, skip_special_tokens=True)
                truncated[i] = not self.eos.intersection(new)
            start += len(idx)
        return texts, truncated

    def chat(self, conversations: list, max_tokens: int) -> tuple[list, list]:
        if self.model is None:
            self._load()
        return self._generate(conversations, max_tokens, self.batch_size)


def _merge_adapter(model, adapter: str):
    """Merge a LoRA adapter into the weights. Fails if its weights did not load: a module-name mismatch would otherwise
    silently leave the base model (the LoRA B matrices start at zero)."""
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
    if not any(p.abs().sum() > 0 for name, p in model.named_parameters() if "lora_B" in name):
        raise RuntimeError(f"The LoRA weights of {adapter} were not loaded into the model")
    return model.merge_and_unload().eval()


def check_access(model_ids: list[str]) -> None:
    """Fail now, not after the install and the download, if a gated model is not accessible."""
    token = _token()
    for model_id in model_ids:
        try:
            auth_check(model_id, token=token)
        except Exception as e:
            raise RuntimeError(f"No access to {model_id}: accept its licence on Hugging Face with the account of the "
                               f"HF_TOKEN secret (a fine-grained token also needs the gated-repos permission): {e}")


def _check(df: pd.DataFrame, val: pd.DataFrame, strategy: str) -> None:
    """Fail before caching if the outputs are unusable, so a broken run is never saved. Failing tool code is a
    model error to analyse, not a broken run, so tool use is checked for empty outputs only."""
    assert df["id"].tolist() == val["id"].tolist(), "ids are not aligned with the input problems"
    empty, unparsed = (df["raw"].str.strip().str.len() < 2).mean(), (~df["ok"]).mean()
    if empty > 0.05 or (strategy != "tool" and unparsed > 0.5):
        raise ValueError(f"{strategy}: {empty:.0%} empty and {unparsed:.0%} unparsed outputs, the generation looks broken")


def run_strategy(engine: LazyEngine, strategy: str, val: pd.DataFrame, fit: pd.DataFrame | None,
                 max_tokens: int | None = None) -> pd.DataFrame:
    """Answers of one strategy to the problems in `val` (the validation split or a part of the test set): id, raw output,
    truncated flag, canonical prediction and whether one was found. `fit` gives the few-shot examples."""
    shots = few_shots(fit) if strategy == "few_shot" else {}
    conversations = [build_messages(strategy, row.statement, shots.get(row.skill)) for row in val.itertuples()]
    raw, truncated = engine.chat(conversations, max_tokens or MAX_TOKENS[strategy])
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


def run_model(model: str) -> None:
    """All strategies of one model on the validation split; cached ones are skipped (the worker's job)."""
    train, split = load_train(), get_split()
    fit, val = train.iloc[split["train"]], train.iloc[split["val"]]
    engine = LazyEngine(MODELS[model])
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
    """Run the models that are not fully cached, one after another, each in its own process on both GPUs."""
    names = [m for m in MODELS if not all(is_cached(**_cache_args(m, s)) for s in STRATEGIES)]
    if not names:
        print("all results are cached")
        return
    n_gpu = gpu_count()
    if n_gpu < 2:
        raise RuntimeError(f"Found {n_gpu} GPU(s): the float32 model needs both T4s, switch the accelerator to GPU T4 x2")
    check_access([MODELS[m] for m in names])
    token = _token()
    env ={**os.environ, **({"HF_TOKEN": token} if token else {})}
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
    """The lines that explain a failure (the root cause is often printed far above the final traceback)."""
    pattern = re.compile(r"error|exception|out of memory|not supported|unsupported|failed", re.IGNORECASE)
    lines = path.read_text(errors="replace").splitlines()
    return [line for line in lines if pattern.search(line)][-n:] or lines[-n:]
