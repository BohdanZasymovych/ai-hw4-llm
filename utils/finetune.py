"""Fine-tuning (notebook 03): Qwen3 writes solutions of the train part, MamayLM learns the checked ones with LoRA
(Unsloth, https://github.com/unslothai/unsloth), and the adapters are evaluated on the validation split.

Every GPU step runs in its own worker process (`python -m utils.worker teacher|train|eval <arg>`), which frees the GPU
memory on exit, and is cached: finished steps are skipped on rerun."""
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import pandas as pd

from .answers import extract_answer, normalize
from .cache import artifact_dir, cached, find_artifact, is_cached
from .config import (BASE, DTYPE, LORA, MAX_TOKENS, MODELS, PER_PROBLEM, PER_PROBLEM_WEAK, SEED, TEACHER, TEACHER_BATCH,
                     TEACHER_DTYPE, TEACHER_SAMPLES, TEACHER_SAMPLING, TEACHER_SYSTEM, TRAIN, VARIANTS, WEAK_SKILLS)
from .data import load_train
from .hub import _token, sync_up
from .inference import LazyEngine, _error_lines, check_access, gpu_count, run_strategy
from .paths import ARTIFACTS_DIR, REPO_ROOT
from .prompts import build_messages
from .split import get_split

N_SHARDS = 2  # the train part is split in two halves for the teacher, one per GPU


def parts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train part, validation split) of train.csv."""
    train, split = load_train(), get_split()
    return train.iloc[split["train"]], train.iloc[split["val"]]


def _missing():
    raise FileNotFoundError("Not computed yet: run the step in the notebook first")


# ---------- teacher solutions ----------

def _teacher_args(shard: int) -> dict:
    key = {"model": TEACHER, "system": TEACHER_SYSTEM, "prompt": "cot", "samples": TEACHER_SAMPLES,
           "sampling": TEACHER_SAMPLING, "dtype": TEACHER_DTYPE, "max_tokens": MAX_TOKENS["cot"],
           "shard": f"{shard}/{N_SHARDS}", "seed": SEED, "v": 1}
    return {"name": f"teacher_{shard}", "key": key, "kind": "jsonl"}


def teacher_messages(statement: str) -> list:
    """The chain-of-thought prompt of notebook 02 plus a system message about the style of the solution."""
    return [{"role": "system", "content": TEACHER_SYSTEM}, *build_messages("cot", statement)]


def generate_teacher(shard: int) -> None:
    """Worker job: TEACHER_SAMPLES sampled solutions for every problem of one half of the train part."""
    fit = parts()[0].iloc[shard::N_SHARDS]

    def make():
        engine = LazyEngine(TEACHER, dtype=TEACHER_DTYPE, sampling=TEACHER_SAMPLING, batch_size=TEACHER_BATCH)
        statements = fit["statement"].repeat(TEACHER_SAMPLES)
        raw, truncated = engine.chat([teacher_messages(s) for s in statements], MAX_TOKENS["cot"])
        df = pd.DataFrame({"id": fit["id"].repeat(TEACHER_SAMPLES).values, "raw": raw, "truncated": truncated})
        df["pred"], df["ok"] = df["raw"].map(extract_answer), df["raw"].str.contains("Відповідь:")
        if (df["raw"].str.strip().str.len() < 2).mean() > 0.05 or df["ok"].mean() < 0.5:
            raise ValueError("The teacher outputs are empty or have no answer line, the generation looks broken")
        return df

    cached(fn=make, **_teacher_args(shard))


def load_teacher() -> pd.DataFrame:
    return pd.concat([cached(fn=_missing, **_teacher_args(s)) for s in range(N_SHARDS)], ignore_index=True)


def teacher_stats(teacher: pd.DataFrame, fit: pd.DataFrame) -> pd.DataFrame:
    """Per skill: share of correct teacher samples and share of problems with at least one correct sample."""
    df = teacher.merge(fit[["id", "skill", "answer"]], on="id")
    df["correct"] = df["ok"] & ~df["truncated"] & (df["pred"] == df["answer"].map(normalize))
    per_problem = df.groupby(["skill", "id"])["correct"].any().groupby("skill").mean()
    return pd.DataFrame({"correct samples": df.groupby("skill")["correct"].mean(), "solved problems": per_problem})


# ---------- training data ----------

def build_sft(teacher: pd.DataFrame, fit: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Training examples of one variant: complete teacher solutions of a share `problems` of the train part, checked
    against the answer if `verify`, at most PER_PROBLEM distinct ones per problem (PER_PROBLEM_WEAK for the weak skills
    if `oversample`)."""
    setup = VARIANTS[variant]
    ids = fit["id"].sample(frac=1, random_state=SEED)  # fixed order, so the smaller subsets are nested
    fit = fit[fit["id"].isin(ids.head(round(setup.get("problems", 1) * len(ids))))]
    df = teacher.merge(fit[["id", "skill", "statement", "answer"]], on="id")
    df = df[df["ok"] & ~df["truncated"]].assign(solution=lambda d: d["raw"].str.strip())
    df["correct"] = df["pred"] == df["answer"].map(normalize)
    if setup["verify"]:
        df = df[df["correct"]]
    df = df.drop_duplicates(["id", "solution"]).sample(frac=1, random_state=SEED)
    limit = df["skill"].isin(WEAK_SKILLS).map({True: PER_PROBLEM_WEAK, False: PER_PROBLEM}) if setup["oversample"] else PER_PROBLEM
    df = df[df.groupby("id").cumcount() < limit]
    return df[["id", "skill", "statement", "answer", "solution", "correct"]].reset_index(drop=True)


def data_stats(data: dict) -> pd.DataFrame:
    """Size and make-up of the training set of every variant."""
    return pd.DataFrame.from_dict({variant: {"examples": len(df), "problems": df["id"].nunique(),
                                             "correct solutions, %": round(100 * df["correct"].mean(), 1),
                                             "weak-skill examples, %": round(100 * df["skill"].isin(WEAK_SKILLS).mean(), 1)}
                                   for variant, df in data.items()}, orient="index")


def encode(tokenizer, statement: str, solution: str) -> dict:
    """Tokens of one chat (the evaluation prompt, then the solution); the loss is computed on the solution only."""
    prompt = build_messages("cot", statement)
    head = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": solution}], tokenize=False)
    head_ids = tokenizer(head, add_special_tokens=False)["input_ids"]  # the chat template adds <bos>
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    assert ids[:len(head_ids)] == head_ids, "the prompt tokens differ inside the full chat"
    # token_type_ids: all text; older transformers versions require them to train Gemma 3
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "token_type_ids": [0] * len(ids),
            "labels": [-100] * len(head_ids) + ids[len(head_ids):]}


# ---------- LoRA training ----------

def _adapter_key(variant: str) -> dict:
    return {"base": MODELS[BASE], "teacher": _teacher_args(0)["key"], "variant": VARIANTS[variant], "weak": WEAK_SKILLS,
            "per_problem": [PER_PROBLEM, PER_PROBLEM_WEAK], "lora": LORA, "train": TRAIN, "seed": SEED, "v": 1}


def adapter_path(variant: str):
    """Folder of a trained adapter, or None. log_history.json is written last, so it marks a finished run."""
    return find_artifact(f"lora_{variant}", _adapter_key(variant), "log_history.json")


def train(variant: str) -> None:
    """Worker job: LoRA SFT of the base model on the training set of one variant."""
    if adapter_path(variant):
        return
    import torch
    cuda = torch.cuda.is_available()
    if cuda:  # Unsloth must be imported before transformers; it keeps Gemma 3 from overflowing in float16 on the T4
        from unsloth import FastModel
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    out = artifact_dir(f"lora_{variant}", _adapter_key(variant))
    tokenizer = AutoTokenizer.from_pretrained(MODELS[BASE])
    tokenizer.padding_side = "right"
    data = build_sft(load_teacher(), parts()[0], variant)
    examples = [encode(tokenizer, r.statement, r.solution) for r in data.itertuples()]
    examples = [e for e in examples if len(e["input_ids"]) <= TRAIN["max_len"]]
    print(f"{variant}: {len(examples)} examples", flush=True)

    if cuda:  # QLoRA: 4-bit frozen weights, LoRA on attention and MLP of the language model
        model, _ = FastModel.from_pretrained(MODELS[BASE], max_seq_length=TRAIN["max_len"], load_in_4bit=True)
        model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                         finetune_attention_modules=True, finetune_mlp_modules=True, r=LORA["r"],
                                         lora_alpha=LORA["alpha"], lora_dropout=0, bias="none", random_state=SEED)
    else:  # CPU: only for the local test of this code with a tiny model
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText
        model = get_peft_model(AutoModelForImageTextToText.from_pretrained(MODELS[BASE]),
                               LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"],
                                          target_modules=r".*language_model.*\.(q|k|v|o|gate|up|down)_proj"))

    steps = math.ceil(len(examples) / (TRAIN["batch"] * TRAIN["grad_accum"])) * TRAIN["epochs"]
    args = TrainingArguments(
        output_dir=tempfile.mkdtemp(), num_train_epochs=TRAIN["epochs"], learning_rate=TRAIN["lr"],
        per_device_train_batch_size=TRAIN["batch"], gradient_accumulation_steps=TRAIN["grad_accum"],
        lr_scheduler_type="cosine", warmup_steps=max(1, steps // 20), logging_steps=min(5, steps), save_strategy="no",
        report_to="none", seed=SEED, fp16=cuda, optim="adamw_8bit" if cuda else "adamw_torch",
        remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=examples,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True))
    trainer.train()
    losses = [log["loss"] for log in trainer.state.log_history if "loss" in log]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise RuntimeError(f"The training loss is not finite (float16 overflow?): {losses[-5:]}")
    model.save_pretrained(out)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history))


def load_log(variant: str) -> pd.DataFrame:
    """Training loss by step."""
    path = adapter_path(variant) or _missing()
    logs = json.loads((path / "log_history.json").read_text())
    return pd.DataFrame([log for log in logs if "loss" in log])[["step", "epoch", "loss"]]


# ---------- evaluation ----------

def _eval_args(variant: str) -> dict:
    key = {"adapter": _adapter_key(variant), "strategy": "cot", "split": "val", "dtype": DTYPE, "v": 1}
    return {"name": f"val_ft_{variant}", "key": key, "kind": "jsonl"}


def evaluate(variant: str) -> None:
    """Worker job: greedy answers of the fine-tuned model to the validation split, the same way as in notebook 02."""
    fit, val = parts()
    path = adapter_path(variant) or _missing()
    cached(fn=lambda: run_strategy(LazyEngine(MODELS[BASE], adapter=str(path)), "cot", val, fit), **_eval_args(variant))


def load_ft_result(variant: str) -> pd.DataFrame:
    return cached(fn=_missing, **_eval_args(variant))


# ---------- running the workers ----------

def _launch(jobs: list[list[str]], lanes: list[str]) -> None:
    """Run worker jobs in parallel lanes (a lane is a CUDA_VISIBLE_DEVICES value); a free lane takes the next job."""
    token = _token()
    env = {**os.environ, **({"HF_TOKEN": token} if token else {})}
    (ARTIFACTS_DIR / "logs").mkdir(parents=True, exist_ok=True)
    queue, failed = list(jobs), []

    def lane(gpus: str) -> None:
        while True:
            try:
                job = queue.pop(0)
            except IndexError:
                return
            name, start = "_".join(job), time.time()
            log_path = ARTIFACTS_DIR / "logs" / f"{name}.log"
            with open(log_path, "w") as log:
                code = subprocess.run([sys.executable, "-m", "utils.worker", *job], cwd=REPO_ROOT, stdout=log,
                                      stderr=subprocess.STDOUT, env={**env, "CUDA_VISIBLE_DEVICES": gpus}).returncode
            print(f"{name}: {'done' if code == 0 else 'FAILED'} after {(time.time() - start) / 60:.1f} min", flush=True)
            if code:
                failed.append(log_path)

    threads = [threading.Thread(target=lane, args=(gpus,)) for gpus in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        for path in failed:
            print(f"--- errors in {path.name} ---\n" + "\n".join(_error_lines(path)))
        sync_up()  # the full logs go to the HF repo (logs/) for debugging
        raise RuntimeError(f"{len(failed)} job(s) failed, see the logs above; finished steps are cached, fix and rerun")


def _lanes(gpus_per_job: int) -> list[str]:
    n = gpu_count()
    if n < gpus_per_job:
        raise RuntimeError(f"Found {n} GPU(s), need {gpus_per_job}: switch the accelerator to GPU T4 x2")
    if gpus_per_job == 2:
        return ["0,1"]
    return [str(i) for i in range(n)]


def run_teacher() -> None:
    """Teacher solutions, both halves at once on the two GPUs."""
    jobs = [["teacher", str(s)] for s in range(N_SHARDS) if not is_cached(**_teacher_args(s))]
    if jobs:
        check_access([TEACHER])
        _launch(jobs, _lanes(1))
    print("teacher solutions are ready")


def run_training() -> None:
    """One adapter per variant, two at a time (one per GPU)."""
    jobs = [["train", v] for v in VARIANTS if not adapter_path(v)]
    if jobs:
        check_access([MODELS[BASE]])
        _launch(jobs, _lanes(1))
    print("all adapters are trained")


def run_eval() -> None:
    """Validation answers of every adapter, one after another: the float32 model needs both GPUs."""
    jobs = [["eval", v] for v in VARIANTS if not is_cached(**_eval_args(v))]
    if jobs:
        _launch(jobs, _lanes(2))
    print("all adapters are evaluated")


# ---------- publication ----------

def _data_lines(variant: str, n_examples: int) -> str:
    setup = VARIANTS[variant]
    weak = f", {PER_PROBLEM_WEAK} for the weak skills ({', '.join(WEAK_SKILLS)})" if setup["oversample"] else ""
    check = "only solutions whose final answer equals the reference answer are kept" if setup["verify"] else "no answer check"
    return (f"{setup.get('problems', 1):.0%} of the train-part problems; {check}; up to {PER_PROBLEM} distinct solutions "
            f"per problem{weak}; {n_examples} training examples")


def _card_sections(subfolder: str | None = None) -> str:
    """Training setup, prompt and usage: the same for every adapter."""
    template = build_messages("cot", "{statement}")[0]["content"]
    sub = f', subfolder="{subfolder}"' if subfolder else ""
    return f"""## Training setup
Supervised fine-tuning with Unsloth (QLoRA: 4-bit base weights, float16 on a T4), loss on the solution tokens only.
LoRA rank {LORA["r"]}, alpha {LORA["alpha"]}, attention and MLP projections of the language model;
{TRAIN["epochs"]} epochs, learning rate {TRAIN["lr"]}, cosine schedule, effective batch {TRAIN["batch"] * TRAIN["grad_accum"]}.
No test problems or test answers were used.

## Prompt
One user message (Gemma has no system role), the same as in training:
```text
{template.replace("{statement}", "<умова задачі>")}
```
The answer is the number after the last `Відповідь:`, written in the canonical format: an integer, a decimal with a
dot and no trailing zeros, or a reduced fraction `a/b`.

## Usage
```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "{MODELS[BASE]}"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.float32)  # Gemma 3 overflows in float16
model = PeftModel.from_pretrained(base, "<this repo>"{sub}).merge_and_unload().eval()

PROMPT = {template!r}
messages = [{{"role": "user", "content": PROMPT.format(statement="Обчисли: 2709 : 3")}}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""


def _card_header(title: str, intro: str) -> str:
    return f"""---
base_model: {MODELS[BASE]}
library_name: peft
language: [uk]
license: gemma
tags: [lora, math, ukrainian, unsloth]
---
# {title}

{intro} Homework 4 of UCU AI 2026.

## Training data
Problems from the train part of the competition's `train.csv` (the fixed validation split is held out). Solutions
written by the open teacher model [{TEACHER}](https://huggingface.co/{TEACHER}): {TEACHER_SAMPLES} sampled solutions per
problem, temperature {TEACHER_SAMPLING["temperature"]}.
"""


def model_card(variant: str, n_examples: int, n_val: int, accuracy: float, baseline: float, baseline_name: str) -> str:
    """Hugging Face model card of a published adapter."""
    intro = (f"LoRA adapter for [{MODELS[BASE]}](https://huggingface.co/{MODELS[BASE]}) that solves grade-5 Ukrainian "
             "math word problems step by step and ends with `Відповідь: <число>`.")
    return f"""{_card_header("MamayLM-4B math LoRA (grade-5 Ukrainian math)", intro)}
This adapter: {_data_lines(variant, n_examples)}.

## Validation accuracy
Greedy decoding, exact match of the canonical answer on the fixed validation split ({n_val} problems):
**{accuracy:.1%}**, against {baseline:.1%} for the base model with {baseline_name}.

{_card_sections()}"""


def vote_card(sizes: dict, n_val: int, accuracy: dict, final: str) -> str:
    """Model card of the ensemble: one adapter per subfolder, answers combined by majority vote.
    `sizes` maps a variant to its number of training examples, `accuracy` a label to a validation accuracy."""
    intro = (f"Five LoRA adapters for [{MODELS[BASE]}](https://huggingface.co/{MODELS[BASE]}), one per subfolder, that "
             "solve grade-5 Ukrainian math word problems step by step. Each adapter answers with greedy decoding, and the "
             f"most frequent answer wins; a tie goes to `{final}`, the best single adapter on validation.")
    rows = "\n".join(f"| `{v}` | {_data_lines(v, n)} |" for v, n in sizes.items())
    scores = "\n".join(f"| {label} | {acc:.1%} |" for label, acc in accuracy.items())
    return f"""{_card_header("MamayLM-4B math LoRA ensemble (grade-5 Ukrainian math)", intro)}
| Subfolder | Training data |
|---|---|
{rows}

## Validation accuracy
Exact match of the canonical answer on the fixed validation split ({n_val} problems):

| Configuration | Accuracy |
|---|---|
{scores}

{_card_sections(final)}
Repeat this for every subfolder and take the most frequent answer.
"""
