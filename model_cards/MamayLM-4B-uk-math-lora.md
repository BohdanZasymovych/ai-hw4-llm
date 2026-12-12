---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language: [uk]
license: gemma
tags: [lora, math, ukrainian, unsloth]
---
# MamayLM-4B math LoRA (grade-5 Ukrainian math)

LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) that solves grade-5 Ukrainian math word problems step by step and ends with `Відповідь: <число>`. Homework 4 of UCU AI 2026.

## Training data
Problems from the train part of the competition's `train.csv` (the fixed validation split is held out). Solutions
written by the open teacher model [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): 4 sampled solutions per
problem, temperature 0.7.

This adapter: 100% of the train-part problems; only solutions whose final answer equals the reference answer are kept; up to 2 distinct solutions per problem; 2327 training examples.

## Validation accuracy
Greedy decoding, exact match of the canonical answer on the fixed validation split (306 problems):
**95.8%**, against 91.8% for the base model with few-shot prompting.

## Training setup
Supervised fine-tuning with Unsloth (QLoRA: 4-bit base weights, float16 on a T4), loss on the solution tokens only.
LoRA rank 32, alpha 32, attention and MLP projections of the language model;
2 epochs, learning rate 0.0002, cosine schedule, effective batch 16.
No test problems or test answers were used.

## Prompt
One user message (Gemma has no system role), the same as in training:
```text
Розв'яжи задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).

Задача: <умова задачі>
```
The answer is the number after the last `Відповідь:`, written in the canonical format: an integer, a decimal with a
dot and no trailing zeros, or a reduced fraction `a/b`.

## Usage
```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.float32)  # Gemma 3 overflows in float16
model = PeftModel.from_pretrained(base, "BohdanZasymovych/MamayLM-4B-uk-math-lora").merge_and_unload().eval()

PROMPT = "Розв'яжи задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).\n\nЗадача: {statement}"
messages = [{"role": "user", "content": PROMPT.format(statement="Обчисли: 2709 : 3")}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
