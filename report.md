---
title: Homework 4 -- Make LLM solve grade-5 math
author: Bohdan Zasymovych
course: Artificial Intelligence · UCU
date: 2026-12-12
---

The task is to make a 4B LLM solve grade-5 math problems in Ukrainian.

---

## Data

The train split has 1,526 problems and the test split has 3,561. Each train problem has a skill code with a human-readable title (e.g. U-TIME $\to$ "Одиниці часу: секунда, хвилина, година, доба"), the problem statement and the correct answer. It also has solution steps, hints and typical errors. I did not use the last three: the steps are mostly a single number and sometimes empty, the hints are quite general, and none of them exist in the test split.

The dataset is mostly balanced, with 50-60 problems for most of the 29 skills ([problems per skill](#fig-a1)). A few skills have far fewer: G-PERIM (15), G-AREA (16), F-MIXED (34), which can make the results on them worse. About 90% of the answers are integers, and decimals and fractions are rare.

I split `train.csv` 80/20, stratified by skill, into a train part (1,220 problems) and a fixed validation part (306 problems). All comparisons in this report use this validation part. It has only 8-12 problems per skill (fewer for the small skills), so the validation results, especially per skill, are noisy.

I also wrote a function that normalizes the model output. It parses the number from the output, removes spaces between digits, turns a decimal comma into a dot, drops trailing zeros and reduces fractions. It is applied to the outputs of all models, and the validation scores and the submission files use only its result.

---

## Prompting

I compared 2 models, Gemma-3-4B-it and MamayLM-4B, with 4 prompting strategies each: Zero-shot, Chain-of-thought, Few-shot and Tool use. The [full prompts](#appendix-b) are in the appendix. The metric is accuracy, $\frac{\#\text{correct}}{\#\text{all}}$ on the validation part. Results are in the [accuracy table](#tab-c1).

- **Models.** MamayLM-4B is about equal to Gemma-3-4B-it with Zero-shot and Chain-of-thought, and better with Few-shot and Tool use. The best configuration is MamayLM-4B with Few-shot (91.8%).
- **Strategies.** Reasoning gives the biggest gain: Chain-of-thought is about 16 points above Zero-shot for both models. Tool use is the weakest strategy, mainly for Gemma-3-4B-it (46.4%). In 121 of its 124 failed programs it assigns `answer` inside a function, so the runner cannot read it and returns no answer ([example: Problem 2](#problem-2)). A better prompt would probably fix this.
- **Skills.** The hardest skills are rounding, fraction reduction and divisibility tests, which need digit-level reasoning. Word problems, geometry and motion are almost always solved ([accuracy per skill](#fig-c1)).

Only a small share of the errors are the typical errors from `train.csv` (for the best configuration, 2 of 25 errors; [error categories](#fig-c2)). So either the models avoid them or the errors are too diverse to be called typical, and this column is of little use. Most failures are not calculation mistakes but misread tasks. For example, in [Problem 1](#problem-1) Gemma-3-4B-it does not understand "неповна частка" (the integer part of a quotient) and answers $11.8$ instead of $11$.

---

## Fine-tuning

I fine-tuned MamayLM-4B because it was clearly better than Gemma-3-4B-it. As a bonus task I distilled Qwen3-4B-Instruct: it solved every problem of the train part 4 times with the Chain-of-thought prompt from the previous section, and I used its answers and reasoning as training data. Qwen3-4B-Instruct is only a teacher and never answers test problems. It solved most problems correctly (98.6% of samples), with issues in a few skills ([teacher accuracy per skill](#fig-e1)). I dropped the solutions whose answer differs from the correct one. I also oversampled: 2 solutions for most problems and 4 for the weak skills.

I trained with LoRA (rank 32) for 2 epochs with learning rate $2 \cdot 10^{-4}$. The loss decreases and stays on a plateau at about 0.1, so the training was complete ([training loss](#fig-e2)).

To see what actually helps, I trained 4 more models: without the answer check, without oversampling, and on only 50% and 25% of the problems. All fine-tuned models are better than the best prompting result, Few-shot (91.8%). The best are the models without oversampling (95.8%) and on 50% of the problems (96.1%), but the differences between fine-tuned models are small and likely noise from the small validation part ([fine-tuning results table](#tab-e1)). The answer check helps slightly (93.8% without it). Even with 25% of the data the score is almost the same (94.4% vs 95.4%), so more data most likely will not help, and I dropped the idea of generating more data.

---

## Model ensemble and final results

The final model is an ensemble of the 5 fine-tuned MamayLM-4B models from the previous section. I assume that their mistakes are mostly different and random, so the majority answer should more often be correct. The models agree on 84.8% of the test problems. On the validation part the ensemble scores 98.7%, higher than any single model (the best has 96.1%).

I submitted to Kaggle two models: the best single fine-tuned model (SFT without oversampling) and the ensemble. The ensemble is better on the public leaderboard too: 97.4% against 94.0%. The [comparison of all main models](#tab-f1) is in the appendix. The models are published on Hugging Face: the [ensemble of all five adapters](https://huggingface.co/BohdanZasymovych/MamayLM-4B-uk-math-lora-vote) and the [best single adapter](https://huggingface.co/BohdanZasymovych/MamayLM-4B-uk-math-lora).

---

## Results reproduction

Clone the [repository](https://github.com/BohdanZasymovych/ai-hw4-llm) and run (on Ubunutu)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt unsloth
python3 reproduce.py
```

---

## Appendices

### Appendix A. Data

<a id="fig-a1"></a>

![Figure A1. Number of train problems per skill (notebook 01, section Skills)](images/skills_counts.png)

### Appendix B. Prompts <a id="appendix-b"></a>

The four prompts for one validation problem ("Переведи 10 год у хвилини."), printed in notebook 02, section Prompts. Zero-shot asks only for the answer, Chain-of-thought asks for step-by-step reasoning, Few-shot adds 3 solved train problems of the same skill, and Tool use asks for Python code that sets `answer`.

**Zero-shot**

```text
Розв'яжи задачу. Напиши лише фінальну відповідь у форматі «Відповідь: <число>». Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).

Задача: Переведи 10 год у хвилини.
```

**Chain-of-thought**

```text
Розв'яжи задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).

Задача: Переведи 10 год у хвилини.
```

**Few-shot**

```text
Ось приклади задач цього типу з правильними відповідями:

Задача: Переведи 1080 с у хвилини.
Відповідь: 18

Задача: Переведи 40 год у хвилини.
Відповідь: 2400

Задача: Переведи 7 год у хвилини.
Відповідь: 420

Тепер розв'яжи нову задачу, міркуючи крок за кроком. В останньому рядку напиши «Відповідь: <число>». Відповідь — одне число: ціле без пробілів, десятковий дріб через крапку без зайвих нулів (3.5), звичайний дріб у вигляді a/b у найпростішому вигляді (9/10).

Задача: Переведи 10 год у хвилини.
```

**Tool use**

````text
Напиши програму на Python, яка розв'язує задачу. Використовуй Fraction для звичайних дробів і Decimal для десяткових (наприклад, Decimal('0.5')), можна використовувати gcd і lcm. Тип результату має відповідати умові задачі. Запиши результат у змінну answer. Виведи лише код у блоці ```python ... ```, без пояснень.

Задача: Переведи 10 год у хвилини.
````

### Appendix C. Prompting results

<a id="tab-c1"></a>

Table C1. Validation accuracy, % (notebook 02, section Results).

| Strategy | Gemma-3-4B-it | MamayLM-4B |
|---|---|---|
| Zero-shot | 67.6 | 66.7 |
| Chain-of-thought | 83.0 | 83.3 |
| Few-shot | 85.0 | 91.8 |
| Tool use | 46.4 | 77.1 |

<a id="fig-c1"></a>

![Figure C1. Accuracy per skill for every model and strategy, hardest skills on top (notebook 02, section Skills)](images/prompting_skills.png)

<a id="fig-c2"></a>

![Figure C2. Share of correct answers and error categories per configuration (notebook 02, section Error analysis)](images/prompting_errors.png)

### Appendix D. Example failures

Failed answers to two validation problems. "Other" and "no answer" are the error categories from notebook 02, section Error analysis.

---

<a id="problem-1"></a>

#### Problem 1 (N-DIVREM) · Gemma-3-4B-it · Zero-shot

- **Problem:** Знайди неповну частку від ділення 118 на 10.
- **Correct answer:** 11
- **Model answer:** 1.18 (other)

Відповідь: 1.18

---

#### Problem 1 (N-DIVREM) · Gemma-3-4B-it · Few-shot

- **Problem:** Знайди неповну частку від ділення 118 на 10.
- **Correct answer:** 11
- **Model answer:** 11.8 (other)

Спочатку ділимо 118 на 10.
118 / 10 = 11.8
Неповна частка - це десятковий дріб, який отримали в результаті ділення.
Відповідь: 11.8

---

#### Problem 1 (N-DIVREM) · Gemma-3-4B-it · Tool use

- **Problem:** Знайди неповну частку від ділення 118 на 10.
- **Correct answer:** 11
- **Model answer:** 59/5 (other)

```python
from fractions import Fraction
from decimal import Decimal

def find_incomplete_quotient(numerator, denominator):
    """
    Finds the incomplete quotient of division.

    Args:
        numerator: The numerator of the division.
        denominator: The denominator of the division.

    Returns:
        The incomplete quotient as a Fraction object.
    """
    fraction = Fraction(numerator, denominator)
    return fraction

numerator = 118
denominator = 10
answer = find_incomplete_quotient(numerator, denominator)
```

---

#### Problem 1 (N-DIVREM) · MamayLM-4B · Tool use

- **Problem:** Знайди неповну частку від ділення 118 на 10.
- **Correct answer:** 11
- **Model answer:** 0 (other)

```python
from fractions import Fraction
from decimal import Decimal

def divide_and_find_remainder(dividend, divisor):
    quotient = dividend / divisor
    remainder = dividend - (quotient * divisor)
    return quotient, remainder

dividend = 118
divisor = 10

quotient, remainder = divide_and_find_remainder(dividend, divisor)

answer = remainder

print(answer)
```

---

<a id="problem-2"></a>

#### Problem 2 (N-DIVTEST) · Gemma-3-4B-it · Tool use

- **Problem:** Скільки з чисел 250, 453, 603, 449, 517, 658, 376, 221 діляться на 3?
- **Correct answer:** 2
- **Model answer:** 0 (no answer: `answer` is set inside the function)

```python
from fractions import Fraction
from decimal import Decimal

def solve():
    numbers = [250, 453, 603, 449, 517, 658, 376, 221]
    count = 0
    for number in numbers:
        if number % 3 == 0:
            count += 1
    answer = count

solve()
```

### Appendix E. Fine-tuning results

<a id="fig-e1"></a>

![Figure E1. Share of correct Qwen3-4B-Instruct samples per skill, weak skills marked with * (notebook 03, section Teacher solutions)](images/teacher_accuracy.png)

<a id="fig-e2"></a>

![Figure E2. Training loss of all fine-tuned models (notebook 03, section Training)](images/training_loss.png)

<a id="tab-e1"></a>

Table E1. Validation accuracy, % (notebook 03, section Results). All models are MamayLM-4B; Chain-of-thought and Few-shot are not fine-tuned.

| Configuration | Accuracy | Correct / 306 |
|---|---|---|
| Chain-of-thought | 83.3 | 255 |
| Few-shot | 91.8 | 281 |
| SFT | 95.4 | 292 |
| SFT, no oversampling | 95.8 | 293 |
| SFT, no answer check | 93.8 | 287 |
| SFT, 50% of problems | 96.1 | 294 |
| SFT, 25% of problems | 94.4 | 289 |

### Appendix F. Final comparison

<a id="tab-f1"></a>

![Table F1. Validation accuracy and Kaggle public score of the main models, sorted by validation accuracy; green is higher, red is lower. Only the two submitted models have a public score (notebook 04, section Results, and the Kaggle submissions page)](images/final_results.png)
