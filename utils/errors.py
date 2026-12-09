"""Classification of wrong answers using the typical_errors given in train.csv."""
import json
from fractions import Fraction

import pandas as pd

from .answers import normalize
from .config import MODEL_LABELS, STRATEGY_LABELS


def _same_value(a: str, b: str) -> bool:
    try:
        return Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError):
        return False


def classify(row: pd.Series) -> tuple[str, str]:
    """(category, typical error id): correct, typical error, format (same value, other notation), no answer, truncated, other."""
    if row["pred"] == row["answer"]:
        return "correct", ""
    if row["truncated"]:
        return "truncated", ""
    if not row["ok"]:
        return "no answer", ""
    typical = {normalize(e["value"]): e["id"] for e in json.loads(row["typical_errors"])}
    if row["pred"] in typical:
        return "typical error", typical[row["pred"]]
    return ("format" if _same_value(row["pred"], row["answer"]) else "other"), ""


def outputs_markdown(runs: pd.DataFrame, problem_id, title: str) -> str:
    """Markdown with one problem and the full output of every model and strategy, grouped by model."""
    rows = runs[runs["id"] == problem_id]
    first = rows.iloc[0]
    parts = [f"### {title}: `{first['skill']}`", f"> {first['statement']}", f"**Correct answer:** `{first['answer']}`"]
    for model, group in rows.groupby("model", sort=False):
        parts.append(f"#### {MODEL_LABELS[model]}")
        for _, r in group.iterrows():
            mark = "✅" if r["correct"] else f"❌️ {r['category']}"
            # four backticks, so the ``` fences inside tool-use outputs stay inside the block
            parts.append(f"**{STRATEGY_LABELS[r['strategy']]}**: answer `{r['pred']}` {mark}")
            parts.append(f"````text\n{r['raw'].strip()}\n````")
    return "\n\n".join(parts)
