"""Classification of wrong answers using the typical_errors given in train.csv."""
import json
from fractions import Fraction

import pandas as pd

from .answers import normalize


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
