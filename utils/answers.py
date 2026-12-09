"""Parsing and scoring of model answers in the canonical format: 1220, 3.5, 9/10."""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pandas as pd

NUMBER = re.compile(r"-?\d+(?:[  ]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    """Canonical form of one number: integer, decimal with a dot and no trailing zeros, or reduced a/b. '0' if invalid."""
    s = re.sub(r"[  ]", "", str(text)).replace(",", ".").rstrip(".")
    try:
        if "/" in s:
            frac = Fraction(int(s.split("/")[0]), int(s.split("/")[1]))
            return str(frac.numerator) if frac.denominator == 1 else str(frac)
        dec = Decimal(s)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return "0"
    if not dec.is_finite():
        return "0"
    return str(int(dec)) if dec == dec.to_integral_value() else format(dec.normalize(), "f")


def extract_answer(output: str) -> str:
    """Canonical number after the last 'Відповідь:' (or the last number if there is none); '0' if nothing found."""
    tail = output.rsplit("Відповідь:", 1)[-1] if "Відповідь:" in output else output
    matches = NUMBER.findall(tail)
    if not matches:
        return "0"
    return normalize(matches[0] if "Відповідь:" in output else matches[-1])


def answer_type(answer: str) -> str:
    s = str(answer)
    return "fraction" if "/" in s else "decimal" if "." in s else "integer"


def is_canonical(answer: str) -> bool:
    return normalize(answer) == str(answer)


def accuracy(pred: pd.Series, gold: pd.Series) -> float:
    return float((pred.map(normalize).values == gold.map(normalize).values).mean())
