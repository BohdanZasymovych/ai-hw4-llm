"""Run the Python code the model wrote (tool-use strategy). The model builds the expression; this only executes it."""
import re
import resource
import subprocess
import sys

from .answers import normalize

HEADER = "from fractions import Fraction\nfrom decimal import Decimal\nfrom math import gcd, lcm\n"
FOOTER = "\nif isinstance(answer, float):\n    answer = round(answer, 6)\nprint(answer)\n"


def extract_code(output: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", output, re.DOTALL)
    return match.group(1) if match else output


def _limit_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))


def run_code(code: str, timeout: int = 5) -> tuple[str, bool]:
    """(canonical answer, ok). Runs the code in a separate limited process; ('0', False) on any failure."""
    try:
        run = subprocess.run([sys.executable, "-I", "-c", HEADER + code + FOOTER], capture_output=True, text=True,
                             timeout=timeout, preexec_fn=_limit_memory)
    except subprocess.TimeoutExpired:
        return "0", False
    lines = run.stdout.strip().splitlines()
    if run.returncode != 0 or not lines:
        return "0", False
    return normalize(lines[-1]), True
