"""Run the Python code the model wrote (tool-use strategy). The model builds the expression; this only executes it."""
import re
import subprocess
import sys

from .answers import normalize

# The memory limit is set inside the child: preexec_fn is unsafe in a threaded parent such as a torch process.
HEADER = ("import resource\nresource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))\n"
          "import math\nfrom fractions import Fraction\nfrom decimal import Decimal\nfrom math import gcd, lcm\n")
# Print `answer` if the model set it; otherwise its own last printed line is the result.
FOOTER = ("\nif 'answer' in globals():\n    if isinstance(answer, float):\n        answer = round(answer, 6)\n"
          "    print(answer)\n")


def extract_code(output: str) -> str:
    """Code inside the first ``` block (any language tag, closing fence optional); the whole output if there is none."""
    match = re.search(r"```[^\n]*\n(.*?)(?:```|$)", output, re.DOTALL)
    return match.group(1) if match else output


def run_code(code: str, timeout: int = 5) -> tuple[str, bool]:
    """(canonical answer, ok). Runs the code in a separate limited process; ('0', False) on any failure."""
    try:
        run = subprocess.run([sys.executable, "-I", "-c", HEADER + code + FOOTER], capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        return "0", False
    lines = run.stdout.strip().splitlines()
    if run.returncode != 0 or not lines:
        return "0", False
    return normalize(lines[-1]), True
