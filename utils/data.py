"""Loading of the competition files; downloads them first if they are missing."""
import subprocess
import sys
import zipfile

import pandas as pd

from .config import ANSWER_COL
from .paths import DATA_DIR, ENV, data_present

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"


def ensure_data() -> None:
    """Download and unpack the data into DATA_DIR unless it is already there."""
    if data_present():
        return
    if ENV == "kaggle":
        raise FileNotFoundError("Attach the competition data as a notebook input (Add Input).")
    # Needs Kaggle credentials (~/.kaggle) and accepted competition rules.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(DATA_DIR)],
                   check=True)
    zip_path = DATA_DIR / f"{COMPETITION}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)
        zip_path.unlink()
    print("Downloaded:", sorted(p.name for p in DATA_DIR.iterdir()))


def load_train() -> pd.DataFrame:
    ensure_data()
    return pd.read_csv(DATA_DIR / "train.csv", dtype={ANSWER_COL: str})


def load_test() -> pd.DataFrame:
    ensure_data()
    return pd.read_csv(DATA_DIR / "test.csv")


def load_sample() -> pd.DataFrame:
    ensure_data()
    return pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str)
