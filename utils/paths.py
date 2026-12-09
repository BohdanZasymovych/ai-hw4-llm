"""Environment detection and shared paths (local / Kaggle / Colab).

Override locations with env vars HW4_DATA_DIR and HW4_ARTIFACTS_DIR.
"""
import os
import sys
from pathlib import Path

REQUIRED_DATA_FILES = ("train.csv", "test.csv", "sample_submission.csv")


def detect_env() -> str:
    if Path("/kaggle").exists():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules:
        return "colab"
    return "local"


ENV = detect_env()
REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_artifacts() -> Path:
    if ENV == "kaggle":
        return Path("/kaggle/working/artifacts")
    if ENV == "colab":
        return Path("/content/artifacts")
    return REPO_ROOT / "artifacts"


def _default_data() -> Path:
    if ENV == "kaggle":
        return next((p.parent for p in Path("/kaggle/input").rglob("train.csv")), Path("/kaggle/input"))
    return REPO_ROOT / "data"


DATA_DIR = Path(os.environ.get("HW4_DATA_DIR") or _default_data())
ARTIFACTS_DIR = Path(os.environ.get("HW4_ARTIFACTS_DIR") or _default_artifacts())

# Read-only fallbacks: artifacts of earlier Kaggle runs attached as inputs, found by their .key.json files.
EXTRA_ARTIFACT_DIRS = (
    sorted({p.parent for depth in range(1, 6) for p in Path("/kaggle/input").glob("*/" * depth + "*.key.json")})
    if ENV == "kaggle"
    else []
)


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def data_present() -> bool:
    return all((DATA_DIR / f).exists() for f in REQUIRED_DATA_FILES)
