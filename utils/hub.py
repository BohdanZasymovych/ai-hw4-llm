"""Share the artifacts folder between Kaggle and the laptop through a private HF dataset repo.

Call sync_down() at the top of a notebook and sync_up() after expensive steps.
Auth: HF_TOKEN env var, `hf auth login` locally, or a Kaggle secret named HF_TOKEN.
Repo: env var HW4_HF_REPO, default "<your HF username>/hw4-artifacts".
HW4_OFFLINE=1 turns all uploads and downloads off (local tests).
"""
import os

from huggingface_hub import HfApi, snapshot_download

from .paths import ARTIFACTS_DIR, ENV, ensure_dirs

OFFLINE = os.environ.get("HW4_OFFLINE") == "1"


def _token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if ENV == "kaggle":
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    return None  # falls back to the `hf auth login` token


def _repo() -> str:
    return os.environ.get("HW4_HF_REPO") or f"{HfApi(token=_token()).whoami()['name']}/hw4-artifacts"


def sync_up() -> None:
    """Upload new or changed files of the artifacts folder."""
    if OFFLINE:
        return
    api = HfApi(token=_token())
    api.create_repo(_repo(), repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=_repo(), repo_type="dataset", folder_path=ARTIFACTS_DIR, ignore_patterns=["*.tmp", "**/checkpoint-*/**"])


def sync_down(allow_patterns: list[str] | None = None) -> None:
    """Download missing files; existing identical files are skipped. Filter with e.g. ["val_*"]."""
    if OFFLINE:
        return
    ensure_dirs()
    snapshot_download(_repo(), repo_type="dataset", local_dir=ARTIFACTS_DIR, token=_token(), allow_patterns=allow_patterns)


def push_model(folder, name: str, card: str) -> str:
    """Publish a model folder (e.g. a LoRA adapter) with its model card as a public HF model repo; returns its URL."""
    if OFFLINE:
        return f"(offline) {name}"
    api = HfApi(token=_token())
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=folder, ignore_patterns=["log_history.json", "README.md"])
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    return f"https://huggingface.co/{repo}"
