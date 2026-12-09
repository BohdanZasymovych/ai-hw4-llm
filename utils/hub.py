"""Share the artifacts folder between Kaggle and the laptop through a private HF dataset repo.

Call sync_down() at the top of a notebook and sync_up() after expensive steps.
Auth: HF_TOKEN env var, `hf auth login` locally, or a Kaggle secret named HF_TOKEN.
Repo: env var HW4_HF_REPO (e.g. "user/hw4-artifacts").
"""
import os

from huggingface_hub import HfApi, snapshot_download

from .paths import ARTIFACTS_DIR, ENV, ensure_dirs


def _token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if ENV == "kaggle":
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    return None  # falls back to the `hf auth login` token


def _repo() -> str:
    repo = os.environ.get("HW4_HF_REPO")
    if not repo:
        raise RuntimeError("Set HW4_HF_REPO, e.g. 'user/hw4-artifacts'")
    return repo


def sync_up() -> None:
    """Upload new or changed files of the artifacts folder."""
    api = HfApi(token=_token())
    api.create_repo(_repo(), repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=_repo(), repo_type="dataset", folder_path=ARTIFACTS_DIR, ignore_patterns=["*.tmp", "**/checkpoint-*/**"])


def sync_down(allow_patterns: list[str] | None = None) -> None:
    """Download missing files; existing identical files are skipped. Filter with e.g. ["val_*"]."""
    ensure_dirs()
    snapshot_download(_repo(), repo_type="dataset", local_dir=ARTIFACTS_DIR, token=_token(), allow_patterns=allow_patterns)
