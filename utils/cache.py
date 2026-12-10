"""Cache results of long steps (inference, training, teacher generation) on disk.

    KEY = {"model": "mamay", "prompt": "cot", "split": "val", "v": 1}
    df = cached("val_mamay_cot", lambda: generate(val), key=KEY, kind="jsonl")
    adapter = artifact_dir("lora_sft", key=KEY)   # skip training if it is non-empty

`key` lists everything that changes the result (model, prompt, decoding, split, seed).
It is saved as <name>.key.json next to the result; if it differs, the step is recomputed.
Code changes are NOT detected: bump a "v" entry in the key, or pass force=True.
Results can be shared between machines with utils.hub (sync_down / sync_up).
"""
import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .paths import ARTIFACTS_DIR, EXTRA_ARTIFACT_DIRS, ensure_dirs

_EXT = {"pickle": ".pkl", "json": ".json", "jsonl": ".jsonl"}


def _save(obj: Any, path: Path, kind: str) -> None:
    tmp = path.with_name(path.name + ".tmp")  # write then rename: no half-written files
    if kind == "jsonl":
        obj.to_json(tmp, orient="records", lines=True, force_ascii=False)
    elif kind == "json":
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load(path: Path, kind: str) -> Any:
    if kind == "jsonl":
        return pd.read_json(path, orient="records", lines=True, dtype=False)
    if kind == "json":
        return json.loads(path.read_text())
    with open(path, "rb") as f:
        return pickle.load(f)


def _norm_key(key: dict) -> dict:
    return json.loads(json.dumps(key, sort_keys=True, default=str))


def _key_path(base: Path, name: str) -> Path:
    return base / f"{name}.key.json"


def _key_matches(base: Path, name: str, key: dict) -> bool:
    path = _key_path(base, name)
    return path.exists() and json.loads(path.read_text()) == _norm_key(key)


def _write_key(name: str, key: dict) -> None:
    _key_path(ARTIFACTS_DIR, name).write_text(json.dumps(_norm_key(key), indent=2))


def artifact_dir(name: str, key: dict) -> Path:
    """Directory for models/checkpoints. Reuses an existing copy only if its saved key matches;
    a stale local copy is emptied. Skip training if the returned dir is non-empty."""
    for base in (ARTIFACTS_DIR, *EXTRA_ARTIFACT_DIRS):
        path = base / name
        if path.is_dir() and any(path.iterdir()) and _key_matches(base, name, key):
            return path
    path = ARTIFACTS_DIR / name
    if path.exists():
        print(f"[cache] key changed, clearing {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    _write_key(name, key)
    return path


def find_artifact(name: str, key: dict, marker: str) -> Path | None:
    """A finished artifact dir: it holds `marker` (the file written last) and its key matches. None if there is none."""
    for base in (ARTIFACTS_DIR, *EXTRA_ARTIFACT_DIRS):
        if (base / name / marker).exists() and _key_matches(base, name, key):
            return base / name
    return None


def is_cached(name: str, key: dict, kind: str = "pickle") -> bool:
    return any((base / f"{name}{_EXT[kind]}").exists() and _key_matches(base, name, key)
               for base in (ARTIFACTS_DIR, *EXTRA_ARTIFACT_DIRS))


def cached(name: str, fn: Callable[[], Any], *, key: dict, kind: str = "pickle", force: bool = False,
           quiet: bool = False) -> Any:
    """Return the saved result for `name` if its key matches `key`; otherwise run `fn()`, save and return it.
    `quiet` hides the message about a loaded result."""
    if kind not in _EXT:
        raise ValueError(f"kind must be one of {list(_EXT)}")
    ensure_dirs()
    if not force:
        for base in (ARTIFACTS_DIR, *EXTRA_ARTIFACT_DIRS):
            path = base / f"{name}{_EXT[kind]}"
            if path.exists() and _key_matches(base, name, key):
                if not quiet:
                    print(f"[cache] loaded {path.name}")
                return _load(path, kind)
            if path.exists():
                print(f"[cache] key changed for {path.name}, recomputing")
    result = fn()
    _save(result, ARTIFACTS_DIR / f"{name}{_EXT[kind]}", kind)
    _write_key(name, key)
    print(f"[cache] saved {name}{_EXT[kind]}")
    return result
