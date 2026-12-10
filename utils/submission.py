"""Test predictions (notebook 04): every fine-tuned adapter answers test.csv in the same way as on validation, then
a single-model submission and a majority-vote submission are written in the format of sample_submission.csv."""
import pandas as pd

from .answers import is_canonical, normalize
from .cache import cached, is_cached
from .config import BASE, DTYPE, FINAL, MODELS, TEST_MAX_TOKENS, VARIANTS
from .data import load_sample, load_test
from .finetune import _adapter_key, _lanes, _launch, _missing, adapter_path
from .hub import sync_up
from .inference import LazyEngine, run_strategy
from .paths import ARTIFACTS_DIR

N_TEST_SHARDS = 4  # each adapter's test answers are cached and uploaded in parts, so a lost session loses little
ORDER = [FINAL, *(v for v in VARIANTS if v != FINAL)]  # the single submission first


def _test_args(variant: str, shard: int) -> dict:
    key = {"adapter": _adapter_key(variant), "strategy": "cot", "split": "test", "shard": f"{shard}/{N_TEST_SHARDS}",
           "max_tokens": TEST_MAX_TOKENS, "dtype": DTYPE, "v": 1}
    return {"name": f"test_ft_{variant}_{shard}", "key": key, "kind": "jsonl"}


def _cached(variant: str) -> bool:
    return all(is_cached(**_test_args(variant, s)) for s in range(N_TEST_SHARDS))


def predict(variant: str) -> None:
    """Worker job: greedy answers of one adapter to the test set, cached and uploaded part by part."""
    test = load_test()
    engine = LazyEngine(MODELS[BASE], adapter=str(adapter_path(variant) or _missing()))
    for shard in range(N_TEST_SHARDS):
        part = test.iloc[shard::N_TEST_SHARDS]
        cached(fn=lambda: run_strategy(engine, "cot", part, None, max_tokens=TEST_MAX_TOKENS),
               **_test_args(variant, shard))
        sync_up()


def run_predictions(variants: list[str] = ORDER) -> None:
    """Test answers of the adapters, one after another (the float32 model needs both GPUs)."""
    jobs = [["predict", v] for v in variants if not _cached(v)]
    if jobs:
        _launch(jobs, _lanes(2))
    print("all test answers are ready")


def load_test_preds(variant: str) -> pd.DataFrame:
    return pd.concat([cached(fn=_missing, quiet=True, **_test_args(variant, s)) for s in range(N_TEST_SHARDS)],
                     ignore_index=True)


def write_submission(pred: pd.Series, name: str) -> pd.DataFrame:
    """id,answer in the order of sample_submission.csv; '0' where there is no answer. Checked before saving."""
    sample = load_sample()
    sub = pd.DataFrame({"id": sample["id"], "answer": sample["id"].map(pred).fillna("0").map(normalize)})
    assert set(sub["id"]) == set(load_test()["id"]) and sub["id"].is_unique, "the ids differ from test.csv"
    assert sub["answer"].map(is_canonical).all(), "answers not in the canonical format"
    path = ARTIFACTS_DIR / "submissions" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return sub
