"""Fixed train/validation split of train.csv, made once, cached and shared by all notebooks."""
import numpy as np

from .answers import answer_type
from .cache import cached
from .config import ANSWER_COL, SEED, SKILL_COL, VAL_FRAC
from .data import load_train


def get_split(val_frac: float = VAL_FRAC, seed: int = SEED) -> dict:
    """Row positions in train.csv: {"train": ..., "val": ...}, stratified by skill (or answer type if there is none).
    Use with `train.iloc[split["val"]]`."""
    def make():
        df = load_train()
        strata = df[SKILL_COL] if SKILL_COL and SKILL_COL in df else df[ANSWER_COL].map(answer_type)
        val = df.groupby(strata, group_keys=False).sample(frac=val_frac, random_state=seed).index
        train = df.index.difference(val)
        return {"train": train.tolist(), "val": sorted(val.tolist())}

    key = {"val_frac": val_frac, "seed": seed, "skill_col": SKILL_COL, "v": 1}
    split = cached("split", make, key=key, kind="json")
    return {k: np.array(v) for k, v in split.items()}
