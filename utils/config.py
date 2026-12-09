"""Settings shared by all notebooks. Changing one recomputes every cached step whose key uses it."""
SEED = 42
VAL_FRAC = 0.2  # share of train.csv held out as the fixed validation split

# Column names of train.csv / test.csv. Check them in notebook 01 and fix here if they differ.
ID_COL = "id"
PROBLEM_COL = "statement"
ANSWER_COL = "answer"
SKILL_COL = "skill"  # set to None if train.csv has no skill column

ANSWER_TYPES = ["integer", "decimal", "fraction"]
ANSWER_COLORS = {"integer": "#4C78A8", "decimal": "#F2A93B", "fraction": "#E45756"}
