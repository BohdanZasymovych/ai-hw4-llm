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

# Models and prompting strategies compared in notebook 02.
MODELS = {"gemma": "google/gemma-3-4b-it", "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"}
MODEL_LABELS = {"gemma": "Gemma-3-4B-it", "mamay": "MamayLM-4B"}
MODEL_COLORS = {"gemma": "#4C78A8", "mamay": "#F2A93B"}
STRATEGIES = ["zero_shot", "cot", "few_shot", "tool"]
STRATEGY_LABELS = {"zero_shot": "Zero-shot", "cot": "Chain-of-thought", "few_shot": "Few-shot", "tool": "Tool use"}
MAX_TOKENS = {"zero_shot": 256, "cot": 1024, "few_shot": 1024, "tool": 512}
N_SHOTS = 3  # same-skill examples from the train part, fixed by SEED
DTYPE = "float32"  # Gemma 3 overflows in float16 and the T4 has no bfloat16; the 17 GB of weights are split over both GPUs
BATCH_SIZE = 16  # prompts per generate call; halved automatically on out-of-memory

CATEGORIES = ["correct", "typical error", "format", "no answer", "truncated", "other"]
CATEGORY_COLORS = {"correct": "#54A24B", "typical error": "#F2A93B", "format": "#72B7B2",
                   "no answer": "#9D9D9D", "truncated": "#B279A2", "other": "#E45756"}
