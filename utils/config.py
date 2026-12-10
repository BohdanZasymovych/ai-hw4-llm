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

# Fine-tuning (notebook 03): Qwen3 writes solutions of the train part, MamayLM learns them with LoRA.
TEACHER = "Qwen/Qwen3-4B-Instruct-2507"  # teacher only, never answers validation or test problems
TEACHER_SYSTEM = ("Розв'язуй українською мовою, коротко і по кроках, звичайним текстом без LaTeX і markdown. "
                  "Перевіряй кожне обчислення.")
TEACHER_SAMPLES = 4  # sampled solutions per problem
TEACHER_SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen's recommended values
TEACHER_DTYPE = "float16"  # Qwen3 is fine in float16, so it fits on one T4 and each GPU runs half of the problems
TEACHER_BATCH = 32
BASE = "mamay"  # best model of notebook 02
# Skills the task statement names as weak for both Gemma models (multi-digit addition and subtraction, decimals,
# rounding, reducing fractions); taken from the statement, not from validation results.
WEAK_SKILLS = ["N-ADD-MULTI", "N-SUB-MULTI", "D-ADD", "D-SUB", "D-MUL10", "N-ROUND", "F-REDUCE"]
PER_PROBLEM, PER_PROBLEM_WEAK = 2, 4  # distinct solutions kept per problem; the weak skills get more (oversampling)
# The main run and the ablations, each changing one factor: oversampling, answer check of the teacher solutions, and
# the share of train-part problems used ("problems", default 1; the smaller subsets are nested), which shows whether
# more problems (e.g. synthetic ones) would help.
VARIANTS = {"main": {"verify": True, "oversample": True},
            "no_oversample": {"verify": True, "oversample": False},
            "no_filter": {"verify": False, "oversample": True},
            "half": {"verify": True, "oversample": True, "problems": 0.5},
            "quarter": {"verify": True, "oversample": True, "problems": 0.25}}
VARIANT_LABELS = {"main": "SFT", "no_oversample": "SFT, no oversampling", "no_filter": "SFT, no answer check",
                  "half": "SFT, 50% of problems", "quarter": "SFT, 25% of problems"}
LORA = {"r": 32, "alpha": 32}
TRAIN = {"epochs": 2, "lr": 2e-4, "batch": 4, "grad_accum": 4, "max_len": 1536}

# Submission (notebook 04): every adapter answers the test set; the single submission uses FINAL, the best full-data
# adapter on validation (published in notebook 03), and the vote uses all adapters, a tie going to FINAL.
FINAL = "no_oversample"
TEST_MAX_TOKENS = 512  # the longest correct validation answer of the full-data adapters has about 400 tokens

CATEGORIES = ["correct", "typical error", "format", "no answer", "truncated", "other"]
CATEGORY_COLORS = {"correct": "#54A24B", "typical error": "#F2A93B", "format": "#72B7B2",
                   "no answer": "#9D9D9D", "truncated": "#B279A2", "other": "#E45756"}
