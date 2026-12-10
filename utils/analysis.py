"""Scoring and plots for comparing configurations (prompting strategies or fine-tuned models) on the validation split."""
import matplotlib.pyplot as plt
import pandas as pd

from .config import CATEGORIES, CATEGORY_COLORS
from .errors import classify


def score_runs(results: dict, val: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration and validation problem with its error category; `results` maps a label to outputs."""
    runs = pd.concat([df.assign(config=label) for label, df in results.items()])
    runs = runs.merge(val[["id", "skill", "statement", "answer", "typical_errors"]], on="id")
    runs[["category", "error_id"]] = runs.apply(classify, axis=1, result_type="expand")
    runs["correct"] = runs["category"] == "correct"
    return runs


def accuracy_table(runs: pd.DataFrame, configs: list) -> pd.DataFrame:
    g = runs.groupby("config")["correct"]
    return pd.DataFrame({"accuracy, %": (100 * g.mean()).round(1), "correct": g.sum(), "problems": g.size()}).loc[configs]


def paired_table(runs: pd.DataFrame, reference: str, configs: list) -> pd.DataFrame:
    """Against a reference configuration on the same problems: wrong answers fixed, correct ones broken, net change."""
    wide = runs.pivot(index="id", columns="config", values="correct")
    rows = {c: {"fixed": int((~wide[reference] & wide[c]).sum()), "broken": int((wide[reference] & ~wide[c]).sum())}
            for c in configs if c != reference}
    table = pd.DataFrame(rows).T
    return table.assign(net=table["fixed"] - table["broken"])


def plot_accuracy(table: pd.DataFrame, colors: list) -> None:
    ax = table["accuracy, %"].plot.barh(color=colors, figsize=(7, 0.45 * len(table) + 1))
    ax.invert_yaxis()
    labels = [f"{r['accuracy, %']:.1f}% ({r['correct']}/{r['problems']})" for _, r in table.astype(object).iterrows()]
    ax.bar_label(ax.containers[0], labels=labels, label_type="center")  # inside the bars, so they never hit the frame
    ax.set_xlim(0, 100)
    ax.set_xlabel("validation accuracy, %")
    ax.set_ylabel(None)
    plt.show()


def plot_skills(runs: pd.DataFrame, configs: list) -> None:
    """Accuracy per skill and configuration, skills sorted from hardest to easiest."""
    by_skill = runs.groupby(["skill", "config"])["correct"].mean().unstack()[configs]
    by_skill = by_skill.loc[by_skill.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(by_skill) + 2))
    image = ax.imshow(by_skill, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(configs)), configs, rotation=30, ha="right")
    ax.set_yticks(range(len(by_skill)), by_skill.index)
    fig.colorbar(image, label="accuracy")
    plt.show()


def plot_categories(runs: pd.DataFrame, configs: list) -> None:
    """Share of every error category per configuration."""
    categories = pd.crosstab(runs["config"], runs["category"], normalize="index").reindex(
        index=configs, columns=CATEGORIES, fill_value=0)
    categories.plot.barh(stacked=True, color=CATEGORY_COLORS, figsize=(8, 0.45 * len(configs) + 1))
    plt.gca().invert_yaxis()
    plt.xlabel("share of validation problems")
    plt.ylabel(None)
    plt.legend(title=None, loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def vote(preds: pd.DataFrame, tie: str) -> pd.Series:
    """Majority vote over the columns (one per model) for every row; among equally frequent answers, the answer of
    column `tie` if it is one of them, otherwise the one of the first such column."""
    def pick(row: pd.Series) -> str:
        counts = row.value_counts()
        top = set(counts[counts == counts.max()].index)
        return row[tie] if row[tie] in top else next(a for a in row if a in top)
    return preds.apply(pick, axis=1)
