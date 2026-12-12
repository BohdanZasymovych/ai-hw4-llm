"""Image of the final comparison table for the report (values copied from notebooks 02-04 and the Kaggle submissions page)."""
import matplotlib.pyplot as plt
from matplotlib import cm

# (configuration, validation accuracy %, Kaggle public score % or None if not submitted)
ROWS = [
    ("Gemma-3-4B-it / Few-shot", 85.0, None),
    ("MamayLM-4B / Chain-of-thought", 83.3, None),
    ("MamayLM-4B / Few-shot", 91.8, None),
    ("MamayLM-4B / SFT", 95.4, None),
    ("MamayLM-4B / SFT, no oversampling", 95.8, 94.007),
    ("MamayLM-4B / SFT, no answer check", 93.8, None),
    ("MamayLM-4B / SFT, 50% of problems", 96.1, None),
    ("MamayLM-4B / SFT, 25% of problems", 94.4, None),
    ("MamayLM-4B / vote of 5 adapters", 98.7, 97.378),
]


def save_table(path, vmin=80, vmax=100):
    rows = sorted(ROWS, key=lambda r: -r[1])
    cell = lambda v: "-" if v is None else f"{v:.1f}"
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(rows) + 0.8))
    ax.axis("off")
    table = ax.table(cellText=[[n, cell(v), cell(k)] for n, v, k in rows],
                     colLabels=["Configuration", "Validation accuracy, %", "Kaggle public, %"],
                     colWidths=[0.46, 0.30, 0.24], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    for j in range(3):
        table[0, j].set_facecolor("#DDDDDD")
        table[0, j].set_text_props(weight="bold")
    for i, (_, val, kaggle) in enumerate(rows, start=1):
        table[i, 0].set_text_props(ha="left")
        table[i, 0]._loc = "left"
        for j, v in [(1, val), (2, kaggle)]:
            if v is not None:
                table[i, j].set_facecolor(cm.RdYlGn((v - vmin) / (vmax - vmin)))
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    save_table("images/final_results.png")
