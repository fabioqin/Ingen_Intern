import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parents[1] / "W04_Logit_Lens_Figures"
    with (folder / "ranks.csv").open() as file:
        rows = list(csv.reader(file))
    ranks = np.array([row[3:] for row in rows[1:]], dtype=int)
    layers = np.arange(ranks.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(f"GPT-2 small  |  First token of the capital  ·  {len(ranks)} prompts")
    axes[0].plot(layers, np.median(ranks, axis=0), "o-", color="#146682")
    axes[0].set_yscale("log")
    axes[0].set_title("Median rank (lower is better)")
    for k, color in [(1, "#146682"), (10, "#aa491b")]:
        hits = (ranks <= k).sum(axis=0)
        axes[1].plot(layers, hits, "o-", color=color, label=f"Top {k}")
    axes[1].set_title("Prompts within each cutoff")
    axes[1].set_ylim(0, len(ranks))
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(layers)
        ax.set_xlabel("Block index")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(folder / "recall.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
