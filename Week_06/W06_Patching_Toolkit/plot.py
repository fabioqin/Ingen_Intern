"""Rebuild the report figures from the saved tables on CPU."""

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .study import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#182f43"
BLUE = "#006b73"
RUST = "#b34322"
SCALE = LinearSegmentedColormap.from_list(
    "effect", ["#a43819", "#ec9366", "#f5f6f6", "#58b1b0", "#005466"], N=257
)
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
    }
)


def maps(panels, limit, name):
    residual = name == "residual"
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.85 if residual else 4.55))
    fig.subplots_adjust(left=0.068, right=0.91, bottom=0.16, top=0.88, wspace=0.18)
    for ax, (title, data) in zip(axes, panels):
        img = ax.imshow(data, cmap=SCALE, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_yticks(range(12))
        ax.set_xticks(range(data.shape[1]), data.columns)
        ax.set_title(title, pad=9, fontsize=12)
        ax.set_xlabel("Token position" if residual else "Head", labelpad=5)
        ax.tick_params(which="both", length=0)
        ax.set_yticks(np.arange(0.5, 11.5), minor=True)
        ax.set_xticks(np.arange(0.5, data.shape[1] - 0.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if residual:
            for (y, x), value in np.ndenumerate(data.to_numpy()):
                if abs(value) >= 0.1:
                    ax.text(
                        x,
                        y,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=9.3,
                        color="white" if abs(value) > 5.5 else INK,
                    )
    axes[0].set_ylabel("Layer", labelpad=4)
    bar = fig.colorbar(
        img,
        cax=fig.add_axes([0.928, 0.16, 0.016, 0.72]),
        ticks=np.arange(-limit, limit + 0.1, 2) if residual else np.arange(-3, 4),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def interpolation():
    data = pd.read_csv(OUT / "curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.72))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.81, bottom=0.24, wspace=0.23)
    for ax, kind in zip(axes, ("resid", "head")):
        d = data[data.kind == kind]
        r = d.iloc[0]
        label = (
            f"Block {r.layer} residual"
            if kind == "resid"
            else f"L{r.layer}H{r['head']}"
        )
        ax.set_title(f"{label} at position {r.pos}", fontsize=11, pad=8)
        ax.plot(d.alpha, d.exact, "o-", color=BLUE, ms=4, lw=2, label="Actual patch")
        ax.plot(d.alpha, d.estimate, "--", color=RUST, lw=2, label="Gradient estimate")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.set_xlabel("Clean activation mixed in (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#abbcc6")
        ax.tick_params(length=2)
        ax.grid(axis="y", color="#dae2e7", lw=0.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Change in logits")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(OUT / "curve.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    data = pd.read_csv(OUT / "sites.csv")
    heads = data[data.kind == "head"]
    maps(
        [
            (
                title,
                heads[heads.pos == pos].pivot(
                    index="layer", columns="head", values="exact"
                ),
            )
            for pos, title in [(9, "Repeated subject (9)"), (13, "Final token (13)")]
        ],
        3.2,
        "heads",
    )
    resid = data[data.kind == "resid"]
    maps(
        [
            (title, resid.pivot(index="layer", columns="pos", values=key))
            for key, title in [
                ("exact", "Actual patch"),
                ("estimate", "Gradient estimate"),
            ]
        ],
        8,
        "residual",
    )
    interpolation()


if __name__ == "__main__":
    main()
