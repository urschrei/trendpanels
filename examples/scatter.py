"""Draw one group of points in each panel, with the other groups behind it."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import trendpanels as tp

NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]


def main() -> None:
    rng = np.random.default_rng(3)
    plt.style.use("trendpanels.paper")
    groups = {}
    for i, name in enumerate(NAMES):
        x = rng.normal(size=40)
        y = 0.6 * x + rng.normal(0, 0.7, x.size)
        groups[name] = (x + 0.8 * i, y - 0.3 * i)

    fig, axes = tp.panels(len(groups), 5, figsize=(13, 4.2))
    for ax, (name, (x, y)) in zip(axes, groups.items(), strict=True):
        for other, points in groups.items():
            if other != name:
                ax.scatter(*points, s=10, color=tp.GRID, linewidths=0, zorder=1)
        ax.scatter(x, y, s=20, color=tp.CRIMSON, alpha=0.75, linewidths=0)
        tp.panel_title(ax, name, f"{x.size} points")
    tp.headline(fig, "Five simulated groups", "One group in each panel", size=24)
    tp.footer(fig, "Simulated data.")
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
