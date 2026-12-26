"""Draw a heat map with the colour map of the style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import trendpanels as tp

NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]


def main() -> None:
    rng = np.random.default_rng(4)
    plt.style.use("trendpanels.paper")
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    years = np.arange(2000, 2027)
    phase = np.linspace(0, 3, len(NAMES))[:, None]
    values = 50 + 35 * np.sin(np.linspace(0, 5, years.size) + phase)
    values += rng.normal(0, 6, values.shape)
    values[5, 8:11] = np.nan
    image = tp.heatmap(
        ax,
        values,
        aspect="auto",
        extent=(years[0] - 0.5, years[-1] + 0.5, len(NAMES) - 0.5, -0.5),
    )
    ax.set_yticks(range(len(NAMES)), NAMES)
    fig.colorbar(image, label="Simulated index")
    tp.panel_title(ax, "Eight series", "simulated data, with three absent years")
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
