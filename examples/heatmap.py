"""Draw heat maps with the two colour maps of the style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import trendpanels as tp

NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]


def main() -> None:
    rng = np.random.default_rng(4)
    plt.style.use("trendpanels.paper")
    fig, (top, bottom) = plt.subplots(2, figsize=(7, 7.2), layout="constrained")
    years = np.arange(2000, 2027)
    phase = np.linspace(0, 3, len(NAMES))[:, None]
    values = 50 + 35 * np.sin(np.linspace(0, 5, years.size) + phase)
    values += rng.normal(0, 6, values.shape)
    values[5, 8:11] = np.nan
    extent = (years[0] - 0.5, years[-1] + 0.5, len(NAMES) - 0.5, -0.5)

    image = tp.heatmap(top, values, aspect="auto", extent=extent)
    fig.colorbar(image, label="Simulated index")
    tp.panel_title(top, "Values", "simulated data, with three absent years")

    image = tp.heatmap(bottom, values, baseline=50, aspect="auto", extent=extent)
    fig.colorbar(image, label="Simulated index")
    tp.panel_title(bottom, "Differences", "the same data, with a baseline of 50")

    for ax in (top, bottom):
        ax.set_yticks(range(len(NAMES)), NAMES)
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
