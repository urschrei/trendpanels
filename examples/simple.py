"""Draw an ordinary multi-line chart with only the style sheet and a title."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import trendpanels as tp


def main() -> None:
    rng = np.random.default_rng(11)
    plt.style.use("trendpanels.paper")
    fig, ax = plt.subplots(layout="constrained")
    x = np.arange(2000, 2027)
    for i, name in enumerate(["Ink", "Rose", "Blue", "Ochre", "Violet"]):
        y = 10 * (4 - i) + np.cumsum(rng.normal(0, 1.2, x.size))
        (line,) = ax.plot(x, y)
        ax.plot(x[-1], y[-1], "o", color=line.get_color())
        ax.annotate(
            name, (x[-1], y[-1]), (6, 0), textcoords="offset points", va="center"
        )
    ax.set_ylabel("Simulated index")
    tp.panel_title(ax, "Five series", "simulated data")
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
