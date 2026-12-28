"""Draw a simulated ten-panel figure that has the layout of the original."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import trendpanels as tp

NAMES = [
    "Alpha",
    "Beta",
    "Gamma",
    "Delta",
    "Epsilon",
    "Zeta",
    "Eta",
    "Theta",
    "Iota",
    "Kappa",
]
LETTERS = "αβγδεζηθικ"
LEVELS = [14, 6, 4, 2, 1, -2, -6, -7, -11, -22]
YEARS = np.arange(1986, 2027)


def main() -> None:
    rng = np.random.default_rng(15)
    plt.style.use("trendpanels.paper")
    fig, axes = tp.panels(len(NAMES), 5, figsize=(20, 12), sharey="row")
    for i, (ax, name, level) in enumerate(zip(axes, NAMES, LEVELS, strict=True)):
        samples = rng.integers(3, 15, YEARS.size)
        drift = 6 * np.sin(
            np.linspace(0, rng.uniform(5, 11), YEARS.size) + rng.uniform(0, 6)
        )
        difference = level + drift + rng.normal(0, 5 if i < 9 else 16, YEARS.size)
        selected = np.zeros(YEARS.size, bool)
        if i < 4:
            top = np.argsort(difference)[-9:]
            selected[rng.choice(top, 4 - i, replace=False)] = True
        tp.plot_trend(ax, YEARS, difference, weights=samples, highlight=selected)
        ax.set_xlim(1984, 2027)
        ax.set_ylim(*((-20, 35) if i < 5 else (-50, 21)))
        ax.set_yticks(range(-20, 31, 10) if i < 5 else range(-50, 21, 10))
        tp.year_axis(ax, range(1987, 2028, 4))
        tp.mark_off_scale(ax, YEARS, difference)
        mean = np.average(difference, weights=samples)
        tp.panel_title(ax, name, f"{mean:+.1f} from baseline · {samples.sum()} samples")
        # Cinzel has no Greek letters, and panel_title would capitalise them.
        ax.set_title(f"{name.upper()} {LETTERS[i]}", fontfamily=[tp.DISPLAY, tp.TEXT])

    tp.reserve(fig, top=0.25)
    key = fig.add_axes((0.4125, 0.7655, 0.186, 0.089))
    x = np.arange(12)
    y = np.array([-14, -3, -9, 3, 0, 13, 16, 22, 11, 16, 4, 12])
    line = np.array([-10, -8, -4, -1, 3, 8, 13, 16, 15, 11, 8, 9])
    tp.plot_trend(key, x, y, smooth=line, weights=x % 5 + 2, highlight=x == 7)
    key.set_xlim(-0.6, 11.2)
    key.set_ylim(-16, 24)
    key.set_axis_off()
    tp.callout(key, "0: equal to the baseline", (-0.6, 0), (-1.2, 7))
    tp.callout(
        key, "one year: mean difference from the baseline", (0.8, -3), (-1.2, -4)
    )
    tp.callout(key, "highlighted year", (7.3, 22), (11.9, 21))
    tp.callout(key, "three-year trend", (11, 9), (11.9, 12))
    tp.callout(key, "red: trend above the baseline", (9.5, 3), (11.9, 2))
    fig.text(
        0.504, 0.871, "HOW TO READ", ha="center", fontfamily=tp.DISPLAY, fontsize=11.5
    )

    tp.headline(fig, "Ten simulated series", "Yearly differences from a baseline")
    tp.footer(fig, "Simulated data.")
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
