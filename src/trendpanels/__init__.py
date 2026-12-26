"""Matplotlib style and helpers after "Joy, Hope, and Despair" by Julien Migozzi.

Importing the package registers the bundled fonts and the colour map with Matplotlib.
"""

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, LinearSegmentedColormap
from matplotlib.dates import date2num
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.layout_engine import ConstrainedLayoutEngine
from numpy.typing import ArrayLike, NDArray

PAPER = "#f4f0e5"
INK = "#1e1a17"
MUTED = "#74695e"
GRID = "#e5dccd"
DOT = "#2b2b2b"
CRIMSON = "#ce1530"
GOLD = "#caa228"

DOT_ALPHA = 0.75
WASH_ALPHA = 0.16
HAIRLINE = 0.36
RULE = 0.52
TREND = 1.2

DISPLAY = "Cinzel"
TEXT = "EB Garamond"
DATA = "Fira Sans Condensed"

for _font in sorted((Path(__file__).parent / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(_font)


# The lightness decreases in equal steps, and CRIMSON is on the curve in Oklab. The
# light end is darker than PAPER, thus the lowest values and NaN look different.
_CRIMSON_MAP = LinearSegmentedColormap.from_list(
    "trendpanels.crimson",
    [
        "#e5d0b5",
        "#e3ac93",
        "#df8772",
        "#d95d54",
        "#d02535",
        "#ac152b",
        "#851224",
        "#600f1d",
        "#3d0a16",
    ],
)
# The two sides have the same lightness at the same distance from the centre. The
# centre is darker than PAPER, thus the baseline and NaN look different. An odd
# number of colours gives the centre its own colour.
_BLUE_CRIMSON_MAP = LinearSegmentedColormap.from_list(
    "trendpanels.blue_crimson",
    [
        "#0c446e",
        "#145c92",
        "#2b75b0",
        "#5f8fb8",
        "#8ba7be",
        "#b7c0c3",
        "#e3d8c6",
        "#e4b0a0",
        "#e1877b",
        "#da5b57",
        "#ce1931",
        "#a41329",
        "#7a1022",
    ],
    N=257,
)
for _cmap in (_CRIMSON_MAP, _BLUE_CRIMSON_MAP):
    mpl.colormaps.register(_cmap, force=True)
    mpl.colormaps.register(_cmap.reversed(), force=True)


def trend(
    y: ArrayLike, window: int = 3, weights: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Return the centred moving average of ``y``.

    The window is shorter at the two ends. NaN values are ignored. A NaN weight
    is the same as a weight of zero.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd number, not {window}")
    values = np.asarray(y, dtype=float)
    w = np.ones_like(values) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != values.shape:
        raise ValueError("weights must have the same shape as y")
    w = np.where(np.isnan(values), 0.0, np.nan_to_num(w))
    kernel = np.ones(window)
    half = window // 2
    end = half + values.size
    total = np.convolve(np.nan_to_num(values) * w, kernel)[half:end]
    count = np.convolve(w, kernel)[half:end]
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def _x_values(ax: Axes, x: ArrayLike) -> NDArray[np.float64]:
    """Return ``x`` as axis values. Dates set the date scale of the axis."""
    ax.xaxis.update_units(x)
    return np.asarray(ax.xaxis.convert_units(x), dtype=float)


def _gaps(xs: NDArray[np.float64], step: float | None, most: int) -> NDArray[np.intp]:
    """Return the insertion index of each absent point, ``most`` or fewer per gap."""
    spacing = np.abs(np.diff(xs))
    if spacing.size == 0:
        return np.empty(0, dtype=np.intp)
    if step is None:
        step = float(np.median(spacing))
    if not step > 0:
        return np.empty(0, dtype=np.intp)
    # Round half up, thus an interval of 1.5 steps is a gap.
    absent = np.clip(np.floor(spacing / step + 0.5) - 1, 0, most).astype(np.intp)
    return np.repeat(np.arange(1, xs.size), absent)


def plot_trend(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    smooth: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    highlight: ArrayLike | None = None,
    step: float | None = None,
    window: int = 3,
    baseline: float = 0,
    above: str | None = CRIMSON,
    below: str | None = None,
) -> None:
    """Draw one panel: yearly dots, the trend, and a wash between it and the baseline.

    ``window`` is the number of points in the moving average. ``smooth`` replaces
    the moving average. ``weights`` sets the dot area and weights the moving
    average. ``highlight`` is a boolean mask of the points to show in gold.

    ``above`` and ``below`` are the colours of the wash on each side of
    ``baseline``. Use None for no wash.

    ``x`` can contain numbers or dates, in order. The lines stop where a value is
    NaN or a point is absent. ``step`` is the interval between points, in days for
    dates; the default is the median interval. Use ``np.inf`` to join all points.
    """
    xs = _x_values(ax, x)
    ys = np.asarray(y, dtype=float)
    # More absent points than half the window have no effect on the trend.
    absent = _gaps(xs, step, most=max(1, window // 2))
    line_xs = np.insert(xs, absent, np.nan)
    line_ys = np.insert(ys, absent, np.nan)
    if smooth is None:
        w = np.ones_like(ys) if weights is None else np.asarray(weights, dtype=float)
        line = trend(line_ys, window, weights=np.insert(w, absent, 0))
        line[np.isnan(line_ys)] = np.nan
    else:
        line = np.insert(np.asarray(smooth, dtype=float), absent, np.nan)
    gold = (
        np.zeros(xs.shape, dtype=bool)
        if highlight is None
        else np.asarray(highlight, dtype=bool)
    )
    if weights is None:
        area = np.full(xs.shape, 6.0)
    else:
        share = np.nan_to_num(np.asarray(weights, dtype=float))
        area = 2.0 + 12.0 * share / (share.max(initial=0) or 1)

    for colour, where in ((above, line >= baseline), (below, line <= baseline)):
        if colour is not None:
            ax.fill_between(
                line_xs,
                line,
                baseline,
                where=where,
                interpolate=True,
                color=colour,
                alpha=WASH_ALPHA,
                linewidth=0,
                zorder=1,
            )
    ax.axhline(baseline, color=INK, linewidth=RULE, zorder=2)
    ax.plot(line_xs, line_ys, color=MUTED, alpha=0.6, linewidth=HAIRLINE, zorder=2.5)
    ax.plot(line_xs, line, color=INK, linewidth=TREND, zorder=3)
    ax.scatter(
        xs[~gold],
        ys[~gold],
        s=area[~gold],
        color=DOT,
        alpha=DOT_ALPHA,
        linewidths=0,
        zorder=4,
    )
    ax.scatter(
        xs[gold],
        ys[gold],
        s=30,
        facecolor=GOLD,
        edgecolor=INK,
        linewidths=RULE,
        zorder=5,
    )


def heatmap(
    ax: Axes,
    values: ArrayLike,
    *,
    baseline: float | None = None,
    limit: float | None = None,
    **kwargs: Any,
) -> AxesImage:
    """Draw ``values`` with ``imshow`` and hide the grid, which would be on top.

    With ``baseline``, the colours are blue below it and crimson above it, on one
    scale. ``limit`` is the difference from the baseline that has the strongest
    colour; the default is the largest difference. Use the same ``limit`` to
    compare heat maps.

    The other keyword arguments go to ``imshow``. Give the result to
    ``fig.colorbar``.
    """
    data = np.ma.masked_invalid(values)
    if baseline is None:
        if limit is not None:
            raise ValueError("limit has no effect without baseline")
    else:
        if "norm" in kwargs:
            raise ValueError("use baseline or norm, not both")
        if limit is None:
            differences = np.abs(data.compressed() - baseline)
            limit = float(differences.max(initial=0)) or 1.0
        elif not limit > 0:
            raise ValueError(f"limit must be positive, not {limit}")
        kwargs.setdefault("cmap", _BLUE_CRIMSON_MAP.name)
        kwargs["norm"] = CenteredNorm(baseline, limit)
    ax.grid(False)
    return ax.imshow(data, **kwargs)


def panel_title(ax: Axes, title: str, stats: str | None = None) -> None:
    """Set a capitalised display title, with an optional line of figures below it."""
    ax.set_title(title.upper(), fontfamily=DISPLAY)
    if stats is not None:
        ax.annotate(
            stats,
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=MUTED,
            fontfamily=DATA,
            fontsize=8,
        )


def panels(
    n: int,
    ncols: int | None = None,
    *,
    figsize: tuple[float, float] | None = None,
    sharex: bool | Literal["none", "all", "row", "col"] = True,
    sharey: bool | Literal["none", "all", "row", "col"] = True,
) -> tuple[Figure, list[Axes]]:
    """Return a figure and ``n`` panels in rows of ``ncols``.

    The figure uses constrained layout, thus ``headline`` and ``footer`` can
    reserve their space. All panels show their tick labels.
    """
    if n < 1:
        raise ValueError(f"n must be positive, not {n}")
    if ncols is None:
        ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)
    fig, grid = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (3.2 * ncols, 2.8 * nrows + 1),
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    engine = fig.get_layout_engine()
    assert isinstance(engine, ConstrainedLayoutEngine)
    engine.set(w_pad=0.1, h_pad=0.1, rect=(0.02, 0.02, 0.96, 0.96))
    axes = list(grid.flat)
    for ax in axes[n:]:
        ax.remove()
    for ax in axes[:n]:
        ax.tick_params(labelbottom=True, labelleft=True)
    return fig, axes[:n]


def reserve(fig: Figure, *, top: float = 0, bottom: float = 0) -> None:
    """Keep the panels out of the top and bottom of the figure.

    The sizes are fractions of the figure height. This has no effect without
    constrained layout.
    """
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        left, low, width, height = engine.get()["rect"]
        high = min(low + height, 1 - top)
        low = max(low, bottom)
        engine.set(rect=(left, low, width, high - low))


def headline(
    fig: Figure, title: str, subtitle: str | None = None, *, size: float | None = None
) -> None:
    """Centre a display title and an italic subtitle at the top of the figure.

    The default ``size`` is 35 points, or less if the figure is narrower than 12
    inches. Constrained layout moves the panels below the text.
    """
    if size is None:
        size = 35 * min(1, fig.get_figwidth() / 12)
    line = size / (fig.get_figheight() * 72)
    fig.text(
        0.5,
        1 - 1.71 * line,
        title.upper(),
        ha="center",
        fontfamily=DISPLAY,
        fontsize=size,
    )
    if subtitle is not None:
        fig.text(
            0.5,
            1 - 2.42 * line,
            subtitle,
            ha="center",
            fontfamily=TEXT,
            fontstyle="italic",
            fontsize=size * 0.486,
        )
    reserve(fig, top=(2.1 if subtitle is None else 2.9) * line)


def footer(
    fig: Figure,
    left: str = "",
    right: str = "",
    *,
    span: tuple[float, float] = (0.035, 0.974),
) -> None:
    """Put notes at the bottom left and credits at the bottom right of the figure.

    ``span`` gives the left and right limits as fractions of the figure width.
    Constrained layout moves the panels above the text.
    """
    size = 9.6
    height = fig.get_figheight() * 72
    y = min(27 / height, 1 / 32)
    fig.text(span[0], y, left, color=MUTED, fontfamily=TEXT, fontsize=size)
    fig.text(span[1], y, right, ha="right", color=MUTED, fontfamily=TEXT, fontsize=size)
    reserve(fig, bottom=y + 1.5 * size / height)


def callout(
    ax: Axes, text: str, xy: tuple[float, float], xytext: tuple[float, float]
) -> None:
    """Label the data point ``xy`` with a thin leader that ends in a dot.

    ``xytext`` is in data coordinates. The text goes on the far side of it.
    """
    left = xytext[0] < xy[0]
    ax.plot(
        [xytext[0], xy[0]],
        [xytext[1], xy[1]],
        color=MUTED,
        linewidth=HAIRLINE,
        clip_on=False,
        scalex=False,
        scaley=False,
        zorder=6,
    )
    ax.plot(
        *xy,
        "o",
        color=MUTED,
        markersize=1.6,
        clip_on=False,
        scalex=False,
        scaley=False,
        zorder=6,
    )
    ax.annotate(
        text,
        xytext,
        xytext=(-7 if left else 7, 0),
        textcoords="offset points",
        ha="right" if left else "left",
        va="center",
        fontfamily=TEXT,
        fontsize=11.5,
        annotation_clip=False,
    )


def _spread(positions: NDArray[np.float64], gap: float) -> NDArray[np.float64]:
    """Return the nearest positions that are ``gap`` or more apart, in the same order."""
    order = np.argsort(positions, kind="stable")
    offsets = gap * np.arange(positions.size)
    # Merge adjacent blocks until their means increase (isotonic regression).
    blocks: list[tuple[float, int]] = []
    for value in positions[order] - offsets:
        mean, size = float(value), 1
        while blocks and blocks[-1][0] > mean:
            previous, count = blocks.pop()
            mean = (previous * count + mean * size) / (count + size)
            size += count
        blocks.append((mean, size))
    result = np.empty_like(positions)
    means = [mean for mean, _ in blocks]
    sizes = [size for _, size in blocks]
    result[order] = np.repeat(means, sizes) + offsets
    return result


def label_ends(ax: Axes, *, fontsize: float = 8) -> None:
    """Write the label of each line at its last point, in place of a legend.

    Labels that would overlap move apart. Draw all lines and set the scale and
    the title first, because the positions come from the current layout.
    """
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("the axes must be part of a figure")
    ends = []
    for line in ax.get_lines():
        xy = np.asarray(line.get_xydata(), dtype=float)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if xy.size and not str(line.get_label()).startswith("_"):
            ends.append((line, xy[-1]))
    if not ends:
        return
    fig.draw_without_rendering()
    points = 72 / fig.dpi
    heights = ax.transData.transform([xy for _, xy in ends])[:, 1] * points
    shifts = _spread(heights, 1.2 * fontsize) - heights
    for (line, xy), shift in zip(ends, shifts, strict=True):
        ax.plot(
            *xy,
            "o",
            color=line.get_color(),
            clip_on=False,
            scalex=False,
            scaley=False,
            zorder=line.get_zorder(),
        )
        ax.annotate(
            str(line.get_label()),
            (xy[0], xy[1]),
            xytext=(6, shift),
            textcoords="offset points",
            va="center",
            fontsize=fontsize,
            annotation_clip=False,
        )


def mark_off_scale(ax: Axes, x: ArrayLike, y: ArrayLike, *, fmt: str = ".0f") -> None:
    """Mark each point that is off the y-axis with an arrow and its value.

    Set the y-limits first. ``fmt`` is the format specification of the value.
    """
    bottom, top = ax.get_ylim()
    low, high = sorted((bottom, top))
    for xi, yi in zip(_x_values(ax, x), np.asarray(y, float), strict=True):
        if yi < low:
            edge = low
        elif yi > high:
            edge = high
        else:
            continue
        inward = 1 if edge == bottom else -1
        ax.annotate(
            "",
            (xi, edge),
            xytext=(0, 15 * inward),
            textcoords="offset points",
            arrowprops={
                "arrowstyle": "-|>,head_width=0.13,head_length=0.26",
                "color": INK,
                "linewidth": RULE,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=6,
        )
        ax.annotate(
            format(yi, fmt),
            (xi, edge),
            xytext=(3, 3 * inward),
            textcoords="offset points",
            va="baseline" if inward == 1 else "top",
            fontsize=7,
            zorder=6,
        )


def year_axis(ax: Axes, years: Sequence[int]) -> None:
    """Set year ticks with vertical labels.

    On a date axis, each tick is at the start of the year.
    """
    ticks: ArrayLike = years
    if ax.xaxis.have_units():
        ticks = date2num([date(year, 1, 1) for year in years])
    ax.set_xticks(ticks, [str(year) for year in years], rotation=90)
