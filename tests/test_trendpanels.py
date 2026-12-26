import itertools
import subprocess
import sys
from datetime import date

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import font_manager
from matplotlib.collections import PathCollection
from matplotlib.dates import date2num
from matplotlib.text import Annotation

import trendpanels as tp


@pytest.fixture(autouse=True)
def _style():
    with plt.style.context("trendpanels.paper"):
        yield
    plt.close("all")


@pytest.mark.parametrize("family", [tp.DISPLAY, tp.TEXT, tp.DATA])
def test_fonts_come_from_the_package(family):
    path = font_manager.findfont(family, fallback_to_default=False)
    assert "trendpanels" in path


def test_style_registers_its_resources_without_an_explicit_import():
    code = (
        "import matplotlib.pyplot as plt\n"
        "from matplotlib import font_manager\n"
        "plt.style.use('trendpanels.paper')\n"
        f"print(font_manager.findfont({tp.DISPLAY!r}, fallback_to_default=False))\n"
        "plt.get_cmap()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "trendpanels" in result.stdout


def test_style_sets_the_paper_colour():
    assert mpl.colors.same_color(mpl.rcParams["axes.facecolor"], tp.PAPER)
    assert mpl.colors.same_color(mpl.rcParams["grid.color"], tp.GRID)


def test_trend_shortens_the_window_at_the_ends():
    np.testing.assert_allclose(tp.trend([0, 3, 6, 0]), [1.5, 3, 3, 3])


def test_trend_uses_weights_and_ignores_nan():
    np.testing.assert_allclose(tp.trend([0, 4], weights=[1, 3]), [3, 3])
    np.testing.assert_allclose(tp.trend([2, np.nan, 4]), [2, 3, 4])
    assert np.isnan(tp.trend([np.nan, np.nan, np.nan, 1])[0])


@pytest.mark.parametrize("window", [0, 2, -1])
def test_trend_rejects_a_window_that_has_no_centre(window):
    with pytest.raises(ValueError, match="odd"):
        tp.trend([1, 2, 3], window=window)


def test_wash_stops_at_zero():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1, 2], [-5, 5, -5], smooth=[-5, 5, -5])
    vertices = np.asarray(ax.collections[0].get_paths()[0].vertices)
    assert vertices[:, 1].min() == pytest.approx(0)
    assert vertices[:, 0].min() == pytest.approx(0.5)


def test_highlighted_points_are_gold():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1, 2], [1, 2, 3], highlight=[False, True, False])
    gold = ax.collections[-1]
    assert np.asarray(gold.get_offsets()).shape == (1, 2)
    assert mpl.colors.to_hex(np.asarray(gold.get_facecolor())[0]) == tp.GOLD


def trend_line(ax):
    return next(ln for ln in ax.lines if ln.get_linewidth() == tp.TREND)


def test_a_nan_weight_is_a_weight_of_zero():
    np.testing.assert_allclose(
        tp.trend([1, 5, 3], weights=[1, np.nan, 1]),
        tp.trend([1, 5, 3], weights=[1, 0, 1]),
    )


@pytest.mark.parametrize(
    "years",
    [
        np.arange("2000", "2004", dtype="datetime64[Y]"),
        [date(year, 1, 1) for year in range(2000, 2004)],
    ],
    ids=["datetime64", "date"],
)
def test_dates_give_a_date_axis(years):
    fig, ax = plt.subplots()
    tp.plot_trend(ax, years, [1, 2, 3, 4])
    fig.canvas.draw()
    assert trend_line(ax).get_xdata()[0] == date2num(date(2000, 1, 1))
    assert any(t.get_text().startswith("2001") for t in ax.get_xticklabels())
    tp.year_axis(ax, [2000, 2002])
    np.testing.assert_allclose(
        ax.get_xticks(), date2num([date(2000, 1, 1), date(2002, 1, 1)])
    )
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2000", "2002"]


def test_lines_stop_at_absent_years():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [2000, 2001, 2002, 2010, 2011], [1, 1, 1, 9, 9])
    np.testing.assert_allclose(
        trend_line(ax).get_ydata(), [1, 1, 1, np.nan, 9, 9], equal_nan=True
    )


def test_lines_stop_at_nan_values():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1, 2, 3, 4], [1, 1, np.nan, 9, 9])
    np.testing.assert_allclose(trend_line(ax).get_ydata(), [1, 1, np.nan, 9, 9])


def test_an_infinite_step_joins_all_points():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1, 2, 10], [1, 1, 1, 1], step=np.inf)
    np.testing.assert_allclose(trend_line(ax).get_ydata(), [1, 1, 1, 1])


def test_weights_of_zero_draw_the_smallest_dots():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1], [1, 2], weights=[0, 0])
    dots = ax.collections[1]
    assert isinstance(dots, PathCollection)
    np.testing.assert_allclose(dots.get_sizes(), 2)


def value_labels(ax):
    return [t for t in ax.texts if isinstance(t, Annotation) and t.get_text()]


def test_mark_off_scale_labels_only_points_off_the_scale():
    _, ax = plt.subplots()
    ax.set_ylim(-50, 20)
    tp.mark_off_scale(ax, [1, 2, 3, 4, 5], [-66, -50, 5, 20, 31])
    labels = value_labels(ax)
    assert [t.get_text() for t in labels] == ["-66", "31"]
    assert [t.xy[1] for t in labels] == [-50, 20]


@pytest.mark.parametrize("limits", [(-50, 20), (20, -50)])
def test_mark_off_scale_puts_the_labels_in_the_axes(limits):
    fig, ax = plt.subplots()
    ax.set(xlim=(0, 3), ylim=limits)
    tp.mark_off_scale(ax, [1, 2], [-66, 31])
    fig.canvas.draw()
    for label in value_labels(ax):
        box = label.get_window_extent()
        assert ax.bbox.y0 <= box.y0 and box.y1 <= ax.bbox.y1


def test_mark_off_scale_formats_the_value():
    _, ax = plt.subplots()
    ax.set_ylim(0, 1)
    tp.mark_off_scale(ax, [1], [1.234], fmt=".2f")
    assert [t.get_text() for t in value_labels(ax)] == ["1.23"]


def test_panels_removes_the_spare_axes():
    fig, axes = tp.panels(5, 3)
    assert len(axes) == len(fig.axes) == 5
    assert fig.axes == axes


def test_panels_rejects_an_empty_figure():
    with pytest.raises(ValueError, match="positive"):
        tp.panels(0)


@pytest.mark.parametrize("subtitle", [None, "Subtitle, with a descender: gy"])
@pytest.mark.parametrize("figsize", [(4, 4), (7, 4.5), (20, 12)])
def test_headline_and_footer_do_not_touch_the_panels(figsize, subtitle):
    fig, axes = tp.panels(4, 2, figsize=figsize)
    for ax in axes:
        tp.panel_title(ax, "Panel", "n = 40")
    tp.headline(fig, "Title", subtitle)
    tp.footer(fig, "Notes, with a descender: gy", "Credits")
    fig.canvas.draw()
    panels = [box for ax in axes if (box := ax.get_tightbbox())]
    assert len(panels) == 4
    for text in fig.texts:
        box = text.get_window_extent()
        assert fig.bbox.y0 <= box.y0 and box.y1 <= fig.bbox.y1
        assert not any(box.overlaps(panel) for panel in panels)


def test_label_ends_labels_the_last_finite_point_of_each_named_line():
    _, ax = plt.subplots()
    ax.plot([0, 1, 2], [1, 2, np.nan], label="Short")
    ax.plot([0, 1, 2], [5, 6, 7], label="Long")
    ax.plot([0, 1, 2], [9, 9, 9])
    tp.label_ends(ax)
    assert [(t.get_text(), *t.xy) for t in value_labels(ax)] == [
        ("Short", 1, 2),
        ("Long", 2, 7),
    ]


@pytest.mark.parametrize("inverted", [False, True])
def test_label_ends_separates_labels_and_keeps_their_order(inverted):
    fig, ax = plt.subplots(layout="constrained")
    values = [5, 5.01, 4.99, 5, 0, 10]
    for value in values:
        ax.plot([0, 1], [0, value], label=str(value))
    if inverted:
        ax.invert_yaxis()
    tp.panel_title(ax, "Title", "figures")
    tp.label_ends(ax)
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts if t.get_text() != "figures"]
    assert len(boxes) == len(values)
    order = sorted(range(len(values)), key=lambda i: boxes[i].y0)
    for low, high in itertools.pairwise(order):
        assert boxes[low].y1 <= boxes[high].y0 + 0.01
    ranked = [values[i] for i in order]
    assert ranked == sorted(values, reverse=inverted)


def test_label_ends_does_not_change_the_colour_cycle_or_the_limits():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    limits = ax.axis()
    tp.label_ends(ax)
    assert ax.axis() == limits
    (line,) = ax.plot([0, 1], [1, 0])
    assert mpl.colors.same_color(line.get_color(), "#b5473f")


def test_label_ends_without_named_lines_does_nothing():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    tp.label_ends(ax)
    assert not ax.texts


def test_window_sets_the_length_of_the_moving_average():
    _, ax = plt.subplots()
    y = [0, 5, 1, 8, 2, 9]
    tp.plot_trend(ax, range(6), y, window=5)
    np.testing.assert_allclose(trend_line(ax).get_ydata(), tp.trend(y, 5))


def test_a_long_window_does_not_cross_a_gap():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1, 2, 3, 10, 11, 12], [1, 1, 1, 1, 9, 9, 9], window=5)
    line = np.asarray(trend_line(ax).get_ydata())
    np.testing.assert_allclose(line[np.isfinite(line)], [1, 1, 1, 1, 9, 9, 9])


def test_an_absent_year_is_the_same_as_a_nan_year():
    y = np.array([1, 4, 2, np.nan, 7, 3, 5])
    known = np.isfinite(y)
    _, (left, right) = plt.subplots(1, 2)
    tp.plot_trend(left, np.arange(7), y, window=5)
    tp.plot_trend(right, np.arange(7)[known], y[known], window=5)
    np.testing.assert_allclose(
        trend_line(left).get_ydata(), trend_line(right).get_ydata()
    )


def test_washes_meet_at_the_baseline():
    _, ax = plt.subplots()
    tp.plot_trend(
        ax, [0, 1, 2], [0, 0, 0], smooth=[95, 105, 95], baseline=100, below="#1a6fae"
    )
    above, below = (
        np.concatenate([np.asarray(path.vertices) for path in wash.get_paths()])
        for wash in ax.collections[:2]
    )
    assert above[:, 1].min() == pytest.approx(100)
    assert below[:, 1].max() == pytest.approx(100)


def test_no_wash_without_a_colour():
    _, ax = plt.subplots()
    tp.plot_trend(ax, [0, 1], [1, 2], above=None)
    assert all(isinstance(c, PathCollection) for c in ax.collections)


def luminance(colour):
    rgb = np.array(mpl.colors.to_rgb(colour))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


@pytest.mark.parametrize("colour", [tp.INK, tp.MUTED])
def test_text_has_the_wcag_aa_contrast(colour):
    ratio = (luminance(tp.PAPER) + 0.05) / (luminance(colour) + 0.05)
    assert ratio >= 4.5


def test_style_and_helpers_use_the_same_secondary_colour():
    for key in ("axes.labelcolor", "xtick.color", "ytick.color"):
        assert mpl.colors.same_color(mpl.rcParams[key], tp.MUTED)


def test_style_sets_a_registered_colour_map():
    _, ax = plt.subplots()
    assert ax.pcolormesh([[1, 2]]).get_cmap().name == "trendpanels.crimson"
    assert "trendpanels.crimson_r" in mpl.colormaps


def test_colour_map_gets_darker_and_is_different_from_the_paper():
    colours = mpl.colormaps["trendpanels.crimson"](np.linspace(0, 1, 64))
    light = np.array([luminance(colour[:3]) for colour in colours])
    assert (np.diff(light) < 0).all()
    assert light[0] < luminance(tp.GRID)


def test_heatmap_hides_the_grid():
    fig, ax = plt.subplots()
    image = tp.heatmap(ax, [[1, 2], [3, 4]], vmin=0)
    fig.canvas.draw()
    assert image.get_clim() == (0, 4)
    lines = ax.get_xgridlines() + ax.get_ygridlines()
    assert not any(line.get_visible() for line in lines)


def test_two_sided_map_has_equal_lightness_on_both_sides():
    cmap = mpl.colormaps["trendpanels.blue_crimson"]
    distance = np.linspace(0, 0.5, 20)

    def lightness(positions):
        # Oklab lightness.
        rgb = cmap(positions)[:, :3]
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        to_lms = [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
        return np.cbrt(linear @ np.transpose(to_lms)) @ [
            0.2104542553,
            0.7936177850,
            -0.0040720468,
        ]

    below, above = lightness(0.5 - distance), lightness(0.5 + distance)
    np.testing.assert_allclose(below, above, atol=0.01)
    assert (np.diff(above) < 0).all()


def test_two_sided_map_has_a_centre_that_is_darker_than_the_paper():
    centre = mpl.colormaps["trendpanels.blue_crimson"](0.5)[:3]
    assert luminance(centre) < luminance(tp.GRID)


def test_heatmap_puts_the_baseline_at_the_centre():
    _, ax = plt.subplots()
    image = tp.heatmap(ax, [[95, 100], [np.nan, 120]], baseline=100)
    assert image.get_cmap().name == "trendpanels.blue_crimson"
    assert image.get_clim() == (80, 120)
    assert image.norm(np.array([100])) == 0.5


def test_heatmap_limit_sets_the_scale():
    _, ax = plt.subplots()
    image = tp.heatmap(ax, [[-1, 500]], baseline=0, limit=10)
    assert image.get_clim() == (-10, 10)


@pytest.mark.parametrize("values", [[[3, 3]], [[np.nan, np.nan]]])
def test_heatmap_without_differences_keeps_the_baseline_at_the_centre(values):
    _, ax = plt.subplots()
    assert tp.heatmap(ax, values, baseline=3).norm(np.array([3])) == 0.5


def test_heatmap_ignores_masked_values():
    _, ax = plt.subplots()
    values = np.ma.masked_equal([[1, 2, -999]], -999)
    assert tp.heatmap(ax, values).get_clim() == (1, 2)
    assert tp.heatmap(ax, values, baseline=0).get_clim() == (-2, 2)


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 5},
        {"baseline": 0, "limit": 0},
        {"baseline": 0, "norm": mpl.colors.Normalize()},
        {"baseline": 0, "vmin": 1},
    ],
)
def test_heatmap_rejects_options_that_conflict(options):
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        tp.heatmap(ax, [[1, 2]], **options)
