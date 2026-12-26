import subprocess
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import font_manager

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


def test_style_registers_the_fonts_without_an_explicit_import():
    code = (
        "import matplotlib.pyplot as plt\n"
        "from matplotlib import font_manager\n"
        "plt.style.use('trendpanels.paper')\n"
        f"print(font_manager.findfont({tp.DISPLAY!r}, fallback_to_default=False))"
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


def test_mark_below_labels_only_points_off_the_scale():
    _, ax = plt.subplots()
    ax.set_ylim(-50, 20)
    tp.mark_below(ax, [1, 2, 3], [-66, -50, 5])
    assert [t.get_text() for t in ax.texts if t.get_text()] == ["-66"]
