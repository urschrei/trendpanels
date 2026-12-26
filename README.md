# trendpanels

A Matplotlib style for small-multiple line charts.

![Ten small line charts on a cream background. Each has yearly dots, a black trend line, and a pale red wash where the trend is above zero.](examples/demo.png)

## Use the style

Add the package to a project:

```bash
uv add git+https://github.com/urschrei/trendpanels
```

Apply the style, then draw as usual:

```python
import matplotlib.pyplot as plt
import trendpanels as tp

plt.style.use("trendpanels.paper")
fig, ax = plt.subplots()
tp.plot_trend(ax, years, differences, weights=samples, highlight=selected)
tp.panel_title(ax, "Alpha", "+13.0 from baseline")
fig.savefig("chart.png")
```

To apply the style to one figure only, draw and save it in a context:

```python
with plt.style.context("trendpanels.paper"):
    fig, ax = plt.subplots()
    ax.plot(years, differences)
    fig.savefig("chart.png")
```

To draw small multiples, start with `panels`:

```python
fig, axes = tp.panels(len(series), 3)
for ax, (name, values) in zip(axes, series.items()):
    tp.plot_trend(ax, years, values)
    tp.panel_title(ax, name)
tp.headline(fig, "Title", "Subtitle")
tp.footer(fig, "Notes", "Credits")
```

`headline`, `footer` and `reserve` move the panels only if the figure uses constrained layout. `panels` sets this. For other figures, use `plt.subplots(layout="constrained")`.

The style and its fonts do not require `import trendpanels`; it is required by the helpers.

## Examples

`uv run examples/demo.py` draws the figure at the top of this page. `uv run examples/simple.py` draws an ordinary line chart with the style and a title:

![One line chart with five labelled lines in black, red, blue, ochre and violet.](examples/simple.png)

`uv run examples/heatmap.py` draws two heat maps of the same data:

![Two heat maps of eight labelled series by year. The first goes from sand to dark red. The second is blue below a baseline and crimson above it. Three absent years show the paper.](examples/heatmap.png)

`uv run examples/scatter.py` draws one group of points in each panel:

![Five scatter plots. Each shows one group in crimson, with the other four groups in a pale colour behind it.](examples/scatter.png)

## Helpers

| Function | Result |
|---|---|
| `panels` | Figure with a grid of panels |
| `plot_trend` | Yearly dots, trend line, and a wash above the baseline |
| `trend` | Centred moving average, with optional weights |
| `heatmap` | `imshow` without the grid on top, with an optional baseline |
| `panel_title` | Capitalised title and a line of figures |
| `headline` | Figure title and italic subtitle |
| `label_ends` | Label at the last point of each line, in place of a legend |
| `callout` | Label with a leader line |
| `mark_off_scale` | Arrow and value for points above or below the y-axis |
| `year_axis` | Vertical year labels |
| `footer` | Notes and credits |
| `reserve` | Empty space above or below the panels |

## Options of `plot_trend`

| Option | Default | Effect |
|---|---|---|
| `window` | 3 | Number of points in the moving average |
| `smooth` | None | Values that replace the moving average |
| `weights` | None | Weights for the dot area and the moving average |
| `highlight` | None | Mask of the points to show in gold |
| `baseline` | 0 | Position of the horizontal line and the edge of the wash |
| `above` | `#ce1530` | Colour of the wash above the baseline, or None |
| `below` | None | Colour of the wash below the baseline, or None |
| `step` | None | Interval between points |

## Dates and missing data

`plot_trend` accepts numbers or dates for `x`, in order.

The lines stop where a value is NaN or a year is absent. To find absent years, `plot_trend` compares each interval with the median interval. Set `step` to give the interval, in days for dates. Use `step=np.inf` to join all points.

A NaN weight is the same as a weight of zero.

## Colour maps

The style sets `trendpanels.crimson` as the default colour map. It is sequential: the lightness decreases in equal steps from sand to dark red. The reversed version is `trendpanels.crimson_r`.

For differences from a baseline, give `heatmap` the baseline:

```python
image = tp.heatmap(ax, differences, baseline=0, limit=20)
fig.colorbar(image, extend="both")
```

This uses `trendpanels.blue_crimson`: blue below the baseline, sand at the baseline and crimson above it. Equal differences have equal lightness on the two sides. `limit` is the difference that has the strongest colour; its default is the largest difference in the data. Use the same `limit` to compare heat maps. If values are beyond the limit, `extend="both"` shows this on the colour bar.

Matplotlib draws the grid **on top of** `imshow`. This is a default that cannot be overridden by style sheet. Use `heatmap`, or call `ax.grid(False)`. `pcolormesh`, `contourf` and `hexbin` do not have this problem.

## Scatter plots

The default dots are small and opaque. These options are better for some data:

| Data | Options |
|---|---|
| Points that overlap | `ax.scatter(x, y, s=20, alpha=0.75, linewidths=0)` |
| Thousands of points | `ax.hexbin(x, y, gridsize=28, mincnt=1)` |
| Points coloured by value | `ax.scatter(x, y, c=values, s=24, edgecolor=tp.INK, linewidths=0.3)` |
| Groups that overlap | One group in each panel, as in `examples/scatter.py` |

With `alpha`, set `linewidths=0`. If not, each dot has a darker ring.

## Values

| Element | Value |
|---|---|
| Paper | `#f4f0e5` |
| Ink | `#1e1a17` |
| Secondary text | `#74695e` |
| Grid | `#e5dccd`, 0.36 pt |
| Zero line | Ink, 0.52 pt |
| Trend line | Ink, 1.2 pt |
| Wash | `#ce1530` at 16% opacity |
| Dots | `#2b2b2b` at 75% opacity |
| Highlight | `#caa228` with an ink outline |
| Titles | Cinzel |
| Text | EB Garamond |
| Numbers | Fira Sans Condensed |


## Licences

The code is under the [Blue Oak Model License 1.0.0](LICENSE.md).

The fonts are under the SIL Open Font License 1.1. The licence texts are in `src/trendpanels/fonts`.

## Acknowledgement

The style is based on some of [Julien Migozzi](https://www.polis.cam.ac.uk/people/julien-migozzi)'s data visualisation work; he is far more talented and patient than I.
