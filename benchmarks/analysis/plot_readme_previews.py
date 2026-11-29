"""Render the verification funnel and nightly runtime previews for the README."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.dates as mdates
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator


def preview_figure(title, subtitle):
    # Both images display at 380 × 202 in the README.
    figure = Figure(figsize=(4.75, 2.525), facecolor="white")
    figure.text(0.035, 0.88, title, fontsize=16, weight="bold")
    figure.text(0.035, 0.77, subtitle, fontsize=10)
    return figure


def funnel_chart():
    figure = preview_figure("How do we make the verifier efficient?", "WK17a · MNIST test images")
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, 380), ylim=(202, 0), frameon=False)
    ax.set_axis_off()
    # WK17a images entering each stage in the walkthrough's measured run.
    stages = [
        ("Check original image", 2000),
        ("Bound rival scores", 1951),
        ("Test candidate images", 107),
        ("Call the solver", 34),
    ]
    fills = ["#a9d6c7", "#5aa88e", "#14725b"]
    previous_edge = None
    for index, (label, count) in enumerate(stages):
        y = 67 + 35 * index
        half_width = 51 * count / stages[0][1]
        edge = [(64 - half_width, y), (64 + half_width, y)]
        if previous_edge:
            ax.add_patch(Polygon(previous_edge + edge[::-1], facecolor=fills[index - 1]))
        ax.plot(*zip(*edge), color="#196d57", linewidth=1.5)
        ax.text(131, y, label, fontsize=12, va="center")
        ax.text(
            366,
            y,
            f"{count:,}",
            fontsize=14,
            weight="bold",
            ha="right",
            va="center",
            color="#173e33",
        )
        previous_edge = edge
    return figure


def runtime_chart(rows):
    minutes = {date.fromisoformat(row["date"]): row["wall_clock_seconds"] / 60 for row in rows}
    end = max(minutes)
    start = max(min(minutes), end - timedelta(days=89))
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    observed = [minutes[day] for day in days if day in minutes]
    low, high = min(observed), max(observed)
    padding = 0.06 * (high - low) if high > low else max(0.05 * high, 0.1)

    figure = preview_figure("Nightly verification time", "WK17a · 500 MNIST test images · minutes")
    ax = figure.subplots()
    figure.subplots_adjust(left=0.11, right=0.94, bottom=0.17, top=0.71)
    # Leave a break in the line where the archive has no run.
    ax.plot(
        days,
        [minutes.get(day, float("nan")) for day in days],
        color="#086b56",
        linewidth=1.4,
        marker=".",
        markersize=3,
    )
    ax.set_ylim(max(0, low - padding), high + padding)
    ax.set_xlim(start if start < end else start - timedelta(days=1), end)
    ax.set_xticks(sorted({start, days[len(days) // 2], end}))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(length=0, pad=4, labelsize=9, colors="#40514c")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3df")
    return figure


def save_preview(figure, output):
    # Matplotlib needs static TrueType faces for the walkthrough's variable web font.
    source = Path(__file__).resolve().parents[2] / "docs/src/benchmarks/instrument-sans.woff2"
    with TemporaryDirectory() as directory, TTFont(source) as font:
        labels = figure.findobj(Text)
        for weight, axis_value in [("normal", 400), ("bold", 700)]:
            face = instantiateVariableFont(font, {"wght": axis_value})
            face.flavor = None
            path = Path(directory) / f"{weight}.ttf"
            face.save(path)
            for label in labels:
                if label.get_fontweight() == weight:
                    properties = label.get_fontproperties().copy()
                    properties.set_file(path)
                    label.set_fontproperties(properties)
        figure.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    charts = parser.add_subparsers(dest="chart", required=True)
    runtime = charts.add_parser("runtime", help="Plot the dashboard's daily runtime history")
    runtime.add_argument("daily_json", type=Path)
    runtime.add_argument("output_png", type=Path)
    funnel = charts.add_parser("funnel", help="Plot the walkthrough's measured WK17a run")
    funnel.add_argument("output_png", type=Path)
    args = parser.parse_args()
    figure = (
        runtime_chart(json.loads(args.daily_json.read_text()))
        if args.chart == "runtime"
        else funnel_chart()
    )
    save_preview(figure, args.output_png)
