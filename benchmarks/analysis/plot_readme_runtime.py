"""Render the README preview from the same daily runtime history as the dashboard."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def runtime_chart(rows):
    minutes = {date.fromisoformat(row["date"]): row["wall_clock_seconds"] / 60 for row in rows}
    end = max(minutes)
    start = max(min(minutes), end - timedelta(days=89))
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    observed = [minutes[day] for day in days if day in minutes]
    low, high = min(observed), max(observed)
    padding = 0.06 * (high - low) if high > low else max(0.05 * high, 0.1)

    figure = Figure(figsize=(4.75, 2.525), facecolor="white")
    ax = figure.subplots()
    figure.subplots_adjust(left=0.11, right=0.94, bottom=0.17, top=0.71)
    figure.text(0.035, 0.88, "Nightly verification time", fontsize=16, weight="bold")
    figure.text(0.035, 0.77, "WK17a · 500 MNIST test images · minutes", fontsize=10)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily_json", type=Path)
    parser.add_argument("output_png", type=Path)
    args = parser.parse_args()
    runtime_chart(json.loads(args.daily_json.read_text())).savefig(args.output_png, dpi=160)
