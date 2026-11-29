"""Check the README chart's date window and runtime scale."""

import math
import unittest

from plot_readme_previews import runtime_chart


class TestRuntimeChart(unittest.TestCase):
    def test_scale_uses_only_runs_in_window(self):
        chart = runtime_chart(
            [
                {"date": "2026-01-01", "wall_clock_seconds": 6000},  # Outside the 90-day window.
                {"date": "2026-04-01", "wall_clock_seconds": 600},  # Ten minutes at its left edge.
                {
                    "date": "2026-06-29",
                    "wall_clock_seconds": 900,
                },  # Fifteen minutes at its right edge.
            ]
        )
        ax = chart.axes[0]
        low, high = ax.get_ylim()
        self.assertLess(low, 10)
        self.assertGreater(high, 15)
        self.assertGreater(5 / (high - low), 0.8)  # Data fills most of the vertical axis.
        self.assertTrue(math.isnan(ax.lines[0].get_ydata()[1]))  # No run on April 2.

    def test_single_run_has_visible_scale(self):
        chart = runtime_chart([{"date": "2026-04-01", "wall_clock_seconds": 600}])
        low, high = chart.axes[0].get_ylim()
        self.assertLess(low, 10)  # Leave space around the only observed runtime.
        self.assertGreater(high, 10)
