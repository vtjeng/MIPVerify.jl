"""Summarize a complete set of paired timing CSVs from time.jl."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main(paths):
    cohorts = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with Path(path).open() as stream:
            for row in csv.DictReader(stream):
                cohort = (row["network"], row["screen"], int(row["target_lp_calls"]) > 0)
                image = int(row["image"])
                slot = (row["arm"], int(row["repeat"]))
                measurements = cohorts[cohort][image]
                if slot in measurements:
                    raise ValueError(f"Duplicate observation for {cohort}, {image}, {slot}")
                measurements[slot] = row

    slots = [(arm, repeat) for arm in ("base", "after") for repeat in (1, 2)]
    writer = csv.writer(sys.stdout)
    writer.writerow(["network", "screen", "needs_lp", "images", "base1", "base2",
                     "after1", "after2", "base_mean", "after_mean", "change_pct",
                     "baseline_repeat_spread_pp", "base_formulation", "after_formulation"])
    for (network, screen, needs_lp), images in sorted(cohorts.items()):
        for image, measurements in images.items():
            if set(measurements) != set(slots):
                raise ValueError(f"Incomplete observations for {network}, {screen}, {image}")
            if len({(r["hostname"], r["cpu"]) for r in measurements.values()}) != 1:
                raise ValueError(f"Machine or pinned CPU changed for {network}, {screen}, {image}")

        def totals(field):
            return [sum(float(records[slot][field]) for records in images.values()) for slot in slots]

        seconds = totals("seconds")
        base = statistics.mean(seconds[:2])
        after = statistics.mean(seconds[2:])
        change = 100 * (after / base - 1)
        spread = 100 * abs(seconds[0] - seconds[1]) / base
        formulation = totals("formulation_seconds")
        writer.writerow([network, screen, needs_lp, len(images), *seconds, base, after,
                         change, spread, statistics.mean(formulation[:2]),
                         statistics.mean(formulation[2:])])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python summarize.py observations.csv [more.csv ...]")
    main(sys.argv[1:])
