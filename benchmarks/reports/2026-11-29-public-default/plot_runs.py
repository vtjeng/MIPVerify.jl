"""Five-plot layout adapted from the WK17a benchmark at 53e17cf."""
import numpy as np

METHODS = ("baseline", "candidate")

def plot(output, network, labels, data, specs):
    n_images = len(data["baseline"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    out = output / "plots"
    out.mkdir(exist_ok=True)
    colors = ["#0072B2", "#D08000", "#009E73", "#B15B9B"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def ecdf(ax, values, **kwargs):
        x = np.sort(values)
        ax.step(
            np.r_[x[0], x],
            np.r_[0, np.arange(1, len(x) + 1) / len(x)],
            where="post",
            **kwargs,
        )

    def finish(fig, name, title, foot):
        fig.suptitle(title, fontsize=18, weight="bold", y=0.98)
        fig.text(
            0.5, 0.025, foot, ha="center", va="bottom", fontsize=10.5, color="#444444"
        )
        fig.subplots_adjust(top=0.80, bottom=0.21, left=0.09, right=0.98, wspace=0.32)
        fig.savefig(out / name, facecolor="white")
        plt.close(fig)

    def tidy(ax):
        ax.grid(alpha=0.16, which="major")
        ax.set_axisbelow(True)

    def axis(ax, axis_name, unit, upper):
        # A linear neighborhood retains actual zeros. Positive values use logarithmic spacing.
        fn = getattr(ax, "set_" + axis_name + "scale")
        fn("symlog", linthresh=0.001 if unit == "s" else 1, linscale=0.5)
        ticks = [0, 0.001, 0.01, 0.1, 1, 10, 100] if unit == "s" else [0, 1, 10, 100]
        getattr(ax, "set_" + axis_name + "ticks")([t for t in ticks if t <= upper])
        getattr(ax, axis_name + "axis").set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:g}")
        )

    fig, ax = plt.subplots(figsize=(11, 6.8))
    ratio_maximum = 0.0
    for (key, label, _), c in zip(specs, colors):
        a, b = (data[m][key].to_numpy() for m in METHODS)
        eligible = a > 0
        ratios = b[eligible] / a[eligible]
        if not len(ratios):
            continue
        ratio_maximum = max(ratio_maximum, float(ratios.max()))
        ecdf(ax, ratios, color=c, lw=2.4, label=f"{label} (n = {eligible.sum():,})")
    ax.set_xscale("symlog", linthresh=0.01, linscale=0.4)
    ax.set_xticks(
        [
            x
            for x in [0, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]
            if x <= ratio_maximum * 1.05
        ]
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.axvline(1, color="#555555", ls="--", lw=1.2)
    ax.set(
        xlabel=f"{labels[1]} / {labels[0]} (lower = cheaper)",
        ylabel="Cumulative fraction of paired images",
        ylim=(0, 1.01),
        xlim=(0, None),
    )
    ax.legend(loc="lower right", framealpha=0.95)
    tidy(ax)
    omitted = {label: int((data["baseline"][key] == 0).sum()) for key, label, unit in specs}
    foot = (
        "Per-image means. True zero candidate costs retained. Ratios omit only zero baseline denominators.\n"
        + ". ".join(
            f"{label}: {count} omitted" for label, count in omitted.items()
        )
    )
    finish(fig, "ratio_ecdf.png", f"{network} · {labels[1]} vs {labels[0]}", foot)
    for unit, absolute, scatter in [
        ("s", "absolute_runtime_ecdf.png", "magnitude_scatter.png"),
        ("calls", "absolute_calls_ecdf.png", "calls_scatter.png"),
    ]:
        selected = [(s, c) for s, c in zip(specs, colors) if s[2] == unit]
        fig, axes = plt.subplots(
            1,
            len(selected),
            figsize=(16, 6.7) if unit == "s" else (8.5, 6.7),
            squeeze=False,
        )
        for ax, ((key, label, _), color) in zip(axes.flat, selected):
            for method, name, c, ls in [
                ("baseline", labels[0], "#707070", "--"),
                ("candidate", labels[1], color, "-"),
            ]:
                ecdf(
                    ax, data[method][key].to_numpy(), color=c, lw=2.3, ls=ls, label=name
                )
            upper = max(data[m][key].max() for m in METHODS) * 1.15
            axis(ax, "x", unit, upper)
            ax.set_xlim(0, upper or 1)
            ax.set(
                title=f"{label}\nn = {n_images:,} images",
                xlabel="Seconds per image"
                if unit == "s"
                else "Bound solver calls per image",
                ylabel="Cumulative fraction",
                ylim=(0, 1.01),
            )
            ax.legend(frameon=False, loc="lower right")
            tidy(ax)
        finish(
            fig,
            absolute,
            "Runtime distributions" if unit == "s" else "Bound-call distributions",
            f"Per-image means, all {n_images:,} images. Zero costs are retained.\nOutside final solve = total verification time minus final MIP wall time, including backward bounds and witness search.",
        )
        fig, axes = plt.subplots(
            1,
            len(selected),
            figsize=(16, 6.7) if unit == "s" else (8.5, 6.7),
            squeeze=False,
        )
        for ax, ((key, label, _), color) in zip(axes.flat, selected):
            a, b = (data[m][key].to_numpy() for m in METHODS)
            hi = max(a.max(), b.max()) * 1.15 or 1
            for direction in ("x", "y"):
                axis(ax, direction, unit, hi)
            ax.fill_between([0, hi], [0, hi], hi, color="#eeeeee", zorder=0)
            ax.plot([0, hi], [0, hi], color="#555555", ls="--", lw=1)
            ax.scatter(a, b, s=15, color=color, alpha=0.38, edgecolors="none", zorder=2)
            ax.set(
                xlim=(-0.00003 if unit == "s" else -0.05, hi),
                ylim=(-0.00003 if unit == "s" else -0.05, hi),
                title=f"{label}\nn = {n_images:,} images",
                xlabel=f"{labels[0]} ({unit})",
                ylabel=f"{labels[1]} ({unit})",
            )
            ax.set_aspect("equal", adjustable="box")
            ax.text(
                0.04,
                0.96,
                f"Higher: {(b > a).sum():,}\nEqual: {(b == a).sum():,}",
                transform=ax.transAxes,
                va="top",
                fontsize=11,
            )
            ax.text(
                0.96,
                0.04,
                f"Lower: {(b < a).sum():,}",
                transform=ax.transAxes,
                ha="right",
                fontsize=11,
            )
            tidy(ax)
        finish(
            fig,
            scatter,
            "Paired runtimes" if unit == "s" else "Paired bound solver calls",
            f"Each point compares the same image under both methods. Below the diagonal = lower cost with {labels[1]}.\nAll {n_images:,} images, with true zeros retained on symmetric-log axes.",
        )




if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import pandas as pd

    parser = argparse.ArgumentParser(description="Redraw the five plots in a benchmark cohort.")
    parser.add_argument("cohort", type=Path, help="Directory with summary.json and paired-means.csv")
    args = parser.parse_args()
    summary = json.loads((args.cohort / "summary.json").read_text())
    means = pd.read_csv(args.cohort / "paired-means.csv", index_col="sample_index")
    frames = {
        arm: means.filter(regex=f"^{arm}_").rename(columns=lambda name: name.removeprefix(f"{arm}_"))
        for arm in METHODS
    }
    plot(args.cohort, summary["network"], summary["labels"], frames, [
        ("outside_final_solve_seconds", "Outside final solve", "s"),
        ("main_solve_wall_time_seconds", "Final MIP solve", "s"),
        ("total_time_seconds", "Total end-to-end time", "s"),
        ("bound_solver_call_count", "Bound solver calls", "calls"),
    ])
