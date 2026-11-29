# Backward screening on WK17a and RSL18a

Both modes checked proposed witnesses on the same configuration. Screening cut total time on both
networks in both repeats. WK17a’s absolute times varied considerably between repeats.

[Default public-API results, plots and raw observations](default/README.md)

## Reproducing a timing lane

The default comparison uses MNIST test images 1–2,000 for WK17a and 1–100 for RSL18a. Both arms and
both repeats for each image used the same workstation and pinned physical core. The four lanes used
logical CPUs 2, 4, 6 and 8. Arm order was rotated across lanes and reversed on the second repeat.
The solver limit was 120 seconds per default solve and 5 seconds for the single-target comparison.

The [measurement record](measurement.json) identifies all three measured revisions and the driver
checksum. Use the benchmark project with the measured MIPVerify checkout and the MNIST example
weights and dataset installed. The following example runs the first WK17a lane for the candidate.
The driver checks the checkout revision and records CPU affinity.

```sh
gzip -dc measure.jl.gz > measure.jl
taskset -c 2 julia --threads=1 --project=benchmarks measure.jl wk17a.csv WK17a default true 1 0 4 2000 6173e6c2266def4fb25177f715da673074caeacb
```

The per-image tables use the mean of two public calls. Each raw file retains the repeat, CPU,
verification result and any witness coordinates. Some images reach the time limit in only one arm or
repeat. Across all comparisons, every image on which two calls gave definitive verdicts had the same
verdict.

To redraw the plots, run the following from the repository root. Pass the RSL18a directory to draw
its figures.

```sh
uv run --frozen --project benchmarks/analysis python benchmarks/reports/2026-11-29-public-default/plot_runs.py benchmarks/reports/2026-11-29-public-default/default/WK17a
```

[Independent witness replay](replay_witnesses.jl) loads the saved Float64 pixels, weights and biases
as exact rational numbers. For each returned image it checks the pixel box and the requested score
comparison. Pass the cohort directory and its mode (`default` or `targeted`).
