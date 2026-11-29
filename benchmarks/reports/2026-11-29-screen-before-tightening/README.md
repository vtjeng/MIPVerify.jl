# Screening before solver tightening on WK17a and RSL18a

At the default settings the change in total time fell within repeat variation on both networks. The
separate single-target LP comparison measures a configuration where screening newly applies.

[Default public-API results, plots and raw observations](default/README.md)

[Single-target LP results and plots](targeted-lp/README.md)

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
taskset -c 2 julia --threads=1 --project=benchmarks measure.jl wk17a.csv WK17a default true 1 0 4 2000 0569cbb1891cb4e185c8c440e7ed9caed22a3a50
```

The per-image tables use the mean of two public calls. Each raw file retains the repeat, CPU,
verification result and any witness coordinates. Some images reach the time limit in only one arm or
repeat. Across all comparisons, every image on which two calls gave definitive verdicts had the same
verdict.
