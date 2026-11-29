# Scratch-array reuse on WK17a and RSL18a

Scratch reuse cut median per-image WK17a time by 37.6%. The change in total time fell within repeat
variation on both networks. Timing the entire verifier includes the solver time on images the screen
leaves open.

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
taskset -c 2 julia --threads=1 --project=benchmarks measure.jl wk17a.csv WK17a default true 1 0 4 2000 f2f02c072abb24c49cee5514787657d52f2792c1
```

The per-image tables use the mean of two public calls. Each raw file retains the repeat, CPU,
verification result and any witness coordinates. Some images reach the time limit in only one arm or
repeat. Across all comparisons, every image on which two calls gave definitive verdicts had the same
verdict.
