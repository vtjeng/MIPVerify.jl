# Reuse scratch arrays for hidden-neuron bounds

For the final paired run on the reviewed code, see the
[November 29 report](../2026-11-29-scratch-reuse/README.md).

The verifier can make two backward passes per hidden neuron, one for each end of its input range.
The candidate reuses the coefficient arrays across these calculations. This comparison isolates the
change from the rest of #327.

We measured the full wall time of `find_adversarial_example` at `c7e09bb` (before) and `9c11771`
(after). These measurements predate the scratch-storage checks and the later #327 solver-fallback
changes. The final revisions will be measured together with #327 and #335. Both revisions ran twice
on the same Intel Core i7-8700K, pinned to logical CPU 2, with identical settings. We used Julia
1.12.6, HiGHS.jl 1.23.0 and HiGHS 1.14.0, with one Julia, BLAS and solver thread. The pixel budget
was ±0.1. Tightening solves had a 0.2 s limit and the final solve had a 5 s limit. Each repetition
used a fresh Julia process and one untimed warm-up call on each of images 33 and 480.

The main cohort checks every rival of the true digit on the first 32 MNIST test images, with Target
LP and zero margin. Image 480 is a separately selected case that exercises the solver fallback.

## End-to-end measurements

| Workload           | Before, repeats 1 / 2 (s) | After, repeats 1 / 2 (s) | Mean before → after (s) | Time reduction ± repeat spread |
| ------------------ | ------------------------: | -----------------------: | ----------------------: | -----------------------------: |
| WK17a, images 1–32 |             4.017 / 4.517 |            3.372 / 3.171 |           4.267 → 3.272 |                23.3% ± 11.7 pp |
| WK17a, image 480   |             5.778 / 5.768 |            5.571 / 5.696 |           5.773 → 5.633 |                  2.4% ± 2.2 pp |

Each time sums every call in the workload, including solver timeouts. The reduction compares the
means of the two totals per version. The repeat spread in percentage points is the larger absolute
difference between repeats of either version divided by the mean baseline total. It describes
observed repeat variation.

| Workload           | Per-image after/before ratio, 25th / 50th / 75th percentiles | Faster / slower | MB allocated per call, before → after | GC seconds per cohort, before → after |
| ------------------ | -----------------------------------------------------------: | --------------: | ------------------------------------: | ------------------------------------: |
| WK17a, images 1–32 |                                           0.67 / 0.86 / 1.02 |          23 / 9 |                        125.52 → 49.80 |                         1.701 → 1.021 |
| WK17a, image 480   |                                           0.98 / 0.98 / 0.98 |           1 / 0 |                       794.05 → 718.32 |                         0.185 → 0.192 |

Ratios compare mean time per image across its two repeats. Allocation counts are Julia-managed bytes
measured around the public function. GC is time spent in Julia garbage collection.

## Outcomes

WK17a, images 1–32 had the same status, witness-verification flag and route per image in all four
runs (31 ruled out by backward bounds, 1 checked corner witness).

WK17a, image 480 had the same status, witness-verification flag and route per image in all four runs
(1 checked solver witness).

## Recommendation

Keep the change. Reuse cut Julia allocations by 75.7 MB per call and reduced end-to-end time by
23.3% ± 11.7 percentage points on the first 32 images. The one solver fallback gives limited
evidence about solver-heavy workloads. The scratch arrays belong to a single hidden-layer
calculation. Each affine step clears its destination, and the objective resets its active
coefficient before the next neuron. If the reset is missing, a coefficient from the previous neuron
can silently narrow the next range enough to exclude a reachable activation. The
`Consecutive hidden-neuron objectives` test checks this case after a skipped lower-bound
calculation. The implementation adds no dependencies or user settings.

## Reproduce

Use the pinned benchmark environment linked below in a checkout of each measured revision. Point
`probe` at this report’s driver. Run before, after, after, before sequentially on the same CPU. Give
each run a separate output path.

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 \
  julia --project=benchmarks "$probe" before-1.csv before 1
```

Use the version and repeat labels `before 1`, `after 1`, `after 2`, and `before 2`. Each file
already has the columns of `observations.csv`. To assemble the archive, keep the first header and
concatenate the data rows in this order: before 1, before 2, after 1, after 2.

[Driver](paired.jl) · [Raw public-call observations](observations.csv) ·
[Pinned environment and setup](../2026-11-28-public-default/README.md#reproduce)
