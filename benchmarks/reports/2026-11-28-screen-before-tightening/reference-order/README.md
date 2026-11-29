# Compare higher-scoring non-targets first

A target must beat every non-target class by the requested margin. A single upper bound below that
margin rules out the target. The candidate checks non-targets in descending order of their scores on
the original image. If the target survives, equal bounds use the same corner as before. This
comparison isolates ordering from earlier changes in #335.

We measured the full wall time of `find_adversarial_example` at `2c85464` (before) and `a9b6496`
(after). Both revisions ran twice on the same Intel Core i7-8700K, pinned to logical CPU 2, with
identical settings. We used Julia 1.12.6, HiGHS.jl 1.23.0 and HiGHS 1.14.0, with one Julia, BLAS and
solver thread. The pixel budget was ±0.1. Tightening solves had a 0.2 s limit and the final solve
had a 5 s limit. Each repetition used a fresh Julia process and untimed warm-up calls on images 33
and 480 for each mode.

For each classifier we took MNIST test images 1–32, targeted the next digit after the true label
(wrapping from 9 to 0), and required a margin of 0.125 over every non-target. Both versions used LP
tightening. As a control we ran the usual nine-rival check on WK17a images 1–8, with Target LP and
zero margin. That call has a single non-target, so the candidate uses its original order.

## End-to-end measurements

| Workload                 | Before, repeats 1 / 2 (s) | After, repeats 1 / 2 (s) | Mean before → after (s) | Time reduction ± repeat spread |
| ------------------------ | ------------------------: | -----------------------: | ----------------------: | -----------------------------: |
| WK17a, single target     |           14.535 / 12.254 |          12.228 / 13.076 |         13.394 → 12.652 |                 5.5% ± 17.0 pp |
| WK17a, single non-target |             1.051 / 1.014 |            1.047 / 1.093 |           1.033 → 1.070 |                 -3.6% ± 4.4 pp |
| RSL18a, single target    |           39.547 / 39.491 |          39.453 / 39.241 |         39.519 → 39.347 |                  0.4% ± 0.5 pp |

Each time sums every call in the workload, including solver timeouts. The reduction compares the
means of the two totals per version. The repeat spread in percentage points is the larger absolute
difference between repeats of either version divided by the mean baseline total. It describes
observed repeat variation.

| Workload                 | Per-image after/before ratio, 25th / 50th / 75th percentiles | Faster / slower | MB allocated per call, before → after | GC seconds per cohort, before → after |
| ------------------------ | -----------------------------------------------------------: | --------------: | ------------------------------------: | ------------------------------------: |
| WK17a, single target     |                                           0.88 / 0.94 / 1.13 |         21 / 11 |                       156.67 → 156.65 |                         2.486 → 2.469 |
| WK17a, single non-target |                                           0.91 / 1.09 / 1.28 |           3 / 5 |                       125.18 → 125.18 |                         0.419 → 0.445 |
| RSL18a, single target    |                                           0.54 / 0.84 / 1.00 |          24 / 8 |                         55.20 → 55.17 |                         1.675 → 1.658 |

Ratios compare mean time per image across its two repeats. Allocation counts are Julia-managed bytes
measured around the public function. GC is time spent in Julia garbage collection.

## Outcomes

On WK17a, 31 of 32 targeted images were ruled out by the screen in every run. Image 9 reached the
solver each time. Both revisions reported OPTIMAL once with an unverified candidate and TIME_LIMIT
once without a verified witness. Neither revision established a verdict on that image.

The single-non-target control ruled out all eight WK17a images by backward bounds in every run.

On RSL18a, both orders ruled out 24 targets directly and found one checked witness with projected
gradient descent. Seven images reached the solver. It ruled out one target and timed out on the
other six in every repeat.

On the images ruled out directly, summing full public-call times gave WK17a (31 images, 3.926 s →
4.119 s) and RSL18a (24 images, 0.602 s → 0.361 s). These subsets exclude the solver and
witness-search cases. The headline comparison includes them.

## Decision

We shelved score ordering and kept label order. Across the first 32 targeted images on each
classifier, the end-to-end timing differences were within repeat variation.

A separate count on the same 32 WK17a targets found 86 pairwise comparisons in label order and 40 in
descending score order. Both orders left only image 9 open. This isolates work saved in the output
comparisons. Hidden-bound computation runs before them in both revisions.
[Counts by image](wk17a-comparisons.csv)

## Reproduce

Use the pinned benchmark environment linked below in a checkout of each measured revision. Point
`probe` at this report’s driver. Run before, after, after, before sequentially on the same CPU. Give
each run a separate output path.

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 \
  julia --project=benchmarks "$probe" before-1.csv before 1 WK17a
```

Use `RSL18a` as the final argument for the second classifier.

Use the version and repeat labels `before 1`, `after 1`, `after 2`, and `before 2`. Each file
already has the columns of `observations.csv`. To assemble the archive, keep the first header and
concatenate the data rows in this order: before 1, before 2, after 1, after 2. Include all four
WK17a files first, then all four RSL18a files.

[Driver](paired.jl) · [Raw public-call observations](observations.csv) ·
[Pinned environment and setup](../../2026-11-28-public-default/README.md#reproduce)
