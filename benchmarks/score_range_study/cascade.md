# Screening a rival on the combined output weights

I would keep the separate-score check as the candidate for a solver follow-up. Combining output
weights ruled out 2,148 additional WK17a rivals, but the extra pruning had a small end-to-end effect
on the timed sample. Relative to separate scores, combining weights directly saved 1.76% and the
cascade saved 2.19% on 100 WK17a images. The unchanged separate-score totals differed by 2.27
percentage points. Neither comparison clears that benchmark’s repeat spread.

In a direct comparison with the combined-weight check, the cascade saved 0.030 seconds across 100
WK17a images on average. Its advantage was 0.013% in the first repeat and 0.865% in the second. It
was faster on 52 images and slower on 48. On RSL18a neither cheap check removed a rival. The small
timing differences do not justify adding a second check and maintaining the intermediate
coefficients needed to resume full propagation for a surviving pair. All three strategies remain
experimental.

## How much work can each check skip?

Each method starts with the same hidden-neuron ranges. The separate-score check computes an upper
bound for the rival and subtracts a lower bound for the true digit. The combined-weight check first
subtracts the two logits’ weights and biases, then bounds the resulting expression over the last
hidden layer. Shared contributions can cancel. If a rival survives, the implementation reuses that
expression to continue backward to the pixels. The cascade runs the separate-score check first and
computes the combined-weight bound only for survivors.

| Network | Rivals checked | Excluded by separate scores | Further exclusions from combining weights | Rivals requiring full backward propagation with either combined-weight strategy |
| ------- | -------------: | --------------------------: | ----------------------------------------: | ------------------------------------------------------------------------------: |
| WK17a   |         17,559 |                      14,160 |                                     2,148 |                                                                           1,251 |
| RSL18a  |            882 |                           0 |                                         0 |                                                                             882 |

Counts cover all nine rivals on correctly classified images among the first 2,000 WK17a and 100
RSL18a images. They are taken from the preceding
[per-rival study](https://github.com/vtjeng/MIPVerify.jl/blob/4f2df476920388eb187d4854df021fa1d13e45a8/benchmarks/score_range_study/README.md).

## End-to-end timing

| Network | Output check                           | Images | Repeat 1 (s) | Repeat 2 (s) | Mean (s) |
| ------- | -------------------------------------- | -----: | -----------: | -----------: | -------: |
| WK17a   | Separate score ranges                  |    100 |        6.918 |        7.077 |    6.998 |
| WK17a   | Combined output weights                |    100 |        6.875 |        6.874 |    6.875 |
| WK17a   | Separate ranges, then combined weights |    100 |        6.874 |        6.815 |    6.845 |
| RSL18a  | Separate score ranges                  |     12 |      731.330 |      731.462 |  731.396 |
| RSL18a  | Combined output weights                |     12 |      731.341 |      732.029 |  731.685 |
| RSL18a  | Separate ranges, then combined weights |     12 |      731.408 |      731.323 |  731.366 |

| Network | Earlier check → alternative                                      | Candidate / baseline | Time saved ± baseline repeat spread | Faster / slower images | Time change by image, 10th / 50th / 90th percentiles |
| ------- | ---------------------------------------------------------------- | -------------------: | ----------------------------------: | ---------------------: | ---------------------------------------------------: |
| WK17a   | Separate score ranges → Combined output weights                  |               0.9824 |                    +1.76% ± 2.27 pp |                67 / 33 |                             -9.38% / -2.25% / +7.63% |
| WK17a   | Separate score ranges → Separate ranges, then combined weights   |               0.9781 |                    +2.19% ± 2.27 pp |                67 / 33 |                            -11.17% / -2.50% / +7.51% |
| WK17a   | Combined output weights → Separate ranges, then combined weights |               0.9956 |                    +0.44% ± 0.01 pp |                52 / 48 |                             -8.66% / -0.05% / +7.30% |
| RSL18a  | Separate score ranges → Combined output weights                  |               1.0004 |                    -0.04% ± 0.02 pp |                  3 / 9 |                             -0.17% / +0.02% / +1.85% |
| RSL18a  | Separate score ranges → Separate ranges, then combined weights   |               1.0000 |                    +0.00% ± 0.02 pp |                  5 / 7 |                             -0.33% / +0.00% / +0.57% |
| RSL18a  | Combined output weights → Separate ranges, then combined weights |               0.9996 |                    +0.04% ± 0.09 pp |                 10 / 2 |                             -2.09% / -0.02% / +0.12% |

Time saved compares the mean totals across repeats. The ± value is the difference between the two
unchanged baseline totals divided by their mean, in percentage points. It estimates repeat
variation. Percentiles use the percentage change in the two-run mean for each image. Negative
per-image changes mean a shorter call.

All six observations per image agreed on verification status, semantic outcome, verification source,
witness verification, solver-model construction and bound-solver call count. One WK17a image and six
RSL18a images reached a solver model. For the six RSL18a images settled before building a model, the
mean totals were 0.0525 seconds for separate ranges, 0.0534 for combined weights and 0.0528 for the
cascade. The six solver-bound cases accounted for over 731 seconds per run on RSL18a.

## Reproduction

The [workflow](../../.github/workflows/score-range-study.yml) ran the
[public API driver](measure.jl) on the first 100 WK17a and first 12 RSL18a MNIST test images at a
pixel budget of ±0.1, with Target LP, a 20-second tightening limit, and a single-threaded HiGHS
solve with a 120-second limit. Each GitHub-hosted Ubuntu runner timed all three arms twice for its
images, pinned to the same core. Each of the six arm orders ran on two runners. Each runner reversed
its order for the second repeat. The driver warmed the solver paths before timing and used the same
Julia version and dependencies for each arm.

[Hosted run](https://github.com/vtjeng/MIPVerify.jl/actions/runs/46328942935) ·
[Raw timings](cascade-timings.csv.gz) ·
[Separate-score revision](https://github.com/vtjeng/MIPVerify.jl/commit/4f2df47) ·
[Combined-weight revision](https://github.com/vtjeng/MIPVerify.jl/commit/c806f4d) ·
[Cascade revision](https://github.com/vtjeng/MIPVerify.jl/commit/83f2a9e)
