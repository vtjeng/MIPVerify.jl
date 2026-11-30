# Checking the score difference at the last hidden layer

For each correctly classified image, the verifier checks nine other digits against the true digit.
Each competing digit is a rival. The verifier already knows a range for each hidden output. We
measured whether using those ranges to rule out a rival saves the time required to propagate its
score difference back to the pixels. We measured the first 100 WK17a and first 12 RSL18a MNIST test
images through the public feasibility API.

On WK17a the check saved 11.24% ± 0.50 percentage points (7.28 → 6.47 seconds). It reduced time on
95 of the 100 images. On RSL18a the measured saving of 0.06% was within the 0.11 percentage-point
spread between baseline repeats.

## Paired verification times

| Network | Baseline route | Images | Baseline repeats (s) | Difference check repeats (s) | After / before | Time saved ± repeat spread |
| ------- | -------------- | -----: | -------------------: | ---------------------------: | -------------: | -------------------------: |
| WK17a   | All            |    100 |         7.302, 7.266 |                 6.494, 6.438 |         0.8876 |          +11.24% ± 0.50 pp |
| WK17a   | No model       |     99 |         6.970, 6.942 |                 6.151, 6.108 |         0.8813 |          +11.87% ± 0.40 pp |
| WK17a   | Built model    |      1 |         0.333, 0.324 |                 0.342, 0.329 |         1.0222 |           -2.22% ± 2.48 pp |
| RSL18a  | All            |     12 |     735.147, 734.306 |             734.339, 734.182 |         0.9994 |           +0.06% ± 0.11 pp |
| RSL18a  | No model       |      6 |         0.050, 0.051 |                 0.050, 0.050 |         0.9953 |           +0.47% ± 1.77 pp |
| RSL18a  | Built model    |      6 |     735.097, 734.255 |             734.289, 734.132 |         0.9994 |           +0.06% ± 0.11 pp |

Each repeat sums end-to-end time over its images. Time saved compares the mean totals across
repeats. The ± term is the absolute difference between the two unchanged baseline totals divided by
their mean.

| Network | Faster / slower images | 10th percentile |  Median | 90th percentile |
| ------- | ---------------------: | --------------: | ------: | --------------: |
| WK17a   |                 95 / 5 |         -17.63% | -12.72% |          -3.95% |
| RSL18a  |                  9 / 3 |          -1.75% |  -0.02% |          +1.32% |

Percentiles use the percentage change in the mean time for each image. Negative values indicate a
shorter call.

All four observations on each of the 112 images agreed on verification status, semantic outcome,
verification source, witness verification, model construction and number of bound-solver calls.

All six timed RSL18a images that built a model reached the 120-second solver limit in every run.
Those limits account for 720 seconds of the roughly 735-second total. The other six images took
about 0.050 seconds together with either revision. Only one WK17a image built a model, so the WK17a
timings chiefly describe screening.

## What the check can skip

The baseline propagates each pair’s score difference back to the pixels. The difference check starts
with the same difference and bounds it over the last hidden layer’s outputs. If that rules out the
rival, it skips the earlier layers. If the rival survives, it continues from the combined
coefficients and intercept computed in that first step.

The earlier
[per-rival study](https://github.com/vtjeng/MIPVerify.jl/blob/4f2df476920388eb187d4854df021fa1d13e45a8/benchmarks/score_range_study/README.md)
compared prototype bounds on correctly classified MNIST images. Among the first 2,000 WK17a inputs,
1,951 were correctly classified, giving 17,559 image–rival pairs. The difference check ruled out
16,308 of those pairs. Separate score ranges ruled out 14,160. On RSL18a, 98 of the first 100 inputs
were correctly classified, and both checks left all 882 pairs open. The
[three-way timing study](https://github.com/vtjeng/MIPVerify.jl/blob/1f4f14339e4db9254e8cf10758b12ccb17a06563/benchmarks/score_range_study/cascade.md)
timed these two checks and the combination.

## Reproduction

The
[workflow](https://github.com/vtjeng/MIPVerify.jl/blob/588cb20563ebebf3d13ba31a50b27df5b881dde1/.github/workflows/score-range-study.yml)
compares
[the baseline](https://github.com/vtjeng/MIPVerify.jl/commit/283c9de462ecc210aed681ecd0d817c7e9ed88aa)
with
[the difference check](https://github.com/vtjeng/MIPVerify.jl/commit/e8e6d9011a95f033d1801177499fb30b4a2a727c).
The
[driver](https://github.com/vtjeng/MIPVerify.jl/blob/588cb20563ebebf3d13ba31a50b27df5b881dde1/benchmarks/score_range_study/measure.jl)
calls `find_adversarial_example` with a pixel budget of ±0.1, Target LP, single-threaded HiGHS and a
120-second final solve limit. Both revisions used identical settings and pinned dependencies. Each
of 12 Linux runners pinned every observation assigned to it to one CPU core. Half started with the
baseline and half with the difference check, then reversed the order for the second repeat. Warm-up
calls preceded each set of timings.
[Hosted run](https://github.com/vtjeng/MIPVerify.jl/actions/runs/46333239739) ·
[448 per-image observations](timings.csv.gz)

## Recommendation

Check each score difference at the last hidden layer before propagating it to the pixels. The 99
WK17a images that finished before building a model accounted for the time saved. On RSL18a the
benchmark could not resolve a change. The implementation adds one maximization over the last hidden
outputs per pair and reuses both the coefficients and the existing propagation code when the pair
survives. It requires no new option or dependency. The earlier three-way comparison gave little
timing evidence for computing separate score ranges as an additional step.
