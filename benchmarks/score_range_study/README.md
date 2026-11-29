# Comparing score ranges before backward propagation

The early comparison saved **11.1% ± 3.3 percentage points** end to end on the first 100 WK17a
images, from 7.75 to 6.89 seconds. It skipped backward passes for 14,160 of 17,559 rivals in the
larger WK17a diagnostic. It skipped none on RSL18a. I recommend keeping the early comparison for a
solver follow-up on the strength of the WK17a result. The implementation adds one outward-rounded
output-layer interval calculation per eligible image and a comparison per target, with no new
runtime dependency. It leaves the existing backward pass available whenever the ranges overlap.

The first 12 RSL18a images took 735.4 seconds on the baseline and 731.4 seconds on the candidate.
Image 12 accounted for 4.02 of the 4.04 seconds saved, and it reached the solver in every run. Since
the early check removed no rivals, these runs give no evidence of an RSL18a speedup from pruning.

## End-to-end time

Both revisions first compute hidden-neuron bounds. The candidate carries the last hidden output
ranges through the final affine layer with outward-rounded interval arithmetic. At zero margin, a
rival whose upper score bound falls strictly below the true digit’s lower score bound can skip its
backward pass. The baseline computes the backward score-gap bound for every rival. All other API
settings match.

| Network | Public call        | Images | Baseline seconds, repeats 1 and 2 | Candidate seconds, repeats 1 and 2 | Ratio of mean totals | Time saved ± baseline repeat spread |
| ------- | ------------------ | -----: | --------------------------------: | ---------------------------------: | -------------------: | ----------------------------------: |
| WK17a   | All images         |    100 |                      7.624, 7.877 |                       6.875, 6.900 |               0.8887 |                   +11.13% ± 3.27 pp |
| WK17a   | No solver model    |     99 |                      7.082, 7.325 |                       6.325, 6.366 |               0.8809 |                   +11.91% ± 3.38 pp |
| WK17a   | Built solver model |      1 |                      0.542, 0.552 |                       0.550, 0.534 |               0.9910 |                    +0.90% ± 1.77 pp |
| RSL18a  | All images         |     12 |                  735.538, 735.247 |                   731.408, 731.297 |               0.9945 |                    +0.55% ± 0.04 pp |
| RSL18a  | No solver model    |      6 |                      0.055, 0.055 |                       0.055, 0.056 |               1.0017 |                    -0.17% ± 0.01 pp |
| RSL18a  | Built solver model |      6 |                  735.483, 735.191 |                   731.353, 731.242 |               0.9945 |                    +0.55% ± 0.04 pp |

The first 100 WK17a and first 12 RSL18a test images were selected before measurement. Each row sums
wall time across its images. Solver-model subgroups follow the baseline route. Positive savings mean
a shorter call. The error bar is the absolute difference between the two unchanged baseline totals
divided by their mean. It estimates repeat variation on these images. It is not a confidence
interval.

| Network | Faster images | Slower images | 10th percentile | Median | 90th percentile |
| ------- | ------------: | ------------: | --------------: | -----: | --------------: |
| WK17a   |            94 |             6 |          -20.1% | -11.7% |           -3.1% |
| RSL18a  |             6 |             6 |           -0.4% |  +0.0% |           +0.5% |

Percentiles use the change in mean time on each image. A negative change is faster.

## Which rivals does each bound rule out?

A separate control ran forward interval arithmetic all the way from the pixels to the logits.
Comparing its score ranges ruled out **zero rivals on either network**. WK17a’s 14,160 exclusions
came from applying the same output calculation after the verifier had tightened intermediate hidden
ranges. RSL18a has only one hidden layer, so it gets the same ranges under both calculations.
[Plain interval results](plain-intervals.csv.gz)

The diagnostic compares the same rivals on the correctly classified images among the first 2,000
WK17a and 100 RSL18a inputs. All three methods start with the same hidden-neuron bounds. The first
bounds the two logits independently. The second subtracts the output weights and biases, then bounds
the resulting affine expression over the last hidden layer’s ranges. The third propagates that
expression through the preceding layers to the pixels. The candidate uses the first method followed
by the third for surviving rivals. The second is an untimed diagnostic.

| Network | Calculation                                        | Rivals ruled out | Images with all nine rivals ruled out |
| ------- | -------------------------------------------------- | ---------------: | ------------------------------------: |
| WK17a   | Separate score ranges                              |  14,160 / 17,559 |                           753 / 1,951 |
| WK17a   | Subtract final weights first                       |  16,308 / 17,559 |                         1,416 / 1,951 |
| WK17a   | Full backward propagation                          |  17,430 / 17,559 |                         1,844 / 1,951 |
| WK17a   | Separate score ranges or Full backward propagation |  17,430 / 17,559 |                         1,844 / 1,951 |
| RSL18a  | Separate score ranges                              |          0 / 882 |                                0 / 98 |
| RSL18a  | Subtract final weights first                       |          0 / 882 |                                0 / 98 |
| RSL18a  | Full backward propagation                          |        554 / 882 |                               35 / 98 |
| RSL18a  | Separate score ranges or Full backward propagation |        554 / 882 |                               35 / 98 |

On WK17a, subtracting the final weights ruled out every rival that separate ranges excluded, plus
2,148 more. Propagating the difference through the preceding layers ruled out a further 1,122. These
are incremental counts with the same hidden ranges in all three calculations. On RSL18a, all 554
exclusions needed propagation through the hidden layer.

All four timed observations on each of the 112 images agreed on verification status, outcome,
verification source, witness verification, model construction and bound-solver call count. On WK17a
only one of the 100 timed images reached a solver model, so this sample provides little information
about changes to solver time.

## Reproduction

[Hosted run and logs](https://github.com/vtjeng/MIPVerify.jl/actions/runs/46323492509) ·
[Baseline](https://github.com/vtjeng/MIPVerify.jl/commit/407294964acddaffc32401389040ac951d2dbaff) ·
[Measured candidate](https://github.com/vtjeng/MIPVerify.jl/commit/34501a6d41c99fdc3fd854ef820618c731f01da6)
· [Raw timings](timings.csv.gz) · [Per-rival bounds](rival-bounds.csv.gz)

The [workflow](../../.github/workflows/score-range-study.yml) records the commands and pinned Julia
dependencies. It distributes the images across eight Ubuntu runners and pins all four observations
on a given image to the same CPU of the same runner. Half the runners start with the baseline and
the others with the candidate. Each reverses the order for its second pair. Each Julia process warms
the code before timing. The [driver](measure.jl) times the entire public call with a pixel budget of
±0.1, default screening enabled, Target LP, and a single-threaded HiGHS solve with a 120-second
limit. The [bound comparison](compare.jl) runs outside the timed calls. The
[plain interval control](plain_intervals.jl) ran separately on the baseline with the same images,
weights and pixel box. Its argument is the output CSV path.
