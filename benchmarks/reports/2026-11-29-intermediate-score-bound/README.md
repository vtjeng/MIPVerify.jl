# Testing the score difference at WK17a’s second convolution

This pilot added a score-difference check at WK17a’s second convolution. It stopped 3 of 1,251
surviving pairs early (0.24%). The pixel bound ruled out those same three pairs. See the
[all-layer comparison](../2026-11-29-all-hidden-score-checks/README.md) for the implementation
proposed as the default and its separate measurements.

## Which rivals did the extra check rule out?

Both versions start by bounding the rival’s score minus the true digit’s score over the last hidden
layer. If that bound still allows a tie, #345 carries the difference back to the pixels. The
candidate takes the same backward steps but also maximizes the current affine bound over the output
ranges of the preceding hidden layer. On WK17a that is the second convolution, after its ReLU. A
strictly negative bound rules out the rival. Otherwise the candidate continues to the pixels from
the same coefficients. RSL18a has one hidden layer, so it has no additional check.

The last-hidden-layer check left 1,251 of 17,559 WK17a pairs and all 882 RSL18a pairs undecided.

| Outcome for pairs still undecided after the last hidden layer |     WK17a |  RSL18a |
| ------------------------------------------------------------- | --------: | ------: |
| Ruled out at the second convolution                           |         3 |       — |
| Ruled out at the pixels after continuing                      |     1,119 |     554 |
| Still undecided after the pixel bound                         |       129 |     328 |
| **Total entering these checks**                               | **1,251** | **882** |

On WK17a, the pixel bound alone ruled out 1,122 pairs, including the three that stopped at the
second convolution.

We checked all nine rivals of each correctly classified image among the first 2,000 WK17a and 100
RSL18a test images. For each pair that reached the additional check, the diagnostic also computed
the pixel bound, even if an early exit was possible. For every pair, the diagnostic checked the
bound returned by the experimental solver and verified that only pairs reaching the pixels received
pixel coefficients. All 18,441 pairs reproduced the
[previous study’s last-hidden-layer and pixel bounds](https://github.com/vtjeng/MIPVerify.jl/blob/4f2df476920388eb187d4854df021fa1d13e45a8/benchmarks/score_range_study/rival-bounds.csv.gz)
exactly. [Bounds by image and rival](bounds.csv.gz)

The intermediate bound improved on the last-hidden-layer bound for 25 of the 1,251 pairs. Only three
crossed below zero. All three had the same rival, digit 0, and true label, digit 8. They were MNIST
test images 543, 607 and 1471 (one-based indices). The pixel bound was at least as tight as the
intermediate bound on every tested pair. The three early exits saved the rest of a backward pass for
those pairs. They added no robustness certificates.

The pilot checked the second convolution only. WK17a’s first convolution provides another
opportunity to stop before reaching the pixels. The all-layer comparison tests both.

## End-to-end time through the public API

On the first 100 WK17a test images, mean total time went from 6.700 to 6.752 seconds (0.78% more
time, baseline repeat spread 0.22 percentage points). On the first 12 RSL18a images it went from
730.813 to 730.907 seconds (0.01% more time, baseline repeat spread 0.02 percentage points).

| Network | Images                   | Count | Baseline repeats (s) | Extra check repeats (s) | After / before | Change in time ± baseline repeat spread |
| ------- | ------------------------ | ----- | -------------------- | ----------------------- | -------------- | --------------------------------------- |
| WK17a   | All                      | 100   | 6.692, 6.707         | 6.761, 6.742            | 1.0078         | +0.78% ± 0.22 pp                        |
| WK17a   | No model                 | 99    | 6.252, 6.256         | 6.319, 6.293            | 1.0084         | +0.84% ± 0.05 pp                        |
| WK17a   | Built model              | 1     | 0.440, 0.452         | 0.442, 0.449            | 0.9996         | -0.04% ± 2.62 pp                        |
| WK17a   | Additional check reached | 23    | 1.858, 1.897         | 1.890, 1.899            | 1.0093         | +0.93% ± 2.06 pp                        |
| WK17a   | Additional check skipped | 77    | 4.834, 4.811         | 4.871, 4.843            | 1.0072         | +0.72% ± 0.49 pp                        |
| RSL18a  | All                      | 12    | 730.871, 730.756     | 730.817, 730.998        | 1.0001         | +0.01% ± 0.02 pp                        |
| RSL18a  | No model                 | 6     | 0.055, 0.055         | 0.056, 0.055            | 1.0005         | +0.05% ± 0.34 pp                        |
| RSL18a  | Built model              | 6     | 730.815, 730.701     | 730.761, 730.943        | 1.0001         | +0.01% ± 0.02 pp                        |

In the WK17a timing sample, 23 images reached the new check, for 58 pairs. All 58 continued to the
pixels. The other 77 images also took slightly longer in aggregate, so the overall difference cannot
be attributed solely to the extra scan. All four observations per image agreed on verification
status, semantic outcome, witness verification, verification source, model construction and number
of bound-solver calls on both classifiers.

Each repeat sums wall time over the images in that row. The two model rows partition the totals by
whether the baseline built a solver model. The last two WK17a rows partition the same 100 images by
whether any rival reached the added check. Change in time is the percentage change in the mean
repeat total from the baseline to the extra-check version. Positive changes mean the extra check
took longer. The ± term is the absolute difference between baseline repeat totals divided by their
mean, in percentage points.

| Network | Faster / slower images | 10th percentile | Median | 90th percentile |
| ------- | ---------------------- | --------------- | ------ | --------------- |
| WK17a   | 37 / 63                | -7.80%          | +0.79% | +10.38%         |
| RSL18a  | 5 / 7                  | -0.12%          | +0.03% | +1.76%          |

The percentiles use the percentage change in mean time for each image. Negative means faster.
[All 448 public API observations](timings.csv.gz)

<details>
<summary>Mean time on each RSL18a control image</summary>

| RSL18a image | #345 (s) | Extra check (s) | Solver model with #345 |
| -----------: | -------: | --------------: | ---------------------- |
|            1 |   0.0091 |          0.0091 | Skipped                |
|            2 |   0.0096 |          0.0097 | Skipped                |
|            3 | 121.8094 |        121.8222 | Built                  |
|            4 |   0.0075 |          0.0076 | Skipped                |
|            5 | 120.8985 |        120.8907 | Built                  |
|            6 |   0.0080 |          0.0081 | Skipped                |
|            7 | 121.8362 |        121.9157 | Built                  |
|            8 | 122.1466 |        122.1281 | Built                  |
|            9 |   0.0111 |          0.0112 | Skipped                |
|           10 | 121.8827 |        121.9362 | Built                  |
|           11 |   0.0101 |          0.0096 | Skipped                |
|           12 | 122.1846 |        122.1591 | Built                  |

</details>

## Reproduction

The
[driver and pinned dependencies](https://github.com/vtjeng/MIPVerify.jl/tree/be366af6b4fc6503c343f3b0f35e609fe6b0e8c3/benchmarks/intermediate_score_study)
ran the same `find_adversarial_example` call on
[#345](https://github.com/vtjeng/MIPVerify.jl/commit/da894a693b7f289a42f6986723b2a988bff72b4a) and
the
[experimental solver](https://github.com/vtjeng/MIPVerify.jl/commit/32939a5591a0b5d97a144629220715f1855193a7).
Both used the feasibility objective, a pixel budget of ±0.1, zero margin, Target LP, and
single-threaded HiGHS with a 120-second final solve limit and a 20-second tightening limit. The
diagnostic ran separately after the timed calls.

The
[workflow](https://github.com/vtjeng/MIPVerify.jl/blob/be366af6b4fc6503c343f3b0f35e609fe6b0e8c3/.github/workflows/intermediate-score-study.yml)
splits images across 12 GitHub-hosted Linux runners with Julia 1.12.6. Each runner pins both
revisions and repeats for an image to the same core. Half the runners start with #345, half with the
candidate, and each reverses the order for the second repeat. Each timed group follows warm-up
calls. [Completed benchmark](https://github.com/vtjeng/MIPVerify.jl/actions/runs/46343602814)
