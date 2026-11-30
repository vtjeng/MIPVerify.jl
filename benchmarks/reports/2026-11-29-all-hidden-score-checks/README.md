# Checking the score difference at every hidden layer

The requested margin is the smallest lead a target class must achieve over the reference class. At
the zero margin used here, a tie counts. The verifier bounds their score difference while
propagating its coefficients backward.
[#345](https://github.com/vtjeng/MIPVerify.jl/commit/da894a693b7f289a42f6986723b2a988bff72b4a)
checks the last hidden layer, then the pixels.
[This change](https://github.com/vtjeng/MIPVerify.jl/commit/d0f9ba9) checks each hidden layer
reached along the way. A finite upper bound strictly below the margin rules out the target for every
allowed image. When a bound equals or exceeds the margin, the verifier substitutes the ReLU bounds
and continues to the preceding layer.

## Where did propagation stop?

Of the 1,251 WK17a comparisons that survived the last hidden layer, 3 stopped at the second
convolution and 68 at the first. The pixels ruled out 1,051 more, leaving 129 undecided. All 71
early exits also fell below the margin at the pixels. RSL18a has one hidden layer, so the two
versions check the same layers there.

| Outcome for each pair | WK17a pairs | RSL18a pairs |
| --------------------- | ----------: | -----------: |
| Last hidden           |      16,308 |            0 |
| Second convolution    |           3 |            — |
| First convolution     |          68 |            — |
| Pixels                |       1,051 |          554 |
| Undecided             |         129 |          328 |
| **Total**             |  **17,559** |      **882** |

Each pair contributes one count, at the first check that ruled out the rival or in the undecided
row. We tested nine rival digits per correctly classified image among the first 2,000 WK17a and 100
RSL18a MNIST test images. For every pair the diagnostic also propagated all the way to the pixels.
It maximized the affine expression over explicit post-ReLU ranges at each hidden layer, and checked
that the default implementation returned the first qualifying bound, or the same pixel bound and
coefficients for a pair that reached the input. For each of the 18,441 pairs, both the
last-hidden-layer bound and the pixel bound matched the earlier study exactly.
[Values for each layer, image and rival](bounds.csv.gz)

## End-to-end time comparison

| Public API sample |      #345 | All hidden layers | Change in time ± baseline repeat spread |
| ----------------- | --------: | ----------------: | --------------------------------------: |
| WK17a, first 100  |   6.793 s |           6.821 s |                        +0.40% ± 0.22 pp |
| RSL18a, first 12  | 730.715 s |         730.924 s |                      +0.029% ± 0.003 pp |

On WK17a, the all-layer version took 17 ms less in the first repeat and 72 ms more in the second.
The mean 100-image total rose by 27 ms. The two all-layer totals differed by 104 ms. On RSL18a,
which has no additional layer to scan, the mean 12-image total rose by 210 ms and the two all-layer
totals differed by 326 ms. These end-to-end measurements do not resolve how much time the extra
scans cost.

Of the 58 WK17a pairs in the timing sample that reached the second convolution, none stopped there.
Six stopped at the first convolution and 52 reached the pixels.

The timing covers the public `find_adversarial_example` call, including hidden bounds, witness
checks and any solver work. Each of an image’s four measurements ran on the same machine and CPU
core. Both revisions used the same networks, images, feasibility objective, ±0.1 pixel budget, zero
margin, Target LP and single-threaded HiGHS. The final solver time limit was 120 seconds and the
tightening limit was 20 seconds. Six of the 12 RSL18a images reached the final solve limit under
both revisions. RSL18a measures the cost of changing the common implementation on a one-hidden-layer
model. The study covers up to three hidden layers.

| Network | Images                   | Count | Baseline repeats (s) | All hidden layers, repeats (s) | After / before | Change in time ± baseline repeat spread |
| ------- | ------------------------ | ----- | -------------------- | ------------------------------ | -------------- | --------------------------------------- |
| WK17a   | All                      | 100   | 6.786, 6.801         | 6.769, 6.872                   | 1.0040         | +0.40% ± 0.22 pp                        |
| WK17a   | No model                 | 99    | 6.250, 6.267         | 6.238, 6.322                   | 1.0034         | +0.34% ± 0.28 pp                        |
| WK17a   | Built model              | 1     | 0.536, 0.533         | 0.531, 0.550                   | 1.0115         | +1.15% ± 0.48 pp                        |
| WK17a   | Additional check reached | 23    | 1.942, 1.920         | 1.930, 1.970                   | 1.0100         | +1.00% ± 1.16 pp                        |
| WK17a   | Additional check skipped | 77    | 4.843, 4.881         | 4.838, 4.902                   | 1.0017         | +0.17% ± 0.77 pp                        |
| RSL18a  | All                      | 12    | 730.725, 730.705     | 731.087, 730.762               | 1.0003         | +0.029% ± 0.003 pp                      |
| RSL18a  | No model                 | 6     | 0.056, 0.056         | 0.055, 0.055                   | 0.9879         | -1.21% ± 0.28 pp                        |
| RSL18a  | Built model              | 6     | 730.669, 730.649     | 731.032, 730.706               | 1.0003         | +0.029% ± 0.003 pp                      |

Each repeat sums wall time over the indicated images. Positive changes mean the all-layer version
took longer. The ± term describes the spread of the two baseline totals as a percentage of their
mean. It measures baseline repeatability and excludes variation in the all-layer repeats. The WK17a
rows for reaching or skipping an additional layer partition the 100 images according to whether any
rival survived the last hidden layer. Both revisions agreed on verification status, outcome, source,
witness verification, model construction and bound-solver calls for all 112 timed images in both
repeats.

| Network | Faster / slower images | 10th percentile | Median | 90th percentile |
| ------- | ---------------------- | --------------- | ------ | --------------- |
| WK17a   | 47 / 53                | -8.35%          | +0.54% | +7.26%          |
| RSL18a  | 6 / 6                  | -3.43%          | +0.00% | +0.25%          |

The percentiles use the percentage change in mean time for each image. Negative means faster.
[All 448 public API timings](timings.csv.gz)

<details>
<summary>Time by RSL18a image</summary>

| RSL18a image | #345 (s) | All hidden layers (s) | Solver model with #345 |
| -----------: | -------: | --------------------: | ---------------------- |
|            1 |   0.0078 |                0.0077 | Skipped                |
|            2 |   0.0113 |                0.0115 | Skipped                |
|            3 | 122.2650 |              122.3954 | Built                  |
|            4 |   0.0078 |                0.0075 | Skipped                |
|            5 | 121.4168 |              121.4119 | Built                  |
|            6 |   0.0092 |                0.0092 | Skipped                |
|            7 | 121.0699 |              121.0844 | Built                  |
|            8 | 122.5029 |              122.4876 | Built                  |
|            9 |   0.0095 |                0.0095 | Skipped                |
|           10 | 122.2357 |              122.2764 | Built                  |
|           11 |   0.0103 |                0.0098 | Skipped                |
|           12 | 121.1686 |              121.2135 | Built                  |

</details>

## Cost of making this the default

A surviving pair pays one scan of the coefficients at each additional layer it reaches. It reuses
the affine expression and the existing neuron ranges. An exit saves the remaining substitutions for
that pair. The implementation extends the existing backward loop and removes the separate last-layer
case. Hidden-neuron tightening still runs to the pixels. The change adds no solver option or
dependency.

Across the 2,000 WK17a images, 1,251 pairs reached the second convolution and 1,248 continued to the
first. The 2,499 additional scans visited 5,875,296 coefficients. On one core of an Intel Core
i7-8700K, their median total cost was 50.5 ms. Continuing from the 71 early exits to the pixels took
a median of 10.4 ms when timed separately. This isolates the extra scans and saved substitutions
with coefficients already in memory. It excludes model construction, witness search and solver work.
We took 30 measurements after warm-up with Julia 1.12.6.
[Measurement script and raw timings](https://github.com/vtjeng/MIPVerify.jl/tree/5fffb2a37d1c6a533a94ffb959fdd9fb38dc6551/benchmarks/intermediate_score_study)

We recommend making early exits the default. The implementation uses one backward loop for all
supported depths, and a surviving pair reuses its coefficients all the way to the pixels. The
isolated timings put the net scan cost at about 40 ms across the 2,000 WK17a images on the local
i7-8700K. For each classifier the two all-layer repeats differed by more than the mean difference
between revisions. Any performance benefit on a deeper trained network remains unmeasured.

## Reproduction

The
[measurement driver and pinned dependencies](https://github.com/vtjeng/MIPVerify.jl/tree/2752fa6/benchmarks/intermediate_score_study)
ran 12 shards with Julia 1.12.6 on GitHub-hosted Linux runners. Half started with #345 and half with
the all-layer version. Each reversed the order for the second repeat and warmed up both revisions
before timing. The layer diagnostic ran outside the timed call.
[Hosted run](https://github.com/vtjeng/MIPVerify.jl/actions/runs/46348574282) ·
[Earlier pilot checking only the second convolution](../2026-11-29-intermediate-score-bound/README.md)
