# Backward screening before solver tightening

The before and after revisions were
[`6173e6c`](https://github.com/vtjeng/MIPVerify.jl/commit/6173e6c2266def4fb25177f715da673074caeacb)
and
[`0569cbb`](https://github.com/vtjeng/MIPVerify.jl/commit/0569cbb1891cb4e185c8c440e7ed9caed22a3a50).
Both revisions used the public feasibility API with backward screening enabled and a pixel budget of
±0.1. Each call checked one target with LP tightening and a score margin of 0.125. This supplemental
comparison used the first eight test images on each network. Each image ran twice per arm on the
same machine and pinned CPU. Times cover the full API call after warm-up.

| Network | Images | Before (min) | After (min) | Time reduction ± repeat spread | Median after/before per image |
| ------- | -----: | -----------: | ----------: | -----------------------------: | ----------------------------: |
| WK17a   |      8 |        0.106 |     0.04422 |              58.30% ± 23.74 pp |                        0.1826 |
| RSL18a  |      8 |       0.7416 |      0.5537 |               25.33% ± 2.35 pp |                      0.007698 |

“pp” means percentage points. Each total is the mean of the two repeat totals. The allowance is the
larger difference between unchanged-arm repeat totals divided by that arm’s mean. A reduction
smaller than that spread is unresolved.

## WK17a

| Arm  | First repeat (s) | Second repeat (s) |
| ---- | ---------------: | ----------------: |
| #327 |            6.036 |             6.688 |
| #335 |            2.968 |             2.338 |

| Outcome and route                                     | Before R1 | Before R2 | After R1 | After R2 |
| ----------------------------------------------------- | --------: | --------: | -------: | -------: |
| `certified_no_adversarial_example` · `backward_bound` |         0 |         0 |        8 |        8 |
| `certified_no_adversarial_example` · `mip`            |         8 |         8 |        0 |        0 |

Neither arm returned a witness in either repeat.

[Independent witness checks](WK17a/audit/witness-summary.csv) ·
[Per-image times](WK17a/paired-means.csv) · [Verdicts by repeat](WK17a/outcomes-by-repeat.csv) ·
[Raw runs](WK17a/runs/)

![WK17a Paired cost ratios](WK17a/plots/ratio_ecdf.png)

![WK17a Per-image runtime distributions](WK17a/plots/absolute_runtime_ecdf.png)

![WK17a Paired runtimes](WK17a/plots/magnitude_scatter.png)

![WK17a Bound-solver call distributions](WK17a/plots/absolute_calls_ecdf.png)

![WK17a Paired bound-solver calls](WK17a/plots/calls_scatter.png)

## RSL18a

| Arm  | First repeat (s) | Second repeat (s) |
| ---- | ---------------: | ----------------: |
| #327 |            45.02 |             43.97 |
| #335 |            33.23 |             33.22 |

| Outcome and route                                     | Before R1 | Before R2 | After R1 | After R2 |
| ----------------------------------------------------- | --------: | --------: | -------: | -------: |
| `certified_no_adversarial_example` · `backward_bound` |         0 |         0 |        6 |        6 |
| `certified_no_adversarial_example` · `mip`            |         3 |         3 |        0 |        0 |
| `time_limit_unresolved` · `mip`                       |         5 |         5 |        2 |        2 |

Neither arm returned a witness in either repeat.

[Independent witness checks](RSL18a/audit/witness-summary.csv) ·
[Per-image times](RSL18a/paired-means.csv) · [Verdicts by repeat](RSL18a/outcomes-by-repeat.csv) ·
[Raw runs](RSL18a/runs/)

![RSL18a Paired cost ratios](RSL18a/plots/ratio_ecdf.png)

![RSL18a Per-image runtime distributions](RSL18a/plots/absolute_runtime_ecdf.png)

![RSL18a Paired runtimes](RSL18a/plots/magnitude_scatter.png)

![RSL18a Bound-solver call distributions](RSL18a/plots/absolute_calls_ecdf.png)

![RSL18a Paired bound-solver calls](RSL18a/plots/calls_scatter.png)
