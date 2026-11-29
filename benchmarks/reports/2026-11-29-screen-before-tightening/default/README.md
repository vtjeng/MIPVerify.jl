# Backward screening before solver tightening

The before and after revisions were
[`6173e6c`](https://github.com/vtjeng/MIPVerify.jl/commit/6173e6c2266def4fb25177f715da673074caeacb)
and
[`0569cbb`](https://github.com/vtjeng/MIPVerify.jl/commit/0569cbb1891cb4e185c8c440e7ed9caed22a3a50).
Both revisions used the public feasibility API with backward screening enabled and a pixel budget of
±0.1. Each call checked all nine rivals at zero margin with Target LP. WK17a used the first 2,000
MNIST test images and RSL18a the first 100. Each image ran twice per arm on the same machine and
pinned CPU. Times cover the full API call after warm-up.

| Network | Images | Before (min) | After (min) | Time reduction ± repeat spread | Median after/before per image |
| ------- | -----: | -----------: | ----------: | -----------------------------: | ----------------------------: |
| WK17a   |  2,000 |        15.91 |       18.87 |             -18.61% ± 54.25 pp |                         1.014 |
| RSL18a  |    100 |        97.23 |       96.08 |                1.18% ± 4.77 pp |                        0.9989 |

“pp” means percentage points. Each total is the mean of the two repeat totals. The allowance is the
larger difference between unchanged-arm repeat totals divided by that arm’s mean. A reduction
smaller than that spread is unresolved.

## WK17a

| Arm  | First repeat (s) | Second repeat (s) |
| ---- | ---------------: | ----------------: |
| #327 |            695.6 |              1213 |
| #335 |            915.6 |              1349 |

| Outcome and route                                             | Before R1 | Before R2 | After R1 | After R2 |
| ------------------------------------------------------------- | --------: | --------: | -------: | -------: |
| `adversarial_example_found_or_best_known` · `corner`          |        68 |        68 |       68 |       68 |
| `adversarial_example_found_or_best_known` · `mip`             |         4 |         4 |        4 |        4 |
| `adversarial_example_found_or_best_known` · `pgd`             |         5 |         5 |        5 |        5 |
| `adversarial_example_found_or_best_known` · `predicted_input` |        49 |        49 |       49 |       49 |
| `certified_no_adversarial_example` · `backward_bound`         |      1844 |      1844 |     1844 |     1844 |
| `certified_no_adversarial_example` · `mip`                    |        28 |        28 |       27 |       28 |
| `time_limit_unresolved` · `mip`                               |         2 |         2 |        3 |        2 |

Exact replay verified all 252 returned witnesses before and all 252 after, counting both repeats.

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
| #327 |             5973 |              5695 |
| #335 |             5870 |              5660 |

| Outcome and route                                             | Before R1 | Before R2 | After R1 | After R2 |
| ------------------------------------------------------------- | --------: | --------: | -------: | -------: |
| `adversarial_example_found_or_best_known` · `corner`          |        12 |        12 |       12 |       12 |
| `adversarial_example_found_or_best_known` · `pgd`             |         2 |         2 |        2 |        2 |
| `adversarial_example_found_or_best_known` · `predicted_input` |         2 |         2 |        2 |        2 |
| `certified_no_adversarial_example` · `backward_bound`         |        35 |        35 |       35 |       35 |
| `certified_no_adversarial_example` · `mip`                    |         4 |         7 |        5 |        7 |
| `time_limit_unresolved` · `mip`                               |        45 |        42 |       44 |       42 |

Exact replay verified all 32 returned witnesses before and all 32 after, counting both repeats.

[Independent witness checks](RSL18a/audit/witness-summary.csv) ·
[Per-image times](RSL18a/paired-means.csv) · [Verdicts by repeat](RSL18a/outcomes-by-repeat.csv) ·
[Raw runs](RSL18a/runs/)

![RSL18a Paired cost ratios](RSL18a/plots/ratio_ecdf.png)

![RSL18a Per-image runtime distributions](RSL18a/plots/absolute_runtime_ecdf.png)

![RSL18a Paired runtimes](RSL18a/plots/magnitude_scatter.png)

![RSL18a Bound-solver call distributions](RSL18a/plots/absolute_calls_ecdf.png)

![RSL18a Paired bound-solver calls](RSL18a/plots/calls_scatter.png)
