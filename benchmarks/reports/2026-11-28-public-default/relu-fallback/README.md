# WK17a solver fallbacks after intersecting ReLU bounds

Intersecting the backward bounds with the bounds of each JuMP expression removed two to six split
ReLUs on each of the four images that reached the solver. Fewer binary variables did not
consistently shorten the solve. The comparison covers the review fixes between `c7e09bb` and
`6321ea6`. Both revisions ran with backward screening enabled.

## Five-second solver limit

We used the two fallback images identified in review (66 and 212), two known solver witnesses (480
and 952), and a corner witness (63). Times are end-to-end seconds from `find_adversarial_example`,
averaged over two runs per revision. Every split count repeated exactly.

| Image     | Before (s) | After (s) | After / before | Split ReLUs, before → after |
| --------- | ---------: | --------: | -------------: | --------------------------: |
| 63        |      0.401 |     0.522 |           1.30 |                       0 → 0 |
| 66        |      0.965 |     1.076 |           1.12 |                   151 → 145 |
| 212       |      5.768 |     5.719 |           0.99 |                   154 → 152 |
| 480       |      5.866 |     5.701 |           0.97 |                   155 → 153 |
| 952       |      3.354 |     3.722 |           1.11 |                   162 → 157 |
| **Total** |  **16.35** | **16.74** |       **1.02** |                             |

Total time rose by 2.4% ± 2.8 percentage points. The repeat allowance is the larger within-revision
spread divided by that revision’s mean (2.4% before and 2.8% after). The timing difference falls
within that spread. Image 212 timed out in all four runs. Image 480 returned a verified witness in
one of the two baseline runs and timed out in the other three runs. Both revisions found witnesses
on 63 and 952 and certified 66.

## Published benchmark limits

We also checked 212 and 480 at the report’s 120-second final solve limit and 20-second tightening
limit. Both revisions returned verified witnesses on both images. There is one observation per
revision here.

| Image | Before (s) | After (s) |
| ----- | ---------: | --------: |
| 212   |      48.29 |      9.40 |
| 480   |       6.70 |      7.59 |

## Reproduction

The runs used Julia 1.12.6, HiGHS.jl 1.23.0 and native HiGHS 1.14.0 on an Intel Core i7-8700K. Each
revision used the same machine, physical core and single-thread settings within each profile. The
short runs used core 2, a 0.2-second tightening limit and fresh Julia processes in
before/after/after/before order. The longer runs used core 6. The driver warms the direct and
fallback paths before collecting observations.

Copy [the driver](run.jl) outside the checkout so it can run against either revision. From each
checkout, instantiate the benchmark environment described in the
[original report](../README.md#reproduce), then run the corresponding command.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 taskset -c 2 julia --project=benchmarks /tmp/run.jl short short.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 taskset -c 6 julia --project=benchmarks /tmp/run.jl nightly-limits nightly-limits.csv
```

The [individual observations](observations.csv) include each solver status, witness check and split
count.
