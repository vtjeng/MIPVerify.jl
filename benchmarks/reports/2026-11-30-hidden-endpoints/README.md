# Which bound is tighter for a hidden neuron?

Keep the forward interval when tightening hidden-neuron bounds. On the first 100 MNIST test images
at pixel radius 0.1, the backward pass usually gave the tighter endpoint for WK17a. The forward
interval still won 22 upper and 65 lower comparisons in its second convolution. On RSL18a, the only
hidden layer takes the pixels as its inputs, so the verifier uses the forward interval alone.

## Endpoint comparisons

Each count represents one neuron on one image. For an upper endpoint, the smaller bound wins. For a
lower endpoint, the larger bound wins. Each comparison used the same pixel box and the same bounds
for all preceding layers. We compared the outward-rounded Float64 values that the verifier uses,
with exact equality counting as a tie.

| WK17a layer         | Endpoint | Forward tighter | Backward tighter | Ties |
| ------------------- | -------- | --------------: | ---------------: | ---: |
| Second convolution  | Upper    |              22 |          116,338 |    0 |
| Second convolution  | Lower    |              65 |           74,966 |    0 |
| Hidden linear layer | Upper    |               0 |              901 |    0 |
| Hidden linear layer | Lower    |               0 |              888 |    0 |

The forward upper endpoint won on 21 images and lowered the upper bound by as much as 0.04809. The
forward lower endpoint won on 44 images and raised the lower bound by as much as 0.06897. These are
changes to the input range of a hidden ReLU. The study measures the endpoints used to construct its
bounding lines. It does not measure changes in final classification verdicts.

## When the verifier skips a backward pass

| Model and hidden layer     | Neurons across 100 images | Inactive from forward interval | Additional inactive from backward upper bound |
| -------------------------- | ------------------------: | -----------------------------: | --------------------------------------------: |
| WK17a, first convolution   |                   313,600 |                        222,838 |                                             — |
| WK17a, second convolution  |                   156,800 |                         40,440 |                                        41,329 |
| WK17a, hidden linear layer |                    10,000 |                          9,099 |                                            13 |
| RSL18a, first linear layer |                    50,000 |                         12,398 |                                             — |

In the first layer, each neuron is an affine function of the pixels. Choosing each pixel's endpoint
by the sign of its weight gives the exact box range in real arithmetic. The verifier rounds that
range outward and uses it directly.

In deeper layers, the forward interval uses the preceding layer's tightened output ranges. If its
upper endpoint is at most zero, the ReLU always outputs zero and the verifier skips both backward
passes. Otherwise it computes the backward upper bound. If that proves the neuron inactive, it skips
the backward lower bound. For instance, in WK17a's second convolution, 116,360 neurons needed an
upper comparison and 75,031 also needed a lower one.

The forward calculation therefore serves two purposes even in WK17a's last hidden layer, where the
backward bound won every comparison it ran. It screened out 9,099 neurons before those comparisons
and supplied the lower endpoint for the 13 more proved inactive by the backward upper bound. These
measurements support keeping the existing algorithm. No solver change or end-to-end timing
comparison was needed.

## Reproduction

From the repository root, instantiate the benchmark environment and run the comparison:

```sh
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks benchmarks/reports/2026-11-30-hidden-endpoints/compare.jl
```

The [script](compare.jl) includes all of the first 100 test images for each network, regardless of
prediction. It calls the verifier's `hidden_bounds`, replays the individual comparisons, and checks
both endpoints against the retained interval for every neuron. The
[per-image counts and maximum forward improvements](by-image.csv) include all four hidden layers.
