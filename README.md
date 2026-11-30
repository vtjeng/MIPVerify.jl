# MIPVerify.jl

[![CI](https://github.com/vtjeng/MIPVerify.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/vtjeng/MIPVerify.jl/actions?query=workflow%3ACI+branch%3Amaster)
[![PkgEval][pkgeval-img]][pkgeval-url]
[![code coverage](https://codecov.io/gh/vtjeng/MIPVerify.jl/branch/master/graph/badge.svg)](http://codecov.io/github/vtjeng/MIPVerify.jl?branch=master)
[![docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://vtjeng.github.io/MIPVerify.jl/stable)
[![docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://vtjeng.github.io/MIPVerify.jl/dev)

[pkgeval-img]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/M/MIPVerify.svg
[pkgeval-url]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/M/MIPVerify.html

MIPVerify.jl uses mixed-integer programming to verify the robustness of neural networks. For
example, can small changes to the pixels make a classifier read a handwritten 9 as a 5?
[Companion paper](https://arxiv.org/abs/1711.07356).

<table>
  <thead><tr>
    <th><a href="https://vtjeng.github.io/MIPVerify.jl/dev/walkthrough/">Try the interactive walkthrough</a></th>
    <th><a href="https://vtjeng.github.io/MIPVerify.jl/dev/benchmarks/?interval=90&amp;fixed=0">Explore the nightly benchmarks</a></th>
  </tr></thead>
  <tbody>
    <tr>
      <td width="50%" align="center"><a href="https://vtjeng.github.io/MIPVerify.jl/dev/walkthrough/"><img src="docs/src/walkthrough/readme-funnel.png" width="380" alt="Of 2,000 WK17a test images, 1,951 reach score bounding, 107 reach candidate testing, and 34 reach the solver."></a></td>
      <td width="50%" align="center"><a href="https://vtjeng.github.io/MIPVerify.jl/dev/benchmarks/?interval=90&amp;fixed=0"><img src="https://raw.githubusercontent.com/vtjeng/MIPVerify.jl/benchmark-results/nightly-runtime.png" width="380" alt="Nightly WK17a verification time in minutes over the latest 90 days."></a></td>
    </tr>
    <tr>
      <td>Explore a toy problem with two pixels to better understand how we can verify the behavior of the network without solving a full optimization problem for each image.</td>
      <td>Compare nightly runs on the first 500 MNIST test images to see how verification performance has improved over time.</td>
    </tr>
  </tbody>
</table>

## Getting Started

Installation should only take a couple of minutes, including installing Julia itself.

- See the [documentation](https://vtjeng.github.io/MIPVerify.jl/latest) for
  [installation instructions](https://vtjeng.github.io/MIPVerify.jl/latest/#Installation-1), a
  [quick-start guide](https://nbviewer.jupyter.org/github/vtjeng/MIPVerify.jl/blob/master/examples/00_quickstart.ipynb),
  and
  [additional examples](https://nbviewer.jupyter.org/github/vtjeng/MIPVerify.jl/tree/master/examples/).
- This [companion repository](https://github.com/vtjeng/MIPVerify-converter) provides code examples
  for loading models saved by common frameworks / tools.

## Why Verify Neural Networks?

Neural networks trained only to optimize for training accuracy have been shown to be vulnerable to
_adversarial examples_, with small perturbations to input potentially leading to large changes in
the output. In the context of image classification, the perturbed input is often indistinguishable
from the original input, but can lead to misclassifications into any target category chosen by the
adversary.

There is now a large body of work proposing defense methods to produce classifiers that are more
robust to adversarial examples. However, as long as a defense is evaluated only via attacks that
find local optima, we have no guarantee that the defense actually increases the robustness of the
classifier produced.

Fortunately, we _can_ evaluate robustness to adversarial examples in a principled fashion. One
option is to determine (for each test input) the minimum distance to the closest adversarial
example, which we call the _minimum adversarial distortion_. The second option is to determine the
_adversarial test accuracy_, which is the proportion of the test set for which no bounded
perturbation causes a misclassification. An increase in the mean minimum adversarial distortion or
in the adversarial test accuracy indicates an improvement in robustness.

Determining the minimum adversarial distortion for some input (or proving that no bounded
perturbation of that input causes a misclassification) corresponds to solving an optimization
problem. For piecewise-linear neural networks, the optimization problem can be expressed as a
mixed-integer linear programming (MILP) problem.

## Choose an adversarial-example objective

`find_adversarial_example` uses `MIPVerify.closest` by default to compute the minimum adversarial
distortion. It uses `MIPVerify.target_lp` tightening by default. Pass
`tightening_algorithm = MIPVerify.mip` to use the previous full-MIP tightening strategy. It also
supports `MIPVerify.worst`, which maximizes the target margin.

For a fixed perturbation budget, use the `feasibility` objective to ask whether any adversarial
input satisfies the constraints:

```julia
result = find_adversarial_example(
    nn,
    input,
    target_selection,
    optimizer,
    main_solve_options;
    adversarial_example_objective = MIPVerify.feasibility,
)
```

The feasibility objective can stop as soon as it finds an adversarial example, while inputs with no
such example still require an infeasibility proof. A time limit or another inconclusive status
remains unresolved. This objective does not compute a minimum distortion or set solution- or
objective-limit attributes, whose support varies by optimizer. For every objective, MIPVerify checks
each proposed witness against the selected perturbation family's input constraints and runs it
through the numeric network. It sets `result[:WitnessVerified]` only when both checks pass. The
`1e-8` verification tolerances are stricter than typical solver feasibility tolerances, so an
occasional boundary-tight incumbent can fail verification; that result is unresolved, not a solver
error. Custom perturbation families must implement `MIPVerify.verify_perturbation_witness`;
otherwise their points fail closed as unverified. Treat results without either an infeasibility
proof or a verified witness as unresolved.

## Features

`MIPVerify.jl` translates your query on the robustness of a neural network for some input into an
MILP problem, which can then be solved by any optimizer supported by
[JuMP](https://github.com/JuliaOpt/JuMP.jl). Efficient solves are enabled by tight specification of
ReLU and maximum constraints and a progressive bounds tightening approach where time is spent
refining bounds only if doing so could provide additional information to improve the problem
formulation.

The package provides

- High-level abstractions for common types of neural network layers:
  - Layers that are linear transformations (fully-connected, convolution, and average-pooling
    layers)
  - Layers that use piecewise-linear functions (ReLU and maximum-pooling layers)
- Support for bounding perturbations to:
  - Perturbations of bounded l-infty norm
  - Perturbations where the image is convolved with an adversarial blurring kernel
- Utility functions for:
  - Evaluating the robustness of a network on multiple samples in a dataset, with good support for
    pausing and resuming evaluation or running optimizers with different parameters
- MNIST and CIFAR10 datasets for verification
- Sample neural networks, including the networks verified in our paper.

## Results in Brief

**Evaluating Robustness of Neural Networks with Mixed Integer Programming** _Vincent Tjeng, Kai
Xiao, Russ Tedrake_ https://arxiv.org/abs/1711.07356

Below is a modified version of Table 1 from our paper, where we report the adversarial error for
classifiers to bounded perturbations with l-infinity norm-bound `eps`. For our verifier, a time
limit of 120s per sample is imposed. Gaps between our bounds correspond to cases where the optimizer
reached the time limit for some samples. Error is over the full MNIST test set of 10,000 samples.

| Dataset | Training Approach                                            | `eps` | Lower<br>Bound<br>(PGD Error) | Lower<br>Bound<br>(ours) | Upper<br>Bound<br>(SOA)\^ | Upper<br>Bound<br>(ours) | Name in package\*              |
| ------- | ------------------------------------------------------------ | ----- | ----------------------------- | ------------------------ | ------------------------- | ------------------------ | ------------------------------ |
| MNIST   | [Wong et al. (2017)](https://arxiv.org/abs/1711.00851)       | 0.1   | 4.11%                         | **4.38%**                | 5.82%                     | **4.38%**                | `MNIST.WK17a_linf0.1_authors`  |
| MNIST   | [Ragunathan et al. (2018)](https://arxiv.org/abs/1801.09344) | 0.1   | 11.51%                        | **14.36%**               | 34.77%                    | **30.81%**               | `MNIST.RSL18a_linf0.1_authors` |

\^ Values in this column represent previous state-of-the-art (SOA), as described in our paper.<br>
\* Neural network available for import via listed name using `get_example_network_params`.

## Benchmarks

Historical benchmark results are tracked on the
[`benchmark-results`](https://github.com/vtjeng/MIPVerify.jl/tree/benchmark-results) branch, updated
nightly by CI. [Explore the nightly results](https://vtjeng.github.io/MIPVerify.jl/dev/benchmarks/)
or read the [benchmark instructions](./benchmarks/README.md). The
[interactive verification walkthrough](https://vtjeng.github.io/MIPVerify.jl/dev/walkthrough/) shows
how the verifier screens rival digits before calling the solver.

### Negative results

We keep reports on plausible optimization ideas that did not improve benchmark performance. Future
work can inspect the evidence without merging the experimental code.

- [Projected gradient descent (PGD) warm-start benchmark](./benchmarks/reports/2026-07-20-pgd-warm-start.md):
  The benchmark selected 12 MNIST WK17a samples for which PGD did not find an allowed perturbation
  that changed the model's predicted class. For each selected sample, it used the PGD input that
  came closest to changing the prediction to derive a complete solver warm start that initialized
  every variable in the mixed-integer programming model. Compared with no solver start, the PGD warm
  start increased solver work by 6.8%, measured as the geometric mean of per-sample
  simplex-iteration ratios. On the four samples with the highest no-start simplex work, the increase
  was 21.6%.
- [Single interval traversal benchmark](./benchmarks/reports/2026-07-27-single-interval-traversal.md):
  Computing an affine expression's interval bounds walks every term and yields both endpoints, so
  asking for the upper bound and then the lower bound traversed each expression twice. Reading both
  endpoints from one traversal removed the second walk. On 500 MNIST WK17a samples the median
  per-sample ratio of Julia-only formulation time was 1.001. Three behaviorally identical runs of
  this benchmark spanned 412.1 s to 440.4 s of total Julia-only time, so an effect this small cannot
  be resolved here. Interval arithmetic is cheap enough that the redundant walks cost about 11 s
  against a 435 s baseline. Removing them entirely has a ceiling near 2.5%, below that spread.
- [Parallel lower ReLU lines in back-substitution](./benchmarks/reports/2026-11-28-backward-lower-lines/README.md).
  Replacing the adaptive lower line with one parallel to the upper line sent more images to the
  solver at a pixel budget of ±0.10. Solver referrals rose from 34 to 42 on 2,000 WK17a images and
  from 49 to 55 on 100 RSL18a images. The WK17a timing difference was within repeat variation.
  RSL18a took 0.42% longer. Both rules gave the same final outcome on every image.
- [Checking the highest-scoring non-target first](./benchmarks/reports/2026-11-28-screen-before-tightening/reference-order/README.md).
  Across 32 targeted WK17a images, ordering non-targets by their original scores reduced pairwise
  comparisons from 86 to 40. End-to-end timing differences on both WK17a and RSL18a were within
  repeat variation, so the verifier keeps label order.
- [Deferring LP relaxation inside Target LP](https://github.com/vtjeng/MIPVerify.jl/blob/9da366656db27da87d12688a0e901265b0a13ae3/benchmarks/reports/2026-11-29-deferred-target-relaxation/README.md).
  With default screening, all 83 images that reached Target LP still needed at least one LP to bound
  a target’s score margin. With screening off, eight WK17a images avoided LP preparation, but the
  timing gain did not repeat.
- [Checking the score difference at WK17a’s second convolution](./benchmarks/reports/2026-11-29-intermediate-score-bound/README.md).
  Of 1,251 pairs that reached this layer, three stopped early. The pixel bound already ruled out all
  three. The extra check took 0.78% more time on the first 100 WK17a images.

## Contributing

Please see [CONTRIBUTING.md](./CONTRIBUTING.md) for instructions.

## Citing this Library

```bibtex
@article{tjeng2017evaluating,
  title={Evaluating Robustness of Neural Networks with Mixed Integer Programming},
  author={Tjeng, Vincent and Xiao, Kai and Tedrake, Russ},
  journal={arXiv preprint arXiv:1711.07356},
  year={2017}
}
```
