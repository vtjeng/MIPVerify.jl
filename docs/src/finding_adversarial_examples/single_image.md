# Single Image

[`find_adversarial_example`](@ref) searches for an adversarial example to a given input image for a
particular [`NeuralNet`](@ref), using the selected closest, worst-margin, or feasibility objective.

As a sanity check, we suggest that you verify that the [`NeuralNet`](@ref) imported achieves the
expected performance on the test set. This can be done using [`frac_correct`](@ref).

## Fixed-budget verification

For a feasibility check against all rivals of one class, pass
`adversarial_example_objective=MIPVerify.feasibility` and
`pp=MIPVerify.LInfNormBoundedPerturbationFamily(radius)`. Backward score-gap screening is enabled by
default for zero-margin checks on supported sequential networks with Float64 pixels in [0, 1] when
the original prediction is the sole non-target class and the caller uses `target_lp` tightening (the
default). The verifier can rule out every rival or find a checked input before it builds a JuMP
model. In those cases the result records `:VerificationSource` and `:SolveStatus`. For example,
`:backward_bound` and `INFEASIBLE` mean the upper bound for each rival was strictly negative
throughout the pixel box.

If the screen leaves the answer open, the verifier passes the hidden-neuron bounds to Target LP and
the caller’s MIP solver. Both settings check the exact pixel budget and target score on supported
zero-margin feasibility problems with one non-target class. If a solver candidate narrowly misses,
the verifier clips it to the budget and tries nearby points. If local repair stalls, projected
gradient search retries from the clipped point and fresh starts inside the box. Only a checked point
counts as a witness. With `backward_screen=false`, the verifier skips the backward bounds and
pre-solver search. Wide hidden layers can require two backward passes per neuron. Solver time limits
do not limit this preprocessing. With `collect_stats=true`, `:ScreenTime` reports its elapsed
seconds. A time limit can still leave the answer unresolved. The default optimization objective is
`closest`, which still solves for the minimum perturbation distance.

## Index

```@index
Pages   = ["basic_usage.md"]
Order   = [:function, :type]
```

## Public Interface

```@autodocs
Modules = [MIPVerify]
Order   = [:function, :type]
Pages   = ["MIPVerify.jl"]
Private = false
```

## Adversarial-example objectives

```@docs
MIPVerify.AdversarialExampleObjective
```

## Internal witness verification

```@docs
MIPVerify.PerturbationFamily
MIPVerify.get_target_margin
MIPVerify.witness_satisfies_target
MIPVerify.clear_witness_values!
MIPVerify.record_no_witness!
MIPVerify.record_witness!
MIPVerify.witness_value_in_closed_interval
MIPVerify.witness_inputs_satisfy_common_constraints
MIPVerify.witness_arrays_are_approximately_equal
MIPVerify.blur_kernel_size_is_valid
MIPVerify.verify_perturbation_witness
MIPVerify.identity_blur_kernel
MIPVerify.numeric_blur_kernel
```
