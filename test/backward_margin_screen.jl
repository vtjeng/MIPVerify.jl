using Test
using MIPVerify, SparseArrays, Random, HiGHS, JuMP
using MIPVerify.BackwardBounds:
    AffineStage,
    forward,
    confirms_witness,
    witness_box,
    compute_witness_box,
    check_witness,
    exact_scores,
    compile_stages,
    hidden_bounds,
    margin_bounds,
    bounded_fallback_network,
    repair_witness

function screened_test_result(
    network,
    input,
    label;
    solve_if_predicted_in_targeted = true,
    margin = 0,
    tightening_algorithm = MIPVerify.target_lp,
    invert_target_selection = true,
    backward_screen = true,
)
    # Use the package suite’s platform-default HiGHS scheduler for every model.
    # The generous 120 s solve and 20 s tightening limits keep these tests independent of machine speed.
    # The small synthetic networks exercise the public feasibility entry point.
    return MIPVerify.find_adversarial_example(
        network,
        input,
        label,
        HiGHS.Optimizer,
        Dict("output_flag" => false, "time_limit" => 120.0);
        invert_target_selection,
        pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1),
        norm_order = Inf,
        adversarial_example_objective = MIPVerify.feasibility,
        tightening_algorithm,
        margin,
        tightening_options = Dict("output_flag" => false, "time_limit" => 20.0),
        collect_stats = true,
        solve_if_predicted_in_targeted,
        backward_screen,
    )
end

# Enumerate exact line segments for a one-dimensional ReLU network. On each
# segment every logit is affine, so its maximum margin occurs at an endpoint.
function exact_breakpoints(stages, lo, hi)
    Q = Rational{BigInt}
    segments = [(Q(lo), Q(hi), Q[1], Q[0])]
    for (k, stage) in enumerate(stages)
        out = typeof(segments)()
        for (l, u, slope, constant) in segments
            a = Q.(stage.weights)' * slope
            b = Q.(stage.weights)' * constant + Q.(stage.bias)
            knots = [l, u]
            if k < length(stages)
                for j in eachindex(a)
                    iszero(a[j]) && continue
                    root = -b[j]/a[j]
                    l < root < u && push!(knots, root)
                end
            end
            sort!(unique!(knots))
            for (left, right) in zip(knots, knots[2:end])
                active = k == length(stages) ? trues(length(a)) : a .* ((left+right)/2) + b .> 0
                push!(out, (left, right, a .* active, b .* active))
            end
        end
        segments = out
    end
    return maximum((a[2]-a[1])*t+b[2]-b[1] for (l, u, a, b) in segments for t in (l, u))
end

@testset "Backward margin upper bound" begin
    # Fix the seed for reproducibility across the 100 small networks. Halving the bias scale
    # puts more rectifier crossings inside the pixel box.
    rng = MersenneTwister(20261125)
    # Two hidden layers exercise intermediate tightening. Offset rectifiers
    # cross inside the box, and mixed signs exercise both ReLU envelopes.
    for _ in 1:100
        s = [
            AffineStage(sparse(randn(rng, inputs, units)), randn(rng, units) ./ 2) for
            (inputs, units) in [(1, 4), (4, 3), (3, 2)]
        ]
        x = [0.5] # Centered box avoids clipping when checking exact extrema.
        upper = margin_bounds(s, x, 1)[2]
        # Compute the exact maximum over the pixel interval for the Float64 radius used by margin_bounds.
        radius = 0.1
        r = Rational{BigInt}(radius)
        exact = exact_breakpoints(s, 1//2 - r, 1//2 + r)
        @test Rational{BigInt}(upper) >= exact

        # Force a hidden-box exit, force propagation to the pixel, then check the upper bound at the default margin.
        for margin in (floatmax(Float64), -floatmax(Float64), 0.0)
            check = (; stages = s, non_targets = [1], targets = [2], radius, margin)
            screened = MIPVerify.BackwardBounds.screen(check, x)
            @test Rational{BigInt}(screened.bounds[2]) >= exact
            if margin == -floatmax(Float64)
                @test screened.bounds[2] == upper
            end
        end
    end
    # An exact tie is feasible for MIPVerify's zero-margin target condition.
    tied = [AffineStage(sparse(reshape([1.0, 1.0], 1, 2)), zeros(2))]
    @test margin_bounds(tied, [0.5], 1)[2] >= 0
    @test !confirms_witness(tied, [0.5], 1, 2)
    # Check padding, channel order, asymmetric flatten permutation and logits
    # against the independently implemented WK17a forward pass.
    # An asymmetric convolution and flatten permutation expose channel-order
    # mistakes without loading weights or datasets from the network.
    nn = MIPVerify.Sequential(
        [
            MIPVerify.Conv2d(reshape(collect(-3.0:4.0), 2, 2, 1, 2), [0.25, -0.5], 1),
            MIPVerify.ReLU(),
            MIPVerify.Flatten([1, 3, 2, 4]),
            MIPVerify.Linear(reshape(collect(-12.0:11.0), 12, 2) ./ 10, [0.5, -0.25]),
        ],
        "synthetic convolution",
    )
    input = rand(rng, 1, 2, 3, 1)
    stages = compile_stages(nn, size(input))
    @test last(forward(stages, input)) ≈ nn(input) rtol = 1e-12
    @test_throws ArgumentError hidden_bounds(stages, fill(NaN, size(input)))
    # A nontrivial leading permutation catches a swap of the input pixel axes.
    # RSL18a flattens its image before the first dense layer.
    flatten = MIPVerify.Flatten([1, 3, 2, 4])
    pixels = reshape(collect(1.0:6.0), 1, 2, 3, 1)
    # Distinct weights expose a wrong pixel order in each basis direction.
    dense = MIPVerify.Linear(reshape(collect(1.0:12.0), 6, 2), zeros(2))
    flat_net = MIPVerify.Sequential([flatten, dense], "input permutation")
    flat_stages = compile_stages(flat_net, size(pixels))
    for index in eachindex(pixels)
        basis = zeros(size(pixels))
        basis[index] = 1.0
        @test last(forward(flat_stages, basis)) == flat_net(basis)
    end
    @test_throws ArgumentError compile_stages(MIPVerify.Sequential([], "empty"), (1,))

end

@testset "Pass certified bounds to the integer fallback" begin
    # The box crosses zero for the first unit, lies below zero for the
    # second and above zero for the third. Each ReLU case enters the model.
    network = MIPVerify.Sequential(
        [
            MIPVerify.Linear(reshape([1.0, 1.0, 1.0], 1, 3), [-0.5, -1.0, 0.5]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0.0; 1.0 0.0; 0.0 1.0], [0.0, 0.0]),
        ],
        "bounded fallback check",
    )
    center = [0.5]
    stages = compile_stages(network, size(center))
    hidden, _, _ = hidden_bounds(stages, center)
    bounded = bounded_fallback_network(network, hidden, MIPVerify.target_lp)
    # Check both ends and the center of the radius-0.1 box.
    for pixel in [0.4, 0.5, 0.6]
        @test bounded([pixel]) == network([pixel])
    end
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    pixel = @variable(model, 0.4 <= p <= 0.6)
    scores = bounded([pixel])
    @objective(model, Max, scores[1] - scores[2])
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test objective_value(model) ≈ -0.9 # At the lower pixel endpoint, ReLU(−0.1) is zero.
end

@testset "Verification routes and solver counters" begin
    # Constant scores certify the first class. A rival score x - 0.55 loses
    # at the center but wins at the upper corner of the radius-0.1 box.
    for (weights, bias, source, status, witness) in [
        (zeros(1, 2), [1.0, 0.0], :backward_bound, MOI.INFEASIBLE, false),
        (reshape([0.0, 1.0], 1, 2), [0.0, -0.55], :corner, MOI.OPTIMAL, true),
    ]
        network = MIPVerify.Sequential([MIPVerify.Linear(weights, bias)], "screen routes")
        center = [0.5] # Interior point gives a nonempty radius-0.1 box.
        result = screened_test_result(network, center, 1)
        @test result[:VerificationSource] == source
        @test result[:SolveStatus] == status
        @test result[:SolveTime] == 0
        @test !haskey(result, :Model)
        @test !haskey(result, :BoundSolverCallCount)
        @test result[:WitnessVerified] == witness
    end
    # The original-input shortcut retains its status-free result, even when
    # screening is enabled. Class 2 already wins without perturbing the input.
    wrong = MIPVerify.Sequential([MIPVerify.Linear(zeros(1, 2), [0.0, 1.0])], "clean error")
    original = screened_test_result(wrong, [0.5], 1; solve_if_predicted_in_targeted = false)
    @test !haskey(original, :Model)
    @test !haskey(original, :SolveStatus)
    @test !haskey(original, :VerificationSource)
    @test original[:ScreenTime] > 0 # The original input was checked before building a model.
    @test original[:WitnessVerified]
    @test original[:PerturbedInputValue] == [0.5]
    # Identical constant scores attain a tie at the corner.
    tied = MIPVerify.Sequential([MIPVerify.Linear(zeros(1, 2), zeros(2))], "tied scores")
    result = screened_test_result(tied, [0.5], 1)
    @test result[:VerificationSource] == :corner
    @test result[:SolveStatus] == MOI.OPTIMAL
    @test result[:WitnessVerified]
    @test result[:SolveTime] == 0
    # The rival's margin peaks inside the box at x=0.53. Both corners and
    # the original input lose, so the public entry point reaches PGD.
    peak = MIPVerify.Sequential(
        [
            MIPVerify.Linear(reshape([1.0, -1.0], 1, 2), [-0.53, 0.53]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([0.0 -1.0; 0.0 -1.0], [0.0, 0.02]),
        ],
        "interior witness",
    )
    result = screened_test_result(peak, [0.5], 1)
    @test result[:VerificationSource] == :pgd
    @test result[:WitnessVerified]
    @test peak(result[:PerturbedInputValue])[2] > peak(result[:PerturbedInputValue])[1]
end

@testset "Strict witness validation and repair" begin
    Q = Rational{BigInt}
    # The public box uses the exact values of the stored Float64 pixels and radius.
    center = [0.0, 1 / 255, 51 / 255, 1.0]
    # Check every cached brightness in reverse order, and the non-byte fallback.
    bytes = collect(255:-1:0) ./ 255
    @test witness_box(bytes) == compute_witness_box(bytes)
    @test witness_box([0.5, 0.25]) == compute_witness_box([0.5, 0.25])
    lower, upper = witness_box(center)
    for i in eachindex(center)
        @test 0 <= Q(lower[i]) <= Q(upper[i]) <= 1
        @test abs(Q(lower[i]) - Q(center[i])) <= Q(0.1)
        @test abs(Q(upper[i]) - Q(center[i])) <= Q(0.1)
        @test lower[i] == 0 || Q(prevfloat(lower[i])) < Q(center[i]) - Q(0.1)
        @test upper[i] == 1 || Q(nextfloat(upper[i])) > Q(center[i]) + Q(0.1)
    end
    # Identical nonzero columns produce an exact tie with uncertain rounded scores.
    tied = [AffineStage(sparse(reshape([1.0, 1.0], 1, 2)), zeros(2))]
    lo, hi = witness_box([0.5])
    # Two ambiguous evaluations at different pixels share the same rational weights.
    cache = MIPVerify.BackwardBounds.exact_stage_cache()
    @test check_witness(tied, [0.5], 1, lo, hi; exact_stages = cache) == "exact_rational"
    converted = cache[]
    @test check_witness(tied, hi, 1, lo, hi; exact_stages = cache) == "exact_rational"
    @test cache[] === converted
    @test check_witness(tied, [0.7], 1, lo, hi) == "invalid"
    @test check_witness(tied, [NaN], 1, lo, hi) == "invalid"
    @test check_witness(tied, Float64[], 1, lo, hi) == "invalid"
    # Solving cannot make a strictly losing constant target a valid witness.
    losing = [AffineStage(sparse(zeros(1, 2)), [1.0, 0.0])]
    @test repair_witness(losing, [0.5], [0.5], 1) === nothing
    @test repair_witness(losing, [0.5], nothing, 1) === nothing
    # The exact target-minus-true difference is positive although the native
    # affine accumulation loses the cancellation between the unit coefficients.
    cancellation = [AffineStage(sparse([1.0 1.0; 0.75eps() -1.0; -1.0 0.9eps()]), zeros(2))]
    point = ones(3)
    lo, hi = witness_box(point)
    @test exact_scores(cancellation, point)[2] > exact_scores(cancellation, point)[1]
    @test check_witness(cancellation, point, 1, lo, hi) == "exact_rational"
    # Reverse the uncertain cancellation to make the exact target score lower.
    reversed = [AffineStage(cancellation[1].weights[:, [2, 1]], zeros(2))]
    @test check_witness(reversed, point, 1, lo, hi) == "invalid"
    # Binary Float64(0.1) lies above the exact decimal budget from a zero center.
    # That Float64 endpoint is allowed. Its next neighbor is outside the public box.
    lo_zero, hi_zero = witness_box([0.0])
    @test hi_zero == [0.1]
    @test check_witness(tied, [nextfloat(0.1)], 1, lo_zero, hi_zero) == "invalid"
    @test check_witness(tied, [hi_zero[1]], 1, lo_zero, hi_zero) == "exact_rational"
    # At x=1/2 the target trails by one ulp. A nearby gradient step recovers
    # a strict witness, exercising repair without a sample-specific branch.
    local_stages = [AffineStage(sparse(reshape([0.0, 1.0], 1, 2)), [0.0, -nextfloat(0.5)])]
    repaired = repair_witness(local_stages, [0.5], [0.5], 1)
    @test repaired !== nothing
    @test repaired.witness[1] > 0.5
    @test check_witness(local_stages, vec(repaired.witness), 1, witness_box([0.5])...) != "invalid"
    # The minimizing pixel endpoint is zero after clipping. The exact check
    # accepts a tie attained only there, before PGD or the MIP.
    network = MIPVerify.Sequential(
        [MIPVerify.Linear(reshape([1.0, 0.0], 1, 2), zeros(2))],
        "endpoint tie",
    )
    result = screened_test_result(network, [0.05], 1)
    @test result[:VerificationSource] == :corner
    @test result[:SolveStatus] == MOI.OPTIMAL
    @test result[:WitnessVerified]
    @test result[:PerturbedInputValue][1] == 0
    @test check_witness(compile_stages(network, (1,)), [0.0], 1, witness_box([0.05])...) ==
          "exact_rational"
end

@testset "An optimal solver status does not verify a witness" begin
    # Duplicate rectifiers are exactly equal on the whole box. Their separate
    # relaxations leave a positive upper bound, so this reaches the MIP. A
    # target score 1e-9 below true is within typical feasibility tolerances.
    network = MIPVerify.Sequential(
        [
            MIPVerify.Linear(reshape([1.0, 1.0], 1, 2), [-0.5, -0.5]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0.0; 0.0 1.0], [1e-9, 0.0]),
        ],
        "near-tie duplicate rectifiers",
    )
    for backward_screen in (false, true)
        result = screened_test_result(network, [0.5], 1; backward_screen)
        @test haskey(result, :Model)
        @test !result[:WitnessVerified]
        @test result[:SolveStatus] == JuMP.termination_status(result[:Model])
        @test result[:SolveStatus] in (MOI.OPTIMAL, MOI.INFEASIBLE)
        # A solver may establish infeasibility exactly enough to reject this model.
        # If it accepts a primal point, preserve OPTIMAL but reject that point.
        if result[:SolveStatus] == MOI.OPTIMAL
            @test result[:WitnessAvailable]
            @test !result[:WitnessTargetVerified]
        end
    end
end

@testset "public feasibility includes the stored radius endpoint" begin
    # The only witness for x >= Float64(0.1) is the upper endpoint. A proposal
    # rounded into the narrower decimal interval misses this exact tie by one ulp.
    network = MIPVerify.Sequential([MIPVerify.Linear([0.0 1.0], [0.1, 0.0])], "boundary tie")
    for backward_screen in (false, true)
        result = screened_test_result(network, [0.0], 1; backward_screen)
        @test result[:WitnessVerified]
        @test result[:PerturbedInputValue] == [0.1]
        @test result[:PerturbationValue] == result[:PerturbedInputValue]
        @test result[:WitnessMargin] == 0
        @test haskey(result, :Model) == !backward_screen
    end
end

@testset "Original-input shortcuts require an exact score comparison" begin
    # In Float64 the first logit can round to zero and tie the second one. At
    # this input its exact value is -eps()/4. Class 1 cannot be a shortcut.
    net = MIPVerify.Sequential(
        [MIPVerify.Linear([1.0 0.0; -eps()/4 0.0; -1.0 0.0], zeros(2))],
        "rounded original tie",
    )
    input = ones(3)
    for backward_screen in (false, true)
        result = screened_test_result(
            net,
            input,
            2;
            backward_screen,
            solve_if_predicted_in_targeted = false,
        )
        @test haskey(result, :SolveStatus)
        if result[:WitnessVerified]
            @test result[:PerturbedInputValue] != input
        end
    end
end

@testset "Solver repair returns the verified pixel coordinates" begin
    # At zero the rival trails by 1e-9, within solver tolerance. Any accepted
    # image must actually reach the threshold even if the solver proposed zero.
    threshold = 1e-9
    net = MIPVerify.Sequential([MIPVerify.Linear([0.0 1.0], [threshold, 0.0])], "nearby witness")
    for backward_screen in (false, true)
        result = screened_test_result(net, [0.0], 1; backward_screen)
        @test result[:WitnessVerified]
        point = result[:PerturbedInputValue]
        @test threshold <= only(point) <= 0.1
        @test result[:WitnessOutput] == net(point)
        @test result[:WitnessDistance] == only(point)
        @test result[:PerturbationValue] == point
    end
end

@testset "A corner must also pass native network evaluation" begin
    # The first layer rounds offset + increment to offset. Subtracting offset
    # at the output loses the target's entire lead in native evaluation.
    offset, increment = 2.0^30, 2.0^-24
    net = MIPVerify.Sequential(
        [
            MIPVerify.Linear(fill(increment, 1, 1), [offset]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([0.0 1.0], [increment/2, -offset]),
        ],
        "rounded hidden activation",
    )
    input = [1.0]
    pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1)
    check = MIPVerify.BackwardBounds.prepare_witness_check(
        net,
        input,
        [1],
        [2];
        radius = pp.norm_bound,
        margin = 0,
    )
    @test MIPVerify.BackwardBounds.check_witness(check, input, input) == "exact_rational"
    @test net(input) == [increment/2, 0.0]

    result = Dict{Symbol,Any}(:TargetIndexes => [2])
    screen = MIPVerify.screen_feasibility!(result, net, input, pp, Inf, check)
    @test screen !== nothing
    @test !haskey(result, :SolveStatus)
    @test !result[:WitnessAvailable]
    @test !result[:WitnessVerified]
    @test !haskey(result, :PerturbedInputValue)
    @test !haskey(result, :WitnessOutput)
end

@testset "An out-of-budget solver tie cannot verify after clipping" begin
    # Float64 addition rounds 0.3 + 0.1 up to 0.4. The model admits a tie at
    # that endpoint, but every pixel inside the exact budget loses to class 1.
    net = MIPVerify.Sequential([MIPVerify.Linear([0.0 1.0], [0.4, 0.0])], "rounded box endpoint")
    result = screened_test_result(net, [0.3], 1; backward_screen = false)
    @test !result[:WitnessVerified]
    @test result[:SolveStatus] == JuMP.termination_status(result[:Model])
    @test result[:WitnessAvailable] == (JuMP.primal_status(result[:Model]) == MOI.FEASIBLE_POINT)
    if result[:WitnessAvailable]
        @test result[:PerturbedInputValue] == JuMP.value.(result[:PerturbedInput])
        pixel = only(result[:PerturbedInputValue])
        in_budget = abs(Rational{BigInt}(pixel) - Rational{BigInt}(0.3)) <= Rational{BigInt}(0.1)
        @test result[:WitnessPerturbationVerified] == in_budget
        if pixel == 0.4
            @test result[:WitnessTargetVerified]
        end
    end
end

@testset "Repair a solver point at an inactive ReLU" begin
    # The target needs a positive ReLU output to overcome a one-ulp deficit.
    # Just below the kink, local ascent has zero gradient even though the
    # allowed interval contains an entire half-interval of strict witnesses.
    net = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 1), [-0.5]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([0.0 1.0], [eps(0.5), 0.0]),
        ],
        "stalled repair",
    )
    input = [0.5]
    proposed = [prevfloat(0.5)]
    BB = MIPVerify.BackwardBounds
    check = BB.prepare_witness_check(net, input, [1], [2]; radius = 0.125, margin = 0)
    @test BB.check_witness(check, input, proposed) == "invalid"
    repaired = BB.repair_witness(check, input, proposed)
    @test !isnothing(repaired)
    if !isnothing(repaired)
        @test BB.check_witness(check, input, repaired.witness) != "invalid"
    end
end

@testset "Witness repair accumulates improving steps" begin
    # The largest individual repair step is 0.02. Starting at zero, only
    # accumulated progress can reach the target threshold of 0.021.
    stages = [AffineStage(sparse([0.0 1.0]), [0.021, 0.0])]
    repaired = repair_witness(stages, [0.0], [0.0], 1)
    @test repaired !== nothing
    @test 0.021 <= only(repaired.witness) <= 0.1
end

@testset "Constant and stable inputs in the screened fallback" begin
    # The first two rectifiers duplicate each other; class 2 always trails by
    # less than the solver tolerance. The third rectifier is dead over the box.
    net = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 3), [-0.5, -0.5, -5.0]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0 0; 0 1 0; 0 0 1], zeros(3)),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0; 0 1; 0 0], [1e-9, 0.0]),
        ],
        "constant zero at second layer",
    )
    result = screened_test_result(net, [0.5], 1)
    @test haskey(result, :Model)
    @test result[:ScreenTime] > 0
    @test result[:TighteningApproach] == "backward_bound+target_lp"
    @test result[:BoundIntervalArithmeticCount] > 0
    @test result[:ReLUSplitCount] == 2 # Only the two first-layer crossings need binaries.
    @test !result[:WitnessVerified]
end

@testset "Screen the requested margin against every non-target before tightening" begin
    # At x=0.5 class 1 wins. At x=0.6 class 2 ties class 3, enough for a
    # zero-margin witness. Class 3 prevents class 2 from ever winning by 1/32.
    net = MIPVerify.Sequential(
        [MIPVerify.Linear(reshape([0.0, 1.0, 1.0], 1, 3), [0.55, 0.0, 0.0])],
        "tied targets",
    )
    for algorithm in
        (MIPVerify.interval_arithmetic, MIPVerify.lp, MIPVerify.mip, MIPVerify.target_lp)
        for (margin, route) in ((0, :corner), (1//32, :backward_bound))
            result = screened_test_result(
                net,
                [0.5],
                [2];
                invert_target_selection = false,
                margin,
                tightening_algorithm = algorithm,
            )
            @test result[:VerificationSource] == route
            @test result[:WitnessVerified] == iszero(margin)
            @test !haskey(result, :Model)
        end
    end

    # Class 2 already leads, but its 1/8 lead cannot satisfy a requested 1/4.
    # The original-input check fails and the screen can still rule it out.
    leading = MIPVerify.Sequential([MIPVerify.Linear(zeros(1, 2), [0.0, 0.125])], "small lead")
    result = screened_test_result(
        leading,
        [0.5],
        [2];
        invert_target_selection = false,
        solve_if_predicted_in_targeted = false,
        margin = 0.25,
    )
    @test result[:VerificationSource] == :backward_bound
    @test !result[:WitnessVerified]

    # The target beats each non-target separately at opposite endpoints,
    # but never both on one input. A positive margin rules out the center tie.
    cross = MIPVerify.Sequential(
        [MIPVerify.Linear(reshape([1.0, 0.0, -1.0], 1, 3), [-0.5, 0.0, 0.5])],
        "different corners",
    )
    result = screened_test_result(
        cross,
        [0.5],
        [2];
        invert_target_selection = false,
        margin = 1/32,
        tightening_algorithm = MIPVerify.lp,
    )
    @test haskey(result, :Model)
    @test result[:SolveStatus] == MOI.INFEASIBLE
    @test !result[:WitnessVerified]

    # Equal non-target scores and binary-exact gap exercise inclusive equality
    # and a margin one ulp beyond it in the independent witness checker.
    tied = [AffineStage(sparse(reshape([1.0, 1.0, 1.0], 1, 3)), [0.0, 0.25, 0.0])]
    for (margin, accepted) in ((0.25, true), (nextfloat(0.25), false))
        # Fix the input at the midpoint so only the requested score margin varies.
        proof = check_witness(tied, [0.5], [1, 3], [0.5], [0.5]; targets = [2], margin)
        @test (proof != "invalid") == accepted
    end
end

@testset "LP and MIP reuse backward ReLU bounds" begin
    # The first two exact neuron inputs have known signs. The third still crosses zero.
    # Its LP variable bounds [-1, 1] are weaker than the known range [-1/4, 1/2].
    for algorithm in (MIPVerify.lp, MIPVerify.mip)
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        stats = MIPVerify.VerificationStats()
        model.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(algorithm, stats)
        pixels = @variable(model, -1 <= p[1:4] <= 1)
        # At either integer value of gate the third input lies in [-1/4, 1/2].
        # Relaxing gate to 1/2 permits both variable endpoints, -1 and 1.
        gate = @variable(model, binary = true)
        for slack in (gate, 1-gate)
            @constraint(model, pixels[3] >= -0.25 - 2slack)
            @constraint(model, pixels[3] <= 0.5 + 2slack)
        end
        @constraint(model, pixels[1] >= 0.125)
        @constraint(model, pixels[1] <= 0.75)
        @constraint(model, pixels[2] <= -0.125)
        # The fourth backward range crosses zero. Only the model proves it is always off.
        @constraint(model, pixels[4] <= -0.0625)
        layer = MIPVerify.BackwardBounds.PreboundedReLU(
            algorithm,
            [0.125, -1.0, -0.25, -1.0],
            [0.75, -0.125, 0.5, 0.5],
        )
        outputs = layer(pixels)
        summary = MIPVerify.summarize_verification_stats(stats)
        @test summary[:ReLUSplitCount] == summary[:ReLULinearInInputCount] == 1
        @test summary[:ReLUZeroOutputCount] == 2
        # The screen alone fixed two signs and avoided both bound solves for each.
        @test summary[:BoundBackwardSignCount] == 4
        @test summary[:BoundIntervalCutoffCount] == 0 # The model interval crosses zero.
        # Each mode runs three LPs. Only the third input still needs two MIP solves.
        @test summary[:BoundSolverCallCount] == (algorithm == MIPVerify.lp ? 3 : 5)
        @test MIPVerify.upper_bound(outputs[3]) ≈ 0.5
        @objective(model, Max, outputs[3])
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test objective_value(model) ≈ 0.5 # The ambiguous unit attains its screened upper bound.
        @objective(model, Min, pixels[3])
        optimize!(model)
        @test objective_value(model) ≈ -0.25 # The ambiguous unit attains its screened lower bound.
    end
end


@testset "Partial target pruning in the solver fallback" begin
    # With t = x - 1/2, class 2 scores zero against non-targets t and -t.
    # It can beat either one separately, but never both by 1/32 on the same input.
    # Target 3 scores t - 1/64 and can be eliminated against class 1 immediately.
    network = MIPVerify.Sequential(
        [MIPVerify.Linear([1.0 0.0 1.0 -1.0], [-0.5, 0.0, -0.5 - 1/64, 0.5])],
        "one excluded target, one open target",
    )
    result = MIPVerify.BackwardBounds.screen(network, [0.5], [1, 4], [2, 3]; margin = 1/32)
    @test result.bounds[3] < 1/32 <= result.bounds[2]
    for algorithm in
        (MIPVerify.interval_arithmetic, MIPVerify.target_lp, MIPVerify.lp, MIPVerify.mip)
        d = screened_test_result(
            network,
            [0.5],
            [2, 3];
            invert_target_selection = false,
            margin = 1/32,
            tightening_algorithm = algorithm,
        )
        @test d[:TargetIndexes] == [2, 3]
        @test d[:SolveStatus] == MOI.INFEASIBLE
        # With one surviving target an affine network needs no binary target selector or bound solves.
        @test d[:NumBinaryVariables] == d[:BoundSolverCallCount] == 0

        # Target 2 meets the margin exactly against class 1. Treating the excluded target
        # (score 1/8) as a second reference would falsely make this model infeasible.
        m = Model(HiGHS.Optimizer)
        set_silent(m)
        stats = MIPVerify.VerificationStats()
        m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(algorithm, stats)
        x = @variable(m, 0 <= x <= 1)
        scores = [x+0, x+1/4, x+1/8]
        # An empty subset or a non-target cannot describe the survivors of pruning.
        for invalid in (Int[], [1])
            @test_throws ArgumentError MIPVerify.set_max_indexes(
                m,
                scores,
                [2, 3];
                remaining_targets = invalid,
            )
        end
        MIPVerify.set_max_indexes(m, scores, [2, 3]; margin = 1/4, remaining_targets = [2])
        # Target LP still checks the sole surviving gap in the original multi-target request.
        @test MIPVerify.summarize_verification_stats(stats)[:BoundSolverCallCount] ==
              (algorithm == MIPVerify.target_lp ? 1 : 0)
        @objective(m, Min, x)
        optimize!(m)
        @test termination_status(m) == MOI.OPTIMAL
    end
end
@testset "Near-integral MIP incumbents during screened tightening" begin
    mock = MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}())
    model = Model(() -> mock)
    @variable(model, -1 <= x <= 1)
    @variable(model, gate, Bin)
    # Integral gate values force |x| <= 1/2. A relaxed gate of 1/2 permits |x| = 1.
    for slack in (gate, 1-gate)
        @constraint(model, x <= 0.5 + 2slack)
        @constraint(model, x >= -0.5 - 2slack)
    end
    # The LP returns the box endpoints with no dual certificate. The two MIP solves
    # accept a gate within 1e-6 of zero and feasible x values just past the exact bounds.
    points = ([1.0, 0.5], [-1.0, 0.5], [0.500001, 1e-6], [-0.500001, 1e-6])
    calls = Ref(0)
    MOI.Utilities.set_mock_optimize!(
        mock,
        optimizer -> begin
            point = points[calls[]+=1]
            MOI.Utilities.mock_optimize!(optimizer, MOI.OPTIMAL, point)
            MOI.set(optimizer, MOI.ObjectiveBound(), first(point))
        end,
    )
    bounds = MIPVerify.progressive_relu_bounds(
        [x],
        [false],
        MIPVerify.mip,
        nothing,
        false,
        ([-0.5], [0.5]),
    )
    @test calls[] == length(points)
    @test bounds == ([-0.5], [0.5])
end

@testset "Shared witness checks with a positive margin and two non-targets" begin
    # Class 2 scores x and must beat both constants. Class 3 sets the boundary
    # at 1/16 + 1e-9. Class 1 alone would let the zero input pass.
    bias = 1e-9
    margin = 1/16
    net =
        MIPVerify.Sequential([MIPVerify.Linear([0.0 1.0 0.0], [-1.0, 0.0, bias])], "two references")
    check = MIPVerify.BackwardBounds.prepare_witness_check(
        net,
        [0.0],
        [1, 3],
        [2];
        radius = 0.1,
        margin,
    )
    @test MIPVerify.BackwardBounds.check_witness(check, [0.0], [0.0]) == "invalid"
    for backward_screen in (false, true)
        r = screened_test_result(
            net,
            [0.0],
            2;
            margin,
            backward_screen,
            invert_target_selection = false,
        )
        @test r[:WitnessVerified]
        x = only(r[:PerturbedInputValue])
        @test Rational{BigInt}(x) >= Rational{BigInt}(bias) + Rational{BigInt}(margin)
        @test x <= 0.1 # Public pixel budget.
    end
end

@testset "Projected gradient repair from the solver point" begin
    # The local steps together move less than 0.022. Starting at zero, only
    # continued ascent can clear the required 1/16 lead over both non-targets.
    net = MIPVerify.Sequential([MIPVerify.Linear([0.0 1.0 0.0], [-1.0, 0.0, 0.0])], "linear target")
    input = [0.0]
    check = MIPVerify.BackwardBounds.prepare_witness_check(
        net,
        input,
        [1, 3],
        [2];
        radius = 0.125,
        margin = 1/16,
    )
    checked = repair_witness(check, input, input)
    @test !isnothing(checked)
    if !isnothing(checked)
        @test 1/16 <= only(checked.witness) <= 0.125
    end
end

@testset "Public LP and MIP fallback with screened ReLU bounds" begin
    # With t = x - 1/2, A = ReLU(t) and B = ReLU(-t), A+B stays below 0.1.
    # Separate intervals allow A+B up to 0.2. Only the backward bound proves
    # the second-layer input 0.15-A-B positive and skips both bound requests.
    net = MIPVerify.Sequential(
        [
            MIPVerify.Linear([1.0 -1.0], [-0.5, 0.5]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0 -1; 0 1 -1], [0.0, 0.0, 0.15]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0 -1; -1 0 1; 1 1 1], zeros(3)),
        ],
        "opposing non-targets",
    )
    # Relative to the shared neuron, the target scores zero and its rivals
    # score t and -t. Neither pairwise bound excludes a lead of 1/32 on its
    # own, but the target cannot beat both rivals on the same input.
    for algorithm in (MIPVerify.lp, MIPVerify.mip)
        result = screened_test_result(
            net,
            [0.5],
            2;
            invert_target_selection = false,
            margin = 1/32,
            tightening_algorithm = algorithm,
        )
        @test haskey(result, :Model)
        @test result[:SolveStatus] == MOI.INFEASIBLE
        @test !result[:WitnessVerified]
        @test result[:BoundBackwardSignCount] == 2
        @test result[:TighteningApproach] == "backward_bound+" * string(algorithm)
    end
end
