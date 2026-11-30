using Test
using JuMP
using MIPVerify

@testset "Production backward bounds" begin
    BB = MIPVerify.BackwardBounds
    # Three output columns distinguish the requested target from another class
    # that wins everywhere. The second class crosses the first at pixel 1/2.
    network = MIPVerify.Sequential(
        [MIPVerify.Linear(reshape([0.0, 1.0, 0.0], 1, 3), [0.0, -0.5, 1.0])],
        "requested target",
    )
    for radius in (0.0, 0.03125, 0.1, 0.25, 2.0)
        # Binary-exact radii exercise the singleton, interior, clipped and full boxes.
        result = BB.screen(network, [0.5], 1, [2]; radius)
        @test result !== nothing
        @test result.bounds[1] == result.bounds[3] == -Inf
        lower, upper = BB.witness_box([0.5]; radius)
        @test Rational{BigInt}(lower[1]) >= max(0, 1//2 - Rational{BigInt}(radius))
        @test Rational{BigInt}(upper[1]) <= min(1, 1//2 + Rational{BigInt}(radius))
        witness = BB.search_checked_witness(result, [0.5])
        @test witness !== nothing
        @test witness.witness[1] >= 0.5
    end
    @testset "Screen the score difference on the last hidden layer" begin
        # Class 1 scores h₂ + 1/4, class 2 scores h₂ - h₁, and class 3 scores h₂ + 1/2.
        # Center and radius of 1/2 give [0, 1], with h₁ = ReLU(3x - 1) and h₂ = ReLU(x).
        shared = MIPVerify.Sequential(
            [
                MIPVerify.Linear(reshape([3.0, 1.0], 1, 2), [-1.0, 0.0]),
                MIPVerify.ReLU(),
                # Class 4 scores h₁ - 2h₂ + 1/2 and attains the margin over class 1 at x = 0.
                MIPVerify.Linear([0.0 -1.0 0.0 1.0; 1.0 1.0 1.0 -2.0], [0.25, 0.0, 0.5, 0.5]),
            ],
            "shared output weights",
        )
        result = BB.screen(shared, [0.5], 1, [2, 3, 4]; radius = 0.5, margin = 0.25)
        # The h₂ terms cancel. Since h₁ ≥ 0, class 2 trails by at least 1/4.
        @test -0.25 <= result.bounds[2] < 0
        @test !haskey(result.corners, 2)
        # Propagating through the diagonal lower line h₁ ≥ 3x - 1 alone misses this.
        @test BB.margin_upper(
            result.stages,
            result.hidden,
            result.input_lower,
            result.input_upper,
            1,
            2,
        ) >= 0.25
        # Class 3 meets the margin exactly. Its corner must be in the one-pixel input space.
        @test result.bounds[3] >= 0.25
        @test length(result.corners[3]) == 1
        # The rounded bound can exceed the true lead. Use the bound itself as the margin
        # to test strict exclusion at floating-point equality. A margin of 1 first forces the early exit.
        hidden_bound = BB.screen(shared, [0.5], 1, [3]; radius = 0.5, margin = 1).bounds[3]
        at_bound = BB.screen(shared, [0.5], 1, [3]; radius = 0.5, margin = hidden_bound)
        @test haskey(at_bound.corners, 3)
        # Substituting 3x - 1 straight through h₁ would give a gap of -3/4 at every x.
        # The relaxed upper line must preserve the feasible endpoint x = 0.
        @test result.bounds[4] >= 0.25
        @test get(result.corners, 4, nothing) == [false]
    end
    @testset "Resume the score difference through two hidden layers" begin
        # On the full pixel box, the first layer gives h₁ = ReLU(1 - 2x), h₂ = ReLU(x).
        # Omitting the first hidden layer’s ReLU relaxation would change the maximizing corner to x = 0.
        # The bias in g = ReLU(2h₁ + 3h₂ + 1/4) keeps the second layer active throughout the box.
        deep = MIPVerify.Sequential(
            [
                MIPVerify.Linear(reshape([-2.0, 1.0], 1, 2), [1.0, 0.0]),
                MIPVerify.ReLU(),
                MIPVerify.Linear(reshape([2.0, 3.0], 2, 1), [0.25]),
                MIPVerify.ReLU(),
                # Relative to class 1, class 2 scores -1/4 and class 3 scores g + 1/2.
                MIPVerify.Linear([1.0 1.0 2.0], [0.25, 0.0, 0.75]),
            ],
            "two hidden layers",
        )
        # Center and radius of 1/2 cover both endpoints of the pixel box.
        result = BB.screen(deep, [0.5], 1, [2, 3]; radius = 0.5)
        @test result.bounds[2] < 0
        @test !haskey(result.corners, 2)
        corners = Dict{Int,BitVector}()
        uninterrupted = BB.margin_upper(
            result.stages,
            result.hidden,
            result.input_lower,
            result.input_upper,
            1,
            3,
            corners,
        )
        # At x = 1, g = 3.25 and the surviving rival leads by 3.75.
        @test result.bounds[3] == uninterrupted
        @test result.bounds[3] >= 3.75
        @test result.corners[3] == corners[3] == [true]
    end
    @testset "Stop at the first of three hidden layers when two paths cancel" begin
        # On [0, 1], both final hidden units equal x + 1. Their separate ranges still
        # allow a lead of 3/4 at each of the two later layers. The coefficients cancel
        # only at the first hidden unit, where the target always trails by 1/4.
        copies = MIPVerify.Sequential(
            [
                MIPVerify.Linear(reshape([1.0], 1, 1), [0.0]),
                MIPVerify.ReLU(),
                MIPVerify.Linear(reshape([1.0, 1.0], 1, 2), ones(2)),
                MIPVerify.ReLU(),
                MIPVerify.Linear([1.0 0.0; 0.0 1.0], zeros(2)),
                MIPVerify.ReLU(),
                MIPVerify.Linear([1.0 0.0; 0.0 1.0], [0.25, 0.0]),
            ],
            "two paths from one hidden output",
        )
        stages = BB.compile_stages(copies, (1,))
        hidden, lo, hi = BB.hidden_bounds(stages, [0.5]; radius = 0.5)
        # At the default zero margin a finite, strictly negative bound is enough.
        plane, upper = BB.screen_margin(stages, hidden, 1, 2, (lo, hi), 0)
        @test -0.25 <= upper < 0
        @test isnothing(plane) # A pixel plane would mean propagation went past the first hidden unit.
    end
    @testset "Only the middle hidden layer can exclude this target" begin
        # On [0, 1], the first layer copies x. The middle layer produces h = ReLU(3x - 1)
        # and x. The last hidden layer adds 1 to keep both outputs strictly active.
        net = MIPVerify.Sequential(
            [
                MIPVerify.Linear(reshape([1.0], 1, 1), [0.0]),
                MIPVerify.ReLU(),
                MIPVerify.Linear(reshape([3.0, 1.0], 1, 2), [-1.0, 0.0]),
                MIPVerify.ReLU(),
                MIPVerify.Linear([1.0 0.0; 1.0 1.0], ones(2)),
                MIPVerify.ReLU(),
                # Target minus reference is (x + 1 + 1/4) - (h + x + 1) = 1/4 - h.
                MIPVerify.Linear([1.0 0.0; 0.0 1.0], [0.0, 0.25]),
            ],
            "shared term at the middle layer",
        )
        stages = BB.compile_stages(net, (1,))
        hidden, lo, hi = BB.hidden_bounds(stages, [0.5]; radius = 0.5)
        # The last-layer box allows a lead of 1.25. At the middle layer h ≥ 0
        # rules out a margin of 0.5, since even the best input reaches only 0.25.
        plane, upper = BB.screen_margin(stages, hidden, 1, 2, (lo, hi), 0.5)
        @test isnothing(plane)
        @test 0.25 <= upper < 0.5
        # Equality with the rounded middle-layer bound must continue. The adaptive
        # lower line h ≥ 3x - 1 gives a looser pixel bound, maximized at x = 0.
        plane, pixel_upper = BB.screen_margin(stages, hidden, 1, 2, (lo, hi), upper)
        @test !isnothing(plane)
        @test pixel_upper >= 1.25
    end
    # At a zero radius, class 3 wins but the requested class 2 strictly loses.
    isolated = BB.screen(network, [0.4], 1, [2]; radius = 0.0)
    @test isolated.bounds[2] < 0
    @test BB.repair_witness(isolated, [0.4], [0.4]) === nothing
    # The input array must store Float64 pixels.
    @test BB.screen(network, Float32[0.5], 1, [2]) === nothing
    # The target must differ from the reference class.
    @test BB.screen(network, [0.5], 1, [1]) === nothing
    # Class 4 is outside this network’s three outputs.
    @test BB.screen(network, [0.5], 1, [4]) === nothing
    # Target indices must be integers.
    @test BB.screen(network, [0.5], 1, [2.0]) === nothing
    # Nonfinite pixels have no valid input box.
    @test BB.screen(network, [NaN], 1, [2]) === nothing
    # The radius must be finite.
    @test BB.screen(network, [0.5], 1, [2]; radius = Inf) === nothing
    # The radius must be nonnegative.
    @test BB.screen(network, [0.5], 1, [2]; radius = -0.1) === nothing
    # Opposite, finite weights can overflow when subtracted for the target gap.
    w = floatmax(Float64)
    overflow = MIPVerify.Sequential([MIPVerify.Linear([-w w], zeros(2))], "overflowing gap")
    @test BB.screen(overflow, [0.5], 1, [2]) === nothing
    # Float32 parameters widen exactly to the Float64 coefficients used by JuMP.
    reduced =
        MIPVerify.Sequential([MIPVerify.Linear(zeros(Float32, 1, 2), Float32[1, 0])], "float32")
    @test BB.screen(reduced, [0.5], 1, [2]) !== nothing
    # BigFloat parameters can lose information when compiled into Float64.
    precise =
        MIPVerify.Sequential([MIPVerify.Linear(zeros(BigFloat, 1, 2), BigFloat[1, 0])], "bigfloat")
    @test BB.screen(precise, [0.5], 1, [2]) === nothing
    # Extra matrix rows must not be silently discarded by the compiler.
    mismatch = MIPVerify.Sequential([MIPVerify.Linear(ones(2, 2), zeros(2))], "wrong shape")
    @test BB.screen(mismatch, [0.5], 1, [2]) === nothing

    # The public perturbation family includes its Float64 radius endpoint, even
    # though Float64(0.1) is larger than the exact decimal value 1/10.
    boundary = MIPVerify.Sequential(
        [MIPVerify.Linear(reshape([0.0, 1.0], 1, 2), [0.1, 0.0])],
        "public radius endpoint tie",
    )
    result = BB.screen(boundary, [0.0], 1, [2])
    repaired = BB.repair_witness(result, [0.0], [0.1])
    @test repaired !== nothing
    @test repaired.witness == [0.1]
    # Explicit tightening choices remain authoritative in the regular formulation.
    custom_relu = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 1), [-0.5]),
            MIPVerify.ReLU(MIPVerify.lp),
            MIPVerify.Linear(ones(1, 2), zeros(2)),
        ],
        "custom tightening",
    )
    screened_custom = BB.screen(custom_relu, [0.5], 1, [2])
    @test screened_custom !== nothing
    @test BB.bounded_fallback_network(custom_relu, screened_custom.hidden, MIPVerify.target_lp).layers[2].tightening_algorithm ==
          MIPVerify.lp
    # Built-in MNIST networks explicitly request interval arithmetic at the first ReLU.
    # This matches the first stage of the backward screen exactly.
    first_interval = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 1), [-0.5]),
            MIPVerify.ReLU(MIPVerify.interval_arithmetic),
            MIPVerify.Linear(ones(1, 2), zeros(2)),
        ],
        "first-layer interval override",
    )
    @test BB.screen(first_interval, [0.5], 1, [2]) !== nothing
    # A later interval override reuses the known ranges without asking for solver tightening.
    later_interval = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 1), [-0.5]),
            MIPVerify.ReLU(),
            # Center the second ReLU kink halfway across the first output range [0, 0.1].
            MIPVerify.Linear(ones(1, 1), [-0.05]),
            MIPVerify.ReLU(MIPVerify.interval_arithmetic),
            MIPVerify.Linear(ones(1, 2), zeros(2)),
        ],
        "later-layer interval override",
    )
    screened_later = BB.screen(later_interval, [0.5], 1, [2])
    @test screened_later !== nothing
    @test BB.bounded_fallback_network(
        later_interval,
        screened_later.hidden,
        MIPVerify.target_lp,
    ).layers[4].tightening_algorithm == MIPVerify.interval_arithmetic
    # Asymmetric shape, padding, stride and flatten order exercise convolution compilation.
    image = reshape(collect(1.0:12.0) ./ 12, 1, 3, 4, 1)
    for padding in (MIPVerify.SamePadding(), MIPVerify.ValidPadding(), (1, 0, 2, 0))
        conv = MIPVerify.Conv2d(reshape(collect(-3.0:4.0), 2, 2, 1, 2), [0.25, -0.5], 2, padding)
        flatten = MIPVerify.Flatten([1, 3, 2, 4])
        units = length(conv(image))
        output = MIPVerify.Linear(reshape(collect(1.0:2units), units, 2), zeros(2))
        compiled =
            MIPVerify.Sequential([conv, MIPVerify.ReLU(), flatten, output], "padded convolution")
        result = BB.screen(compiled, image, 1, [2])
        @test result !== nothing
        @test last(BB.forward(result.stages, image)) ≈ compiled(image) rtol = 1e-12
    end

    # The three units respectively cross zero, remain negative and remain positive.
    relu_net = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 3), [-0.5, -1.0, 0.5]),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 0.0; 1.0 0.0; 0.0 1.0], zeros(2)),
        ],
        "instrumented supplied bounds",
    )
    result = BB.screen(relu_net, [0.5], 1, [2])
    bounded = BB.bounded_fallback_network(relu_net, result.hidden, MIPVerify.target_lp)
    model = Model()
    stats = MIPVerify.VerificationStats()
    model.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(MIPVerify.target_lp, stats)
    # Use the same radius-0.1 box around 0.5 as the backward screen.
    pixel = @variable(model, 0.4 <= p <= 0.6)
    bounded([pixel])
    summary = MIPVerify.summarize_verification_stats(stats)
    @test summary[:ReLULayerCount] == 1
    @test summary[:ReLUSplitCount] == 1
    @test summary[:ReLUZeroOutputCount] == 1
    @test summary[:ReLULinearInInputCount] == 1
    @test summary[:BoundSolverCallCount] == 0
    @test stats.relu_layers[1].tightening_algorithm == "backward"
    @test stats.current_relu_layer_index == 0
end

@testset "Consecutive hidden-neuron objectives" begin
    # Two copies of x cancel in the first objective. Back-substitution proves
    # it equals the bias -0.1 and skips its lower bound. The next objective
    # is 2x - x = x. Both of its bounds need back-substitution to recover x.
    net = MIPVerify.Sequential(
        [
            MIPVerify.Linear(ones(1, 2), zeros(2)),
            MIPVerify.ReLU(),
            MIPVerify.Linear([1.0 2.0; -1.0 -1.0], [-0.1, 0.0]),
            MIPVerify.ReLU(),
            # A final affine layer makes this a complete network with two hidden layers.
            MIPVerify.Linear(ones(2, 1), zeros(1)),
        ],
        "shared inputs",
    )
    BB = MIPVerify.BackwardBounds
    # On [1/4, 3/4], interval arithmetic alone leaves the first unit open.
    stages = BB.compile_stages(net, (1,))
    hidden, lo, hi = BB.hidden_bounds(stages, [0.5]; radius = 0.25)
    lower, upper = hidden[2]
    @test upper[1] < 0
    @test lower[2] ≈ only(lo)
    @test upper[2] ≈ only(hi)
end

@testset "Backward affine scratch storage" begin
    BB = MIPVerify.BackwardBounds
    # An identity stage preserves both objective coefficients and exposes stale scratch entries.
    stage = only(
        BB.compile_stages(
            MIPVerify.Sequential([MIPVerify.Linear([1.0 0.0; 0.0 1.0], zeros(2))], "identity"),
            (2,),
        ),
    )
    objective = [1.0, -1.0]
    scratch = fill(5.0, 2)
    # A zero intercept leaves only the weighted objective in this identity calculation.
    plane, _ = BB.backward_affine!(scratch, stage, objective, 0.0)
    @test plane === scratch
    @test plane ≈ objective
    # Float32 storage could round an outward-rounded coefficient back down.
    @test_throws MethodError BB.backward_affine!(zeros(Float32, 2), stage, objective, 0.0)
    # A single coefficient cannot cover the two inputs or the two outputs.
    @test_throws DimensionMismatch BB.backward_affine!(zeros(1), stage, objective, 0.0)
    @test_throws DimensionMismatch BB.backward_affine!(scratch, stage, zeros(1), 0.0)
    # Distinct views overlap at the middle entry. Reject them before clearing the destination.
    storage = collect(1.0:3.0)
    @test_throws ArgumentError BB.backward_affine!(
        view(storage, 1:2),
        stage,
        view(storage, 2:3),
        0.0,
    )
    @test storage == 1:3

    # The first stage runs last and can overwrite the objective after the second
    # stage consumes it. Positive hidden bounds keep the intervening ReLU active.
    stages = [stage, stage]
    hidden = [(ones(2), fill(2.0, 2))]
    buffers = [similar(scratch), similar(scratch)]
    plane, _ = BB.backward_plane(stages, 2, objective, hidden, buffers)
    @test plane === buffers[1]
    initial_objective, initial_scratch = copy(objective), copy(scratch)
    @test_throws ArgumentError BB.backward_plane(stages, 2, objective, hidden, [objective, scratch])
    @test objective == initial_objective
    @test scratch == initial_scratch

    # Either endpoint of a crossing ReLU must survive every scratch write,
    # including writes by a stage other than the one that reads the bounds.
    for endpoint in (1, 2), k in eachindex(buffers)
        crossing = [(fill(-1.0, 2), ones(2))]
        aliased = copy(buffers)
        aliased[k] = only(crossing)[endpoint]
        saved_bounds = deepcopy(crossing)
        @test_throws ArgumentError BB.backward_plane(stages, 2, objective, crossing, aliased)
        @test crossing == saved_bounds
    end

    # With no affine stage to traverse, the objective already describes the input.
    plane, intercept = BB.backward_plane(stages, 0, objective, hidden, buffers)
    @test plane === objective
    @test iszero(intercept)
end
