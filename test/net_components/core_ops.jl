using Test
using JuMP
using MathOptInterface
using MIPVerify
using MIPVerify:
    relu,
    get_target_indexes,
    set_max_indexes,
    get_max_index,
    matmul,
    tight_upperbound,
    tight_lowerbound,
    abs_ge,
    masked_relu,
    is_constant,
    get_tightening_algorithm,
    mip,
    lp,
    interval_arithmetic,
    TighteningAlgorithm,
    MIPVerifyExt,
    upper_bound,
    lower_bound
@isdefined(TestHelpers) || include("../TestHelpers.jl")

function count_binary_variables(m::Model)
    JuMP.num_constraints(m, JuMP.VariableRef, MathOptInterface.ZeroOne)
end

TestHelpers.@timed_testset "core_ops.jl" begin
    @testset "is_constant" begin
        @testset "JuMP.AffExpr" begin
            m = TestHelpers.get_new_model()
            @test is_constant(zero(JuMP.VariableRef))
            @test is_constant(one(JuMP.VariableRef))
            x = @variable(m)
            y = @variable(m)
            z = 2 * x + 3 * y
            @test !is_constant(z)
        end
        @testset "JuMP.VariableRef" begin
            m = TestHelpers.get_new_model()
            x = @variable(m)
            @test !is_constant(x)
        end
    end

    @testset "owner_model" begin
        m = TestHelpers.get_new_model()
        y1 = @variable(m)
        x1 = one(JuMP.VariableRef) * 1
        x2 = one(JuMP.VariableRef) * 2
        @test MIPVerify.owner_model([x1, y1]) == m
        @test MIPVerify.owner_model([x1, x2]) === nothing
    end

    @testset "get_tightening_algorithm" begin
        m = TestHelpers.get_new_model()

        tightening_algorithms = [interval_arithmetic, mip, lp]

        @testset "if variable known to be constant, always use interval_arithmetic" begin
            x = one(JuMP.VariableRef) # is_constant(x)==true
            for alg in tightening_algorithms
                @test get_tightening_algorithm(x, alg) == interval_arithmetic
            end
            @test get_tightening_algorithm(x, nothing) == interval_arithmetic
        end

        @testset "if variable not known to be constant" begin
            @testset "use tightening algorithm if specified" begin
                m = TestHelpers.get_new_model()
                y = @variable(m)
                for alg in tightening_algorithms
                    @test get_tightening_algorithm(y, alg) == alg
                end
            end
            @testset "fall back to model-level tightening algorithm if specified" begin
                m = TestHelpers.get_new_model()
                y = @variable(m)
                for alg in tightening_algorithms
                    m.ext[:MIPVerify] = MIPVerifyExt(alg)
                    @test get_tightening_algorithm(y, nothing) == alg
                end
            end
            @testset "standalone JuMP models use full-model bounds" begin
                m = TestHelpers.get_new_model()
                y = @variable(m)
                @test get_tightening_algorithm(y, nothing) == mip
            end
        end
    end

    @testset "relax_integrality_context restores integrality after errors" begin
        m = TestHelpers.get_new_model()
        @variable(m, x, Bin)

        @test_throws ErrorException MIPVerify.relax_integrality_context(m, true) do model
            @test count_binary_variables(model) == 0
            error("test error")
        end

        @test count_binary_variables(m) == 1
    end

    @testset "maximum(xs)" begin
        @testset "single variable to maximize over" begin
            m = TestHelpers.get_new_model()
            x1 = @variable(m, lower_bound = 0, upper_bound = 3)
            xmax = MIPVerify.maximum([x1])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Max, x1)
            optimize!(m)
            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 3
        end
        @testset "multiple variables to maximize over, some constant" begin
            m = TestHelpers.get_new_model()
            x0 = one(JuMP.VariableRef) # add constant variable at start
            x1 = @variable(m, lower_bound = 0, upper_bound = 3)
            x2 = @variable(m, lower_bound = 4, upper_bound = 5)
            x3 = @variable(m, lower_bound = 2, upper_bound = 7)
            x4 = @variable(m, lower_bound = -1, upper_bound = 1)
            x5 = @variable(m, lower_bound = -3, upper_bound = 1)
            xmax = MIPVerify.maximum([x0, x1, x2, x3, x4, x5])

            # an efficient implementation does not add binary variables for x1, x4 and x5
            @test count_binary_variables(m) <= 2

            # elements of the input array are made to take their maximum value
            @objective(m, Max, x1 + x2 + x3 + x4 + x5)
            optimize!(m)

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 7
        end
        @testset "single variable to maximize over, constant" begin
            m = TestHelpers.get_new_model()
            x1 = one(JuMP.VariableRef) * 3
            xmax = MIPVerify.maximum([x1])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 3
        end
        @testset "multiple variables to maximize over, all constant" begin
            m = TestHelpers.get_new_model()
            x1 = one(JuMP.VariableRef)
            x2 = one(JuMP.VariableRef) * 2
            xmax = MIPVerify.maximum([x1, x2])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 2
        end
        @testset "regression test to deal with indexing issue in v0.8.0" begin
            m = TestHelpers.get_new_model()
            x1 = @variable(m, lower_bound = -2, upper_bound = 2) # upper_bound of this variable is low enough that it gets filtered away
            x2 = @variable(m, lower_bound = 2.5, upper_bound = 100)
            x3 = @variable(m, lower_bound = 3, upper_bound = 3.3)
            xmax = MIPVerify.maximum([x1, x2, x3])

            # an efficient implementation does not add binary variables for x1
            @test count_binary_variables(m) <= 2

            # elements of the input array are made to take their maximum value
            @objective(m, Max, xmax)
            optimize!(m)

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 100
        end
        @testset "lp tightening relaxes integrality once for the whole call" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp)
            # The only binary variable in the model. `maximum` relaxes it to compute the LP
            # bounds and has to restore it before formulating the max.
            @variable(m, z, Bin)
            # The two constraints are tight at different values of z, so the three tightening
            # algorithms disagree on the upper bound of x1 and the assertions below can tell
            # which one ran: interval arithmetic reads the declared bound of 10, the LP
            # relaxation is maximized at z = 0.5 and gives 6, and the MIP optimum is 4 (at
            # either z = 0 or z = 1).
            x1 = @variable(m, lower_bound = -10, upper_bound = 10)
            @constraint(m, x1 <= 4 + 4 * z)
            @constraint(m, x1 <= 8 - 4 * z)
            # x2 needs no tightening: its declared bounds are already its exact extrema.
            x2 = @variable(m, lower_bound = -1, upper_bound = 1)

            xmax = MIPVerify.maximum([x1, x2])

            # The hoist is not directly observable, since relaxing once per call and once per
            # solve produce the same bounds. What is observable is the failure mode it risks:
            # if the bound solves claimed a relaxation that was not in place, the LP solve would
            # run as a MIP, report no duals, and fall back to the interval bound of 10.
            # Certified LP bounds are rounded outward, so only the upper side is loose here.
            @test 6 - 1e-6 <= upper_bound(xmax) <= 6 + 6e-3
            # max over the LP lower bounds of x1 (-10, unconstrained from below) and x2 (-1).
            @test lower_bound(xmax) ≈ -1

            # z is binary again, with the bounds it had before the relaxation narrowed it to
            # [0, 1]. The two extra binaries belong to the max formulation, which runs after the
            # relaxation has been undone.
            @test JuMP.is_binary(z)
            @test !JuMP.has_lower_bound(z)
            @test !JuMP.has_upper_bound(z)
            @test count_binary_variables(m) == 3
        end
        @testset "mip tightening keeps integrality for its own solves" begin
            # Same model as the lp case above, so the bounds are directly comparable: mip
            # tightening must reach the MIP optimum of 4 rather than stopping at the LP
            # relaxation's 6.
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip)
            @variable(m, z, Bin)
            x1 = @variable(m, lower_bound = -10, upper_bound = 10)
            @constraint(m, x1 <= 4 + 4 * z)
            @constraint(m, x1 <= 8 - 4 * z)
            x2 = @variable(m, lower_bound = -1, upper_bound = 1)

            xmax = MIPVerify.maximum([x1, x2])

            # mip returns the solver's dual bound, which is within the MIP gap tolerance
            # (1e-4 relative by default) of the optimum.
            @test 4 - 1e-6 <= upper_bound(xmax) <= 4 + 4e-3
            @test lower_bound(xmax) ≈ -1
            @test JuMP.is_binary(z)
            @test count_binary_variables(m) == 3
        end
        @testset "interval_arithmetic tightening never relaxes integrality" begin
            # Same model as the lp case above. Here no bound solve runs at all, so the two
            # constraints on x1 are never consulted and its declared upper bound of 10 survives
            # unchanged — the value that separates this path from lp's 6 and mip's 4.
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(interval_arithmetic)
            @variable(m, z, Bin)
            x1 = @variable(m, lower_bound = -10, upper_bound = 10)
            @constraint(m, x1 <= 4 + 4 * z)
            @constraint(m, x1 <= 8 - 4 * z)
            x2 = @variable(m, lower_bound = -1, upper_bound = 1)

            xmax = MIPVerify.maximum([x1, x2])

            # Exact equality rather than a tolerance: these are the declared bounds read back,
            # with no solver in the path to perturb them.
            @test upper_bound(xmax) == 10
            @test lower_bound(xmax) == -1

            # `maximum` skips the relaxation entirely on this path, so z never picks up the
            # [0, 1] bounds that `relax_integrality` would have given it. The lp and mip cases
            # above assert the same end state, but only after a relaxation has been undone.
            @test JuMP.is_binary(z)
            @test !JuMP.has_lower_bound(z)
            @test !JuMP.has_upper_bound(z)
            @test count_binary_variables(m) == 3
        end
        @testset "inputs spanning two models are rejected" begin
            # The hoisted relaxation covers only the model of the first non-constant element, so a
            # second model's element would be solved unrelaxed while being told otherwise.
            mA = TestHelpers.get_new_model()
            mA.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp)
            mB = TestHelpers.get_new_model()
            mB.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp)
            xA = @variable(mA, lower_bound = -1, upper_bound = 1)
            xB = @variable(mB, lower_bound = -1, upper_bound = 1)

            @test_throws ArgumentError MIPVerify.maximum([xA, xB])
            # A constant carries no model, so it is exempt and mixes with either side.
            @test MIPVerify.maximum([one(JuMP.VariableRef) * 2, xA]) !== nothing
        end
        @testset "lower_bound on one matches upper_bound on another; output expected to be constant" begin
            m = TestHelpers.get_new_model()
            x1 = @variable(m, lower_bound = -6, upper_bound = 2)
            x2 = @variable(m, lower_bound = 2, upper_bound = 2)

            xmax = MIPVerify.maximum([x1, x2])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            optimize!(m)

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 2
        end
    end

    @testset "maximum(xs, ls, us)" begin
        @testset "single variable to maximize over" begin
            m = TestHelpers.get_new_model()
            x1 = @variable(m, lower_bound = 0, upper_bound = 3)
            xmax = MIPVerify.maximum([x1], [0], [1])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Max, x1)
            optimize!(m)
            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 3
        end
        @testset "multiple variables to maximize over, all constant" begin
            m = TestHelpers.get_new_model()
            x1 = one(JuMP.VariableRef)
            x2 = one(JuMP.VariableRef) * 2
            xmax = MIPVerify.maximum([x1, x2], [1, 2], [1, 2])

            # no binary variables need to be introduced
            @test count_binary_variables(m) == 0

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 2
        end
    end

    @testset "maximum_ge" begin
        @testset "multiple variables to maximize over, all constant" begin
            m = TestHelpers.get_new_model()
            x1 = one(JuMP.VariableRef)
            x2 = one(JuMP.VariableRef) * 2
            xmax = MIPVerify.maximum_ge([x1, x2])

            solve_output = JuMP.value(xmax)
            @test solve_output ≈ 2
        end
    end

    @testset "abs_ge" begin
        @testset "positive constant input" begin
            m = TestHelpers.get_new_model()
            x = one(JuMP.VariableRef)
            x_abs = MIPVerify.abs_ge(x)

            solve_output = JuMP.value(x_abs)
            @test solve_output ≈ 1
        end

        @testset "negative constant input" begin
            m = TestHelpers.get_new_model()
            x = one(JuMP.VariableRef) * -1
            x_abs = MIPVerify.abs_ge(x)

            solve_output = JuMP.value(x_abs)
            @test solve_output ≈ 1
        end
    end

    @testset "relu(x)" begin
        @testset "Numerical Input" begin
            @test relu(5) == 5
            @test relu(0) == 0
            @test relu(-1) == 0
        end

        @testset "Variable Input" begin
            @testset "constant" begin
                x = one(JuMP.VariableRef)
                x_r = relu(x)
                @test MIPVerify.is_constant(x_r)
                @test x_r.constant == x.constant
            end
            @testset "strictly non-negative" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = 0, upper_bound = 1)
                x_r = relu(x)

                # no binary variables should be introduced
                @test count_binary_variables(m) == 0

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 1
            end
            @testset "strictly non-positive" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = -1, upper_bound = 0)
                x_r = relu(x)

                # no binary variables should be introduced
                @test count_binary_variables(m) == 0

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 1
            end
            @testset "regular" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = -1, upper_bound = 2)
                x_r = relu(x)

                # at most one binary variable to be introduced
                @test count_binary_variables(m) <= 1

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 2
            end
        end
    end

    @testset "relu(x, l, u)" begin
        @testset "Variable Input" begin
            @testset "strictly non-negative" begin
                m = TestHelpers.get_new_model()
                x = @variable(m)
                x_r = relu(x, 1, 2)
                @test count_binary_variables(m) == 0

                @objective(m, Max, x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 0
            end
            @testset "strictly non-positive" begin
                m = TestHelpers.get_new_model()
                x = @variable(m)
                x_r = relu(x, -2, -1)
                @test upper_bound(x_r) == 0
                @test lower_bound(x_r) == 0
            end
            @testset "constant" begin
                m = TestHelpers.get_new_model()
                x = @variable(m)
                x_r = relu(x, 2, 2)
                @test upper_bound(x_r) == 2
                @test lower_bound(x_r) == 2
            end
        end
    end

    @testset "masked_relu" begin
        @testset "Numerical Input" begin
            @test masked_relu(5, -1) == 0
            @test masked_relu(0, -1) == 0
            @test masked_relu(-5, -1) == 0
            @test masked_relu(5, 0) == 5
            @test masked_relu(0, 0) == 0
            @test masked_relu(-5, 0) == 0
            @test masked_relu(5, 1) == 5
            @test masked_relu(0, 1) == 0
            @test masked_relu(-5, 1) == -5
        end

        @testset "Variable Input, single" begin
            @testset "mask is negative" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = -1, upper_bound = 2)
                x_r = masked_relu(x, -1)

                # no binary variables to be introduced
                @test count_binary_variables(m) == 0

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 1
                @test JuMP.value(x) ≈ -1
                @test JuMP.value(x_r) ≈ 0

                @objective(m, Min, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ -2
                @test JuMP.value(x) ≈ 2
                @test JuMP.value(x_r) ≈ 0
            end
            @testset "mask is 0" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = -1, upper_bound = 2)
                x_r = masked_relu(x, 0)

                # at most one binary variable to be introduced
                @test count_binary_variables(m) <= 1

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 2
                @test JuMP.value(x) ≈ 2
                @test JuMP.value(x_r) ≈ 2

                @objective(m, Min, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 0
                @test JuMP.value(x) ≈ 0
                @test JuMP.value(x_r) ≈ 0
            end
            @testset "mask is positive" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, lower_bound = -1, upper_bound = 2)
                x_r = masked_relu(x, 1)

                # no binary variables to be introduced
                @test count_binary_variables(m) == 0

                @objective(m, Max, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 2
                @test JuMP.value(x) ≈ 2
                @test JuMP.value(x_r) ≈ 2

                @objective(m, Min, 2 * x_r - x)
                optimize!(m)
                @test JuMP.objective_value(m) ≈ -1
                @test JuMP.value(x) ≈ -1
                @test JuMP.value(x_r) ≈ -1
            end
        end

        @testset "Variable Input, array" begin
            @testset "invalid mask" begin
                m = TestHelpers.get_new_model()
                @variable(m, x[1:4], lower_bound = -1, upper_bound = 2)

                @test_throws AssertionError masked_relu(x, [-1, 0, 1])
            end
            @testset "valid mask" begin
                m = TestHelpers.get_new_model()
                @variable(m, x[1:3], lower_bound = -1, upper_bound = 2)

                x_r = masked_relu(x, [-1, 0, 1])

                @objective(m, Max, sum(2 * x_r - x))
                optimize!(m)
                @test JuMP.objective_value(m) ≈ 5
                @test JuMP.value.(x) ≈ [-1, 2, 2]
                @test JuMP.value.(x_r) ≈ [0, 2, 2]

                @objective(m, Min, sum(2 * x_r - x))
                optimize!(m)
                @test JuMP.objective_value(m) ≈ -3
                @test JuMP.value.(x) ≈ [2, 0, -1]
                @test JuMP.value.(x_r) ≈ [0, 0, -1]
            end
        end
    end

    @testset "abs_ge" begin
        @testset "strictly non-negative" begin
            m = TestHelpers.get_new_model()
            x = @variable(m, lower_bound = 0, upper_bound = 1)
            x_a = abs_ge(x)

            # no binary variables should be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Max, 2 * x_a - x)
            optimize!(m)
            @test JuMP.objective_value(m) ≈ 1
        end
        @testset "strictly non-positive" begin
            m = TestHelpers.get_new_model()
            x = @variable(m, lower_bound = -1, upper_bound = 0)
            x_a = abs_ge(x)

            # no binary variables should be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Max, 2 * x_a - x)
            optimize!(m)
            @test JuMP.objective_value(m) ≈ 3
        end
        @testset "regular" begin
            m = TestHelpers.get_new_model()
            x = @variable(m, lower_bound = -2, upper_bound = 2)
            x_a = abs_ge(x)

            # no binary variables should be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Max, 2 * x_a - x)
            optimize!(m)
            @test JuMP.objective_value(m) ≈ 6
        end
        @testset "abs_ge is not strict" begin
            # in particular we only need to satisfy the property |x_a| > x
            m = TestHelpers.get_new_model()
            x = @variable(m, lower_bound = -4, upper_bound = 2)
            x_a = abs_ge(x)

            # no binary variables should be introduced
            @test count_binary_variables(m) == 0

            @objective(m, Min, x_a - x)
            optimize!(m)
            @test JuMP.objective_value(m) ≈ 0
        end
    end

    @testset "get_target_indexes" begin
        @test get_target_indexes(1, 5) == [1]
        @test get_target_indexes(1, 5, invert_target_selection = true) == [2, 3, 4, 5]
        @test get_target_indexes([2, 4], 5) == [2, 4]
        @test get_target_indexes([2, 4], 5, invert_target_selection = true) == [1, 3, 5]
        @test_throws AssertionError get_target_indexes(6, 5)
        @test_throws AssertionError get_target_indexes([1, 6], 5)
    end

    @testset "set_max_indexes" begin
        @testset "target LP certificates and ties" begin
            # Both binary logits are strictly below the constant reference. A
            # semicontinuous variable elsewhere in the model makes an unnecessary
            # JuMP integrality relaxation observable: JuMP cannot relax it.
            m = Model()
            x = @variable(m, binary = true)
            @variable(m, z in Semicontinuous(1.0, 2.0))
            stats = MIPVerify.VerificationStats()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(MIPVerify.target_lp, stats)
            set_max_indexes(m, [zero(AffExpr) + 2, x + 0, 1 - x], [2, 3])
            upper = stats.bound_tightening[(0, "lp", "upper")]
            @test upper.solver_call_count == 0
            @test upper.skip_counts[MIPVerify.SKIP_INTERVAL_PROVES_CUTOFF] == 2
            @test is_binary(x)

            # Both rival logits share the reference's input. The first is always
            # one below it and the second ties it, even though their ranges overlap.
            for (margin, status) in [(0.0, MOI.OPTIMAL), (0.25, MOI.INFEASIBLE)]
                m = TestHelpers.get_new_model()
                m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(MIPVerify.target_lp)
                x = @variable(m, 0 <= x <= 2, Int)
                set_max_indexes(m, [x + 0, x - 1, x + 0], [2, 3]; margin = margin)
                @objective(m, Max, x)
                optimize!(m)
                @test is_integer(x)
                @test termination_status(m) == status
            end

            # For x in [0, 1], interval bounds let x tie the true score x + 1.
            # The LP can prove their difference is -1. A second target, either
            # constant 1 or constant 0, tests an attainable tie or a strict loss.
            for (score, calls, status) in [(1.0, 2, MOI.OPTIMAL), (0.0, 1, MOI.INFEASIBLE)]
                m = TestHelpers.get_new_model()
                stats = MIPVerify.VerificationStats()
                m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(MIPVerify.target_lp, stats)
                x = @variable(m, 0 <= x <= 1)
                set_max_indexes(m, [x + 1, x + 0, 0 * x + score], [2, 3])
                @test MIPVerify.summarize_verification_stats(stats)[:BoundSolverCallCount] == calls
                @objective(m, Max, x)
                optimize!(m)
                @test termination_status(m) == status
            end

            # Each rival wins at one end of the box. Keeping both disjuncts
            # excludes the midpoint, where neither clears the positive margin.
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(MIPVerify.target_lp)
            x = @variable(m, -1 <= x <= 1)
            set_max_indexes(m, [0 * x, x + 0, -x], [2, 3]; margin = 0.5)
            fix(x, 0; force = true)
            optimize!(m)
            @test termination_status(m) == MOI.INFEASIBLE
        end
        @testset "single target index" begin
            @testset "vanilla" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, [i = 1:3])
                @constraint(m, x[2] == 5)
                @constraint(m, x[3] == 1)
                set_max_indexes(m, x, [1])
                @objective(m, Min, x[1])
                optimize!(m)
                @test JuMP.value(x[1]) ≈ 5
            end
            @testset "with margin" begin
                margin = 3
                m = TestHelpers.get_new_model()
                x = @variable(m, [i = 1:3])
                @constraint(m, x[2] == 5)
                @constraint(m, x[3] == 1)
                set_max_indexes(m, x, [1], margin = margin)
                @objective(m, Min, x[1])
                optimize!(m)
                @test JuMP.value(x[1]) ≈ 5 + margin
            end
        end
        @testset "multiple target indexes" begin
            @testset "vanilla" begin
                m = TestHelpers.get_new_model()
                x = @variable(m, [i = 1:3])
                @constraint(m, x[1] == 5)
                set_lower_bound(x[2], 0)
                set_upper_bound(x[2], 10)
                set_lower_bound(x[3], -1)
                set_upper_bound(x[3], 10)
                set_max_indexes(m, x, [2, 3])
                @objective(m, Min, x[2] + x[3])
                optimize!(m)
                @test JuMP.value(x[2]) ≈ 5
                @test JuMP.value(x[3]) ≈ -1
            end
            @testset "with margin" begin
                margin = 3
                m = TestHelpers.get_new_model()
                x = @variable(m, [i = 1:3])
                @constraint(m, x[1] == 5)
                set_lower_bound(x[2], 0)
                set_upper_bound(x[2], 10)
                set_lower_bound(x[3], -1)
                set_upper_bound(x[3], 10)
                set_max_indexes(m, x, [2, 3], margin = margin)
                @objective(m, Min, x[2] + x[3])
                optimize!(m)
                @test JuMP.value(x[2]) ≈ 5 + margin
                @test JuMP.value(x[3]) ≈ -1
            end
            @testset "first JuMPLinearType is constant" begin
                @testset "selected variable has non-constant value, and can take the maximum value" begin
                    m = TestHelpers.get_new_model()
                    x1 = one(JuMP.VariableRef)
                    x2 = @variable(m, lower_bound = 4, upper_bound = 5)
                    set_max_indexes(m, [x1, x2], [2])
                    @objective(m, Min, x2)
                    optimize!(m)
                    @test JuMP.value(x2) ≈ 4
                end
                @testset "selected variable has non-constant value, and cannot take the maximum value" begin
                    m = TestHelpers.get_new_model()
                    x1 = one(JuMP.VariableRef)
                    x2 = @variable(m, lower_bound = -5, upper_bound = -4)
                    set_max_indexes(m, [x1, x2], [2])
                    @objective(m, Min, x2)
                    optimize!(m)
                    solve_status = JuMP.termination_status(m)
                    @test (
                        solve_status in
                        [MathOptInterface.INFEASIBLE, MathOptInterface.INFEASIBLE_OR_UNBOUNDED]
                    )
                end
                @testset "selected variable has constant value, and can take the maximum value" begin
                    m = TestHelpers.get_new_model()
                    x1 = one(JuMP.VariableRef)
                    x2 = @variable(m, lower_bound = -5, upper_bound = -4)
                    set_max_indexes(m, [x1, x2], [1])
                    @objective(m, Min, x2)
                    optimize!(m)
                    @test JuMP.value(x2) ≈ -5
                end
                @testset "selected variable has constant value, and cannot take the maximum value" begin
                    m = TestHelpers.get_new_model()
                    x1 = one(JuMP.VariableRef)
                    x2 = @variable(m, lower_bound = 4, upper_bound = 5)
                    set_max_indexes(m, [x1, x2], [1])
                    @objective(m, Min, x2)
                    optimize!(m)
                    solve_status = JuMP.termination_status(m)
                    @test (
                        solve_status in
                        [MathOptInterface.INFEASIBLE, MathOptInterface.INFEASIBLE_OR_UNBOUNDED]
                    )
                end
            end
        end
    end

    @testset "Bounds" begin
        @testset "Bounds on variables" begin
            m = TestHelpers.get_new_model()
            x = @variable(m, [i = 1:2], lower_bound = -1, upper_bound = 1)

            A1 = [1 -0.5; -0.5 1]
            b1 = [0, 0]
            p1 = Linear(A1, b1)

            A2 = [1 -1; 1 -1]
            b2 = [0, 0]
            p2 = Linear(A2, b2)

            test_cases = [(interval_arithmetic, -3.0, 3.0), (lp, -2.0, 2.0), (mip, -1.5, 1.5)]

            for (algorithm, l, u) in test_cases
                @testset "tightening with $(algorithm)" begin
                    m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(algorithm)
                    output = (x |> p1 |> ReLU() |> p2)

                    ub = tight_upperbound(output[1], nta = algorithm)
                    lb = tight_lowerbound(output[2], nta = algorithm)
                    # Computed bounds must never be tighter than the true extremum
                    # (modulo solver numerics), but are only guaranteed to match it
                    # up to solver tolerances: mip returns the solver's dual bound,
                    # within the MIP gap tolerance (default 1e-4 relative) of the
                    # optimum, and lp rounds the certified bound outward.
                    @test u - 1e-6 <= ub <= u + abs(u) * 1e-3
                    @test l - abs(l) * 1e-3 <= lb <= l + 1e-6
                end
            end
        end

        @testset "Bounds on constants" begin
            x1 = one(JuMP.VariableRef)
            @test tight_upperbound(x1) == 1
            @test tight_lowerbound(x1) == 1
        end

        @testset "MIP bounds progress through the LP relaxation" begin
            m_upper = TestHelpers.get_new_model()
            m_upper.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            @variable(m_upper, 0 <= a[1:2] <= 1, Bin)
            @constraint(m_upper, 2 * sum(a) <= 3)

            upper = tight_upperbound(sum(a); nta = mip)

            upper_stats = MIPVerify.get_verification_stats(m_upper)
            @test upper >= 1
            @test upper ≈ 1
            @test upper_stats.bound_tightening[(0, "lp", "upper")].solver_call_count == 1
            @test upper_stats.bound_tightening[(0, "mip", "upper")].solver_call_count == 1
            @test count_binary_variables(m_upper) == 2

            m_lower = TestHelpers.get_new_model()
            m_lower.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            @variable(m_lower, 0 <= b[1:2] <= 1, Bin)
            @constraint(m_lower, 2 * sum(b) >= 1)

            lower = tight_lowerbound(sum(b); nta = mip)

            lower_stats = MIPVerify.get_verification_stats(m_lower)
            @test lower <= 1
            @test lower ≈ 1
            @test lower_stats.bound_tightening[(0, "lp", "lower")].solver_call_count == 1
            @test lower_stats.bound_tightening[(0, "mip", "lower")].solver_call_count == 1
            @test count_binary_variables(m_lower) == 2
        end

        @testset "LP cutoff skips the MIP stage" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            @variable(m, 0 <= a[1:2] <= 1, Bin)
            @constraint(m, 2 * sum(a) <= 3)

            upper = tight_upperbound(sum(a); nta = mip, cutoff = 1.5001)

            stats = MIPVerify.get_verification_stats(m)
            @test upper >= 1.5
            @test upper <= 1.5001
            @test stats.bound_tightening[(0, "lp", "upper")].solver_call_count == 1
            @test !haskey(stats.bound_tightening, (0, "mip", "upper"))
            @test count_binary_variables(m) == 2
        end

        @testset "integrality_is_relaxed" begin
            # Two binaries capped below their combined maximum: the LP relaxation gives 1.5 and
            # the MIP optimum is 1, so the two tightening algorithms are distinguishable.
            m = TestHelpers.get_new_model()
            @variable(m, 0 <= a[1:2] <= 1, Bin)
            @constraint(m, 2 * sum(a) <= 3)

            @testset "rejected under mip tightening" begin
                # The final MIP solve needs the integrality constraints. Were it to run on a
                # relaxed model it would report an uncertified LP objective bound as a MIP dual
                # bound, so the caller is rejected instead.
                @test_throws ArgumentError tight_upperbound(
                    sum(a);
                    nta = mip,
                    integrality_is_relaxed = true,
                )
                @test_throws ArgumentError tight_lowerbound(
                    sum(a);
                    nta = mip,
                    integrality_is_relaxed = true,
                )
                @test count_binary_variables(m) == 2
            end

            @testset "accepted under lp tightening" begin
                # The case the flag exists for: the caller holds the relaxation open, and the
                # bound solve skips relaxing the model a second time. Certified LP bounds are
                # rounded outward, so 1.5 is approached from above.
                MIPVerify.relax_integrality_context(m, true) do _
                    upper = tight_upperbound(sum(a); nta = lp, integrality_is_relaxed = true)
                    @test 1.5 <= upper <= 1.5001
                end
                @test count_binary_variables(m) == 2
            end
        end

    end

    @testset "verification instrumentation" begin
        @testset "summarizes empty statistics" begin
            summary = MIPVerify.summarize_verification_stats(MIPVerify.VerificationStats())
            @test summary[:BoundRequestCount] == 0
            @test summary[:BoundSolverCallCount] == 0
            @test summary[:BoundSolverWallTime] == 0.0
            @test summary[:ReLULayerCount] == 0
            @test summary[:ReLUStableCount] == 0
            @test summary[:ReLUSplitCount] == 0
        end

        @testset "safe_solve_metric" begin
            m = TestHelpers.get_new_model()
            @test MIPVerify.safe_solve_metric(_ -> 5, m, missing) == 5
            @test MIPVerify.safe_solve_metric(_ -> -1, m, missing) === missing
            @test MIPVerify.safe_solve_metric(_ -> NaN, m, missing) === missing
            @test MIPVerify.safe_solve_metric(
                _ -> throw(MathOptInterface.UnsupportedAttribute(MathOptInterface.NodeCount())),
                m,
                missing,
            ) === missing
            @test MIPVerify.safe_solve_metric(
                _ -> throw(
                    MathOptInterface.GetAttributeNotAllowed(
                        MathOptInterface.SimplexIterations(),
                        "",
                    ),
                ),
                m,
                missing,
            ) === missing
            # Errors that do not signal attribute unavailability must propagate.
            @test_throws ErrorException MIPVerify.safe_solve_metric(_ -> error("bug"), m, missing)
        end

        @testset "records a fully constant layer from scoped model context" begin
            stats = MIPVerify.VerificationStats()
            MIPVerify.with_verification_stats(stats) do
                relu([2.0 * one(JuMP.VariableRef), -1.0 * one(JuMP.VariableRef)])
            end

            summary = MIPVerify.summarize_verification_stats(stats)
            @test summary[:ReLULayerCount] == 1
            @test summary[:ReLUZeroOutputCount] == 1
            @test summary[:ReLUConstantOutputCount] == 1
            @test summary[:ReLUStableCount] == 2
            @test summary[:ReLUSplitCount] == 0
        end

        @testset "records ReLU phases without solver calls" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, MIPVerify.VerificationStats())
            x_inactive = @variable(m, lower_bound = -3, upper_bound = -1)
            x_active = @variable(m, lower_bound = 1, upper_bound = 3)
            x_split = @variable(m, lower_bound = -1, upper_bound = 2)
            constant_value = 2.0 * one(JuMP.VariableRef)
            inputs = [1.0 * x_inactive, 1.0 * x_active, constant_value, 1.0 * x_split]

            relu(inputs; nta = interval_arithmetic)

            stats = MIPVerify.get_verification_stats(m)
            summary = MIPVerify.summarize_verification_stats(stats)
            @test length(stats.relu_layers) == 1
            @test stats.relu_layers[1].input_shape == (4,)
            @test stats.relu_layers[1].tightening_algorithm == "interval_arithmetic"
            @test summary[:BoundRequestCount] == 8
            @test summary[:BoundSolverCallCount] == 0
            @test summary[:BoundIntervalArithmeticCount] == 5
            @test summary[:BoundConstantExpressionCount] == 2
            @test summary[:BoundLowerSkippedCount] == 1
            @test summary[:ReLUZeroOutputCount] == 1
            @test summary[:ReLULinearInInputCount] == 1
            @test summary[:ReLUConstantOutputCount] == 1
            @test summary[:ReLUSplitCount] == 1
            @test count_binary_variables(m) == 1
        end

        @testset "uses both interval bounds before LP tightening" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, MIPVerify.VerificationStats())
            x_inactive = @variable(m, lower_bound = -3, upper_bound = -1)
            x_active = @variable(m, lower_bound = 1, upper_bound = 3)
            x_split = @variable(m, lower_bound = -1, upper_bound = 2)

            relu([1.0 * x_inactive, 1.0 * x_active, 1.0 * x_split]; nta = lp)

            stats = MIPVerify.get_verification_stats(m)
            upper_stats = stats.bound_tightening[(1, "lp", "upper")]
            lower_stats = stats.bound_tightening[(1, "lp", "lower")]
            layer = only(stats.relu_layers)
            @test upper_stats.request_count == 3
            @test upper_stats.solver_call_count == 1
            @test upper_stats.skip_counts["interval_proves_cutoff"] == 1
            @test upper_stats.skip_counts["upper_skipped_by_nonnegative_interval_lower"] == 1
            @test lower_stats.request_count == 3
            @test lower_stats.solver_call_count == 1
            @test lower_stats.skip_counts["lower_skipped_by_nonpositive_upper"] == 1
            @test lower_stats.skip_counts["interval_proves_cutoff"] == 1
            summary = MIPVerify.summarize_verification_stats(stats)
            @test summary[:BoundUpperSkippedCount] == 1
            @test summary[:BoundLowerSkippedCount] == 1
            @test layer.num_zero_output == 1
            @test layer.num_linear_in_input == 1
            @test layer.num_split == 1
            @test count_binary_variables(m) == 1
        end

        @testset "rejects LP batches spanning multiple models" begin
            m_1 = TestHelpers.get_new_model()
            m_2 = TestHelpers.get_new_model()
            x_1 = @variable(m_1, lower_bound = -1, upper_bound = 1)
            x_2 = @variable(m_2, lower_bound = -1, upper_bound = 1)

            @test_throws ArgumentError relu([1.0 * x_1, 1.0 * x_2]; nta = lp)
        end

        @testset "LP screening skips MIP tightening for stable units" begin
            m_active = TestHelpers.get_new_model()
            m_active.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            x_active = @variable(m_active, lower_bound = -1, upper_bound = 1)
            @constraint(m_active, x_active >= 0.5)

            relu([1.0 * x_active]; nta = mip)

            active_stats = MIPVerify.get_verification_stats(m_active)
            @test active_stats.bound_tightening[(1, "lp", "upper")].solver_call_count == 1
            @test active_stats.bound_tightening[(1, "lp", "lower")].solver_call_count == 1
            @test !haskey(active_stats.bound_tightening, (1, "mip", "upper"))
            @test !haskey(active_stats.bound_tightening, (1, "mip", "lower"))
            @test only(active_stats.relu_layers).num_linear_in_input == 1
            @test count_binary_variables(m_active) == 0

            m_inactive = TestHelpers.get_new_model()
            m_inactive.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            x_inactive = @variable(m_inactive, lower_bound = -1, upper_bound = 1)
            @constraint(m_inactive, x_inactive <= -0.5)

            relu([1.0 * x_inactive]; nta = mip)

            inactive_stats = MIPVerify.get_verification_stats(m_inactive)
            @test inactive_stats.bound_tightening[(1, "lp", "upper")].solver_call_count == 1
            @test inactive_stats.bound_tightening[(1, "lp", "lower")].solver_call_count == 0
            @test !haskey(inactive_stats.bound_tightening, (1, "mip", "upper"))
            @test !haskey(inactive_stats.bound_tightening, (1, "mip", "lower"))
            @test only(inactive_stats.relu_layers).num_zero_output == 1
            @test count_binary_variables(m_inactive) == 0
        end

        @testset "MIP tightening receives LP-certified bounds" begin
            m_active = TestHelpers.get_new_model()
            m_active.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            a_active = @variable(m_active, binary = true, lower_bound = 0, upper_bound = 1)
            @constraint(m_active, a_active >= 0.5)

            relu([1.0 * a_active - 0.75]; nta = mip)

            active_stats = MIPVerify.get_verification_stats(m_active)
            @test active_stats.bound_tightening[(1, "lp", "upper")].solver_call_count == 1
            @test active_stats.bound_tightening[(1, "lp", "lower")].solver_call_count == 1
            @test active_stats.bound_tightening[(1, "mip", "upper")].solver_call_count == 1
            @test active_stats.bound_tightening[(1, "mip", "lower")].solver_call_count == 1
            @test only(active_stats.relu_layers).num_constant_output == 1
            @test count_binary_variables(m_active) == 1

            m_inactive = TestHelpers.get_new_model()
            m_inactive.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            a_inactive = @variable(m_inactive, binary = true, lower_bound = 0, upper_bound = 1)
            @constraint(m_inactive, a_inactive <= 0.5)

            relu([1.0 * a_inactive - 0.25]; nta = mip)

            inactive_stats = MIPVerify.get_verification_stats(m_inactive)
            @test inactive_stats.bound_tightening[(1, "lp", "upper")].solver_call_count == 1
            @test inactive_stats.bound_tightening[(1, "lp", "lower")].solver_call_count == 1
            @test inactive_stats.bound_tightening[(1, "mip", "upper")].solver_call_count == 1
            mip_lower_stats = inactive_stats.bound_tightening[(1, "mip", "lower")]
            @test mip_lower_stats.solver_call_count == 0
            @test mip_lower_stats.skip_counts["lower_skipped_by_nonpositive_upper"] == 1
            @test only(inactive_stats.relu_layers).num_zero_output == 1
            @test count_binary_variables(m_inactive) == 1
        end

        @testset "skips lower solve after upper bound fixes inactive phase" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, MIPVerify.VerificationStats())
            x = @variable(m, lower_bound = -1, upper_bound = 1)
            @constraint(m, x <= -0.5)

            relu([1.0 * x]; nta = lp)

            stats = MIPVerify.get_verification_stats(m)
            upper_stats = stats.bound_tightening[(1, "lp", "upper")]
            lower_stats = stats.bound_tightening[(1, "lp", "lower")]
            @test upper_stats.request_count == 1
            @test upper_stats.solver_call_count == 1
            @test get(upper_stats.status_counts, "OPTIMAL", 0) == 1
            @test lower_stats.request_count == 1
            @test lower_stats.solver_call_count == 0
            @test lower_stats.skip_counts["lower_skipped_by_nonpositive_upper"] == 1
            @test count_binary_variables(m) == 0
        end

        @testset "attributes bounds outside ReLU layers to layer index 0" begin
            m = TestHelpers.get_new_model()
            stats = MIPVerify.VerificationStats()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, stats)
            # These bounds straddle zero, so the ReLU exercises both bound paths
            # instead of fixing the unit active or inactive.
            x = @variable(m, lower_bound = -1, upper_bound = 1)

            tight_upperbound(1.0 * x; nta = lp)
            relu([1.0 * x]; nta = interval_arithmetic)
            tight_lowerbound(1.0 * x; nta = lp)

            # The lower bound solved after the ReLU layer must return to index 0,
            # proving that finishing a layer resets the attribution index.
            @test stats.current_relu_layer_index == 0
            @test stats.bound_tightening[(0, "lp", "upper")].solver_call_count == 1
            @test stats.bound_tightening[(0, "lp", "lower")].solver_call_count == 1
            @test haskey(stats.bound_tightening, (1, "interval_arithmetic", "upper"))
        end

        @testset "skips active LP upper solve when statistics are disabled" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp)
            x = @variable(m, lower_bound = 0.5, upper_bound = 1)

            relu([1.0 * x]; nta = lp)

            @test JuMP.termination_status(m) == MathOptInterface.OPTIMIZE_NOT_CALLED
            @test MIPVerify.get_verification_stats(m) === nothing
            @test count_binary_variables(m) == 0
        end

        @testset "skips active LP upper solve for a scalar ReLU" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, MIPVerify.VerificationStats())
            x = @variable(m, lower_bound = 0.5, upper_bound = 1)

            relu(x)

            stats = MIPVerify.get_verification_stats(m)
            upper_stats = stats.bound_tightening[(0, "lp", "upper")]
            @test JuMP.termination_status(m) == MathOptInterface.OPTIMIZE_NOT_CALLED
            @test upper_stats.solver_call_count == 0
            @test upper_stats.skip_counts["upper_skipped_by_nonnegative_interval_lower"] == 1
            @test count_binary_variables(m) == 0
        end

        @testset "scalar ReLU progresses from LP to MIP" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(mip, MIPVerify.VerificationStats())
            @variable(m, 0 <= a[1:2] <= 1, Bin)
            @constraint(m, 2 * sum(a) <= 3)

            output = relu(sum(a) - 1.25)

            stats = MIPVerify.get_verification_stats(m)
            @test is_constant(output)
            @test output.constant == 0
            @test stats.bound_tightening[(0, "lp", "upper")].solver_call_count == 1
            @test stats.bound_tightening[(0, "lp", "lower")].solver_call_count == 1
            @test stats.bound_tightening[(0, "mip", "upper")].solver_call_count == 1
            mip_lower = stats.bound_tightening[(0, "mip", "lower")]
            @test mip_lower.solver_call_count == 0
            @test mip_lower.skip_counts["lower_skipped_by_nonpositive_upper"] == 1
            @test count_binary_variables(m) == 2
        end

        @testset "remains disabled by default" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(interval_arithmetic)
            x = @variable(m, lower_bound = -1, upper_bound = 1)

            relu([1.0 * x]; nta = interval_arithmetic)

            @test MIPVerify.get_verification_stats(m) === nothing
            @test count_binary_variables(m) == 1
        end

        @testset "counts masked phase fixes in the full layer" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] =
                MIPVerify.MIPVerifyExt(interval_arithmetic, MIPVerify.VerificationStats())
            x = @variable(m, [i = 1:3], lower_bound = -1, upper_bound = 2)

            masked_relu(x, [-1, 0, 1]; nta = interval_arithmetic)

            stats = MIPVerify.get_verification_stats(m)
            layer = only(stats.relu_layers)
            @test layer.input_shape == (3,)
            @test layer.num_zero_output == 1
            @test layer.num_linear_in_input == 1
            @test layer.num_constant_output == 0
            @test layer.num_split == 1
            @test count_binary_variables(m) == 1
        end

        @testset "tightens only ambiguous unmasked units" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] = MIPVerify.MIPVerifyExt(lp, MIPVerify.VerificationStats())
            x_masked_zero = @variable(m, lower_bound = -1, upper_bound = 2)
            x_masked_linear = @variable(m, lower_bound = -1, upper_bound = 2)
            x_active = @variable(m, lower_bound = 0.5, upper_bound = 1)
            x_split = @variable(m, lower_bound = -1, upper_bound = 2)
            x = [x_masked_zero, x_masked_linear, x_active, x_split]

            masked_relu(x, [-1, 1, 0, 0]; nta = lp)

            stats = MIPVerify.get_verification_stats(m)
            layer = only(stats.relu_layers)
            @test sum(group.request_count for group in values(stats.bound_tightening)) == 4
            @test sum(group.solver_call_count for group in values(stats.bound_tightening)) == 2
            @test layer.input_shape == (4,)
            @test layer.num_zero_output == 1
            @test layer.num_linear_in_input == 2
            @test layer.num_split == 1
            @test count_binary_variables(m) == 1
        end

        @testset "summarizes a fully masked layer" begin
            m = TestHelpers.get_new_model()
            m.ext[:MIPVerify] =
                MIPVerify.MIPVerifyExt(interval_arithmetic, MIPVerify.VerificationStats())
            x = @variable(m, [i = 1:2], lower_bound = -1, upper_bound = 2)

            masked_relu(x, [-1, 1]; nta = interval_arithmetic)

            summary = MIPVerify.summarize_verification_stats(m)
            @test summary[:BoundRequestCount] == 0
            @test summary[:ReLULayerCount] == 1
            @test summary[:ReLUZeroOutputCount] == 1
            @test summary[:ReLULinearInInputCount] == 1
            @test summary[:ReLUSplitCount] == 0
        end
    end

    @testset "get_relu_type" begin
        @test MIPVerify.get_relu_type(-3, -1) == MIPVerify.zero_output
        @test MIPVerify.get_relu_type(0, 0) == MIPVerify.zero_output # special case; this can go either way
        @test MIPVerify.get_relu_type(1, 1) == MIPVerify.constant_output
        @test MIPVerify.get_relu_type(-3, 5) == MIPVerify.split
        @test MIPVerify.get_relu_type(3, 5) == MIPVerify.linear_in_input
    end
end
