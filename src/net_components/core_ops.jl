using JuMP
using Memento
using MathOptInterface

"""
$(SIGNATURES)

Checks whether a JuMPLinearType is constant (and thus has no model associated)
with it. This can only be true if it is an affine expression with no stored
variables.
"""
function is_constant(x::JuMP.AffExpr)
    return iszero(x - JuMP.constant(x))
end

function is_constant(x::JuMP.VariableRef)
    false
end

function get_tightening_algorithm(
    x::JuMPLinearType,
    nta::Union{TighteningAlgorithm,Nothing},
)::TighteningAlgorithm
    if is_constant(x)
        return interval_arithmetic
    elseif !(nta === nothing)
        return nta == target_lp ? interval_arithmetic : nta
    else
        # x is not constant, and thus x must have an associated model
        model = owner_model(x)
        # Standalone JuMP expressions have no target logits and may rely on model
        # constraints for finite bounds. Preserve their full-model bound solves.
        haskey(model.ext, :MIPVerify) || return mip
        algorithm = model.ext[:MIPVerify].tightening_algorithm
        return algorithm == target_lp ? interval_arithmetic : algorithm
    end
end

@enum BoundType lower_bound_type = -1 upper_bound_type = 1
#! format: off
const bound_f = Dict(
    lower_bound_type => lower_bound,
    upper_bound_type => upper_bound
)
const bound_obj = Dict(
    lower_bound_type => MathOptInterface.MIN_SENSE,
    upper_bound_type => MathOptInterface.MAX_SENSE
)
const bound_operator = Dict(
    lower_bound_type => >=,
    upper_bound_type => <=
)
const bound_name = Dict(
    lower_bound_type => "lower",
    upper_bound_type => "upper"
)
#! format: on

include("lp_certification.jl")

"""
$(SIGNATURES)

Context manager for running `f` on `model`. If `should_relax_integrality` is true, the 
integrality constraints are relaxed before `f` is run and re-imposed after.
"""
function relax_integrality_context(f, model::Model, should_relax_integrality::Bool)
    if !should_relax_integrality
        return f(model)
    end

    undo_relax = relax_integrality(model)
    try
        return f(model)
    finally
        undo_relax()
    end
end

function objective_bound_or_nothing(model::JuMP.Model)
    return solver_attribute_or_nothing(
        () -> JuMP.objective_bound(model),
        "the solver objective bound",
    )
end

"""
$(SIGNATURES)

Optimizes the value of `objective` based on `bound_type`, with `b_0`, computed via interval
arithmetic, as a backup.

- If an optimal LP solution is reached and row duals are available, validate them and return the
  resulting certified Lagrangian bound. The certificate is re-verified here with outward
  rounding, so its validity does not depend on the solver's duals being exactly feasible.
  Otherwise, return `b_0`.
- If an optimal MIP solution is reached, return the solver's objective bound (its dual bound).
  In exact arithmetic, weak duality places the objective bound on the valid side of the true
  optimum, overshooting it by at most the achieved gap (objective bound minus incumbent
  objective value), and OPTIMAL termination keeps that gap within the solver's gap tolerance.
  The incumbent objective value can sit on the invalid side by up to the same gap, which is why
  it is not used here. Two claims are trusted rather than verified: (1) the reported bound is
  assembled from floating-point node relaxation bounds without directed rounding, so its
  validity is subject to the solver's numerics; (2) the incumbent is feasible only up to the
  solver's feasibility and integrality tolerances, so the true conservatism can exceed the
  reported gap by a tolerance-scale amount (this weakens the tightness claim, but a
  super-optimal incumbent cannot invalidate the bound). Solvers expose no independently
  checkable MIP certificate through JuMP, so neither claim can be re-verified the way the LP
  certificate is.
- If we reach the user-defined time limit, return `b_0`.
- For all other solve statuses, we warn the user and report `b_0`.

Whenever an optimal solution is reported, its objective value is cross-checked against `b_0`.
The solution is a feasible point of the model, so its value can never lie outside a bound that
interval arithmetic computed for the same model; if it does (beyond solver feasibility
tolerances), the solver and our view of the model disagree — solver numerics have failed or the
model plumbing is desynced — and no bound computed by this run can be trusted, so we raise an
error rather than continue.
"""
function tight_bound_helper(
    m::Model,
    bound_type::BoundType,
    objective::JuMPLinearType,
    b_0::Number,
    tightening_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
)
    @objective(m, bound_obj[bound_type], objective)
    solve_start = time_ns()
    optimize!(m)
    solve_wall_time = elapsed_seconds(solve_start)
    status = JuMP.termination_status(m)
    record_bound_solve!(
        stats,
        tightening_algorithm,
        bound_name[bound_type],
        m,
        status,
        solve_wall_time,
    )
    if status == MathOptInterface.OPTIMAL
        incumbent =
            solver_attribute_or_nothing(() -> JuMP.objective_value(m), "the solver objective value")
        if incumbent !== nothing
            violation = bound_type == lower_bound_type ? b_0 - incumbent : incumbent - b_0
            if violation > 1e-8 * (1 + abs(b_0))
                Memento.error(
                    MIPVerify.LOGGER,
                    "The solver reported a feasible point with objective value $(incumbent), " *
                    "outside the interval-arithmetic bound $(b_0). The solver and the model " *
                    "disagree, so no bound computed by this run can be trusted.",
                )
            end
        end
        if tightening_algorithm == lp
            if !JuMP.has_duals(m)
                Memento.debug(
                    MIPVerify.LOGGER,
                    "Using interval-arithmetic bound: LP solver reported no dual solution.",
                )
                return b_0
            end
            return certified_lp_bound(m, bound_type, objective, b_0)
        end
        solver_bound = objective_bound_or_nothing(m)
        if solver_bound === nothing
            Memento.debug(
                MIPVerify.LOGGER,
                "Using interval-arithmetic bound: solver reported no finite objective bound.",
            )
            return b_0
        end
        return bound_type == lower_bound_type ? max(b_0, solver_bound) : min(b_0, solver_bound)
    elseif status == MathOptInterface.TIME_LIMIT
        return b_0
    else
        Memento.warn(
            MIPVerify.LOGGER,
            "Unexpected solve status $(status); using interval_arithmetic to obtain bound.",
        )
        return b_0
    end
end

# The stage that performs the first optimization solve, and thus the stage credited with any
# interval-level skip. MIP tightening screens with an LP relaxation first, so its pre-solve skips
# are attributed to `lp`; every other algorithm screens under its own name.
first_optimization_stage(algorithm::TighteningAlgorithm)::TighteningAlgorithm =
    algorithm == mip ? lp : algorithm

# Record the pre-solve interval skip shared by every bound path: a constant input, an
# interval-arithmetic request, or an interval bound that already proves the cutoff. Return `true`
# when a skip applied (the caller returns its interval bound) and `false` when the element must be
# solved. Constant and interval-arithmetic requests are credited to interval arithmetic; a proven
# cutoff is credited to the stage that performs the first solve (`lp` for MIP tightening).
function record_interval_skip!(
    stats::Union{Nothing,VerificationStats},
    tightening_algorithm::TighteningAlgorithm,
    bound_type::String,
    constant_expression::Bool,
    proves_cutoff::Bool,
)::Bool
    if constant_expression
        record_bound_skip!(stats, interval_arithmetic, bound_type, SKIP_CONSTANT_EXPRESSION)
    elseif tightening_algorithm == interval_arithmetic
        record_bound_skip!(stats, interval_arithmetic, bound_type, SKIP_INTERVAL_ARITHMETIC)
    elseif proves_cutoff
        record_bound_skip!(
            stats,
            first_optimization_stage(tightening_algorithm),
            bound_type,
            SKIP_INTERVAL_PROVES_CUTOFF,
        )
    else
        return false
    end
    return true
end

function optimization_bound(
    x::JuMPLinearType,
    tightening_algorithm::TighteningAlgorithm,
    bound_type::BoundType,
    fallback_bound::Real,
    stats::Union{Nothing,VerificationStats};
    integrality_is_relaxed::Bool = false,
)::Real
    # `integrality_is_relaxed` exists only to suppress the LP relaxation set up below, so a caller
    # that sets it for any other algorithm has relaxed constraints that algorithm's solve depends
    # on. `tight_bound` turns that away before it reaches here; this covers callers that arrive by
    # another route, for which the flag would otherwise be silently ignored.
    @assert !integrality_is_relaxed || tightening_algorithm == lp "`integrality_is_relaxed` is only valid under `lp` tightening, got $(tightening_algorithm)"
    record_bound_request!(stats, tightening_algorithm, bound_name[bound_type])
    model = owner_model(x)
    if tightening_algorithm != lp || integrality_is_relaxed
        return tight_bound_helper(model, bound_type, x, fallback_bound, tightening_algorithm, stats)
    end
    return relax_integrality_context(model, true) do relaxed_model
        tight_bound_helper(
            relaxed_model,
            bound_type,
            x,
            fallback_bound,
            tightening_algorithm,
            stats,
        )
    end
end

"""
Calculates a tight bound of type `bound_type` on the variable `x` using the specified
tightening algorithm `nta`.

If an upper bound is proven to be below cutoff, or a lower bound is proven to above cutoff,
the algorithm returns early with whatever value was found. MIP tightening first tries the LP
relaxation and passes its certified result to the MIP solve.

Set `integrality_is_relaxed` when the caller has already relaxed the model's integrality
constraints for the duration of this call, so that the LP solve does not relax them again. It is
an error to set it under `mip` tightening, which needs those constraints in the model.

`cutoff_reached(bound, cutoff)` determines when further tightening is unnecessary. The default
accepts equality. Target-label screening uses a strict upper cutoff because ties are feasible.

The caller's relaxation is also in place while this function reads its interval-arithmetic bound,
so an integrality-constrained variable inside `x` contributes the bounds `relax_integrality` gave
it rather than its declared ones. For a binary that is the intersection of its declared bounds
with [0, 1], which the variable satisfies in the unrelaxed model too, so the interval bound stays
valid there; it can come out tighter than the declared bounds, and it is defined even when the
variable declares no bounds at all. None of MIPVerify's own layers hit this: the expressions they
pass down are affine over continuous variables.
"""
function tight_bound(
    x::JuMPLinearType,
    nta::Union{TighteningAlgorithm,Nothing},
    bound_type::BoundType,
    cutoff::Real;
    integrality_is_relaxed::Bool = false,
    cutoff_reached = bound_operator[bound_type],
)
    tightening_algorithm = get_tightening_algorithm(x, nta)
    if integrality_is_relaxed && tightening_algorithm == mip
        # Without this check the MIP solve below would run on a relaxed model and report an
        # uncertified LP objective bound as if it were a MIP dual bound, bypassing the dual
        # certification that the LP path applies.
        throw(
            ArgumentError(
                "integrality may only be relaxed by the caller when every solve below is an LP solve; `mip` tightening needs the integrality constraints in the model",
            ),
        )
    end
    b_0 = bound_f[bound_type](x)
    stats = get_verification_stats(x)
    bound_type_name = bound_name[bound_type]
    if record_interval_skip!(
        stats,
        tightening_algorithm,
        bound_type_name,
        is_constant(x),
        cutoff_reached(b_0, cutoff),
    )
        return b_0
    end

    lp_bound = optimization_bound(
        x,
        lp,
        bound_type,
        b_0,
        stats;
        integrality_is_relaxed = integrality_is_relaxed,
    )
    if tightening_algorithm == lp
        return lp_bound
    elseif cutoff_reached(lp_bound, cutoff)
        return lp_bound
    end
    # This solve needs the integrality constraints, so it is never told that they are relaxed. The
    # guard at the top of this function rejects any caller that relaxed them around this call.
    return optimization_bound(x, mip, bound_type, lp_bound, stats)
end

function tight_upperbound(
    x::JuMPLinearType;
    nta::Union{TighteningAlgorithm,Nothing} = nothing,
    cutoff::Real = -Inf,
    integrality_is_relaxed::Bool = false,
)
    tight_bound(x, nta, upper_bound_type, cutoff; integrality_is_relaxed = integrality_is_relaxed)
end

function tight_lowerbound(
    x::JuMPLinearType;
    nta::Union{TighteningAlgorithm,Nothing} = nothing,
    cutoff::Real = Inf,
    integrality_is_relaxed::Bool = false,
)
    tight_bound(x, nta, lower_bound_type, cutoff; integrality_is_relaxed = integrality_is_relaxed)
end

function log_gap(m::JuMP.Model)
    gap = abs(1 - JuMP.objective_bound(m) / JuMP.objective_value(m))
    Memento.info(
        MIPVerify.LOGGER,
        "Hit user limit during solve to determine bounds. Multiplicative gap was $gap.",
    )
end

function relu(x::T)::T where {T<:Real}
    return max(zero(T), x)
end

function relu(x::AbstractArray{T}) where {T<:Real}
    return relu.(x)
end

"""
    consistent_relu_bounds(x, l, u) -> (lower, upper)

Choose the bounds on the ReLU input `x` to use when formulating `relu(x)`.

If `u < l`, the candidate bounds contradict each other. Log a warning and replace
both with the interval-arithmetic bounds computed from `x`; otherwise, return
`(l, u)` unchanged. This fallback handles numerical errors in solver-derived
bounds.

Only `u < l` is considered inconsistent. Ordered candidates are not checked
against `x`, and the interval-arithmetic fallback is returned without another
ordering check.
"""
function consistent_relu_bounds(x::JuMPLinearType, l::Real, u::Real)::Tuple{Real,Real}
    if u < l
        # This fallback was first needed for sample 4872 (1-indexed) on the lp0.4 network.
        Memento.warn(
            MIPVerify.LOGGER,
            "Inconsistent upper and lower bounds: u-l = $(u - l) is negative. Attempting to use interval arithmetic bounds instead ...",
        )
        u = upper_bound(x)
        l = lower_bound(x)
    end
    return (l, u)
end

function map_with_progress(f, description::String, show_progress_bar::Bool, arrays...)
    if !show_progress_bar
        return map(f, arrays...)
    end
    progress = Progress(length(first(arrays)), desc = description, enabled = isinteractive())
    return map(arrays...) do values...
        next!(progress)
        f(values...)
    end
end

# Interval lower bound used to screen a ReLU. When `interval_upper <= 0` the unit is already
# fixed to zero, so the lower bound is irrelevant; return `interval_upper` as a stand-in to skip
# the `lower_bound(x)` computation (which allocates for `AffExpr` inputs). Every downstream
# consumer short-circuits on `interval_upper <= 0` before reading this value.
function interval_lowerbound_for_relu(x::JuMPLinearType, interval_upper::Real)::Real
    return interval_upper <= 0 ? interval_upper : lower_bound(x)
end

function first_nonconstant_tightening_algorithm(
    x::AbstractArray{T},
    constant_mask::AbstractArray{Bool},
    nta::Union{TighteningAlgorithm,Nothing},
)::TighteningAlgorithm where {T<:JuMPLinearType}
    first_nonconstant_index = findfirst(!, constant_mask)
    return first_nonconstant_index === nothing ? interval_arithmetic :
           get_tightening_algorithm(x[first_nonconstant_index], nta)
end

# A ReLU whose upper bound is nonpositive is fixed inactive, so the lower solve is skipped and the
# upper value is reused as the lower bound. `stage` is the algorithm credited with the skip.
function skip_lower_for_nonpositive_upper!(
    stats::Union{Nothing,VerificationStats},
    stage::TighteningAlgorithm,
    upper_value::Real,
)::Real
    record_bound_skip!(
        stats,
        stage,
        bound_name[lower_bound_type],
        SKIP_LOWER_SKIPPED_BY_NONPOSITIVE_UPPER,
    )
    return upper_value
end

# Credit the screen only when the model interval itself still crosses zero.
function record_screen_skip!(stats, algorithm, direction, model_lower, model_upper, screened_stable)
    if stats !== nothing &&
       screened_stable &&
       algorithm != interval_arithmetic &&
       model_lower < 0 < model_upper
        record_bound_skip!(
            stats,
            first_optimization_stage(algorithm),
            direction,
            SKIP_BACKWARD_PROVES_SIGN,
        )
        return true
    end
    return false
end

function lp_relu_upperbound(
    x::JuMPLinearType,
    constant_expression::Bool,
    interval_lower::Real,
    interval_upper::Real,
    requested_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
    model_lower::Real,
    model_upper::Real,
)::Real
    upper = bound_name[upper_bound_type]
    if record_screen_skip!(
        stats,
        requested_algorithm,
        upper,
        model_lower,
        model_upper,
        interval_upper <= 0 || interval_lower >= 0,
    )
        return interval_upper
    elseif record_interval_skip!(
        stats,
        requested_algorithm,
        upper,
        constant_expression,
        interval_upper <= 0,
    )
        return interval_upper
    elseif interval_lower >= 0
        record_bound_skip!(
            stats,
            first_optimization_stage(requested_algorithm),
            upper,
            SKIP_UPPER_SKIPPED_BY_NONNEGATIVE_INTERVAL_LOWER,
        )
        return interval_upper
    end
    # A relaxed LP can exceed a bound that holds on the true network. Check the LP
    # incumbent against its own domain, then intersect the two valid network bounds.
    return optimization_bound(
        x,
        lp,
        upper_bound_type,
        model_upper,
        stats;
        integrality_is_relaxed = true,
    )
end

function lp_relu_lowerbound(
    x::JuMPLinearType,
    constant_expression::Bool,
    interval_lower::Real,
    interval_upper::Real,
    lp_upper::Real,
    requested_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
    model_lower::Real,
    model_upper::Real,
)::Real
    lower = bound_name[lower_bound_type]
    if record_screen_skip!(
        stats,
        requested_algorithm,
        lower,
        model_lower,
        model_upper,
        interval_upper <= 0 || interval_lower >= 0,
    )
        return lp_upper <= 0 ? lp_upper : interval_lower
    elseif lp_upper <= 0
        stage =
            constant_expression ? interval_arithmetic :
            first_optimization_stage(requested_algorithm)
        return skip_lower_for_nonpositive_upper!(stats, stage, lp_upper)
    elseif record_interval_skip!(
        stats,
        requested_algorithm,
        lower,
        constant_expression,
        interval_lower >= 0,
    )
        return interval_lower
    end
    return optimization_bound(
        x,
        lp,
        lower_bound_type,
        model_lower,
        stats;
        integrality_is_relaxed = true,
    )
end

function requires_lp_relu_tightening(
    constant_expression::Bool,
    interval_lower::Real,
    interval_upper::Real,
    requested_algorithm::TighteningAlgorithm,
)::Bool
    return !constant_expression &&
           requested_algorithm != interval_arithmetic &&
           !(interval_upper <= 0 || interval_lower >= 0)
end

function lp_relu_bounds(
    x::AbstractArray{T},
    constant_mask::AbstractArray{Bool},
    interval_lower::AbstractArray{<:Real},
    interval_upper::AbstractArray{<:Real},
    requested_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
    show_progress_bar::Bool,
    model_lower,
    model_upper,
) where {T<:JuMPLinearType}
    function calculate_bounds()
        lp_upper = map_with_progress(
            (x_i, is_constant_i, l_i, u_i, ml, mu) -> lp_relu_upperbound(
                x_i,
                is_constant_i,
                l_i,
                u_i,
                requested_algorithm,
                stats,
                ml,
                mu,
            ),
            "  Tightening LP upper bounds: ",
            show_progress_bar,
            x,
            constant_mask,
            interval_lower,
            interval_upper,
            model_lower,
            model_upper,
        )
        lp_lower = map_with_progress(
            (x_i, is_constant_i, l_i, u_i, lp_u_i, ml, mu) -> lp_relu_lowerbound(
                x_i,
                is_constant_i,
                l_i,
                u_i,
                lp_u_i,
                requested_algorithm,
                stats,
                ml,
                mu,
            ),
            "  Tightening LP lower bounds: ",
            show_progress_bar,
            x,
            constant_mask,
            interval_lower,
            interval_upper,
            lp_upper,
            model_lower,
            model_upper,
        )
        return (lp_lower, lp_upper)
    end

    # Find the single model shared by every LP-tightened input in one pass, rejecting batches that
    # span more than one model. A layer with no LP-tightened inputs needs no integrality relaxation.
    model = nothing
    for index in eachindex(x)
        if requires_lp_relu_tightening(
            constant_mask[index],
            interval_lower[index],
            interval_upper[index],
            requested_algorithm,
        )
            element_model = owner_model(x[index])
            if model === nothing
                model = element_model
            elseif element_model !== model
                throw(ArgumentError("all LP-tightened ReLU inputs must belong to the same model"))
            end
        end
    end
    if model === nothing
        return calculate_bounds()
    end
    return relax_integrality_context(model, true) do _
        calculate_bounds()
    end
end

function mip_relu_upperbound(
    x::JuMPLinearType,
    lp_lower::Real,
    lp_upper::Real,
    stats::Union{Nothing,VerificationStats},
    solver_bound::Real,
)::Real
    if !(lp_lower < 0 < lp_upper)
        return lp_upper
    end
    return min(lp_upper, optimization_bound(x, mip, upper_bound_type, solver_bound, stats))
end

function mip_relu_lowerbound(
    x::JuMPLinearType,
    lp_lower::Real,
    lp_upper::Real,
    mip_upper::Real,
    stats::Union{Nothing,VerificationStats},
    solver_bound::Real,
)::Real
    if !(lp_lower < 0 < lp_upper)
        return lp_lower
    elseif mip_upper <= 0
        return skip_lower_for_nonpositive_upper!(stats, mip, mip_upper)
    end
    return max(lp_lower, optimization_bound(x, mip, lower_bound_type, solver_bound, stats))
end

function mip_relu_bounds(
    x::AbstractArray{T},
    lp_lower::AbstractArray{<:Real},
    lp_upper::AbstractArray{<:Real},
    requested_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
    show_progress_bar::Bool,
    solver_lower,
    solver_upper,
) where {T<:JuMPLinearType}
    requested_algorithm == mip || return (lp_lower, lp_upper)
    has_mip_candidate = any(l_i < 0 < u_i for (l_i, u_i) in zip(lp_lower, lp_upper))
    has_mip_candidate || return (lp_lower, lp_upper)

    mip_upper = map_with_progress(
        (x_i, l_i, u_i, bound) -> mip_relu_upperbound(x_i, l_i, u_i, stats, bound),
        "  Tightening MIP upper bounds: ",
        show_progress_bar,
        x,
        lp_lower,
        lp_upper,
        solver_upper,
    )
    mip_lower = map_with_progress(
        (x_i, l_i, u_i, mip_u_i, bound) ->
            mip_relu_lowerbound(x_i, l_i, u_i, mip_u_i, stats, bound),
        "  Tightening MIP lower bounds: ",
        show_progress_bar,
        x,
        lp_lower,
        lp_upper,
        mip_upper,
        solver_lower,
    )
    return (mip_lower, mip_upper)
end

function progressive_relu_bounds(
    x::AbstractArray{T},
    constant_mask::AbstractArray{Bool},
    requested_algorithm::TighteningAlgorithm,
    stats::Union{Nothing,VerificationStats},
    show_progress_bar::Bool,
    input_bounds = nothing,
) where {T<:JuMPLinearType}
    interval_upper = map_with_progress(
        upper_bound,
        "  Calculating interval upper bounds: ",
        show_progress_bar,
        x,
    )
    interval_lower = map_with_progress(
        interval_lowerbound_for_relu,
        "  Calculating interval lower bounds: ",
        show_progress_bar,
        x,
        interval_upper,
    )
    model_lower, model_upper = interval_lower, interval_upper
    if input_bounds !== nothing
        interval_lower, interval_upper = copy(model_lower), copy(model_upper)
        screen_lower, screen_upper = input_bounds
        for i in eachindex(x, screen_lower, screen_upper)
            # interval_lower can be a placeholder once the input is known to be nonpositive.
            interval_upper[i] <= 0 && continue
            l, u = max(interval_lower[i], screen_lower[i]), min(interval_upper[i], screen_upper[i])
            interval_lower[i], interval_upper[i] = consistent_relu_bounds(x[i], l, u)
        end
    end
    lp_lower, lp_upper = lp_relu_bounds(
        x,
        constant_mask,
        interval_lower,
        interval_upper,
        requested_algorithm,
        stats,
        show_progress_bar,
        model_lower,
        model_upper,
    )
    # Near-integral MIP incumbents can exceed an exact-network bound. Check incumbents
    # against the LP relaxation, and use the intersected bounds for pruning and the final result.
    network_lower = isnothing(input_bounds) ? lp_lower : max.(interval_lower, lp_lower)
    network_upper = isnothing(input_bounds) ? lp_upper : min.(interval_upper, lp_upper)
    return mip_relu_bounds(
        x,
        network_lower,
        network_upper,
        requested_algorithm,
        stats,
        show_progress_bar,
        lp_lower,
        lp_upper,
    )
end

function relu(x::T, l::Real, u::Real)::JuMP.AffExpr where {T<:JuMPLinearType}
    (l, u) = consistent_relu_bounds(x, l, u)

    if u <= 0
        # rectified value is always 0
        return zero(T)
    elseif u == l
        return one(T) * l
    elseif u < l
        error(
            MIPVerify.LOGGER,
            "Inconsistent upper and lower bounds even after using only interval arithmetic: u-l = $(u - l) is negative",
        )
    elseif l >= 0
        # rectified value is always x
        return x
    else
        # since we know that u!=l, x is not constant, and thus x must have an associated model
        model = owner_model(x)
        x_rect = @variable(model)
        a = @variable(model, binary = true)

        # refined big-M formulation that takes advantage of the knowledge
        # that lower and upper bounds  are different.
        @constraint(model, x_rect <= x + (-l) * (1 - a))
        @constraint(model, x_rect >= x)
        @constraint(model, x_rect <= u * a)
        @constraint(model, x_rect >= 0)

        # Manually set the bounds for x_rect so they can be used by downstream operations.
        set_lower_bound(x_rect, 0)
        set_upper_bound(x_rect, u)
        return x_rect
    end
end

@enum ReLUType split = 0 zero_output = -1 linear_in_input = 1 constant_output = 2

function get_relu_type(l::Real, u::Real)::ReLUType
    if u <= 0
        return zero_output
    elseif u == l
        return constant_output
    elseif l >= 0
        return linear_in_input
    else
        return split
    end
end

struct ReLUInfo
    lowerbounds::Array{Real}
    upperbounds::Array{Real}
end

function Base.show(io::IO, s::ReLUInfo)
    relutypes = get_relu_type.(s.lowerbounds, s.upperbounds)
    print(io, "  Behavior of ReLUs - ")
    for t in instances(ReLUType)
        n = count(x -> x == t, relutypes)
        print(io, "$t: $n")
        if t != last(instances(ReLUType))
            print(io, ", ")
        end
    end
end

function relu(x::JuMPLinearType)::JuMP.AffExpr
    inputs = [x]
    stats = get_verification_stats(inputs)
    constant_mask = is_constant.(inputs)
    tightening_algorithm = first_nonconstant_tightening_algorithm(inputs, constant_mask, nothing)
    l_array, u_array =
        progressive_relu_bounds(inputs, constant_mask, tightening_algorithm, stats, false)
    l = only(l_array)
    u = only(u_array)
    relu(x, l, u)
end

"""
$(SIGNATURES)
Expresses a rectified-linearity constraint: output is constrained to be equal to
`max(x, 0)`.
"""
function relu(
    x::AbstractArray{T};
    nta::Union{TighteningAlgorithm,Nothing} = nothing,
    stats::Union{Nothing,VerificationStats} = get_verification_stats(x),
)::Array{JuMP.AffExpr} where {T<:JuMPLinearType}
    return formulate_relu(x, nta, stats)
end

function formulate_relu(
    x::AbstractArray{T},
    nta,
    stats,
    input_bounds = nothing,
)::Array{JuMP.AffExpr} where {T<:JuMPLinearType}
    constant_mask = is_constant.(x)
    tightening_algorithm = first_nonconstant_tightening_algorithm(x, constant_mask, nta)
    log_bounds_summary::Bool =
        MIPVerify.LOGGER.levels[MIPVerify.LOGGER.level] > MIPVerify.LOGGER.levels["debug"]
    show_progress_bar::Bool = isinteractive() && log_bounds_summary

    layer_stats = if stats === nothing
        nothing
    else
        begin_relu_layer!(stats, size(x), tightening_algorithm)
    end

    bounds_start = time_ns()
    (l, u) = progressive_relu_bounds(
        x,
        constant_mask,
        tightening_algorithm,
        stats,
        show_progress_bar,
        input_bounds,
    )
    bounds_time = elapsed_seconds(bounds_start)

    if stats !== nothing
        # Repair inconsistent bounds before classifying phases. The scalar ReLU below repeats
        # this repair on its inputs, but the recorded phase counts need the repaired bounds.
        consistent_bounds = consistent_relu_bounds.(x, l, u)
        l = first.(consistent_bounds)
        u = last.(consistent_bounds)
    end

    if log_bounds_summary
        reluinfo = ReLUInfo(l, u)
        Memento.info(MIPVerify.LOGGER, "$reluinfo")
    end

    constraint_start = time_ns()
    x_r = map_with_progress(relu, "  Imposing relu constraint: ", show_progress_bar, x, l, u)
    if stats !== nothing
        relutypes = get_relu_type.(l, u)
        finish_relu_layer!(
            stats,
            layer_stats,
            bounds_time,
            elapsed_seconds(constraint_start),
            count(==(zero_output), relutypes),
            count(==(linear_in_input), relutypes),
            count(==(constant_output), relutypes),
            count(==(split), relutypes),
        )
    end
    return x_r
end

function masked_relu(x::T, m::Real)::T where {T<:Real}
    if m < 0
        zero(T)
    elseif m > 0
        x
    else
        relu(x)
    end
end

function masked_relu(x::AbstractArray{<:Real}, m::AbstractArray{<:Real})
    masked_relu.(x, m)
end

function masked_relu(x::T, m::Real)::JuMP.AffExpr where {T<:JuMPLinearType}
    if m < 0
        zero(T)
    elseif m > 0
        x
    else
        relu(x)
    end
end

"""
$(SIGNATURES)
Expresses a masked rectified-linearity constraint, with three possibilities depending on
the value of the mask. Output is constrained to be:
```
1) max(x, 0) if m=0,
2) 0 if m<0
3) x if m>0
```
"""
function masked_relu(
    x::AbstractArray{<:JuMPLinearType},
    m::AbstractArray{<:Real};
    nta::Union{TighteningAlgorithm,Nothing} = nothing,
)::Array{JuMP.AffExpr}
    @assert(size(x) == size(m))
    s = size(m)
    stats = get_verification_stats(x)
    # We add the constraints corresponding to the active ReLUs to the model
    zero_idx = Iterators.filter(i -> m[i] == 0, CartesianIndices(s)) |> collect
    d = Dict(zip(zero_idx, relu(x[zero_idx], nta = nta, stats = stats)))

    # We determine the output of the masked relu, which is either:
    #  1) the output of the relu that we have previously determined when adding the
    #     constraints to the model.
    #  2, 3) the result of applying the (elementwise) masked_relu function.
    output = map(i -> m[i] == 0 ? d[i] : masked_relu(x[i], m[i]), CartesianIndices(s))
    if stats !== nothing
        # `relu` recorded a layer covering only the unmasked entries; widen it to the full
        # layer shape and add the entries whose phase the mask fixes.
        layer_stats = stats.relu_layers[end]
        layer_stats.input_shape = size(x)
        layer_stats.num_zero_output += count(<(0), m)
        layer_stats.num_linear_in_input += count(>(0), m)
    end
    return output
end

function maximum(xs::AbstractArray{T})::T where {T<:Real}
    return Base.maximum(xs)
end

function maximum_of_constants(xs::AbstractArray{T}) where {T<:JuMPLinearType}
    @assert all(is_constant.(xs))
    max_val = map(x -> x.constant, xs) |> maximum
    return one(JuMP.VariableRef) * max_val
end

function log_maximum_candidate_count(model::Model, num_candidates::Integer, num_inputs::Integer)
    counter_key = :MIPVerifyMaximumCallCount
    call_count = get(model.ext, counter_key, 0) + 1
    model.ext[counter_key] = call_count

    log_message = "Maximum call #$(call_count): $(num_candidates) of $(num_inputs) inputs can still attain the maximum."
    if call_count == 1
        Memento.info(MIPVerify.LOGGER, log_message)
    else
        Memento.debug(MIPVerify.LOGGER, log_message)
    end
end

"""
$(SIGNATURES)
Expresses a maximization constraint: output is constrained to be equal to `max(xs)`.
"""
function maximum(xs::AbstractArray{T})::JuMP.AffExpr where {T<:JuMPLinearType}
    if length(xs) == 1
        return xs[1]
    end

    constant_mask = is_constant.(xs)
    if all(constant_mask)
        return maximum_of_constants(xs)
    end
    # at least one of xs is not constant.
    model = owner_model(xs)

    # Every non-constant element has to belong to `model`, because the relaxation hoisted below is
    # applied to that one model while every bound call is told the relaxation is in place. An
    # element owned by a second model would solve unrelaxed, report no duals, and quietly fall back
    # to its interval bound. Rejecting it here names the real problem; left alone it surfaces later
    # and less directly, when the max formulation constrains variables across the two models.
    # `lp_relu_bounds` rejects a mixed batch the same way.
    for index in eachindex(xs)
        constant_mask[index] && continue
        owner_model(xs[index]) === model || throw(
            ArgumentError("all non-constant inputs to `maximum` must belong to the same model"),
        )
    end

    # Relax integrality once for this whole call rather than once per bound solve. Left to itself,
    # `optimization_bound` relaxes integrality before each LP solve and restores it afterwards, and
    # both halves of that cycle walk every variable in the model, so the cost of a single bound
    # scales with the size of the model. Hoisting the relaxation replaces the 2 * length(xs) cycles
    # this call would otherwise pay with one. `lp_relu_bounds` hoists it the same way for the
    # neurons of a ReLU layer. A caller that invokes `maximum` in a loop still pays one cycle per
    # call: #280 tracks that case for the windows of a MaxPool layer.
    #
    # Only `lp` tightening can be hoisted. `mip` tightening has to solve with the integrality
    # constraints present, and a relaxation held across those solves would quietly turn them into
    # LP solves; `tight_bound` rejects that combination outright.
    #
    # The decision to hoist is made once, from the first non-constant element, so every bound call
    # below is given that same algorithm explicitly rather than left to re-derive its own. Passing
    # it keeps the two in step by construction. Constant elements are unaffected: they resolve to
    # `interval_arithmetic` regardless of what is passed, and skip their solves either way.
    tightening_algorithm = first_nonconstant_tightening_algorithm(xs, constant_mask, nothing)
    hoist_relaxation = tightening_algorithm == lp
    us, ls = relax_integrality_context(model, hoist_relaxation) do _
        upper = map_with_progress(
            x -> tight_upperbound(
                x;
                nta = tightening_algorithm,
                integrality_is_relaxed = hoist_relaxation,
            ),
            "  Calculating upper bounds: ",
            isinteractive(),
            xs,
        )
        lower = map_with_progress(
            x -> tight_lowerbound(
                x;
                nta = tightening_algorithm,
                integrality_is_relaxed = hoist_relaxation,
            ),
            "  Calculating lower bounds: ",
            isinteractive(),
            xs,
        )
        return (upper, lower)
    end

    l = Base.maximum(ls)
    u = Base.maximum(us)

    if l == u
        return one(T) * l
        Memento.info(MIPVerify.LOGGER, "Output of maximum is constant.")
    end
    # at least one index will satisfy this property because of check above.
    active_indexes = findall(us .> l)
    log_maximum_candidate_count(model, length(active_indexes), length(xs))

    return maximum(xs[active_indexes], ls[active_indexes], us[active_indexes])
end

function maximum(
    xs::AbstractArray{T,1},
    ls::AbstractArray{<:Real,1},
    us::AbstractArray{<:Real,1},
)::JuMP.AffExpr where {T<:JuMPLinearType}

    @assert length(xs) > 0
    @assert length(xs) == length(ls)
    @assert length(xs) == length(us)

    if all(is_constant.(xs))
        return maximum_of_constants(xs)
    end
    # at least one of xs is not constant.
    model = owner_model(xs)
    if length(xs) == 1
        return first(xs)
    else
        l = Base.maximum(ls)
        u = Base.maximum(us)
        x_max = @variable(model, lower_bound = l, upper_bound = u)
        a = @variable(model, [1:length(xs)], binary = true)
        @constraint(model, sum(a) == 1)
        for (i, x) in enumerate(xs)
            umaxi = Base.maximum(us[1:end .!= i])
            @constraint(model, x_max <= x + (1 - a[i]) * (umaxi - ls[i]))
            @constraint(model, x_max >= x)
        end
        return x_max
    end
end

"""
$(SIGNATURES)
Expresses a one-sided maximization constraint: output is constrained to be at least
`max(xs)`.

Only use when you are minimizing over the output in the objective.

NB: If all of xs are constant, we simply return the largest of them.
"""
function maximum_ge(xs::AbstractArray{T})::JuMPLinearType where {T<:JuMPLinearType}
    @assert length(xs) > 0
    if all(is_constant.(xs))
        return maximum_of_constants(xs)
    end
    if length(xs) == 1
        return first(xs)
    end
    # at least one of xs is not constant.
    model = owner_model(xs)
    x_max = @variable(model)
    @constraint(model, x_max .>= xs)
    # In the standard flow x_max is only created after bound tightening has completed, but
    # declare the lower bound implied by the constraints above anyway: if a variable with no
    # finite declared bounds is present in a model during a later `certified_lp_bound` call,
    # any nonzero stationarity residual on it forces the certificate to be abandoned.
    implied_lower = maximum(lower_bound.(xs))
    isfinite(implied_lower) && set_lower_bound(x_max, implied_lower)
    return x_max
end

"""
$(SIGNATURES)
Expresses a one-sided absolute-value constraint: output is constrained to be at least as
large as `|x|`.

Only use when you are minimizing over the output in the objective.
"""
function abs_ge(x::JuMPLinearType)::JuMP.AffExpr
    if is_constant(x)
        return one(JuMP.VariableRef) * abs(x.constant)
    end
    model = owner_model(x)
    u = upper_bound(x)
    l = lower_bound(x)
    if u <= 0
        return -x
    elseif l >= 0
        return x
    else
        x_abs = @variable(model)
        @constraint(model, x_abs >= x)
        @constraint(model, x_abs >= -x)
        set_lower_bound(x_abs, 0)
        set_upper_bound(x_abs, max(-l, u))
        return x_abs
    end
end

function get_target_indexes(
    target_index::Integer,
    array_length::Integer;
    invert_target_selection::Bool = false,
)

    get_target_indexes(
        [target_index],
        array_length,
        invert_target_selection = invert_target_selection,
    )

end

function get_target_indexes(
    target_indexes::Array{<:Integer,1},
    array_length::Integer;
    invert_target_selection::Bool = false,
)::AbstractArray{<:Integer,1}

    @assert length(target_indexes) >= 1
    @assert all(target_indexes .>= 1) && all(target_indexes .<= array_length)

    invert_target_selection ? filter((x) -> x ∉ target_indexes, 1:array_length) : target_indexes
end

function get_vars_for_max_index(
    xs::Array{<:JuMPLinearType,1},
    target_indexes::Array{<:Integer,1},
    remaining_targets = target_indexes,
)::Tuple{JuMPLinearType,Array{<:JuMPLinearType,1}}

    @assert length(xs) >= 1

    target_vars = xs[Bool[i ∈ remaining_targets for i in 1:length(xs)]]
    nontarget_vars = xs[Bool[i ∉ target_indexes for i in 1:length(xs)]]

    maximum_target_var = length(target_vars) == 1 ? target_vars[1] : MIPVerify.maximum(target_vars)

    return (maximum_target_var, nontarget_vars)
end

# Before JuMP relaxes the model, a binary's [0, 1] limits may be implicit.
# Use the same variable domains as the LP certificate and round outward.
function target_margin_interval_upper(gap::JuMP.AffExpr)
    enclosure = IntervalArithmetic.interval(JuMP.constant(gap))
    for (coefficient, variable) in JuMP.linear_terms(gap)
        domain = variable_interval_or_nothing(variable)
        isnothing(domain) && return Inf
        enclosure += IntervalArithmetic.interval(coefficient) * domain
    end
    return upper_bound(enclosure)
end

# With one non-target, a rival can win only if its individual margin can reach
# the threshold. Relaxing the network gives an upper bound for each such margin.
function constrain_target_margins!(model, xs, target_indexes, reference_index, margin)
    reference = xs[reference_index]
    # Naming the reference avoids rounding coefficient differences when two
    # logits contain the same hidden variable. Its bounds also bound the LP
    # certificate's residual when a row dual is inexact.
    ref_var =
        @variable(model, lower_bound = lower_bound(reference), upper_bound = upper_bound(reference))
    @constraint(model, ref_var == reference)
    stats = get_verification_stats(model)
    gaps = [xs[i] - ref_var for i in target_indexes]
    upper = target_margin_interval_upper.(gaps)
    open = filter(eachindex(gaps)) do j
        # A gap contains the newly created reference variable even for a constant
        # rival. Only a strict interval cutoff can skip its LP; a tie is feasible.
        !record_interval_skip!(stats, lp, "upper", false, upper[j] < margin)
    end
    if !isempty(open)
        relax_integrality_context(model, true) do _
            filter!(open) do j
                bound = optimization_bound(
                    gaps[j],
                    lp,
                    upper_bound_type,
                    upper[j],
                    stats;
                    integrality_is_relaxed = true,
                )
                return !(bound < margin)
            end
        end
    end
    remaining = target_indexes[open]
    if isempty(remaining)
        # Every disjunct has a certificate. Encode the empty disjunction.
        @constraint(model, 0 * ref_var >= 1)
    else
        largest = MIPVerify.maximum(xs[remaining])
        @constraint(model, largest >= ref_var + margin)
    end
    return nothing
end

"""
$(SIGNATURES)

Imposes constraints ensuring that one of the elements at the target_indexes is (tied for) the
largest element of the array x. More specifically, we require `x[j] - x[i] ≥ margin` for
some `j ∈ target_indexes` and for all `i ∉ target_indexes`. When prior bounds exclude targets,
`remaining_targets` is the nonempty subset that can still satisfy the margin. Comparisons always
use the non-targets from the original selection.
"""
function set_max_indexes(
    model::Model,
    xs::Array{<:JuMPLinearType,1},
    target_indexes::Array{<:Integer,1};
    margin::Real = 0,
    remaining_targets = target_indexes,
)::Nothing

    !isempty(remaining_targets) && issubset(remaining_targets, target_indexes) ||
        throw(ArgumentError("remaining_targets must be a nonempty subset of target_indexes"))
    if haskey(model.ext, :MIPVerify) && model.ext[:MIPVerify].tightening_algorithm == target_lp
        nontargets = setdiff(eachindex(xs), target_indexes)
        if length(nontargets) == 1 && length(target_indexes) > 1
            return constrain_target_margins!(model, xs, remaining_targets, only(nontargets), margin)
        end
    end

    (maximum_target_var, nontarget_vars) =
        get_vars_for_max_index(xs, target_indexes, remaining_targets)

    # JuMP does not support strict inequalities; see 
    # https://github.com/jump-dev/JuMP.jl/blob/24c0409c5fa5cae6a4ae64b1c82ab5f83d55fbc6/src/macros/%40variable.jl#L516-L523
    # for more context.
    @constraint(model, nontarget_vars .<= maximum_target_var - margin)
    return nothing
end
