module BackwardBounds

import ..MIPVerify
using SparseArrays
using Random

# WK17a alternates affine layers and ReLUs. Convolutions have few input
# connections per output pixel. Store a column per output so backward
# propagation skips the full receptive field when its coefficient is zero.
struct AffineStage{T}
    weights::SparseMatrixCSC{T,Int} # one column per output
    bias::Vector{T}
end

function affine_stage(p::MIPVerify.Conv2d, ids)
    ndims(ids) == 4 || throw(DimensionMismatch("convolution requires a four-dimensional input"))
    n, h, w, channels = size(ids)
    fh, fw, inputs, outputs = size(p.filter)
    inputs == channels ||
        throw(DimensionMismatch("convolution channel count does not match its filter"))
    (oh, ow), (dy, dx) = MIPVerify.compute_output_parameters(h, w, fh, fw, p.stride, p.padding)
    out = LinearIndices((n, oh, ow, outputs))
    rows, cols, weights = Int[], Int[], Float64[]
    for pos in CartesianIndices(size(out))
        batch, y, x, channel = Tuple(pos)
        for c in 1:channels, j in 1:fw, i in 1:fh
            yy = (y-1)*p.stride+i-dy
            xx = (x-1)*p.stride+j-dx
            if 1 <= yy <= h && 1 <= xx <= w
                push!(rows, ids[batch, yy, xx, c])
                push!(cols, out[pos])
                push!(weights, p.filter[i, j, c, channel])
            end
        end
    end
    return AffineStage(
        sparse(rows, cols, weights, length(ids), length(out)),
        repeat(Float64.(p.bias); inner = n*oh*ow),
    ),
    size(out)
end

function affine_stage(p::MIPVerify.Linear, ids)
    size(p.matrix, 1) == length(ids) ||
        throw(DimensionMismatch("linear input size does not match its weights"))
    return AffineStage(sparse(Float64.(p.matrix[invperm(vec(ids)), :])), Float64.(p.bias)),
    size(p.bias)
end

function compile_stages(nn::MIPVerify.Sequential, shape)
    !isempty(nn.layers) || throw(ArgumentError("network must have affine layers"))
    stages = AffineStage{Float64}[]
    ids = reshape(1:prod(shape), shape)
    expect_relu = false
    flattened = false
    for p in nn.layers
        if p isa MIPVerify.Flatten
            expect_relu && throw(ArgumentError("Flatten must precede an affine layer"))
            flattened && throw(ArgumentError("only one Flatten layer is supported"))
            flattened = true
            sort(p.perm) == 1:ndims(ids) ||
                throw(DimensionMismatch("flatten permutation must match input dimensions"))
            ids = p(collect(ids))
        elseif p isa MIPVerify.ReLU
            expect_relu || throw(ArgumentError("Expected affine layer before ReLU"))
            expect_relu = false
        else
            expect_relu &&
                throw(ArgumentError("Adjacent affine layers require different input bounds"))
            p isa Union{MIPVerify.Conv2d,MIPVerify.Linear} ||
                throw(ArgumentError("only Conv2d, Linear, ReLU, and Flatten layers are supported"))
            values = p isa MIPVerify.Linear ? (p.matrix, p.bias) : (p.filter, p.bias)
            all(v -> eltype(v) <: Union{Float32,Float64} && all(isfinite, v), values) ||
                throw(ArgumentError("affine parameters must be finite Float32 or Float64 values"))
            stage, shape = affine_stage(p, ids)
            push!(stages, stage)
            ids = reshape(1:prod(shape), shape)
            expect_relu = true
        end
    end
    expect_relu || throw(ArgumentError("Expected a final affine layer"))
    return stages
end

# Outward rounding encloses the real affine sum. fma performs one rounding.
function interval_stage(stage, lo, hi)
    W = stage.weights
    lower, upper = copy(stage.bias), copy(stage.bias)
    for j in eachindex(lower)
        l, u = lower[j], upper[j]
        @inbounds for k in nzrange(W, j)
            i, w = rowvals(W)[k], nonzeros(W)[k]
            a, b = w >= 0 ? (lo[i], hi[i]) : (hi[i], lo[i])
            l = prevfloat(fma(w, a, l))
            u = nextfloat(fma(w, b, u))
        end
        lower[j], upper[j] = l, u
    end
    return lower, upper
end

# Base.mightalias is internal to Julia. It detects overlapping views that an
# identity check would miss. It can also reject disjoint index-vector views of one parent.
function require_disjoint_storage(a, b)
    Base.mightalias(a, b) && throw(ArgumentError("scratch storage overlaps an input vector"))
    return nothing
end

function backward_affine!(prev::AbstractVector{Float64}, stage, coeff, intercept)
    W = stage.weights
    axes(prev) == (axes(W, 1),) ||
        throw(DimensionMismatch("expected one coefficient per stage input"))
    axes(coeff) == (axes(W, 2),) ||
        throw(DimensionMismatch("expected one coefficient per stage output"))
    require_disjoint_storage(prev, coeff)
    fill!(prev, 0.0)
    for j in eachindex(coeff)
        a = coeff[j]
        iszero(a) && continue
        intercept = nextfloat(fma(a, stage.bias[j], intercept))
        @inbounds for k in nzrange(W, j)
            i, w = rowvals(W)[k], nonzeros(W)[k]
            # Previous activations (or input pixels) are nonnegative, so
            # rounding each coefficient upward preserves an affine upper bound.
            prev[i] = nextfloat(fma(a, w, prev[i]))
        end
    end
    return prev, intercept
end

function backward_relu!(coeff, intercept, lo, hi)
    for j in eachindex(coeff)
        a, l, u = coeff[j], lo[j], hi[j]
        if u <= 0
            coeff[j] = 0
        elseif l < 0 && !iszero(a)
            if a > 0
                # Choose a slope, then independently cover both endpoints of
                # a*ReLU. This remains valid when the secant slope rounds.
                k = clamp(a*(u/(u-l)), 0, a)
                offset = max(nextfloat(-k*l), nextfloat(nextfloat(a-k)*u))
                intercept = nextfloat(intercept+offset)
                coeff[j] = k
            elseif u < -l
                coeff[j] = 0
            end
        end
    end
    return intercept
end

function upper_at_box(coeff, intercept, lo, hi)
    for (i, a) in enumerate(coeff)
        iszero(a) && continue
        intercept = nextfloat(fma(a, a > 0 ? hi[i] : lo[i], intercept))
    end
    return intercept
end

"""
Construct an affine upper bound on a linear objective on the outputs of affine stage `last` over the pixel box.

`hidden` contains bounds on the inputs to each preceding ReLU. Propagating the
objective through affine layers and upper ReLU envelopes leaves an affine
function of the pixels, maximized at the appropriate box endpoint per pixel.
Optional Float64 scratch vectors must have one entry per input of their respective stages
and be disjoint from the objective and all hidden bounds. Consecutive stages need disjoint scratch vectors
because each reads the preceding step’s result. The alias check can conservatively reject
disjoint views that use index vectors into the same array. For `last >= 1`, a call with scratch
storage returns its plane in `buffers[1]`. Copy the plane to keep it across calls. For
`last == 0`, the plane is the original objective vector and the intercept is zero.
"""
function backward_plane(stages, last, coeff, hidden, buffers = nothing)
    if !isnothing(buffers)
        for k in 1:last
            buffer = buffers[k]
            require_disjoint_storage(buffer, coeff)
            for (lo, hi) in hidden
                require_disjoint_storage(buffer, lo)
                require_disjoint_storage(buffer, hi)
            end
        end
    end
    intercept = 0.0
    for k in last:-1:1
        prev = isnothing(buffers) ? Vector{Float64}(undef, size(stages[k].weights, 1)) : buffers[k]
        coeff, intercept = backward_affine!(prev, stages[k], coeff, intercept)
        if k > 1
            intercept = backward_relu!(coeff, intercept, hidden[k-1]...)
        end
    end
    return coeff, intercept
end

function backward_upper(stages, last, coeff, hidden, input_lo, input_hi, buffers)
    plane, intercept = backward_plane(stages, last, coeff, hidden, buffers)
    return upper_at_box(plane, intercept, input_lo, input_hi)
end

function margin_plane(stages, hidden, reference, target)
    coeff = zeros(length(stages[end].bias))
    coeff[target], coeff[reference] = 1, -1
    return backward_plane(stages, length(stages), coeff, hidden)
end

function margin_upper(stages, hidden, input_lo, input_hi, reference, target, corners = nothing)
    plane, intercept = margin_plane(stages, hidden, reference, target)
    bound = upper_at_box(plane, intercept, input_lo, input_hi)
    if corners !== nothing && bound >= 0
        corners[target] = plane .> 0
    end
    return bound
end

"""
Return preactivation bounds for each hidden layer and the enclosing input box.

Start with forward interval arithmetic. For later layers, tighten each unit by
propagating its positive and negative objectives back to the input box, using
only the bounds already established for earlier layers.
"""
function hidden_bounds(stages, x; radius::Float64 = 0.1)
    all(v -> isfinite(v) && 0 <= v <= 1, x) ||
        throw(ArgumentError("input pixels must be finite values in [0, 1]"))
    isfinite(radius) && radius >= 0 || throw(ArgumentError("radius must be finite and nonnegative"))
    radius = min(radius, 1.0)
    # The center, decimal radius and endpoint arithmetic each contribute at
    # most one ulp at unit scale on [0,1]. Widen by four before clipping.
    input_lo = max.(0.0, vec(x) .- radius .- 4eps())
    input_hi = min.(1.0, vec(x) .+ radius .+ 4eps())
    lo, hi = input_lo, input_hi
    hidden = Tuple{Vector{Float64},Vector{Float64}}[]
    for (k, stage) in enumerate(stages[1:(end-1)])
        l, u = interval_stage(stage, lo, hi)
        if k > 1
            # Each direction overwrites the coefficients at every preceding stage.
            buffers = [Vector{Float64}(undef, size(stages[i].weights, 1)) for i in 1:k]
            coeff = zeros(length(u))
            for j in eachindex(u)
                u[j] <= 0 && continue
                coeff[j] = 1
                u[j] =
                    min(u[j], backward_upper(stages, k, coeff, hidden, input_lo, input_hi, buffers))
                if !(u[j] <= 0)
                    coeff[j] = -1
                    l[j] = max(
                        l[j],
                        -backward_upper(stages, k, coeff, hidden, input_lo, input_hi, buffers),
                    )
                end
                coeff[j] = 0
            end
        end
        push!(hidden, (l, u))
        lo, hi = max.(l, 0), max.(u, 0)
    end
    return hidden, input_lo, input_hi
end

function margin_bounds(stages, y, hidden, input_lo, input_hi, corners = nothing)
    return [
        j == y ? -Inf : margin_upper(stages, hidden, input_lo, input_hi, y, j, corners) for
        j in eachindex(stages[end].bias)
    ]
end

margin_bounds(stages, x, y) = margin_bounds(stages, y, hidden_bounds(stages, x)...)

# The bounds apply only to the input box that produced them. Build a new
# network per image so a later solve cannot reuse another image's bounds.
struct PreboundedReLU <: MIPVerify.Layer
    tightening_algorithm::MIPVerify.TighteningAlgorithm
    lower::Vector{Float64}
    upper::Vector{Float64}
end

(p::PreboundedReLU)(x::Array{<:Real}) = MIPVerify.relu(x)
function (p::PreboundedReLU)(x::Array{<:MIPVerify.JuMPLinearType})
    lower = reshape(p.lower, size(x))
    upper = reshape(p.upper, size(x))
    stats = MIPVerify.get_verification_stats(x)
    if p.tightening_algorithm in (MIPVerify.lp, MIPVerify.mip)
        return MIPVerify.formulate_relu(x, p.tightening_algorithm, stats, (lower, upper))
    end
    layer = MIPVerify.begin_relu_layer!(stats, size(x), MIPVerify.interval_arithmetic)
    layer !== nothing && (layer.tightening_algorithm = "backward")
    bounds_start = time_ns()
    bounds = map(x, lower, upper) do expr, l, u
        # JuMP may have combined shared terms or reduced the input to a constant.
        if !isnothing(stats)
            for direction in (MIPVerify.lower_bound_type, MIPVerify.upper_bound_type)
                MIPVerify.record_interval_skip!(
                    stats,
                    MIPVerify.interval_arithmetic,
                    MIPVerify.bound_name[direction],
                    MIPVerify.is_constant(expr),
                    false,
                )
            end
        end
        interval = MIPVerify.IntervalArithmetic.interval(expr)
        MIPVerify.consistent_relu_bounds(
            expr,
            max(l, MIPVerify.lower_bound(interval)),
            min(u, MIPVerify.upper_bound(interval)),
        )
    end
    lower, upper = first.(bounds), last.(bounds)
    bounds_time = MIPVerify.elapsed_seconds(bounds_start)
    constraints_start = time_ns()
    output = MIPVerify.relu.(x, lower, upper)
    phases = MIPVerify.get_relu_type.(lower, upper)
    MIPVerify.finish_relu_layer!(
        stats,
        layer,
        bounds_time,
        MIPVerify.elapsed_seconds(constraints_start),
        count(==(MIPVerify.zero_output), phases),
        count(==(MIPVerify.linear_in_input), phases),
        count(==(MIPVerify.constant_output), phases),
        count(==(MIPVerify.split), phases),
    )
    return output
end

function bounded_fallback_network(nn, hidden, algorithm)
    layers = copy(nn.layers)
    relus = findall(layer -> layer isa MIPVerify.ReLU, layers)
    length(relus) == length(hidden) || error("A bound pair is required for every ReLU layer")
    for (i, bounds) in zip(relus, hidden)
        tightening = something(layers[i].tightening_algorithm, algorithm)
        layers[i] = PreboundedReLU(tightening, bounds...)
    end
    return MIPVerify.Sequential(layers, nn.UUID)
end

function forward(stages, x)
    act = Vector{Float64}[vec(x)]
    for (k, stage) in enumerate(stages)
        a = transpose(stage.weights) * act[end] + stage.bias
        push!(act, k == length(stages) ? a : max.(a, 0))
    end
    return act
end

reference_labels(y::Integer) = (y,)
reference_labels(labels) = labels

# A rounded subtraction can cross the requested threshold by one ulp. For zero
# margin, comparing the endpoints directly also preserves provable exact ties.
gap_at_least(lower, upper, margin) =
    iszero(margin) ? lower >= upper : prevfloat(lower - upper) >= margin
gap_below(upper, lower, margin) = iszero(margin) ? upper < lower : nextfloat(upper - lower) < margin

# Verify the positive margin over a singleton box with outward rounding.
function confirms_witness(stages, z, y, j; margin = 0)
    lo = hi = z
    for (k, stage) in enumerate(stages)
        lo, hi = interval_stage(stage, lo, hi)
        if k < length(stages)
            lo, hi = max.(lo, 0), max.(hi, 0)
        end
    end
    reference = maximum(i -> hi[i], reference_labels(y))
    return iszero(margin) ? lo[j] > reference : gap_at_least(lo[j], reference, margin)
end

# Round witness endpoints inward with respect to the stored pixels and Float64 budget.
function compute_witness_box(x; radius::Float64 = 0.1)
    Q = Rational{BigInt}
    isfinite(radius) && radius >= 0 || throw(ArgumentError("radius must be finite and nonnegative"))
    exact_radius = Q(radius)
    pixels = vec(x)
    lower, upper = zeros(length(pixels)), zeros(length(pixels))
    for i in eachindex(pixels)
        center = Q(pixels[i])
        l, u = max(Q(0), center - exact_radius), min(Q(1), center + exact_radius)
        lower[i], upper[i] = Float64(l), Float64(u)
        Q(lower[i]) < l && (lower[i] = nextfloat(lower[i]))
        Q(upper[i]) > u && (upper[i] = prevfloat(upper[i]))
    end
    return lower, upper
end

# MNIST reuses the same 256 centers. Compute their exact inward rounding once.
const BYTE_WITNESS_LOWER, BYTE_WITNESS_UPPER = compute_witness_box(collect(0:255) ./ 255)

function witness_box(x; radius::Float64 = 0.1)
    pixels = vec(x)
    bytes = round.(Int, 255 .* pixels)
    if radius == 0.1 &&
       all(i -> 0 <= bytes[i] <= 255 && pixels[i] == bytes[i] / 255, eachindex(pixels))
        indices = bytes .+ 1
        return BYTE_WITNESS_LOWER[indices], BYTE_WITNESS_UPPER[indices]
    end
    return compute_witness_box(x; radius)
end

# A screen owns its rational weights. Only an ambiguous score comparison builds them.
exact_stage_cache() = Ref{Vector{AffineStage{Rational{BigInt}}}}()

function exact_scores(stages, z, cache = exact_stage_cache())
    Q = Rational{BigInt}
    if !isassigned(cache)
        cache[] = [AffineStage(Q.(stage.weights), Q.(stage.bias)) for stage in stages]
    end
    values = Q.(z)
    for (k, stage) in enumerate(cache[])
        values = transpose(stage.weights) * values + stage.bias
        k < length(stages) && (values = max.(values, 0))
    end
    return values
end

# Accept equality when the interval endpoints prove it. Overlapping intervals
# require exact evaluation unless every target is already ruled out.
function check_witness(
    stages,
    z,
    y,
    lower,
    upper;
    exact_stages = exact_stage_cache(),
    targets = setdiff(eachindex(stages[end].bias), y),
    margin = 0,
)
    length(z) == length(lower) || return "invalid"
    all(isfinite, z) && all(lower .<= z .<= upper) || return "invalid"
    lo = hi = z
    for (k, stage) in enumerate(stages)
        lo, hi = interval_stage(stage, lo, hi)
        if k < length(stages)
            lo, hi = max.(lo, 0), max.(hi, 0)
        end
    end
    refs = reference_labels(y)
    reference_upper = maximum(i -> hi[i], refs)
    any(gap_at_least(lo[j], reference_upper, margin) for j in targets) && return "outward_interval"
    reference_lower = maximum(i -> lo[i], refs)
    all(gap_below(hi[j], reference_lower, margin) for j in targets) && return "invalid"
    scores = exact_scores(stages, z, exact_stages)
    threshold = maximum(i -> scores[i], refs) + Rational{BigInt}(margin)
    return any(scores[j] >= threshold for j in targets) ? "exact_rational" : "invalid"
end

# A solver point can miss the exact box or output constraint by its feasibility
# tolerance. Clip into the exact box, then try nearby projected gradient steps.
# Every returned point is independently checked; search failure proves nothing.
function repair_witness(
    stages,
    x,
    proposed,
    y;
    radius::Float64 = 0.1,
    exact_stages = exact_stage_cache(),
    targets = setdiff(eachindex(stages[end].bias), y),
    margin = 0,
)
    proposed === nothing && return nothing
    length(proposed) == length(x) && all(isfinite, proposed) || return nothing
    lower, upper = witness_box(x; radius)
    z = clamp.(vec(proposed), lower, upper)
    proof = check_witness(stages, z, y, lower, upper; targets, margin, exact_stages)
    proof != "invalid" && return (witness = reshape(z, size(x)), proof = proof)
    for step in (1e-9, 1e-7, 1e-5, 1e-3, 0.02)
        act = forward(stages, z)
        target = targets[argmax(act[end][targets])]
        gradient = zeros(length(act[end]))
        reference = argmax(i -> act[end][i], reference_labels(y))
        gradient[target], gradient[reference] = 1, -1
        for k in reverse(eachindex(stages))
            gradient = stages[k].weights * gradient
            k > 1 && (gradient[act[k] .<= 0] .= 0)
        end
        trial = clamp.(z + step * sign.(gradient), lower, upper)
        proof = check_witness(stages, trial, y, lower, upper; targets, margin, exact_stages)
        proof != "invalid" && return (witness = reshape(trial, size(x)), proof = proof)
        current = act[end][target] - act[end][reference]
        scores = last(forward(stages, trial))
        if maximum(scores[targets]) - maximum(i -> scores[i], reference_labels(y)) > current
            z = trial
        end
    end
    return nothing
end

function find_box_witness(stages, x, y, targets, lo, hi; margin = 0, rng = MersenneTwister(1))
    for j in targets
        for start in 1:4
            z = start == 1 ? copy(vec(x)) : lo + (hi-lo) .* rand(rng, length(lo))
            for _ in 1:32
                act = forward(stages, z)
                reference = argmax(i -> act[end][i], reference_labels(y))
                if act[end][j] - act[end][reference] >= margin &&
                   confirms_witness(stages, z, y, j; margin)
                    return reshape(z, size(x))
                end
                g = zeros(length(act[end]))
                g[j], g[reference] = 1, -1
                for k in reverse(eachindex(stages))
                    g = stages[k].weights * g
                    if k > 1
                        g[act[k] .<= 0] .= 0
                    end
                end
                next = clamp.(z .+ 0.02 .* sign.(g), lo, hi)
                next == z && break
                z = next
            end
        end
    end
    return nothing
end

# Check the maximizing corner of each open rival before running PGD.
function search_checked_witness(
    stages,
    x,
    y,
    bounds,
    corners;
    radius::Float64 = 0.1,
    exact_stages = exact_stage_cache(),
    targets = setdiff(eachindex(bounds), y),
    margin = 0,
)
    lower, upper = witness_box(x; radius)
    for target in sortperm(bounds; rev = true)
        bounds[target] < margin && break
        point = ifelse.(corners[target], upper, lower)
        proof = check_witness(stages, point, y, lower, upper; targets, margin, exact_stages)
        if proof != "invalid"
            return (
                witness = reshape(point, size(x)),
                proof = proof,
                source = "corner",
                repaired = false,
            )
        end
    end
    open_targets = filter(j -> bounds[j] >= margin, sortperm(bounds; rev = true))
    proposed = find_box_witness(stages, x, y, open_targets, lower, upper; margin)
    checked = repair_witness(stages, x, proposed, y; radius, targets, margin, exact_stages)
    checked === nothing && return nothing
    return (; checked..., source = "ascent", repaired = vec(checked.witness) != vec(proposed))
end


# Preparing a point check only compiles the layers. It does not bound any neuron
# over the perturbation box or search for candidates.
function prepare_witness_check(nn, input, non_targets, targets; radius, margin)
    margin isa Union{Integer,AbstractFloat,Rational} && isfinite(margin) || return nothing
    nn isa MIPVerify.Sequential && input isa Array{Float64} && radius isa Float64 || return nothing
    isfinite(radius) && radius >= 0 && all(v -> isfinite(v) && 0 <= v <= 1, input) || return nothing
    stages = try
        compile_stages(nn, size(input))
    catch error
        error isa Union{ArgumentError,DimensionMismatch} || rethrow()
        return nothing
    end
    count = length(stages[end].bias)
    refs = reference_labels(non_targets)
    isempty(refs) && return nothing
    all(i -> i isa Integer && 1 <= i <= count, refs) || return nothing
    selected = collect(targets)
    all(j -> j isa Integer && 1 <= j <= count && j ∉ refs, selected) || return nothing
    selected = unique(Int.(selected))
    isempty(selected) && return nothing
    return (;
        stages,
        non_targets = refs,
        targets = selected,
        exact_stages = exact_stage_cache(),
        radius,
        margin,
    )
end

"""
    screen(nn, input, non_targets, targets; radius=0.1, margin=0)

Bound each requested target score minus the highest non-target score.
Return `nothing` when the network or numeric representation is unsupported. Supported
networks alternate finite Float32/Float64 Conv2d/Linear and ReLU layers, optionally flattening
once before an affine layer. Pixels must be Float64 values in [0, 1].

The result retains the hidden bounds and corner choices for witness search or a later
solver model. Only requested targets appear in `bounds`; other entries are `-Inf`.
"""
function screen(nn, input, non_targets, targets; radius = 0.1, margin = 0)
    check = prepare_witness_check(nn, input, non_targets, targets; radius, margin)
    return isnothing(check) ? nothing : screen(check, input)
end

# Combine the two output columns once. Only a surviving pair needs its
# coefficients propagated through the hidden layers to obtain a pixel corner.
function screened_margin(
    stages,
    hidden,
    reference,
    target,
    lo,
    hi,
    input_lower,
    input_upper,
    margin,
)
    output = last(stages)
    objective = zeros(length(output.bias))
    objective[target], objective[reference] = 1, -1
    plane, intercept = backward_affine!(similar(lo), output, objective, 0.0)
    bound = upper_at_box(plane, intercept, lo, hi)
    if isempty(hidden) || (isfinite(bound) && bound < margin)
        return plane, bound
    end
    for k in length(hidden):-1:1
        intercept = backward_relu!(plane, intercept, hidden[k]...)
        buffer = Vector{Float64}(undef, size(stages[k].weights, 1))
        plane, intercept = backward_affine!(buffer, stages[k], plane, intercept)
    end
    return plane, upper_at_box(plane, intercept, input_lower, input_upper)
end

function screen(check::NamedTuple, input)
    (; stages, non_targets, targets, radius, margin) = check
    hidden, input_lower, input_upper = hidden_bounds(stages, input; radius)
    all(pair -> all(isfinite, pair[1]) && all(isfinite, pair[2]), hidden) || return nothing
    lo, hi =
        isempty(hidden) ? (input_lower, input_upper) :
        (max.(0, last(hidden)[1]), max.(0, last(hidden)[2]))
    score_lower, score_upper = interval_stage(last(stages), lo, hi)
    reference_lower = maximum(i -> score_lower[i], non_targets)
    corners = Dict{Int,BitVector}()
    bounds = fill(-Inf, length(stages[end].bias))
    for target in targets
        # A target must clear every non-target. Compare with the largest lower bound.
        interval_upper = nextfloat(score_upper[target] - reference_lower)
        if isfinite(interval_upper) && interval_upper < margin
            bounds[target] = interval_upper
            continue
        end
        # One impossible comparison excludes the target. Otherwise keep the
        # maximizing corner of its tightest pairwise upper bound.
        upper = Inf
        for reference in non_targets
            plane, bound = screened_margin(
                stages,
                hidden,
                reference,
                target,
                lo,
                hi,
                input_lower,
                input_upper,
                margin,
            )
            isfinite(bound) || return nothing
            if bound < upper
                upper = bound
                upper < margin && break
                corners[target] = plane .> 0
            end
        end
        bounds[target] = upper
    end
    return (; check..., hidden, input_lower, input_upper, bounds, corners)
end

function check_witness(check::NamedTuple, input, point)
    lower, upper = witness_box(input; radius = check.radius)
    return check_witness(
        check.stages,
        vec(point),
        check.non_targets,
        lower,
        upper;
        check.targets,
        check.exact_stages,
        check.margin,
    )
end

search_checked_witness(result::NamedTuple, input) = search_checked_witness(
    result.stages,
    input,
    result.non_targets,
    result.bounds,
    result.corners;
    radius = result.radius,
    targets = result.targets,
    exact_stages = result.exact_stages,
    margin = result.margin,
)

function repair_witness(result::NamedTuple, input, proposed)
    checked = repair_witness(
        result.stages,
        input,
        proposed,
        result.non_targets;
        radius = result.radius,
        targets = result.targets,
        exact_stages = result.exact_stages,
        margin = result.margin,
    )
    !isnothing(checked) && return checked
    isnothing(proposed) && return nothing
    length(proposed) == length(input) && all(isfinite, proposed) || return nothing

    # At a corner or a change of the highest non-target, a short local repair can stall.
    # Use a separate random stream so repair explores new starts after a failed pre-solver search.
    lo, hi = witness_box(input; radius = result.radius)
    start = reshape(clamp.(vec(proposed), lo, hi), size(input))
    candidate = find_box_witness(
        result.stages,
        start,
        result.non_targets,
        result.targets,
        lo,
        hi;
        result.margin,
        rng = MersenneTwister(2),
    )
    isnothing(candidate) && return nothing
    proof = check_witness(result, input, candidate)
    return proof == "invalid" ? nothing : (witness = candidate, proof = proof)
end

end # module BackwardBounds
