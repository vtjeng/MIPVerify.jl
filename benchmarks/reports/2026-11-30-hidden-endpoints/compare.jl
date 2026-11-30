using MIPVerify
using CSV, DataFrames

const BB = MIPVerify.BackwardBounds

# Replay each comparison against the ranges hidden_bounds actually kept.
function compare_layer(stages, layer, hidden, input_lo, input_hi)
    lo, hi = layer == 1 ? (input_lo, input_hi) : map(v -> max.(v, 0), hidden[layer-1])
    lower, upper = BB.interval_stage(stages[layer], lo, hi)
    kept_lower, kept_upper = hidden[layer]
    upper_forward = upper_backward = upper_tie = 0
    lower_forward = lower_backward = lower_tie = 0
    inactive_forward = count(<=(0), upper)
    inactive_backward = 0
    max_upper_forward_gain = max_lower_forward_gain = 0.0
    if layer == 1
        @assert (lower, upper) == hidden[layer]
    else
        preceding = hidden[1:(layer-1)]
        buffers = [zeros(size(stage.weights, 1)) for stage in stages[1:layer]]
        coeff = zeros(length(upper))
        for j in eachindex(upper)
            if upper[j] <= 0
                @assert (lower[j], upper[j]) == (kept_lower[j], kept_upper[j])
                continue
            end
            coeff[j] = 1
            b = BB.backward_upper(stages, layer, coeff, preceding, input_lo, input_hi, buffers)
            @assert isfinite(b) && kept_upper[j] == min(upper[j], b)
            max_upper_forward_gain = max(max_upper_forward_gain, b - upper[j])
            upper_forward += upper[j] < b
            upper_backward += b < upper[j]
            upper_tie += upper[j] == b
            if kept_upper[j] <= 0
                inactive_backward += 1
                @assert lower[j] == kept_lower[j]
            else
                coeff[j] = -1
                b = -BB.backward_upper(stages, layer, coeff, preceding, input_lo, input_hi, buffers)
                @assert isfinite(b) && kept_lower[j] == max(lower[j], b)
                max_lower_forward_gain = max(max_lower_forward_gain, lower[j] - b)
                lower_forward += lower[j] > b
                lower_backward += b > lower[j]
                lower_tie += lower[j] == b
            end
            coeff[j] = 0
        end
        @assert upper_forward + upper_backward + upper_tie == length(upper) - inactive_forward
        @assert lower_forward + lower_backward + lower_tie ==
                length(upper) - inactive_forward - inactive_backward
    end
    return (;
        neurons = length(upper),
        inactive_forward,
        inactive_backward,
        upper_forward,
        upper_backward,
        upper_tie,
        lower_forward,
        lower_backward,
        lower_tie,
        max_upper_forward_gain,
        max_lower_forward_gain,
    )
end

function main()
    data = MIPVerify.read_datasets("MNIST").test
    rows = NamedTuple[]
    for model in ("WK17a", "RSL18a")
        nn = MIPVerify.get_example_network_params("MNIST.$(model)_linf0.1_authors")
        stages = BB.compile_stages(nn, size(MIPVerify.get_image(data, 1)))
        for image in 1:100
            x = MIPVerify.get_image(data, image)
            hidden, lo, hi = BB.hidden_bounds(stages, x; radius = 0.1)
            for layer in eachindex(hidden)
                push!(
                    rows,
                    (; model, image, layer, compare_layer(stages, layer, hidden, lo, hi)...),
                )
            end
        end
    end
    df = DataFrame(rows)
    CSV.write(joinpath(@__DIR__, "by-image.csv"), df)
    println(
        combine(
            groupby(df, [:model, :layer]),
            names(df)[4:(end-2)] .=> sum,
            names(df)[(end-1):end] .=> maximum,
            :upper_forward => (v -> count(>(0), v)) => :images_upper_forward,
            :lower_forward => (v -> count(>(0), v)) => :images_lower_forward;
            renamecols = false,
        ),
    )
end

main()
