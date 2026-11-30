using CSV, MIPVerify, LinearAlgebra
BLAS.set_num_threads(1)
const BB = MIPVerify.BackwardBounds

# Record counterfactual bounds even when the normal verifier would stop early.
# Only the timed public calls exercise witness search and the solver.
function measure_bounds(lane, lanes, dest)
    data = MIPVerify.read_datasets("MNIST").test
    rows = NamedTuple[]
    for (name, count) in [("WK17a", 2000), ("RSL18a", 100)]
        nn = MIPVerify.get_example_network_params("MNIST.$(name)_linf0.1_authors")
        stages = BB.compile_stages(nn, size(MIPVerify.get_image(data, 1)))
        for image in lane:lanes:count
            x = MIPVerify.get_image(data, image)
            reference = MIPVerify.get_label(data, image) + 1
            argmax(vec(nn(x))) == reference || continue
            hidden, lo, hi = BB.hidden_bounds(stages, x; radius = 0.1)
            last_box = (max.(0, hidden[end][1]), max.(0, hidden[end][2]))
            for target in 1:10
                target == reference && continue
                coeff, offset = BB.backward_affine!(
                    similar(last_box[1]),
                    stages[end],
                    BB.margin_objective(stages, reference, target),
                    0.0,
                )
                last_bound = BB.upper_at_box(coeff, offset, last_box...)
                pixel = BB.margin_upper(stages, hidden, lo, hi, reference, target)
                intermediate = missing
                if last_bound >= 0 && length(hidden) >= 2
                    offset = BB.backward_relu!(coeff, offset, hidden[end]...)
                    prev = similar(hidden[end-1][1])
                    coeff, offset = BB.backward_affine!(prev, stages[end-1], coeff, offset)
                    # Use explicit post-ReLU endpoint arrays to check the candidate's fused calculation.
                    box = (max.(0, hidden[end-1][1]), max.(0, hidden[end-1][2]))
                    intermediate = BB.upper_at_box(coeff, offset, box...)
                end
                plane, actual =
                    BB.screen_margin(stages, hidden, reference, target, last_box, (lo, hi), 0)
                stop_last = last_bound < 0
                stop_intermediate = !ismissing(intermediate) && intermediate < 0
                @assert actual ==
                        (stop_last ? last_bound : stop_intermediate ? intermediate : pixel)
                @assert isnothing(plane) == (stop_last || stop_intermediate)
                push!(rows, (; name, image, reference, target, last_bound, intermediate, pixel))
            end
        end
    end
    CSV.write(dest, rows)
end

measure_bounds(parse.(Int, ARGS[1:2])..., ARGS[3])
