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
            boxes = [(max.(0, l), max.(0, u)) for (l, u) in hidden]
            for target in 1:10
                target == reference && continue
                coeff = BB.margin_objective(stages, reference, target)
                offset = 0.0
                uppers = Float64[]
                for k in reverse(eachindex(stages))
                    prev = Vector{Float64}(undef, size(stages[k].weights, 1))
                    coeff, offset = BB.backward_affine!(prev, stages[k], coeff, offset)
                    if k > 1
                        push!(uppers, BB.upper_at_box(coeff, offset, boxes[k-1]...))
                        offset = BB.backward_relu!(coeff, offset, hidden[k-1]...)
                    end
                end
                pixel = BB.upper_at_box(coeff, offset, lo, hi)
                stop = findfirst(u -> isfinite(u) && u < 0, uppers)
                plane, actual = BB.screen_margin(stages, hidden, reference, target, (lo, hi), 0)
                @assert actual == (isnothing(stop) ? pixel : uppers[stop])
                @assert isnothing(stop) ? plane == coeff : isnothing(plane)
                @assert length(uppers) == (name == "WK17a" ? 3 : 1)
                last_bound = uppers[1]
                conv2 = get(uppers, 2, missing)
                conv1 = get(uppers, 3, missing)
                first_exit =
                    isnothing(stop) ? (pixel < 0 ? "pixels" : "undecided") :
                    ("last hidden", "second convolution", "first convolution")[stop]
                push!(
                    rows,
                    (; name, image, reference, target, last_bound, conv2, conv1, pixel, first_exit),
                )
            end
        end
    end
    CSV.write(dest, rows)
end

measure_bounds(parse.(Int, ARGS[1:2])..., ARGS[3])
