using CSV, MIPVerify, LinearAlgebra
BLAS.set_num_threads(1)
const BB=MIPVerify.BackwardBounds
function run(dest)
    data=MIPVerify.read_datasets("MNIST").test
    rows=NamedTuple[]
    for (name, n) in [("WK17a", 2000), ("RSL18a", 100)]
        model=MIPVerify.get_example_network_params("MNIST.$(name)_linf0.1_authors")
        stages=BB.compile_stages(model, size(MIPVerify.get_image(data, 1)))
        for image in 1:n
            x=MIPVerify.get_image(data, image)
            ref=MIPVerify.get_label(data, image)+1
            argmax(vec(model(x)))==ref || continue
            # With no hidden stages, hidden_bounds returns just the public pixel box.
            _, lo, hi=BB.hidden_bounds(stages[end:end], x; radius = 0.1)
            for stage in stages[1:(end-1)]
                a, b=BB.interval_stage(stage, lo, hi)
                lo, hi=max.(0, a), max.(0, b)
            end
            a, b=BB.interval_stage(last(stages), lo, hi)
            for j in eachindex(b)
                j==ref && continue
                push!(rows, (; name, image, ref, target = j, raw_separate = nextfloat(b[j]-a[ref])))
            end
        end
    end
    CSV.write(dest, rows)
end
run(ARGS[1])
