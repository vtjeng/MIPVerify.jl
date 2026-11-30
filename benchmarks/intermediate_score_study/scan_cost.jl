using CSV, LinearAlgebra, MIPVerify, Statistics
BLAS.set_num_threads(1)
const BB = MIPVerify.BackwardBounds
const Scan =
    @NamedTuple{coeff::Vector{Float64}, bias::Float64, lo::Vector{Float64}, hi::Vector{Float64}}
scan(s) = BB.upper_at_box(s.coeff, s.bias, s.lo, s.hi, x -> max(0.0, x))
function collect_work(prior)
    net = MIPVerify.get_example_network_params("MNIST.WK17a_linf0.1_authors")
    data = MIPVerify.read_datasets("MNIST").test
    stages = BB.compile_stages(net, size(MIPVerify.get_image(data, 1)))
    pairs = [r for r in CSV.File(prior) if r.name == "WK17a" && r.last_bound >= 0]
    scans = Scan[]
    exits = NamedTuple[]
    for image in unique(r.image for r in pairs)
        hidden, lo, hi = BB.hidden_bounds(stages, MIPVerify.get_image(data, image); radius = 0.1)
        for row in pairs
            row.image == image || continue
            coeff = BB.margin_objective(stages, row.reference, row.target)
            bias = 0.0
            for k in length(stages):-1:2
                coeff, bias = BB.backward_affine!(similar(hidden[k-1][1]), stages[k], coeff, bias)
                if k < length(stages)
                    entry = (; coeff = copy(coeff), bias, lo = hidden[k-1][1], hi = hidden[k-1][2])
                    push!(scans, entry)
                    if scan(entry) < 0
                        push!(exits, (; entry, k, hidden, lo, hi, pixel = row.pixel))
                        break
                    end
                end
                bias = BB.backward_relu!(coeff, bias, hidden[k-1]...)
            end
        end
    end
    return scans, exits, stages
end
function remaining!(coeff, exit, stages)
    bias = BB.backward_relu!(coeff, exit.entry.bias, exit.entry.lo, exit.entry.hi)
    for k in (exit.k-1):-1:1
        tmp = Vector{Float64}(undef, size(stages[k].weights, 1))
        coeff, bias = BB.backward_affine!(tmp, stages[k], coeff, bias)
        k > 1 && (bias = BB.backward_relu!(coeff, bias, exit.hidden[k-1]...))
    end
    return BB.upper_at_box(coeff, bias, exit.lo, exit.hi)
end
function measure(prior, dest)
    scans, exits, stages = collect_work(prior)
    expected = sum(scan, scans)
    rows = NamedTuple[]
    for rep in 0:30
        work = [copy(e.entry.coeff) for e in exits]
        scan_time = @elapsed total = sum(scan, scans)
        @assert total == expected
        saved_time = @elapsed for (v, e) in zip(work, exits)
            @assert remaining!(v, e, stages) == e.pixel
        end
        rep > 0 && push!(rows, (; rep, scan_time, saved_time))
    end
    CSV.write(dest, rows)
    println(
        "checks ",
        length(scans),
        ", exits ",
        length(exits),
        ", coefficient entries ",
        sum(s -> length(s.coeff), scans),
    )
    println(
        "median ms: scan ",
        1000median(r.scan_time for r in rows),
        ", avoided ",
        1000median(r.saved_time for r in rows),
    )
end
measure(ARGS...)
