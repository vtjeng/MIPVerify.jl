include("call.jl")
include(joinpath(pkgdir(MIPVerify), "benchmarks", "benchmark_wk17a_first100.jl"))
function measure(core, lane, lanes, arm, rep, dest)
    revision = readchomp(`git -C $(pkgdir(MIPVerify)) rev-parse HEAD`)
    isempty(readchomp(`git -C $(pkgdir(MIPVerify)) diff HEAD -- src`)) || error("dirty solver")
    data = MIPVerify.read_datasets("MNIST").test
    for (name, n) in [("WK17a", 100), ("RSL18a", 12)]
        nn = MIPVerify.get_example_network_params("MNIST.$(name)_linf0.1_authors")
        # Compile the screen, witness, and fallback paths, with a short warmup solve limit.
        for i in (name == "WK17a" ? (1, 63, 66) : (1, 19, 75))
            verify(nn, data, i, true; final_limit = 0.01)
        end
        GC.gc()
        for i in lane:lanes:n
            ccall(:sched_getcpu, Cint, ()) == core || error("affinity")
            t = @timed verify(nn, data, i, true)
            d = t.value
            f = benchmark_result_fields(d)
            row = (;
                name,
                image = i,
                arm,
                rep,
                revision,
                core,
                host = gethostname(),
                lane,
                seconds = t.time,
                gc = t.gctime,
                bytes = t.bytes,
                model = haskey(d, :Model),
                status = f.verification_status,
                outcome = f.semantic_outcome,
                source = f.verification_source,
                verified = d[:WitnessVerified],
                bound_calls = get(d, :BoundSolverCallCount, 0),
            )
            CSV.write(dest, [row]; append = isfile(dest))
        end
    end
end
measure(parse.(Int, ARGS[1:3])..., ARGS[4], parse(Int, ARGS[5]), ARGS[6])
