include("call.jl")
include(joinpath(pkgdir(MIPVerify), "benchmarks", "benchmark_wk17a_first100.jl"))

function measure(selection, output, arm, repeat, core, expected)
    checkout = pkgdir(MIPVerify)
    revision = readchomp(`git -C $checkout rev-parse HEAD`)
    revision == expected || error("unexpected measured revision")
    isempty(readchomp(`git -C $checkout diff HEAD -- src`)) || error("dirty solver")
    jobs = [r for r in CSV.File(selection) if r.cpu == core]
    data = MIPVerify.read_datasets("MNIST").test
    for network in unique(r.network for r in jobs)
        net = MIPVerify.get_example_network_params("MNIST.$(network)_linf0.1_authors")
        cases = filter(r -> r.network == network, jobs)
        # Warm every selected route before timing. Only the final solve limit
        # is shortened here; the measured calls use the full 120 seconds.
        for category in unique((r.screen, r.calls > 0) for r in cases)
            row = first(r for r in cases if (r.screen, r.calls > 0) == category)
            verify(net, data, row.image, row.screen; final_limit = 0.01)
        end
        for r in cases
            ccall(:sched_getcpu, Cint, ()) == core || error("CPU affinity changed")
            GC.gc()
            run = @timed verify(net, data, r.image, r.screen)
            d = run.value
            haskey(d, :Model) || error("Selected image skipped the solver")
            fields = benchmark_result_fields(d)
            row = (;
                arm,
                repeat,
                revision,
                hostname = gethostname(),
                cpu = core,
                network,
                screen = r.screen,
                image = r.image,
                target_lp_calls = r.calls,
                seconds = run.time,
                gc_seconds = run.gctime,
                allocated_bytes = run.bytes,
                formulation_seconds = d[:FormulationTime],
                main_solve_seconds = d[:MainSolveWallTime],
                bound_solver_calls = d[:BoundSolverCallCount],
                fields...,
                witness_available = d[:WitnessAvailable],
                witness_verified = d[:WitnessVerified],
            )
            CSV.write(output, [row]; append = isfile(output))
        end
    end
end
measure(ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]), ARGS[6])
