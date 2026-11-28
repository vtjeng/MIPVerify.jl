using HiGHS, LinearAlgebra, MIPVerify
BLAS.set_num_threads(1)
MIPVerify.set_log_level!("warn")

function trial(nn, x, label)
    return find_adversarial_example(
        nn,
        x,
        label,
        HiGHS.Optimizer,
        Dict("threads"=>1, "output_flag"=>false, "time_limit"=>5.0);
        invert_target_selection = true,
        solve_if_predicted_in_targeted = false,
        adversarial_example_objective = MIPVerify.feasibility,
        margin = 0.0,
        pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1),
        tightening_algorithm = MIPVerify.target_lp,
        tightening_options = Dict("threads"=>1, "output_flag"=>false, "time_limit"=>0.2),
        collect_stats = true,
    )
end

function main(output, version, repeat)
    nn = MIPVerify.get_example_network_params("MNIST.WK17a_linf0.1_authors")
    data = MIPVerify.read_datasets("MNIST").test
    for i in (33, 480)
        trial(nn, MIPVerify.get_image(data, i), MIPVerify.get_label(data, i) + 1)
    end
    open(output, "w") do io
        println(
            io,
            "version,repeat,workload,image,seconds,bytes,gc_seconds,status,verified,source,model",
        )
        for (name, ids) in (("untargeted", 1:32), ("fallback", [480]))
            for i in ids
                x = MIPVerify.get_image(data, i)
                label = MIPVerify.get_label(data, i)+1
                m = @timed trial(nn, x, label)
                r = m.value
                println(
                    io,
                    join(
                        (
                            version,
                            repeat,
                            name,
                            i,
                            m.time,
                            m.bytes,
                            m.gctime,
                            get(r, :SolveStatus, :skipped),
                            r[:WitnessVerified],
                            get(r, :VerificationSource, haskey(r, :Model) ? :solver : :original),
                            haskey(r, :Model),
                        ),
                        ',',
                    ),
                )
                flush(io)
            end
        end
    end
end
main(ARGS...)
