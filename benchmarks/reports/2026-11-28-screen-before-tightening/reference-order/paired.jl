using HiGHS, LinearAlgebra, MIPVerify
BLAS.set_num_threads(1)
MIPVerify.set_log_level!("warn")

function trial(nn, x, label, targeted)
    target = targeted ? mod1(label + 1, 10) : label
    return find_adversarial_example(
        nn,
        x,
        target,
        HiGHS.Optimizer,
        Dict("threads"=>1, "output_flag"=>false, "time_limit"=>5.0);
        invert_target_selection = !targeted,
        solve_if_predicted_in_targeted = false,
        adversarial_example_objective = MIPVerify.feasibility,
        margin = targeted ? 0.125 : 0.0,
        pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1),
        tightening_algorithm = targeted ? MIPVerify.lp : MIPVerify.target_lp,
        tightening_options = Dict("threads"=>1, "output_flag"=>false, "time_limit"=>0.2),
        collect_stats = true,
    )
end

function main(output, version, repeat, model)
    nn = MIPVerify.get_example_network_params("MNIST.$(model)_linf0.1_authors")
    data = MIPVerify.read_datasets("MNIST").test
    for targeted in (true, false)
        for i in (33, 480)
            trial(nn, MIPVerify.get_image(data, i), MIPVerify.get_label(data, i)+1, targeted)
        end
    end
    open(output, "w") do io
        println(
            io,
            "version,repeat,workload,image,seconds,bytes,gc_seconds,status,verified,source,model",
        )
        cohorts =
            model == "WK17a" ? (("targeted", 1:32, true), ("single_reference", 1:8, false)) :
            (("targeted_RSL18a", 1:32, true),)
        for (name, ids, targeted) in cohorts
            for i in ids
                x = MIPVerify.get_image(data, i)
                label = MIPVerify.get_label(data, i)+1
                m = @timed trial(nn, x, label, targeted)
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
