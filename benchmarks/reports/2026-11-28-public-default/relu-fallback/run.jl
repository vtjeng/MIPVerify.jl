# Run against each revision with the benchmark environment. Arguments are the profile and output CSV.
using MIPVerify, HiGHS, LinearAlgebra
BLAS.set_num_threads(1)
MIPVerify.set_log_level!("warn")

function run(profile, output)
    if profile == "short"
        images = (1, 480, 63, 66, 212, 480, 952)
        final_limit, tightening_limit = 5.0, 0.2
        options = (;)
    elseif profile == "nightly-limits"
        images = (1, 66, 212, 480)
        final_limit, tightening_limit = 120.0, 20.0
        options = (; norm_order = Inf, solve_if_predicted_in_targeted = false)
    else
        error("Choose short or nightly-limits.")
    end

    network = MIPVerify.get_example_network_params("MNIST.WK17a_linf0.1_authors")
    data = MIPVerify.read_datasets("MNIST").test
    open(output, "w") do io
        println(io, "image,seconds,status,verified,source,splits")
        for (i, image) in enumerate(images)
            result = find_adversarial_example(
                network,
                MIPVerify.get_image(data, image),
                MIPVerify.get_label(data, image) + 1,
                HiGHS.Optimizer,
                Dict("threads" => 1, "output_flag" => false, "time_limit" => final_limit);
                invert_target_selection = true,
                collect_stats = true,
                adversarial_example_objective = MIPVerify.feasibility,
                pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1),
                tightening_options = Dict(
                    "threads" => 1,
                    "output_flag" => false,
                    "time_limit" => tightening_limit,
                ),
                options...,
            )
            i <= 2 && continue # Warm both the direct screen and the solver in each process.
            println(
                io,
                join(
                    (
                        image,
                        result[:TotalTime],
                        result[:SolveStatus],
                        result[:WitnessVerified],
                        get(result, :VerificationSource, :solver),
                        get(result, :ReLUSplitCount, 0),
                    ),
                    ',',
                ),
            )
        end
    end
end

run(ARGS...)
