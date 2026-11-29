using CSV, HiGHS, LinearAlgebra, MIPVerify, Sockets
BLAS.set_num_threads(1)
MIPVerify.set_log_level!("warn")

function verify(nn, data, image, screen; final_limit = 120.0)
    MIPVerify.find_adversarial_example(
        nn,
        MIPVerify.get_image(data, image),
        MIPVerify.get_label(data, image) + 1,
        HiGHS.Optimizer,
        Dict("threads"=>1, "output_flag"=>false, "time_limit"=>final_limit);
        adversarial_example_objective = MIPVerify.feasibility,
        pp = MIPVerify.LInfNormBoundedPerturbationFamily(0.1),
        norm_order = Inf,
        invert_target_selection = true,
        solve_if_predicted_in_targeted = false,
        tightening_algorithm = MIPVerify.target_lp,
        backward_screen = screen,
        tightening_options = Dict("threads"=>1, "output_flag"=>false, "time_limit"=>20.0),
        collect_stats = true,
    )
end
