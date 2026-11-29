using CSV, Test
include(joinpath(@__DIR__, "..", "WitnessReplay.jl"))

@testset "Witness replay counts a method with no returned witnesses" begin
    mktempdir() do root
        runs = mkdir(joinpath(root, "runs"))
        audit = joinpath(root, "audit")
        # The same image was certified in both repeats, so neither row has saved pixels.
        for pass in 1:2
            CSV.write(
                joinpath(runs, "baseline-$pass-0.csv"),
                [(;
                    sample_index = 1,
                    source = "backward_bound",
                    semantic_outcome = "certified_no_adversarial_example",
                    witness_available = false,
                )],
            )
        end

        WitnessReplay.replay("WK17a", runs, audit)
        row = only(CSV.File(joinpath(audit, "witness-summary.csv")))
        @test row.method == "baseline"
        @test row.observations == 2
        @test row.available_witnesses ==
              row.public_verified_witnesses ==
              row.exact_valid_witnesses ==
              row.exact_invalid_witnesses ==
              row.unique_coordinates_replayed ==
              0
    end
end
