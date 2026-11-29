include(joinpath(@__DIR__, "..", "..", "WitnessReplay.jl"))

length(ARGS) == 2 || error("Usage: replay_witnesses.jl COHORT default|targeted")
cohort, mode = ARGS
mode in ("default", "targeted") || error("Unknown benchmark mode: $mode")
network = basename(normpath(cohort))
network in ("WK17a", "RSL18a") || error("Expected a WK17a or RSL18a directory")
WitnessReplay.replay(
    network,
    joinpath(cohort, "runs"),
    joinpath(cohort, "audit");
    targeted = mode == "targeted",
)
