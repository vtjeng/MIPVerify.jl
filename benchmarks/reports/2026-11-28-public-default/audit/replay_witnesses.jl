# Arguments: network name, raw-run directory, audit-output directory.
include(joinpath(@__DIR__, "..", "..", "..", "WitnessReplay.jl"))
# This historical audit records discrepancies for comparison in its output tables.
WitnessReplay.replay(ARGS...; require_verified = false)
