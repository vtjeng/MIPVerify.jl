module BenchmarkHelpers
using CSV
using DataFrames
using MIPVerify: MIPVerify
using Pkg
using SHA

export parse_args,
    parse_benchmark_objective,
    parse_sample_spec,
    safe_sum,
    is_infeasible_status,
    classify_semantic_outcome,
    maybe_parse_norm_order,
    regression_ratio,
    percent,
    append_tracking_csv!,
    active_manifest_path,
    collect_dependency_snapshot,
    dependency_change_summary,
    dependency_snapshot_hash,
    load_dependency_snapshot,
    write_dependency_snapshot,
    benchmark_objective,
    benchmark_backward_screen,
    benchmark_schema_version,
    semantic_outcome_schema_version,
    semantic_partition_columns_present,
    semantic_partition_matches,
    semantic_partition_is_complete,
    BENCHMARK_SCHEMA_VERSION,
    SEMANTIC_OUTCOME_SCHEMA_VERSION,
    SEMANTIC_PARTITION_COMPLETENESS_SCHEMA_VERSION,
    WITNESS_SEMANTIC_PARTITION_SCHEMA_VERSION,
    SEMANTIC_PARTITION_COLUMNS

const FEASIBILITY_OBJECTIVE = "feasibility"
const CLOSEST_OBJECTIVE = "closest"

function parse_args(args::Vector{String})::Dict{String,String}
    parsed = Dict{String,String}()
    i = 1
    while i <= length(args)
        arg = args[i]
        if startswith(arg, "--")
            key = arg[3:end]
            if i == length(args) || startswith(args[i+1], "--")
                parsed[key] = "true"
                i += 1
            else
                parsed[key] = args[i+1]
                i += 2
            end
        else
            i += 1
        end
    end
    return parsed
end

"""
    parse_benchmark_objective(raw)

Return the canonical benchmark objective, `closest` or `feasibility`.
"""
function parse_benchmark_objective(raw::AbstractString)::String
    objective = String(lowercase(strip(raw)))
    objective in (CLOSEST_OBJECTIVE, FEASIBILITY_OBJECTIVE) || error(
        "Unsupported benchmark objective $raw. Expected $CLOSEST_OBJECTIVE or $FEASIBILITY_OBJECTIVE.",
    )
    return objective
end

function parse_sample_spec(spec::String)::Vector{Int}
    if occursin(":", spec)
        parts = split(spec, ":")
        length(parts) in (2, 3) || error("Sample spec must be start:stop or start:step:stop.")
        if length(parts) == 2
            start_idx = parse(Int, parts[1])
            stop_idx = parse(Int, parts[2])
            return collect(start_idx:stop_idx)
        else
            start_idx = parse(Int, parts[1])
            step = parse(Int, parts[2])
            stop_idx = parse(Int, parts[3])
            return collect(start_idx:step:stop_idx)
        end
    end
    return parse.(Int, split(spec, ","))
end

function safe_sum(xs)::Float64
    return sum(filter(isfinite, xs))
end

# Delegate so the INFEASIBLE-only rule has a single definition in MIPVerify.is_infeasible.
function is_infeasible_status(status::String)::Bool
    return MIPVerify.is_infeasible(status)
end

"""
    classify_semantic_outcome(status, witness_available, witness_verified)

Classify one benchmark result from its solver status and independently checked witness fields.
Reject the inconsistent case where a witness is verified but not available.
"""
function classify_semantic_outcome(
    status::String,
    witness_available::Bool,
    witness_verified::Bool,
)::String
    witness_verified &&
        !witness_available &&
        error("A verified witness must also be marked available.")
    if witness_verified
        return "adversarial_example_found_or_best_known"
    elseif witness_available
        return "witness_verification_failed"
    elseif is_infeasible_status(status)
        return "certified_no_adversarial_example"
    elseif status == "TIME_LIMIT"
        return "time_limit_unresolved"
    else
        return "no_primal_solution_other"
    end
end

function maybe_parse_norm_order(raw::String)
    lowered = lowercase(strip(raw))
    if lowered == "inf"
        return Inf
    end
    return parse(Float64, raw)
end

function regression_ratio(baseline::Float64, candidate::Float64)::Float64
    if baseline == 0
        return candidate == 0 ? 0.0 : Inf
    end
    return (candidate - baseline) / baseline
end

function percent(v::Float64)::String
    if isfinite(v)
        return string(round(v * 100; digits = 3), "%")
    end
    return "Inf%"
end

const EXCLUDED_DEPENDENCY_NAMES = Set(["MIPVerify"])
const SOURCE_KIND_STDLIB = "stdlib"
const SOURCE_KIND_PATH = "path"
const SOURCE_KIND_REPO = "repo"
const SOURCE_KIND_REGISTRY = "registry"
const SOURCE_KIND_UNKNOWN = "unknown"
const NO_DEPENDENCY_CHANGES = "[no dependency changes]"
const BENCHMARK_SCHEMA_VERSION = 8
const SEMANTIC_OUTCOME_SCHEMA_VERSION = 4
const SEMANTIC_PARTITION_COMPLETENESS_SCHEMA_VERSION = 2
const WITNESS_SEMANTIC_PARTITION_SCHEMA_VERSION = 3
const LEGACY_SCHEMA_VERSION = 1
const LAST_PRE_OBJECTIVE_SCHEMA_VERSION = 3
const PRE_WITNESS_SEMANTIC_PARTITION_COLUMNS = [
    :num_certified_no_adversarial_example,
    :num_adversarial_example_found_or_best_known,
    :num_time_limit_unresolved,
    :num_no_primal_solution_other,
]
const SEMANTIC_PARTITION_COLUMNS =
    [PRE_WITNESS_SEMANTIC_PARTITION_COLUMNS..., :num_witness_verification_failed]
const TRACKING_COLUMNS = [
    :date,
    :run_id,
    :commit_sha,
    :benchmark_schema_version,
    :semantic_outcome_schema_version,
    :adversarial_example_objective,
    :backward_screen,
    :num_screen_certified,
    :num_screen_witness,
    :julia_version,
    :dependency_snapshot_sha256,
    :dependency_change_summary,
    :wall_clock_seconds,
    :sum_total_time_seconds,
    :sum_solve_time_seconds,
    :median_solve_time_seconds,
    :p90_solve_time_seconds,
    :num_samples,
    :num_skipped_predicted_in_targeted,
    SEMANTIC_PARTITION_COLUMNS...,
    :num_witness_target_verification_failed,
    :num_witness_perturbation_verification_failed,
]

function schema_version(metrics::DataFrame, column::Symbol)::Int
    return column in propertynames(metrics) ? Int(metrics[1, column]) : LEGACY_SCHEMA_VERSION
end

"""
    benchmark_objective(metrics) -> String

Return the canonical objective from the first row of `metrics`. Metrics through schema 3 predate
objective metadata and used `closest`; newer schemas must record the objective explicitly.
"""
function benchmark_objective(metrics::DataFrame)::String
    if :adversarial_example_objective in propertynames(metrics) &&
       !ismissing(metrics[1, :adversarial_example_objective])
        return parse_benchmark_objective(string(metrics[1, :adversarial_example_objective]))
    end
    recorded_schema = benchmark_schema_version(metrics)
    recorded_schema <= LAST_PRE_OBJECTIVE_SCHEMA_VERSION ||
        error("Benchmark schema $recorded_schema is missing adversarial_example_objective.")
    return CLOSEST_OBJECTIVE
end

# Schema 7 introduced screening and records the setting even for disabled runs.
function benchmark_backward_screen(metrics::DataFrame)::Bool
    if :backward_screen in propertynames(metrics) && !ismissing(metrics[1, :backward_screen])
        return parse(Bool, string(metrics[1, :backward_screen]))
    end
    schema = benchmark_schema_version(metrics)
    schema < 7 || error("Benchmark schema $schema is missing backward_screen.")
    return false
end

"""
    benchmark_schema_version(metrics) -> Int

Return the benchmark timing and output schema version from the first row of
`metrics`. Treat metrics without a `benchmark_schema_version` column as legacy
schema version `1`.
"""
benchmark_schema_version(metrics::DataFrame)::Int =
    schema_version(metrics, :benchmark_schema_version)

"""
    semantic_outcome_schema_version(metrics) -> Int

Return the semantic outcome schema recorded in the first metrics row. This schema
tracks how samples are counted across outcome categories, separately from the
timing and output schema. Treat metrics without a
`semantic_outcome_schema_version` column as legacy schema version `1`.
"""
semantic_outcome_schema_version(metrics::DataFrame)::Int =
    schema_version(metrics, :semantic_outcome_schema_version)

"""
    semantic_partition_columns_present(metrics) -> Bool

Return whether `metrics` has every outcome-count column in
the partition for its semantic schema version. This checks column presence
only; it does not validate the counts or require `num_samples`.
"""
function semantic_partition_columns_present(metrics::DataFrame)::Bool
    return all(column -> column in propertynames(metrics), semantic_partition_columns(metrics))
end

"""
    semantic_partition_columns(metrics)

Return the outcome-count columns required by the semantic schema recorded in `metrics`.
"""
function semantic_partition_columns(metrics::DataFrame)::Vector{Symbol}
    if semantic_outcome_schema_version(metrics) >= WITNESS_SEMANTIC_PARTITION_SCHEMA_VERSION
        return SEMANTIC_PARTITION_COLUMNS
    end
    return PRE_WITNESS_SEMANTIC_PARTITION_COLUMNS
end

"""
    semantic_partition_matches(baseline, candidate) -> Bool

Return whether the first row of `baseline` and `candidate` has identical counts
in every category for their shared semantic schema version. Return `false` if
the versions differ or either data frame lacks a required column. This does not
check that the counts cover every sample; use
`semantic_partition_is_complete` for that.
"""
function semantic_partition_matches(baseline::DataFrame, candidate::DataFrame)::Bool
    semantic_outcome_schema_version(baseline) == semantic_outcome_schema_version(candidate) ||
        return false
    semantic_partition_columns_present(baseline) && semantic_partition_columns_present(candidate) ||
        return false
    columns = semantic_partition_columns(baseline)
    return all(column -> Int(baseline[1, column]) == Int(candidate[1, column]), columns)
end

"""
    semantic_partition_is_complete(metrics) -> Bool

Return whether the first row's semantic outcome counts sum to `num_samples`.
Return `false` if `num_samples` or any column for that schema version is absent.
"""
function semantic_partition_is_complete(metrics::DataFrame)::Bool
    columns = semantic_partition_columns(metrics)
    required_columns = vcat([:num_samples], columns)
    all(column -> column in propertynames(metrics), required_columns) || return false
    partition_total = sum(Int(metrics[1, column]) for column in columns)
    return partition_total == Int(metrics[1, :num_samples])
end

function active_manifest_path()::String
    project_file = Base.active_project()
    isnothing(project_file) && error("No active project found for benchmark environment.")
    manifest_path = Base.project_file_manifest_path(project_file)
    isnothing(manifest_path) && error("No manifest file found for project at $project_file")
    return manifest_path
end

function normalize_optional_string(value)::Union{Missing,String}
    if isnothing(value) || ismissing(value)
        return missing
    end
    normalized = strip(string(value))
    return isempty(normalized) ? missing : normalized
end

function normalize_required_bool(value)::Bool
    value isa Bool && return value
    s = lowercase(strip(string(value)))
    s in ("true", "false") || error("Invalid boolean value: $value")
    return s == "true"
end

const SNAPSHOT_COLUMNS =
    [:name, :uuid, :version, :tree_hash, :source_kind, :is_direct_dep, :git_revision]

function normalize_required_string(value)::String
    (ismissing(value) || isnothing(value)) && error("Required field is missing")
    s = strip(string(value))
    isempty(s) && error("Required field is empty")
    return s
end

function normalize_dependency_snapshot(snapshot::DataFrame)::DataFrame
    get_col(col, default) =
        col in propertynames(snapshot) ? snapshot[!, col] : fill(default, nrow(snapshot))
    normalized = DataFrame(
        name = normalize_required_string.(get_col(:name, missing)),
        uuid = normalize_required_string.(get_col(:uuid, missing)),
        version = normalize_optional_string.(get_col(:version, missing)),
        tree_hash = normalize_optional_string.(get_col(:tree_hash, missing)),
        source_kind = normalize_required_string.(get_col(:source_kind, missing)),
        is_direct_dep = normalize_required_bool.(get_col(:is_direct_dep, missing)),
        git_revision = normalize_optional_string.(get_col(:git_revision, missing)),
    )
    sort!(normalized, [:name, :uuid])
    return normalized
end

function dependency_source_kind(
    source,
    is_tracking_path::Bool,
    is_tracking_repo::Bool,
    is_tracking_registry::Bool,
)::String
    normalized_source = normalize_optional_string(source)
    if !ismissing(normalized_source)
        stdlib_source = replace(normalized_source, "\\" => "/")
        if occursin("/stdlib/", stdlib_source)
            return SOURCE_KIND_STDLIB
        end
    end
    if is_tracking_path
        return SOURCE_KIND_PATH
    elseif is_tracking_repo
        return SOURCE_KIND_REPO
    elseif is_tracking_registry
        return SOURCE_KIND_REGISTRY
    end
    return SOURCE_KIND_UNKNOWN
end

function collect_dependency_snapshot()::DataFrame
    rows = NamedTuple[]
    for (uuid, info) in Pkg.dependencies()
        push!(
            rows,
            (
                name = info.name,
                uuid = string(uuid),
                version = normalize_optional_string(info.version),
                tree_hash = normalize_optional_string(info.tree_hash),
                source_kind = dependency_source_kind(
                    info.source,
                    info.is_tracking_path,
                    info.is_tracking_repo,
                    info.is_tracking_registry,
                ),
                is_direct_dep = info.is_direct_dep,
                git_revision = normalize_optional_string(info.git_revision),
            ),
        )
    end
    return normalize_dependency_snapshot(DataFrame(rows))
end

function write_dependency_snapshot(path::String, snapshot::DataFrame)
    CSV.write(path, snapshot)
end

function load_dependency_snapshot(path::String)::DataFrame
    return normalize_dependency_snapshot(CSV.read(path, DataFrame))
end

function snapshot_index(snapshot::DataFrame)::Dict{String,NamedTuple}
    index = Dict{String,NamedTuple}()
    for row in eachrow(snapshot)
        if row.name in EXCLUDED_DEPENDENCY_NAMES
            continue
        end
        index[row.uuid] = (; (col => row[col] for col in SNAPSHOT_COLUMNS)...)
    end
    return index
end

function dependency_row_hash_string(row::NamedTuple)::String
    return join(
        [
            row.name,
            row.uuid,
            coalesce(row.version, ""),
            coalesce(row.tree_hash, ""),
            row.source_kind,
            row.is_direct_dep ? "true" : "false",
            coalesce(row.git_revision, ""),
        ],
        "|",
    )
end

function dependency_snapshot_hash(snapshot::DataFrame)
    rows = sort(collect(values(snapshot_index(snapshot))); by = row -> (row.name, row.uuid))
    return bytes2hex(SHA.sha256(join(dependency_row_hash_string.(rows), "\n")))
end

function dependency_row_summary(row::NamedTuple)::String
    summary = coalesce(row.version, "version=missing")
    if !ismissing(row.tree_hash)
        summary = string(summary, "#", row.tree_hash)
    end
    if !ismissing(row.git_revision)
        summary = string(summary, "@", row.git_revision)
    end

    qualifiers = String[]
    if row.source_kind != SOURCE_KIND_REGISTRY
        push!(qualifiers, row.source_kind)
    end
    if row.is_direct_dep
        push!(qualifiers, "direct")
    end
    if !isempty(qualifiers)
        summary = string(summary, "[", join(qualifiers, ","), "]")
    end
    return summary
end

function dependency_change_summary(
    previous_snapshot::DataFrame,
    current_snapshot::DataFrame,
)::String
    previous_index = snapshot_index(previous_snapshot)
    current_index = snapshot_index(current_snapshot)

    package_keys = sort(
        collect(union(keys(previous_index), keys(current_index)));
        by = key ->
            haskey(current_index, key) ? current_index[key].name : previous_index[key].name,
    )

    changes = String[]
    for key in package_keys
        if !haskey(previous_index, key)
            current = current_index[key]
            push!(changes, string("+", current.name, " ", dependency_row_summary(current)))
            continue
        end
        if !haskey(current_index, key)
            previous = previous_index[key]
            push!(changes, string("-", previous.name, " ", dependency_row_summary(previous)))
            continue
        end

        previous = previous_index[key]
        current = current_index[key]
        if !isequal(previous, current)
            push!(
                changes,
                string(
                    current.name,
                    " ",
                    dependency_row_summary(previous),
                    " -> ",
                    dependency_row_summary(current),
                ),
            )
        end
    end
    return join(changes, "; ")
end

function persisted_dependency_change_summary(summary::Union{Missing,String})::Union{Missing,String}
    if ismissing(summary)
        return missing
    end
    return isempty(summary) ? NO_DEPENDENCY_CHANGES : summary
end

# Note: reads tracking[end, :] without locking. This is safe because the nightly workflow
# runs a single benchmark job at a time; concurrent appends are not expected.
function previous_dependency_snapshot_path(
    tracking_csv::String,
    tracking::DataFrame,
)::Union{Nothing,String}
    if nrow(tracking) == 0
        return nothing
    end
    if !(:date in propertynames(tracking)) || !(:run_id in propertynames(tracking))
        return nothing
    end

    previous_row = tracking[end, :]
    date = normalize_optional_string(previous_row[:date])
    run_id = normalize_optional_string(previous_row[:run_id])
    if ismissing(date) || ismissing(run_id)
        return nothing
    end

    snapshot_path =
        joinpath(dirname(abspath(tracking_csv)), "runs", date, run_id, "dependency_versions.csv")
    return isfile(snapshot_path) ? snapshot_path : nothing
end

function build_tracking_row(
    metrics::DataFrame,
    date::String,
    commit_sha::String,
    run_id::String,
    dependency_summary::Union{Missing,String},
)::DataFrame
    overrides = Dict{Symbol,Any}(
        :date => date,
        :run_id => run_id,
        :commit_sha => commit_sha,
        :benchmark_schema_version => benchmark_schema_version(metrics),
        :semantic_outcome_schema_version => semantic_outcome_schema_version(metrics),
        :adversarial_example_objective => benchmark_objective(metrics),
        :dependency_change_summary => dependency_summary,
    )
    row = Dict{Symbol,Any}()
    for col in TRACKING_COLUMNS
        row[col] = if haskey(overrides, col)
            overrides[col]
        elseif col in propertynames(metrics)
            metrics[1, col]
        else
            missing
        end
    end
    return DataFrame(Dict(k => [v] for (k, v) in row))
end

function append_tracking_csv!(;
    metrics_csv::String,
    tracking_csv::String,
    dependency_versions_csv::String,
    date::String,
    commit_sha::String,
    run_id::String,
)
    metrics = CSV.read(metrics_csv, DataFrame)
    current_snapshot = load_dependency_snapshot(dependency_versions_csv)

    tracking = isfile(tracking_csv) ? CSV.read(tracking_csv, DataFrame) : DataFrame()
    current_hash = string(metrics[1, :dependency_snapshot_sha256])

    dependency_summary = missing
    if nrow(tracking) > 0 && :dependency_snapshot_sha256 in propertynames(tracking)
        previous_hash = normalize_optional_string(tracking[end, :dependency_snapshot_sha256])
        if !ismissing(previous_hash)
            if previous_hash == current_hash
                dependency_summary = ""
            else
                prev_path = previous_dependency_snapshot_path(tracking_csv, tracking)
                if !isnothing(prev_path)
                    dependency_summary = dependency_change_summary(
                        load_dependency_snapshot(prev_path),
                        current_snapshot,
                    )
                end
            end
        end
    end

    row = build_tracking_row(
        metrics,
        date,
        commit_sha,
        run_id,
        persisted_dependency_change_summary(dependency_summary),
    )

    combined = nrow(tracking) == 0 ? row : vcat(tracking, row; cols = :union)
    ordered_columns = [column for column in TRACKING_COLUMNS if column in propertynames(combined)]
    extra_columns = [column for column in propertynames(combined) if !(column in ordered_columns)]
    select!(combined, vcat(ordered_columns, extra_columns))
    CSV.write(tracking_csv, combined)
    return row
end

end
