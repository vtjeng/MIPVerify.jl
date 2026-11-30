# Benchmarks

Scripts for benchmarking MIPVerify on the MNIST WK17a network.

## `benchmark_wk17a_first100.jl`

Runs adversarial example search on MNIST test samples using the `MNIST.WK17a_linf0.1_authors`
network. It records formulation structure, progressive bound tightening, ReLU stability, and HiGHS
work in addition to solve outcomes.

### Usage

```sh
julia --project=benchmarks benchmarks/benchmark_wk17a_first100.jl \
  --out /tmp/bench-output \
  --samples 1:100 \
  --tightening interval_arithmetic \
  --main-time-limit 120 \
  --objective feasibility \
  --norm-order Inf \
  --log-level warn
```

### Arguments

| Argument            | Default        | Description                                                                        |
| ------------------- | -------------- | ---------------------------------------------------------------------------------- |
| `--out`             | **(required)** | Output directory for CSV results                                                   |
| `--samples`         | `1:100`        | Sample indices (`start:stop`, `start:step:stop`, or comma-separated)               |
| `--tightening`      | `target_lp`    | Tightening algorithm: `interval_arithmetic`, `lp`, `mip`, or `target_lp`           |
| `--main-time-limit` | `120`          | Time limit in seconds for the main solve                                           |
| `--objective`       | `feasibility`  | Adversarial-example objective: `feasibility` or `closest`                          |
| `--norm-order`      | `Inf`          | Norm order for the perturbation (`Inf` or a number)                                |
| `--backward-screen` | `true`         | Enable backward bounds and checked corner/PGD search for eligible feasibility runs |
| `--log-level`       | `warn`         | MIPVerify log level                                                                |

The benchmark defaults to `feasibility` because its primary series tracks fixed-budget robustness.
MIPVerify's public API still defaults to the exact minimum-distance `closest` objective. Pass
`--objective closest` to benchmark that objective. Eligible fixed-budget feasibility runs use
backward screening by default. Pass `--backward-screen false` for the Target LP baseline. The
requested setting is recorded as `backward_screen` in the metrics and tracking CSVs.

Fresh benchmark environments can resolve HiGHS.jl 1.27.x with native HiGHS 1.16. The test and
benchmark environments exclude native HiGHS 1.15.x because it returned incorrect optima on the blur
regression ([#219](https://github.com/vtjeng/MIPVerify.jl/issues/219)). The older 1.23.x / 1.14.x
pair remains available for controlled comparisons with historical commits.

### Output

- `benchmark_per_sample.csv` — per-sample solve outcome, objective, target and perturbation witness
  checks, timing, formulation structure, aggregate bound-tightening work, ReLU stability, and
  main-solver work; `witness_output` and `perturbed_input_value` are semicolon-separated numeric
  arrays
- `benchmark_relu_layers.csv` — one row per sample and ReLU layer, with layer shape, applied
  tightening algorithm (`interval_arithmetic` when the layer has no nonconstant inputs, since
  constants need no bound solves), bounds and constraint-imposition timing (`bounds_time_seconds`,
  `constraint_time_seconds`), and stable or unstable counts
- `benchmark_tightening.csv` — one row per sample, ReLU layer, applied tightening algorithm, and
  bound direction; layer index `0` identifies bounds computed outside a ReLU layer
- `benchmark_metrics.csv` — aggregate wall-clock time, summed solve times, status and witness
  counts, and run metadata, including objective, Julia version, and dependency snapshot hash
- `dependency_versions.csv` — normalized resolved-package snapshot with package versions, tree
  hashes, source kind, and direct-dependency markers
- `dependency_manifest.toml` — copy of the active benchmark `Manifest.toml` for manual debugging
  (not consumed by any scripts)

Inputs that the network already misclassifies have status `SKIPPED_PREDICTED_IN_TARGETED`. They do
not require a model or solve, but they count as zero-distance adversarial examples in the semantic
totals and have objective value and bound `0`.

Screen certificates and checked search witnesses have `solve_status=NO_SOLVER`. Their
`verification_source` is `backward_bound`, `corner` or `pgd`, and `verification_status` retains the
public result's termination evidence (`INFEASIBLE` or `OPTIMAL`). They record zero final-solve time
and zero bound-solver calls. Model-dependent ReLU instrumentation is unavailable for these results.
`num_screen_certified` and `num_screen_witness` count these routes separately in the aggregate
metrics. Solver-backed results use source `mip`; original-input skips use `predicted_input`.

Only `INFEASIBLE` termination evidence counts as a robustness certificate. `INFEASIBLE_OR_UNBOUNDED`
does not identify which condition the solver established, so the benchmark leaves it unresolved. It
does not promote the benchmark formulation's expected boundedness into a solver proof.

### Per-sample instrumentation

`formulation_time_seconds` covers model construction, progressive tightening, target constraints,
the objective, and main-optimizer setup. `bound_tightening_time_seconds` is the sum of each ReLU
layer's complete bounds phase plus solver wall time for bounds computed outside a ReLU layer.
`formulation_residual_time_seconds` is formulation time minus that bound-tightening time. The
residual includes target and objective construction, optimizer setup, and any unscoped bound-loop
work that is not measured by a solver timer. `formulation_excluding_bound_solver_time_seconds`
subtracts only optimization-based bound-solver wall time, leaving interval propagation and
bound-loop overhead in the formulation time.

The two solver timing fields have different sources:

- `main_solve_wall_time_seconds` measures the wall time around the final `optimize!` call.
- `solve_time_seconds` is the final solve time reported by HiGHS.

The bound columns report logical requests, actual solver calls and statuses, progressive skips,
solver time, and work counters. Tightening rows name the algorithm used at that stage, so a layer
requested with MIP tightening can produce separate LP and MIP rows. ReLU columns use the
formulation's four phase classes: `zero_output`, `linear_in_input`, `constant_output`, and `split`.
Stable count is the sum of the first three; unstable count is `split`.

`num_structural_constraints` excludes variable bounds and integrality declarations.
`num_total_constraints` includes them. Main node, simplex-iteration, barrier-iteration, and relative
gap fields are missing when the solver does not expose a nonnegative value.

In `benchmark_tightening.csv`, `status_counts` and `skip_counts` contain sorted semicolon-separated
`name=count` pairs. Dedicated columns cover optimal and time-limit statuses and each progressive
skip reason.

`benchmark_schema_version` identifies the timing and output schema. Schema 8 extends backward
screening to feasibility runs with any tightening algorithm and records backward sign skips per
sample and per tightening group. Schema 7 applied screening only with `target_lp` and recorded the
backward screen setting, screen outcome counts, verification source and termination evidence
separately from the solver status. Schema 6 records the adversarial-example objective by name.
Schema 5 splits witness verification into target and perturbation checks. Schema 4 added
verified-witness fields and solution- and objective-limit status counts. Schema 3 recorded LP and
MIP stages separately when progressive MIP tightening is requested.
`semantic_outcome_schema_version` identifies the outcome-counting rules. Semantic schema 4 requires
both the numeric target check and perturbation-family membership check before counting an
adversarial example. Semantic schema 3 first required a verified target witness and recorded failed
verification separately. Semantic schema 2 added already-misclassified skipped inputs to the
adversarial count. Comparison tooling rejects runs with different schema versions, objectives, or
effective backward-screen settings. Metrics without objective metadata predate feasibility
benchmarking and use `closest`.

## Nightly Benchmark Workflow

A GitHub Actions workflow (`.github/workflows/nightly-benchmark.yml`) runs the feasibility WK17a
benchmark nightly on 500 samples with `target_lp` tightening and backward screening enabled. Manual
runs can select `backward_screen=false` to measure the baseline. Each run records its method in
`benchmark_metrics.csv` under `tightening_algorithm`.

### Schedule

Runs daily at 6 AM UTC. Manual runs default to `feasibility`; select the closest-objective variant
with `gh workflow run nightly-benchmark.yml -f objective=closest`.

### Dashboard

[Explore the nightly benchmarks](https://vtjeng.github.io/MIPVerify.jl/dev/benchmarks/). Documenter
copies the static dashboard from `docs/src/benchmarks/` when publishing the documentation. Opening
the page reads `daily.json` from the results branch. The nightly workflow rebuilds that file from
the archived metrics and publishes it in the same commit as the new run. To backfill or verify it
locally, run `python3 benchmarks/analysis/build_dashboard_data.py <results-checkout> <output.json>`.
Each per-sample row records pre-solver screening in `screen_time_seconds` and the resulting model’s
tightening method in `tightening_approach`.

For dates with reruns, the daily point uses the latest screened feasibility run if available,
otherwise the latest archived run. All runs remain in the tracking table. Drag the window in the
overview to browse earlier runs, or drag either edge to change the number of days shown. Copy the
address bar to share that view. The URL records the interval in days (or `all`), the metric’s CSV
column name, and both axis settings. By default, the link opens at the newest archived run. Moving
the window into history adds an inclusive UTC `end` date. Moving it back to the newest run removes
the date so the link follows future runs again.

Apply the GitHub label `verification-performance` to a measured verification change. The page reads
labeled PRs separately and marks the first nightly revision containing each merge commit. Unmerged
PRs appear in the list. Purple diamonds identify individual PR days. Select one for the PR titles
and links. The bundled marker snapshot supplies historical links when GitHub's API is unavailable.

### Results storage

Results are committed to the
[`benchmark-results`](https://github.com/vtjeng/MIPVerify.jl/tree/benchmark-results) branch:

- **`tracking.csv`** — one row per nightly run with aggregate metrics (append-only)
- **`runs/YYYY-MM-DD/<run_id>/`** — immutable per-run artifacts for each nightly or rerun
  (`benchmark_metrics.csv`, `benchmark_per_sample.csv`, `benchmark_relu_layers.csv`,
  `benchmark_tightening.csv`, `dependency_versions.csv`, `dependency_manifest.toml`)

### `tracking.csv` columns

| Column                                         | Description                                                                                                                |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `date`                                         | Run date (YYYY-MM-DD)                                                                                                      |
| `run_id`                                       | Immutable per-run identifier (`UTC timestamp` + SHA)                                                                       |
| `commit_sha`                                   | Git commit SHA benchmarked                                                                                                 |
| `benchmark_schema_version`                     | Version of the benchmark timing and output schema                                                                          |
| `semantic_outcome_schema_version`              | Version of the semantic outcome-counting rules                                                                             |
| `adversarial_example_objective`                | `feasibility` or `closest`; missing historical values mean `closest`                                                       |
| `backward_screen`                              | Whether backward screening was enabled for eligible runs                                                                   |
| `num_screen_certified`                         | Certificates reached without a solver                                                                                      |
| `num_screen_witness`                           | Checked search witnesses reached without a solver                                                                          |
| `julia_version`                                | Julia version used for the benchmark                                                                                       |
| `dependency_snapshot_sha256`                   | SHA-256 hash of the normalized dependency snapshot                                                                         |
| `dependency_change_summary`                    | Text diff against the previous appended run's snapshot; `[no dependency changes]` when identical, missing when unavailable |
| `wall_clock_seconds`                           | Total wall-clock time for the benchmark run                                                                                |
| `sum_total_time_seconds`                       | Sum of per-sample total times                                                                                              |
| `sum_solve_time_seconds`                       | Sum of per-sample solve times                                                                                              |
| `median_solve_time_seconds`                    | Median solve time among samples sent to the solver (blank for none)                                                        |
| `p90_solve_time_seconds`                       | 90th percentile solve time among samples sent to the solver (blank for none)                                               |
| `num_samples`                                  | Number of samples evaluated                                                                                                |
| `num_skipped_predicted_in_targeted`            | Already-misclassified inputs skipped before model construction; subset of adversarial outcomes                             |
| `num_certified_no_adversarial_example`         | Samples proven robust (infeasible)                                                                                         |
| `num_adversarial_example_found_or_best_known`  | Samples with adversarial examples found                                                                                    |
| `num_time_limit_unresolved`                    | Samples that hit the time limit                                                                                            |
| `num_no_primal_solution_other`                 | Samples with other non-primal outcomes                                                                                     |
| `num_witness_verification_failed`              | Samples with an available witness that failed either independent check                                                     |
| `num_witness_target_verification_failed`       | Available witnesses that failed the numeric network target or margin check; can overlap the perturbation failure count     |
| `num_witness_perturbation_verification_failed` | Available witnesses that failed perturbation-family membership; can overlap the target failure count                       |

## `append_to_tracking.jl`

Reads `benchmark_metrics.csv` and `dependency_versions.csv`, derives the dependency summary against
the previous run when available, and appends a summary row to `tracking.csv`. Used by the nightly
workflow.

### Usage

```sh
julia --project=benchmarks benchmarks/append_to_tracking.jl \
  --metrics-csv /tmp/bench/benchmark_metrics.csv \
  --dependency-versions-csv /tmp/bench/dependency_versions.csv \
  --tracking-csv /path/to/tracking.csv \
  --date 2024-01-15 \
  --commit-sha abc1234 \
  --run-id 2024-01-15T06-00-00Z-abc1234
```

## `compare_wk17a_benchmark.jl`

Compares two benchmark runs and gates on a maximum allowed regression in wall-clock and total solve
time.

### Usage

```sh
julia --project=benchmarks benchmarks/compare_wk17a_benchmark.jl \
  --baseline /tmp/bench-before \
  --candidate /tmp/bench-after \
  --max-regression 0.05
```

### Arguments

| Argument           | Default        | Description                                            |
| ------------------ | -------------- | ------------------------------------------------------ |
| `--baseline`       | **(required)** | Directory containing baseline `benchmark_metrics.csv`  |
| `--candidate`      | **(required)** | Directory containing candidate `benchmark_metrics.csv` |
| `--max-regression` | `0.05`         | Maximum allowed regression ratio (0.05 = 5%)           |

### Output

Prints a CSV-formatted comparison of wall-clock and total time plus outcome counts. The gate
requires matching schemas, matching semantic partition counts, complete schema-2 partitions, and
timing regressions within the configured limit. It exits with code 0 on `PASS` and 1 on `FAIL`.

## Paired before/after mini-reports

For a **performance-affecting change**, produce a paired before/after report that shows the
_distribution of per-sample improvements_ (not just aggregate totals) and attach it to the PR. The
workflow is three steps: run, analyze, publish.

### 1. Run both commits — `run_pair.sh`

Use `--base-backward-screen false --candidate-backward-screen true` to compare screening on and off
on the same revision. Omit these switches for historical runners that predate the option.

Runs the WK17a benchmark on two commits, each in its own throwaway git worktree (so each uses that
commit's own `src` + `benchmarks`), then analyzes the pair. The current branch and working tree are
untouched. The runner develops each worktree's MIPVerify checkout into its benchmark environment and
pins the historical reference pair (HiGHS.jl 1.23.0 / HiGHS_jll 1.14.0+0) on both sides, including
older commits whose benchmark project did not yet contain the pin.

```sh
benchmarks/run_pair.sh \
  --base <base-commit> --candidate <candidate-commit> \
  --out /tmp/pair-<slug> --samples 1:500 --tightening lp --main-time-limit 120 \
  --base-objective closest --candidate-objective feasibility
```

The paired runner uses `target_lp` on both sides by default. Pass `--tightening lp` when either
revision predates target LP or when reproducing an earlier LP comparison.

The side-specific objective flags are optional; without them, each commit uses its own benchmark
default.

Produces `/tmp/pair-<slug>/{base,candidate}` (benchmark outputs) and `/tmp/pair-<slug>/analysis`
(plots + tables). Write the filled report template to `analysis/report.md` before publishing.

### 2. Analyze — `analysis/`

`run_pair.sh` calls it for you; run it directly to re-analyze existing run dirs. It reports the
per-sample ratio distribution, aggregate saving and concentration, solve-status counts, and grouped
status and semantic-outcome changes, plus ECDF and scatter plots. See
[`analysis/README.md`](analysis/README.md).

### 3. Publish — `publish_report.sh`

Publishes an analysis dir to the **`benchmark-reports`** branch under a unique `pairs/<slug>/`. It
stages the analyzer's flat PNG files under `plots/`, keeps `report.md` and the statistics at the
archive root, and copies the sibling `base/` and `candidate/` runs as `baseline/` and `candidate/`.
The publisher is append-only and never forces: it aborts rather than overwrite an existing slug, and
retries a rejected push with fetch+rebase, so nothing already on the branch can be clobbered.

```sh
benchmarks/publish_report.sh /tmp/pair-<slug>/analysis <YYYY-MM-DD-slug>
```

After a successful push, the publisher prints the pinned raw URL base used by the report template's
`{{pinned-raw-base}}` plot links.

Then post a PR comment following [`REPORT_TEMPLATE.md`](REPORT_TEMPLATE.md): preamble (what the PR
changes, benchmark setup, link to the published `pairs/<slug>/` folder), `## Summary`, then
`## Detailed statistics` with `### Plots` as its first subsection — plots come before every table so
readers get the shape of the distribution before the numbers.

`benchmark-reports` is a manual, human-published branch, separate from the CI-managed
`benchmark-results` branch — the two never share a path.

## Affine score-gap screening for fixed-radius MNIST verification

Open [the interactive walkthrough](../docs/src/walkthrough/index.html) in a browser from a local
checkout. It follows a two-pixel example from interval arithmetic through back-substitution and
Target LP, then traces the measured WK17a and RSL18a results. The page loads its scripts, figures
and data from the same directory and needs no build step.

The public `find_adversarial_example` API enables backward score-gap screening by default for
feasibility checks on supported networks with a bounded L-infinity pixel box, before the chosen
solver tightening. The measured benchmark uses zero margin and Target LP. It first computes an
affine upper bound on each rival's score minus the true score. Positive coefficients use an upper
ReLU line. Negative coefficients use an adaptive lower line. It checks the maximizing pixel corner
for each open rival and then tries targeted projected gradient descent (PGD). Cases still open reach
Target LP and the MIP solver with the computed hidden-neuron bounds.

Run the WK17a benchmark through that public API from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --project=benchmarks \
  benchmarks/benchmark_wk17a_first100.jl --samples 1:2000 --out /tmp/wk17a-backward \
  --tightening target_lp --objective feasibility
```

The runner uses a pixel radius of 0.1, a 20-second limit per bound LP and a 120-second final MIP
limit. Use `--backward-screen false` for the Target LP baseline. The public API also accepts the
RSL18a network through `get_example_network_params("MNIST.RSL18a_linf0.1_authors")`. This runner
loads WK17a and records its layer instrumentation.

The CSV distinguishes the public verification status from an optimizer invocation. Screen-only
results have `solve_status=NO_SOLVER` and a `verification_source` of `backward_bound`, `corner` or
`pgd`. An original-input shortcut uses `predicted_input`. Those routes record zero main-solver time
and bound-solver calls. Solver results use `mip`. The witness columns record whether an available
input satisfies the requested target condition and perturbation family.

The [public API comparison](reports/2026-11-28-public-default/README.md) pairs screening on and off
on the same CPU core for each image. It includes both repeats, the per-image observations and the
settings needed to reproduce the comparison.

The [hidden-neuron endpoint comparison](reports/2026-11-30-hidden-endpoints/README.md) compares
forward and backward bounds for WK17a’s hidden neurons and explains why RSL18a’s single hidden layer
needs only forward intervals.

The [historical experiment](reports/2026-11-27-full-verifier.md) measured a standalone verifier
before this public integration. To reproduce its configurations, check out the
[pinned measured revision](https://github.com/vtjeng/MIPVerify.jl/tree/fae89161ee3aec9cfb630f2079de94d63d3400cc)
and follow that report's driver instructions. Earlier PGD-first timings have their own
[revision and reproduction instructions](reports/2026-11-26-backward-bounds.md).

## Negative results

We keep reports on plausible optimization ideas that did not improve benchmark performance. Future
work can inspect the evidence without merging the experimental code.

- [Projected gradient descent (PGD) warm-start benchmark](reports/2026-07-20-pgd-warm-start.md): The
  benchmark selected 12 MNIST WK17a samples for which PGD did not find an allowed perturbation that
  changed the model's predicted class. For each selected sample, it used the PGD input that came
  closest to changing the prediction to derive a complete solver warm start that initialized every
  variable in the mixed-integer programming model. Compared with no solver start, the PGD warm start
  increased solver work by 6.8%, measured as the geometric mean of per-sample simplex-iteration
  ratios. On the four samples with the highest no-start simplex work, the increase was 21.6%.
- [Single interval traversal benchmark](reports/2026-07-27-single-interval-traversal.md): Computing
  an affine expression's interval bounds walks every term and yields both endpoints, so asking for
  the upper bound and then the lower bound traversed each expression twice. Reading both endpoints
  from one traversal removed the second walk. On 500 MNIST WK17a samples the median per-sample ratio
  of Julia-only formulation time was 1.001. Three behaviorally identical runs of this benchmark
  spanned 412.1 s to 440.4 s of total Julia-only time, so an effect this small cannot be resolved
  here. Interval arithmetic is cheap enough that the redundant walks cost about 11 s against a 435 s
  baseline. Removing them entirely has a ceiling near 2.5%, below that spread.
- [Parallel lower ReLU lines in back-substitution](reports/2026-11-28-backward-lower-lines/README.md).
  Replacing the adaptive lower line with one parallel to the upper line sent more images to the
  solver at a pixel budget of ±0.10. Solver referrals rose from 34 to 42 on 2,000 WK17a images and
  from 49 to 55 on 100 RSL18a images. The WK17a timing difference was within repeat variation.
  RSL18a took 0.42% longer. Both rules gave the same final outcome on every image.
- [Checking the highest-scoring non-target first](reports/2026-11-28-screen-before-tightening/reference-order/README.md).
  Across 32 targeted WK17a images, ordering non-targets by their original scores reduced pairwise
  comparisons from 86 to 40. End-to-end timing differences on both WK17a and RSL18a were within
  repeat variation, so the verifier keeps label order.
- [Deferring LP relaxation inside Target LP](https://github.com/vtjeng/MIPVerify.jl/blob/9da366656db27da87d12688a0e901265b0a13ae3/benchmarks/reports/2026-11-29-deferred-target-relaxation/README.md).
  With default screening, all 83 images that reached Target LP still needed at least one LP to bound
  a target’s score margin. With screening off, eight WK17a images avoided LP preparation, but the
  timing gain did not repeat. See the
  [experiment discussion](https://github.com/vtjeng/MIPVerify.jl/pull/342) and the
  [archived solver commit](https://github.com/vtjeng/MIPVerify.jl/commit/4c0767a8165eaf94d6a51a108c735e92fa311699).
