# Deferring the Target LP relaxation

## Conclusion

We kept the existing solver. Checking the score ranges before preparing the linear program (LP)
would save work only on images where that check rules out every rival. None of the 83 images that
reached Target LP in the default MNIST runs met that condition. With backward screening turned off,
we could select eight images where the check ruled out every rival. Checking first saved 0.21
seconds across those eight in one repeat and took 0.11 seconds longer in the next. That saving was
too small and inconsistent to justify maintaining a separate calculation for bounds before
relaxation.

## Which ranges does the verifier compute?

1. **Before the backward score-gap passes**, the verifier computes a range for each hidden neuron
   over all allowed changes to the pixels. It uses these ranges to choose bounding lines for the
   ReLUs.
2. **During a backward pass**, it starts with one rival’s score minus the true digit’s score and
   works back to the pixels. A negative upper bound rules out that rival. The current screen goes
   straight from the hidden-neuron ranges to these per-rival passes. We also tried comparing
   separate final-score ranges here in a local prototype. That is a different experiment from the
   change measured below.
3. **Inside Target LP**, after model construction, the verifier can bound each final score from the
   ranges on the model variables. For the zero margin used here, it rules out a rival if the rival’s
   highest allowed score is strictly below the true digit’s lowest allowed score. Equality leaves a
   tie open. This is the score-range check whose timing we tested here.

The score-range check needs only arithmetic. Each final score is a bias plus a weighted sum of
hidden outputs. To bound the score from above, start at the bias and, for each positive weight, use
the highest allowed hidden output. For each negative weight, use the lowest. Reversing those choices
gives a lower bound. The verifier can read the required ranges from the model before solving any
target-margin LP.

For example, suppose a hidden output $h$ ranges from 0 to 2, the rival scores $h$, and the true
digit scores $h+1$. Their score ranges are $[0,2]$ and $[1,3]$. Comparing the endpoints gives an
upper bound of $2-1=1$ on the rival’s lead. The rival stays open because the check uses the rival’s
highest score and the true digit’s lowest score, which occur at different inputs. A backward pass
starts with the difference $h-(h+1)=-1$ and immediately rules out the rival.

## What the experiment changed

The experiment reordered two operations inside Target LP, after the verifier had already built the
model.

- **Current solver (relax first).** Prepare the model for an LP by temporarily letting integer
  variables take fractional values. Then check the score ranges. If the ranges settle the image, the
  solver still has to restore the variables it changed.
- **Proposed solver (check first).** Check the score ranges first. Prepare the model for an LP only
  if a rival survives.
  [Archived solver commit](https://github.com/vtjeng/MIPVerify.jl/commit/4c0767a8165eaf94d6a51a108c735e92fa311699)

| Network | Backward screen | Target-margin LPs | Images | Relax first (s) | Check first (s) | Time change ± repeat spread |
| ------- | --------------- | ----------------- | -----: | --------------: | --------------: | --------------------------: |
| WK17a   | Default         | At least one      |      8 |          35.261 |          34.709 |            -1.56% ± 3.65 pp |
| WK17a   | Off             | None              |      8 |           5.243 |           5.193 |            -0.95% ± 0.79 pp |
| WK17a   | Off             | At least one      |      8 |           8.911 |           9.031 |            +1.35% ± 5.44 pp |
| RSL18a  | Default         | At least one      |      8 |         990.340 |         992.176 |            +0.19% ± 0.42 pp |
| RSL18a  | Off             | At least one      |      8 |         623.310 |         624.628 |            +0.21% ± 0.29 pp |

Times are the summed end-to-end seconds for the eight images in each row, averaged over two runs. A
negative change means the candidate took less time. The ± value is the absolute difference between
the two unchanged baseline totals divided by their mean, in percentage points. It measures repeat
variation on this machine. Each image appears in four observations. The screen-off rows measure a
separate configuration.

[Per-image timings and statuses](per-image.csv) · [Raw observations](observations.csv) ·
[Repeat totals and formulation time](totals.csv)

## What changed?

- **Default screening.** All 16 sampled fallback cases needed a margin LP on both revisions. Both
  timing differences were smaller than the baseline repeat spread. All eight RSL18a cases reached
  the 120-second final-solve limit in every observation.
- **Screening disabled, no margin LP.** On eight WK17a images the candidate skipped all eight
  relax-and-restore cycles per repeat. Total time fell from 5.222 to 5.009 seconds on the first
  repeat and rose from 5.263 to 5.376 seconds on the second. Across repeats, the saving averaged
  0.050 seconds for eight images (about 6 ms per image). This sample gives no repeatable end-to-end
  speedup.
- **Screening disabled, one or more margin LPs.** Both revisions relaxed the model once on each of
  the 16 selected cases. The time changes fell within baseline repeat variation on both networks.
- **Verification outcomes.** All four observations for every image/setting agreed on status and on
  the total number of bound solver calls. Each arm returned 48 robustness certificates, six verified
  witnesses and 26 unresolved timeouts across its 80 calls. These counts include both repeats.

## Which images reached Target LP?

We started with the [published runs](../2026-11-29-public-default/README.md) on the first 2,000
WK17a images and the first 100 RSL18a images. Backward screening or the original prediction settled
1,966 WK17a and 51 RSL18a images before model construction. We traced the remaining 34 and 49 images
through the public API on merged master. All 83 reached the target-margin routine, and every one
needed at least one LP there.

We chose up to eight images per network and LP group, in increasing MNIST test index, before timing.
Because the default yielded no examples where all margins could be settled by interval bounds, we
repeated selection with backward screening disabled. WK17a supplied eight examples of each kind by
image 19. On RSL18a, two of the first 100 images skipped the model and all other 98 needed nine
target-margin LPs. The [selection](selection.csv) gives every timed image and CPU. The
[untimed traces](probes.csv) give the LP count and the number of times the target-margin routine
relaxed integrality.

The eight WK17a cases were MNIST test images **1, 2, 3, 4, 5, 6, 7 and 11** (one-based test-set
indices), labeled **7, 2, 1, 0, 4, 1, 4 and 0**, respectively. They were the first eight images, in
index order, for which the score-range check ruled out every rival when backward screening was
disabled. With screening enabled, backward bounds certified all eight before model construction in
both repeats.
[Per-image outcomes](../2026-11-29-public-default/default/WK17a/outcomes-by-repeat.csv)

### Can an image pass backward screening and still need zero margin LPs?

Yes. When backward screening runs, reaching Target LP means a rival survived the backward bound on
its score difference. Target LP then checks an interval derived from the variables in the solver
model. The two bounds can differ even on the same input range.

For a one-pixel example, take $x \in [0,1]$ and a hidden ReLU with input $z=3x-1$ and output
$h=\max(0,z)$. Give the true class a score of $0.25$ and two rivals scores of $-h$ and $-1$. The
second rival loses immediately. For the first, the backward screen uses the lower line $h \ge z$ on
$[-1,2]$. Its upper bound on the rival’s lead is $-z-0.25$, which reaches $+0.75$ at $z=-1$. That
leaves a tie open. The solver model also has the bound $h \ge 0$, so its interval check gives
$-h-0.25 \le -0.25$ and rules out the last rival. On this example the public verifier built the
model and made zero bound-solver calls.

## Paired measurements

We timed the entire public call to `find_adversarial_example`, including model construction,
tightening, the final solve and returned-witness checks. Each call asked whether a rival could tie
or beat the original MNIST label within a pixel budget of ±0.1. Both arms used Target LP, a
20-second tightening limit and a 120-second final-solve limit. The baseline was
[merged master](https://github.com/vtjeng/MIPVerify.jl/commit/407294964acddaffc32401389040ac951d2dbaff)
and the candidate was the
[deferred relaxation](https://github.com/vtjeng/MIPVerify.jl/commit/4c0767a8165eaf94d6a51a108c735e92fa311699).
The archived tag `experiment/deferred-target-lp-relaxation` points to the measured solver commit.

Each image ran twice per arm on the same machine and pinned physical core (Intel Core i7-8700K). Arm
order was balanced across cores and reversed for the second repeat. Each process warmed the selected
routes before measurement. Both arms used Julia 1.12.6, JuMP 1.31.1 and HiGHS.jl 1.23.0 with HiGHS
1.14.0. Julia, BLAS and HiGHS each used one thread. LP counts and relaxation counts were checked
separately on both revisions, outside the timed process. The timing records also include all bound
solver calls throughout model construction.

## Reproduce a timing lane

Use a Linux checkout with the benchmark MNIST weights and dataset available. From the root of the
checkout containing this report, the following commands reproduce both repeats on each revision for
the images assigned to CPU 2. The four timing lanes used CPUs 2, 4, 6 and 8. CPUs 4 and 8 used the
opposite arm order. Each replicate writes a new CSV.

```sh
report="$PWD/benchmarks/reports/2026-11-29-deferred-target-relaxation"
study=$(mktemp -d)
baseline=407294964acddaffc32401389040ac951d2dbaff
candidate=4c0767a8165eaf94d6a51a108c735e92fa311699
for arm in base after; do
    revision=$baseline
    if [ "$arm" = after ]; then revision=$candidate; fi
    mkdir -p "$study/$arm/env"
    git worktree add --detach "$study/$arm/checkout" "$revision"
    cp "$study/$arm/checkout/benchmarks/Project.toml" "$study/$arm/env/"
    gzip -dc "$report/driver/Manifest.toml.gz" > "$study/$arm/env/Manifest.toml"
    julia --project="$study/$arm/env" -e 'using Pkg; Pkg.instantiate()'
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
for repeat in 1 2; do
    arms="base after"
    if [ "$repeat" = 2 ]; then arms="after base"; fi
    for arm in $arms; do
        revision=$baseline
        if [ "$arm" = after ]; then revision=$candidate; fi
        taskset -c 2 julia --project="$study/$arm/env" "$report/driver/time.jl" \
            "$report/selection.csv" "$study/timed-2-$arm-$repeat.csv" "$arm" "$repeat" 2 "$revision"
    done
done
```

To repeat the untimed probe, supply a comma-separated list of one-based image indices in a plain
text file. The last argument controls whether to stop once eight images of each kind have reached
Target LP. The probe stops each verifier call after target-margin screening and records a separate
count for that routine.

```sh
echo 1,2,3,4,5,6,7,11 > "$study/ids"
julia --project="$study/after/env" "$report/driver/probe.jl" \
    WK17a false "$study/ids" "$study/probe.csv" false
```

Recompute the cohort totals from the published observations, or pass the paths to the timing CSVs
from a new run.

```sh
python3 "$report/driver/summarize.py" "$report/observations.csv"
```
