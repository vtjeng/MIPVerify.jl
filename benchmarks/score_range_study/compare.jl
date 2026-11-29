using CSV, MIPVerify, LinearAlgebra
BLAS.set_num_threads(1)
const BB = MIPVerify.BackwardBounds

# Change only the lower line on an unstable ReLU with a negative objective coefficient.
function full_bound(stages, hidden, ilo, ihi, coeff, policy)
    intercept = 0.0
    for k in reverse(eachindex(stages))
        coeff, intercept =
            BB.backward_affine!(zeros(size(stages[k].weights, 1)), stages[k], coeff, intercept)
        if k > 1
            lo, hi = hidden[k-1]
            before = copy(coeff)
            intercept = BB.backward_relu!(coeff, intercept, lo, hi)
            for j in eachindex(coeff)
                if before[j] < 0 && lo[j] < 0 < hi[j]
                    coeff[j] = policy == :zero ? 0.0 : before[j]
                end
            end
        end
    end
    return BB.upper_at_box(coeff, intercept, ilo, ihi)
end

function compare(lane, lanes, dest)
    data=MIPVerify.read_datasets("MNIST").test
    for (name, n) in [("WK17a", 2000), ("RSL18a", 100)]
        nn=MIPVerify.get_example_network_params("MNIST.$(name)_linf0.1_authors")
        stages=BB.compile_stages(nn, size(MIPVerify.get_image(data, 1)))
        rows=NamedTuple[]
        for image in lane:lanes:n
            x=MIPVerify.get_image(data, image)
            ref=MIPVerify.get_label(data, image)+1
            argmax(vec(nn(x))) == ref || continue
            hidden, ilo, ihi=BB.hidden_bounds(stages, x; radius = 0.1)
            lo, hi=max.(0, hidden[end][1]), max.(0, hidden[end][2])
            s=last(stages)
            score_lo, score_hi=BB.interval_stage(s, lo, hi)
            rawhidden=empty(hidden)
            a, b=ilo, ihi
            for stage in stages[1:(end-1)]
                a, b=BB.interval_stage(stage, a, b)
                push!(rawhidden, (a, b))
                a, b=max.(0, a), max.(0, b)
            end
            for j in eachindex(score_hi)
                j==ref && continue
                obj=zeros(length(score_hi))
                obj[j], obj[ref]=1, -1
                plane, bias=BB.backward_affine!(zeros(length(lo)), s, obj, 0.0)
                separate=nextfloat(score_hi[j]-score_lo[ref])
                delta=BB.upper_at_box(plane, bias, lo, hi)
                back=BB.margin_upper(stages, hidden, ilo, ihi, ref, j)
                zero=full_bound(stages, hidden, ilo, ihi, obj, :zero)
                diag=full_bound(stages, hidden, ilo, ihi, obj, :diagonal)
                raw=BB.margin_upper(stages, rawhidden, ilo, ihi, ref, j)
                @assert all(isfinite, (separate, delta, back, zero, diag, raw))
                push!(
                    rows,
                    (; name, image, ref, target = j, separate, delta, back, zero, diag, raw),
                )
            end
        end
        CSV.write(dest, rows; append = isfile(dest))
    end
end
compare(parse.(Int, ARGS[1:2])..., ARGS[3])
