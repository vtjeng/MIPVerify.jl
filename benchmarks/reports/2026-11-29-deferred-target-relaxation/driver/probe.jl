include("call.jl")
# Redefine only the target-margin method in this untimed process. Stop before
# constructing the final disjunction or solving the final MIP.
struct MarginProbe <: Exception
    calls::Int
    relaxations::Int
end
function install_probe()
    raw = read(joinpath(pkgdir(MIPVerify), "src/net_components/core_ops.jl"), String)
    fn = match(r"function constrain_target_margins!\(.*?\nend\n"s, raw).match
    marker = "    if isempty(remaining)"
    @assert occursin(marker, fn)
    src=replace(
        fn,
        "    reference = " => "    nrelax = 0\n    count_calls() = summarize_verification_stats(get_verification_stats(model))[:BoundSolverCallCount]\n    initial_calls = count_calls()\n    reference = ",
    )
    src=replace(
        src,
        "relax_integrality_context(model, true) do _\n" => "relax_integrality_context(model, true) do _\n            nrelax += 1\n",
    )
    @assert occursin("nrelax += 1", src)
    src=replace(
        src,
        marker => "    throw(Main.MarginProbe(count_calls()-initial_calls,nrelax))\n"*marker,
    )
    Base.include_string(MIPVerify, src)
end
install_probe()
function main(network, screen, ids, dest, early)
    net=MIPVerify.get_example_network_params("MNIST.$(network)_linf0.1_authors")
    data=MIPVerify.read_datasets("MNIST").test
    zero=lp=0
    for i in ids
        c=try
            verify(net, data, i, screen)
            nothing
        catch e
            e isa MarginProbe || rethrow()
            e
        end
        row=(;
            network,
            screen,
            image = i,
            reached = !isnothing(c),
            calls = isnothing(c) ? -1 : c.calls,
            relaxations = isnothing(c) ? 0 : c.relaxations,
        )
        CSV.write(dest, [row]; append = isfile(dest))
        if !isnothing(c)
            zero += c.calls==0
            lp += c.calls>0
        end
        early && zero>=8 && lp>=8 && break
    end
end
net=ARGS[1];
screen=parse(Bool, ARGS[2])
main(net, screen, parse.(Int, split(readchomp(ARGS[3]), ',')), ARGS[4], parse(Bool, ARGS[5]))
