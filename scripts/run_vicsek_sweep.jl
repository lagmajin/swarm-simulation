# Vicsek noise sweep: tail-mean order parameter Phi vs noise strength.
# Usage:
#   julia scripts/run_vicsek_sweep.jl [--output PATH] [--steps N] [--seeds 0,1,2]
#                                     [--noises 0,0.2,...] [--n N] [--ns 100,300,600]
#                                     [--density RHO]
# With --density, use a square box of side sqrt(n/rho) for each N, preserving
# density while varying system size. Reports across-seed standard deviation.
include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel

function parse_args(args)
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--")
            opts[a[3:end]] = i < length(args) ? args[i+1] : ""
            i += 2
        else
            i += 1
        end
    end
    return opts
end

function tail_mean_phi(params, seed, steps, tail)
    sim = VicsekSim(params; seed=seed)
    total, count = 0.0, 0
    for s in 1:steps
        step!(sim)
        if s > steps - tail
            total += order_parameter(sim); count += 1
        end
    end
    return total / count
end

function main()
    opts = parse_args(ARGS)
    steps = parse(Int, get(opts, "steps", "400"))
    tail = parse(Int, get(opts, "tail", "100"))
    ns = haskey(opts, "ns") ? parse.(Int, split(opts["ns"], ",")) :
         [parse(Int, get(opts, "n", "300"))]
    density = haskey(opts, "density") ? parse(Float64, opts["density"]) : nothing
    density === nothing || (isfinite(density) && density > 0) ||
        error("--density must be finite and positive")
    seeds = parse.(Int, split(get(opts, "seeds", "0,1,2"), ","))
    noises = parse.(Float64, split(get(opts, "noises", "0.0,0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0"), ","))
    output = get(opts, "output", joinpath(@__DIR__, "..", "results", "vicsek-sweep", "summary.csv"))
    seed_output = get(opts, "seed-output", nothing)

    rows = NamedTuple[]
    seed_rows = NamedTuple[]
    for nval in ns, noise in noises
        side = density === nothing ? 100.0 : sqrt(nval / density)
        phis = [tail_mean_phi(VicsekParams(n=nval, width=side, height=side, noise=noise), s, steps, tail) for s in seeds]
        for (seed, phi) in zip(seeds, phis)
            push!(seed_rows, (n=nval, noise=noise, seed=seed, phi=phi))
        end
        mean_phi = sum(phis) / length(phis)
        std_phi = length(phis) > 1 ?
            sqrt(sum((x - mean_phi)^2 for x in phis) / (length(phis) - 1)) : 0.0
        push!(rows, (n=nval, noise=noise, phi=mean_phi, phi_std=std_phi))
    end
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "noise,n,phi_tail_mean,phi_tail_std")
        for r in rows
            println(io, "$(r.noise),$(r.n),$(r.phi),$(r.phi_std)")
            println("n=$(rpad(r.n, 5)) noise=$(rpad(r.noise, 5)) Phi=$(round(r.phi, digits=4)) std=$(round(r.phi_std, digits=4))")
        end
    end
    println("wrote ", output)
    if seed_output !== nothing
        mkpath(dirname(seed_output))
        open(seed_output, "w") do io
            println(io, "noise,n,seed,phi_tail_mean")
            for r in seed_rows
                println(io, "$(r.noise),$(r.n),$(r.seed),$(r.phi)")
            end
        end
        println("wrote ", seed_output)
    end
end

main()
