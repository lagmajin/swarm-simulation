# Compare per-seed tail means under alternative burn-in windows.
# Usage: julia scripts/analyze_vicsek_burnin.jl [input.csv] [output.csv]
using Statistics

function main()
    input = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "convergence-seeds10.csv")
    output = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "burnin-analysis.csv")

    # key: (particle count, seed, block start); value: block mean polarization
    blocks = Dict{Tuple{Int,Int,Int},Float64}()
    max_step = 0
    for line in readlines(input)[2:end]
        fields = split(line, ',')
        n = parse(Int, fields[1])
        seed = parse(Int, fields[4])
        start = parse(Int, fields[5])
        max_step = max(max_step, parse(Int, fields[6]))
        blocks[(n, seed, start)] = parse(Float64, fields[7])
    end
    ns = sort(unique(key[1] for key in keys(blocks)))
    seeds = sort(unique(key[2] for key in keys(blocks)))
    burnins = (100, 300, 500)

    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,burnin,measured_steps,phi_mean,seed_sd,seed_min,seed_max")
        for n in ns, burn in burnins
            per_seed = Float64[]
            for seed in seeds
                starts = sort([key[3] for key in keys(blocks)
                               if key[1] == n && key[2] == seed && key[3] > burn])
                isempty(starts) && error("no measurement blocks for N=$n seed=$seed burn=$burn")
                push!(per_seed, mean(blocks[(n, seed, start)] for start in starts))
            end
            mean_phi = mean(per_seed)
            sd_phi = length(per_seed) > 1 ? std(per_seed) : 0.0
            measured = max_step - burn
            println(io, "$n,$burn,$measured,$mean_phi,$sd_phi,$(minimum(per_seed)),$(maximum(per_seed))")
            println("N=$n burn=$burn mean=$(round(mean_phi,digits=4)) seed_sd=$(round(sd_phi,digits=4)) range=$(round(minimum(per_seed),digits=4))-$(round(maximum(per_seed),digits=4))")
        end
    end
    println("wrote ", output)
end

main()
