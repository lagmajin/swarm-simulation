# Measure how persistently each seed stays above an order threshold.
# Usage: julia scripts/analyze_vicsek_persistence.jl [input.csv] [output.csv] [start-step] [threshold]
using Statistics

function main()
    input = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "threshold-pairs-seeds10.csv")
    output = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "persistence.csv")
    start_step = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 501
    threshold = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.5
    start_step >= 1 && isfinite(threshold) && 0 <= threshold <= 1 ||
        error("start-step must be positive and threshold must be in [0,1]")

    groups = Dict{Tuple{Int,Float64,Int},Vector{Float64}}()
    for line in readlines(input)[2:end]
        fields = split(line, ',')
        n, noise, seed, block_start = parse(Int, fields[1]), parse(Float64, fields[3]),
            parse(Int, fields[4]), parse(Int, fields[5])
        block_start >= start_step || continue
        push!(get!(groups, (n, noise, seed), Float64[]), parse(Float64, fields[7]))
    end
    isempty(groups) && error("no blocks at or after start-step=$start_step")

    conditions = sort(unique((n, noise) for (n, noise, _) in keys(groups)))
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,noise,start_step,threshold,seeds,mean_occupancy,occupancy_sd,all_blocks_above")
        for (n, noise) in conditions
            occupancies = Float64[]
            for ((nn, nn_noise, _), values) in groups
                nn == n && nn_noise == noise || continue
                push!(occupancies, count(>=(threshold), values) / length(values))
            end
            mean_occ = mean(occupancies)
            sd_occ = length(occupancies) > 1 ? std(occupancies) : 0.0
            all_above = count(==(1.0), occupancies)
            println(io, "$n,$noise,$start_step,$threshold,$(length(occupancies)),$mean_occ,$sd_occ,$all_above")
            println("N=$n noise=$noise occupancy=$(round(mean_occ,digits=3)) sd=$(round(sd_occ,digits=3)) all_blocks_above=$all_above/$(length(occupancies))")
        end
    end
    println("wrote ", output)
end

main()
