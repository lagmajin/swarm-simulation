module VicsekOrderRuns

using Statistics

export order_run_metrics

function order_run_metrics(values::AbstractVector{<:Real}; threshold=0.5)
    isempty(values) && throw(ArgumentError("at least one block is required"))
    isfinite(threshold) && 0 <= threshold <= 1 ||
        throw(ArgumentError("threshold must be in [0,1]"))
    above = values .>= threshold
    longest = current = transitions = 0
    for i in eachindex(above)
        current = above[i] ? current + 1 : 0
        longest = max(longest, current)
        if i > firstindex(above) && above[i] != above[i - 1]
            transitions += 1
        end
    end
    return (occupancy=count(above) / length(above),
            longest_run=longest,
            transitions=transitions)
end

end

using .VicsekOrderRuns
using Statistics

function main()
    input = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "noise17-19-seeds10-3200.csv")
    output = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "order-runs.csv")
    start_step = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 801
    threshold = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.5
    start_step >= 1 || error("start-step must be positive")

    groups = Dict{Tuple{Int,Float64,Int},Vector{Tuple{Int,Float64}}}()
    for line in readlines(input)[2:end]
        f = split(line, ',')
        n, noise, seed, block_start = parse(Int, f[1]), parse(Float64, f[3]),
            parse(Int, f[4]), parse(Int, f[5])
        block_start >= start_step || continue
        push!(get!(groups, (n,noise,seed), Tuple{Int,Float64}[]),
              (block_start,parse(Float64,f[7])))
    end
    isempty(groups) && error("no blocks at or after start-step=$start_step")

    conditions = sort(unique((n,noise) for (n,noise,_) in keys(groups)))
    block_counts = unique(length(rows) for rows in values(groups))
    length(block_counts) == 1 || error("all seed series must have the same number of blocks")
    blocks = only(block_counts)
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,noise,start_step,threshold,seeds,blocks,mean_occupancy,sd_occupancy,mean_longest_run,sd_longest_run,seeds_occupancy_ge_half,seeds_run_ge4,mean_transitions")
        for (n,noise) in conditions
            occupancies, runs, transitions = Float64[], Float64[], Float64[]
            for ((nn,nn_noise,_), rows) in groups
                nn == n && nn_noise == noise || continue
                sort!(rows; by=first)
                phi_values = last.(rows)
                metrics = order_run_metrics(phi_values; threshold)
                push!(occupancies, metrics.occupancy)
                push!(runs, metrics.longest_run)
                push!(transitions, metrics.transitions)
            end
            mean_occ, sd_occ = mean(occupancies), std(occupancies)
            mean_run, sd_run = mean(runs), std(runs)
            occ_half = count(>=(0.5),occupancies)
            run_four = count(>=(4),runs)
            mean_transitions = mean(transitions)
            println(io, "$n,$noise,$start_step,$threshold,$(length(runs)),$blocks,$mean_occ,$sd_occ,$mean_run,$sd_run,$occ_half,$run_four,$mean_transitions")
            println("N=$n noise=$noise occupancy=$(round(mean_occ,digits=3)) longest_run=$(round(mean_run,digits=2))blocks seeds_occ>=0.5=$occ_half/$(length(runs)) seeds_run>=4=$run_four/$(length(runs)) transitions=$(round(mean_transitions,digits=2))")
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
