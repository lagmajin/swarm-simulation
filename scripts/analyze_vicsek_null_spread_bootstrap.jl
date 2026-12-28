include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekNullSpreadBootstrap

using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export paired_null_spread_difference

function paired_null_spread_difference(target::AbstractVector{<:Real},
                                       reference::AbstractVector{<:Real};
                                       replicates::Integer=20_000,
                                       seed::Integer=0)
    return paired_bootstrap_mean_difference(target, reference; replicates, seed)
end

end

using .VicsekNullSpreadBootstrap
using Statistics

function main()
    length(ARGS) >= 2 ||
        error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS) >= 3 && tryparse(Int, ARGS[end]) !== nothing
        inputs, output = ARGS[1:end-2], ARGS[end-1]
        replicates = parse(Int, ARGS[end])
    else
        inputs, output = ARGS[1:end-1], ARGS[end]
        replicates = 20_000
    end
    header = split(readline(first(inputs)), ',')
    column(name) = begin
        index = findfirst(==(name), header)
        index === nothing && error("missing CSV column: $name")
        index
    end
    unweighted_sd = [column("permutation_null_sd_$(scale)r") for scale in (1,2,4,8)]
    weighted_sd = [column("weighted_null_sd_$(scale)r") for scale in (1,2,4,8)]

    grouped = Dict{Tuple{Int,Float64,Int},Vector{NTuple{8,Float64}}}()
    for input in inputs
        split(readline(input), ',') == header || error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            isempty(line) && continue
            row = split(line, ',')
            n, noise, seed = parse(Int,row[1]),parse(Float64,row[3]),parse(Int,row[4])
            values = ntuple(i -> parse(Float64,row[i <= 4 ?
                unweighted_sd[i] : weighted_sd[i-4]]),8)
            all(isfinite,values) && all(>=(0),values) ||
                error("null SD values must be finite and non-negative")
            push!(get!(grouped,(n,noise,seed),NTuple{8,Float64}[]),values)
        end
    end

    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,n,scale,statistic,seed_count,mean_null_sd_change,ci95_low,ci95_high,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in sort(unique(key[1] for key in keys(grouped)))
            n == 300 && continue
            seeds = sort([seed for (nn,nn_noise,seed) in keys(grouped)
                          if nn == n && nn_noise == noise])
            reference_seeds = sort([seed for (nn,nn_noise,seed) in keys(grouped)
                                    if nn == 300 && nn_noise == noise])
            seeds == reference_seeds ||
                error("N=$n and N=300 must contain the same seeds")
            for scale_index in 1:4, (label,offset) in
                (("unweighted",0),("particle_weighted",4))
                target = [mean(row[scale_index+offset] for row in grouped[(n,noise,seed)])
                          for seed in seeds]
                reference = [mean(row[scale_index+offset]
                                  for row in grouped[(300,noise,seed)]) for seed in seeds]
                result = paired_null_spread_difference(target,reference;
                    replicates,seed=round(Int,noise*100_000)+n+scale_index+offset)
                scale = (1,2,4,8)[scale_index]
                println(io,"$noise,$n,$scale,$label,$(length(seeds)),$(result.mean_difference),$(result.lower),$(result.upper),$(result.replicates)")
                println("noise=$noise N=$n scale=$(scale)r $label null-SD Δ=$(round(result.mean_difference,digits=5)) CI=[$(round(result.lower,digits=5)),$(round(result.upper,digits=5))]")
            end
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
