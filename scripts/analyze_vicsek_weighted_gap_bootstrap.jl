include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekWeightedGapBootstrap

using Statistics
using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export paired_weighting_gap_difference

function paired_weighting_gap_difference(unweighted_target::AbstractVector{<:Real},
                                         unweighted_reference::AbstractVector{<:Real},
                                         weighted_target::AbstractVector{<:Real},
                                         weighted_reference::AbstractVector{<:Real};
                                         replicates::Integer=20_000,
                                         seed::Integer=0)
    lengths = (length(unweighted_target), length(unweighted_reference),
               length(weighted_target), length(weighted_reference))
    all(==(first(lengths)), lengths) ||
        throw(ArgumentError("all four paired samples must have equal length"))
    length(unweighted_target) >= 2 ||
        throw(ArgumentError("at least two matched seeds are required"))
    all(isfinite, unweighted_target) && all(isfinite, unweighted_reference) &&
        all(isfinite, weighted_target) && all(isfinite, weighted_reference) ||
        throw(ArgumentError("samples must be finite"))
    unweighted_gap = Float64.(unweighted_target) .- Float64.(unweighted_reference)
    weighted_gap = Float64.(weighted_target) .- Float64.(weighted_reference)
    return paired_bootstrap_mean_difference(weighted_gap, unweighted_gap;
                                             replicates, seed)
end

end

using .VicsekWeightedGapBootstrap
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

    unweighted_observed = [column("permutation_observed_$(scale)r") for scale in (1,2,4,8)]
    unweighted_null = [column("permutation_null_mean_$(scale)r") for scale in (1,2,4,8)]
    weighted_observed = [column("weighted_observed_$(scale)r") for scale in (1,2,4,8)]
    weighted_null = [column("weighted_null_mean_$(scale)r") for scale in (1,2,4,8)]

    grouped = Dict{Tuple{Int,Float64,Int},Vector{NTuple{16,Float64}}}()
    for input in inputs
        split(readline(input), ',') == header ||
            error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input), 1)
            isempty(line) && continue
            row = split(line, ',')
            n, noise, seed = parse(Int,row[1]), parse(Float64,row[3]), parse(Int,row[4])
            values = ntuple(i -> parse(Float64,row[i <= 4 ? unweighted_observed[i] :
                                                        unweighted_null[i-4]]), 8)
            weighted_values = ntuple(i -> parse(Float64,row[i <= 4 ? weighted_observed[i] :
                                                                weighted_null[i-4]]), 8)
            push!(get!(grouped,(n,noise,seed),NTuple{16,Float64}[]),
                  (values..., weighted_values...))
        end
    end

    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,n,scale,seed_count,weighted_minus_unweighted_size_gap,ci95_low,ci95_high,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in sort(unique(key[1] for key in keys(grouped)))
            n == 300 && continue
            seeds = sort([seed for (nn,nn_noise,seed) in keys(grouped)
                          if nn == n && nn_noise == noise])
            reference_seeds = sort([seed for (nn,nn_noise,seed) in keys(grouped)
                                    if nn == 300 && nn_noise == noise])
            seeds == reference_seeds ||
                error("N=$n and N=300 must contain the same seeds")
            for scale_index in 1:4
                unweighted_target, unweighted_reference = Float64[], Float64[]
                weighted_target, weighted_reference = Float64[], Float64[]
                for seed in seeds
                    target_rows = grouped[(n,noise,seed)]
                    reference_rows = grouped[(300,noise,seed)]
                    length(target_rows) == length(reference_rows) ||
                        error("snapshot counts differ for seed=$seed")
                    push!(unweighted_target,
                          mean(row[scale_index]-row[scale_index+4] for row in target_rows))
                    push!(unweighted_reference,
                          mean(row[scale_index]-row[scale_index+4] for row in reference_rows))
                    push!(weighted_target,
                          mean(row[scale_index+8]-row[scale_index+12] for row in target_rows))
                    push!(weighted_reference,
                          mean(row[scale_index+8]-row[scale_index+12] for row in reference_rows))
                end
                result = paired_weighting_gap_difference(
                    unweighted_target, unweighted_reference,
                    weighted_target, weighted_reference;
                    replicates,
                    seed=round(Int,noise*100_000)+n+scale_index)
                scale = (1,2,4,8)[scale_index]
                println(io,"$noise,$n,$scale,$(length(seeds)),$(result.mean_difference),$(result.lower),$(result.upper),$(result.replicates)")
                println("noise=$noise N=$n scale=$(scale)r weighted−unweighted size gap=$(round(result.mean_difference,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))]")
            end
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
