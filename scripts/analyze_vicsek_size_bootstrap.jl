module VicsekSizeBootstrap

using Random
using Statistics

export paired_bootstrap_mean_difference

function paired_bootstrap_mean_difference(a::AbstractVector{<:Real},
                                          b::AbstractVector{<:Real};
                                          replicates::Integer=10_000,
                                          seed::Integer=0)
    length(a) == length(b) || throw(ArgumentError("paired samples must have equal length"))
    length(a) >= 2 || throw(ArgumentError("at least two paired samples are required"))
    replicates > 0 || throw(ArgumentError("replicates must be positive"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    x, y = Float64.(a), Float64.(b)
    all(isfinite, x) && all(isfinite, y) ||
        throw(ArgumentError("samples must be finite"))
    differences = x .- y
    rng = MersenneTwister(seed)
    boot = Vector{Float64}(undef, replicates)
    n = length(differences)
    for r in eachindex(boot)
        total = 0.0
        for _ in 1:n
            total += differences[rand(rng, 1:n)]
        end
        boot[r] = total / n
    end
    sort!(boot)
    lower_index = clamp(ceil(Int, 0.025 * replicates), 1, replicates)
    upper_index = clamp(ceil(Int, 0.975 * replicates), 1, replicates)
    return (mean_difference=mean(differences), lower=boot[lower_index],
            upper=boot[upper_index], replicates=replicates)
end

end

using .VicsekSizeBootstrap
using Statistics

function main()
    length(ARGS) >= 2 || error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS) >= 3 && tryparse(Int,ARGS[end]) !== nothing
        inputs = ARGS[1:end-2]
        output = ARGS[end-1]
        replicates = parse(Int,ARGS[end])
    else
        inputs = ARGS[1:end-1]
        output = ARGS[end]
        replicates = 10_000
    end
    groups = Dict{Tuple{Int,Float64,Int},Vector{Vector{Float64}}}()
    starts = (35,39,43,47)
    for input in inputs
        for line in readlines(input)[2:end]
            f = split(line, ',')
            n, noise, seed = parse(Int,f[1]), parse(Float64,f[3]), parse(Int,f[4])
            gaps = [parse(Float64,f[i])-parse(Float64,f[i+1]) for i in starts]
            push!(get!(groups,(n,noise,seed),Vector{Float64}[]),gaps)
        end
    end
    conditions = sort(unique((noise,seed) for (_,noise,seed) in keys(groups)))
    sizes = sort(unique(n for (n,_,_) in keys(groups)))
    300 in sizes || error("input must include N=300 as the paired reference")
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,n,scale,seed_count,mean_gap_difference,ci95_low,ci95_high,bootstrap_replicates")
        for noise in sort(unique(first(c) for c in conditions)), n in sizes
            n == 300 && continue
            seed_ids = sort([seed for (nn,nn_noise,seed) in keys(groups)
                             if nn == n && nn_noise == noise])
            reference_ids = sort([seed for (nn,nn_noise,seed) in keys(groups)
                                  if nn == 300 && nn_noise == noise])
            seed_ids == reference_ids || error("N=$n and N=300 must have matching seeds")
            for scale_index in eachindex(starts)
                target = Float64[]
                reference = Float64[]
                for seed in seed_ids
                    rows_n = groups[(n,noise,seed)]
                    rows_ref = groups[(300,noise,seed)]
                    length(rows_n) == length(rows_ref) ||
                        error("snapshot counts differ for seed=$seed")
                    push!(target,mean(row[scale_index] for row in rows_n))
                    push!(reference,mean(row[scale_index] for row in rows_ref))
                end
                result = paired_bootstrap_mean_difference(target,reference;
                    replicates,seed=round(Int,noise*100_000)+n+scale_index)
                scale = (1,2,4,8)[scale_index]
                println(io,"$noise,$n,$scale,$(length(seed_ids)),$(result.mean_difference),$(result.lower),$(result.upper),$(result.replicates)")
                println("noise=$noise N=$n scale=$(scale)r Δgap=$(round(result.mean_difference,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))]")
            end
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
