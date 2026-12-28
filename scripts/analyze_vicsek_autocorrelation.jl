module VicsekAutocorrelation

using Statistics

export integrated_autocorrelation_time, lag_one_correlation, lag_correlation

function lag_correlation(values::AbstractVector{<:Real}, lag::Integer)
    1 <= lag < length(values) ||
        throw(ArgumentError("lag must be at least 1 and less than series length"))
    x = Float64.(values)
    all(isfinite, x) || throw(ArgumentError("series must be finite"))
    centered = x .- mean(x)
    variance = sum(abs2, centered)
    variance > 0 || throw(ArgumentError("series must have non-zero variance"))
    return sum(centered[1:end-lag] .* centered[lag+1:end]) / variance
end

function lag_one_correlation(values::AbstractVector{<:Real})
    return lag_correlation(values, 1)
end

function integrated_autocorrelation_time(values::AbstractVector{<:Real})
    length(values) >= 2 || throw(ArgumentError("at least two values are required"))
    x = Float64.(values)
    centered = x .- mean(x)
    variance = sum(abs2, centered)
    variance > 0 || throw(ArgumentError("series must have non-zero variance"))
    n = length(x)
    τ = 1.0
    for lag in 1:(n - 1)
        ρ = lag_correlation(values, lag)
        ρ <= 0 && break
        τ += 2ρ
    end
    return τ
end

end

using .VicsekAutocorrelation
using Statistics

function main()
    input = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "noise17-19-seeds10-3200.csv")
    output = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "autocorrelation.csv")
    start_step = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 801
    start_step >= 1 || error("start-step must be positive")

    groups = Dict{Tuple{Int,Float64,Int},Vector{Tuple{Int,Float64}}}()
    for line in readlines(input)[2:end]
        fields = split(line, ',')
        n, noise, seed, block_start = parse(Int, fields[1]), parse(Float64, fields[3]),
            parse(Int, fields[4]), parse(Int, fields[5])
        block_start >= start_step || continue
        push!(get!(groups, (n, noise, seed), Tuple{Int,Float64}[]),
              (block_start, parse(Float64, fields[7])))
    end
    isempty(groups) && error("no blocks at or after start-step=$start_step")

    conditions = sort(unique((n, noise) for (n, noise, _) in keys(groups)))
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,noise,start_step,seeds,blocks_per_seed,mean_lag1,sd_lag1,mean_tau_int,sd_tau_int,mean_effective_blocks")
        for (n, noise) in conditions
            lag1, taus, effective = Float64[], Float64[], Float64[]
            seed_count = 0
            block_count = 0
            for ((nn, nn_noise, _), ordered) in groups
                nn == n && nn_noise == noise || continue
                sort!(ordered; by=first)
                starts = first.(ordered)
                values = last.(ordered)
                length(values) >= 2 || continue
                all(diff(starts) .== diff(starts)[1]) ||
                    error("non-uniform block spacing for N=$n noise=$noise")
                push!(lag1, lag_one_correlation(values))
                τ = integrated_autocorrelation_time(values)
                push!(taus, τ)
                push!(effective, length(values) / τ)
                seed_count += 1
                block_count = length(values)
            end
            seed_count > 0 || error("no usable seed series for N=$n noise=$noise")
            sd_lag1 = length(lag1) > 1 ? std(lag1) : 0.0
            sd_tau = length(taus) > 1 ? std(taus) : 0.0
            println(io, "$n,$noise,$start_step,$seed_count,$block_count,$(mean(lag1)),$sd_lag1,$(mean(taus)),$sd_tau,$(mean(effective))")
            println("N=$n noise=$noise lag1=$(round(mean(lag1),digits=3)) tau_int=$(round(mean(taus),digits=2)) effective_blocks=$(round(mean(effective),digits=2))")
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
