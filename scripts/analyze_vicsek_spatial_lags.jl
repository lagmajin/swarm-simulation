using Statistics

include(joinpath(@__DIR__, "analyze_vicsek_autocorrelation.jl"))
using .VicsekAutocorrelation

function main()
    length(ARGS) == 2 || error("usage: julia script input.csv output.csv")
    input, output = ARGS
    groups = Dict{Tuple{Int,Float64,Int},Vector{Tuple{Int,Vector{Float64}}}}()
    for line in readlines(input)[2:end]
        f = split(line, ',')
        n, noise, seed, step = parse(Int, f[1]), parse(Float64, f[3]),
            parse(Int, f[4]), parse(Int, f[5])
        values = parse.(Float64, f[[9,12,18,24]])
        push!(get!(groups, (n,noise,seed), Tuple{Int,Vector{Float64}}[]), (step,values))
    end
    lags = (1,2,3,5,8)
    names = ("fano","low_k_power","global_order","local_order_2r")
    conditions = sort(unique((n,noise) for (n,noise,_) in keys(groups)))
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,noise,lag_blocks,metric,seed_count,mean_correlation,sd_correlation")
        for (n,noise) in conditions, (metric_index,name) in enumerate(names), lag in lags
            correlations = Float64[]
            for ((nn,nn_noise,_), rows) in groups
                nn == n && nn_noise == noise || continue
                sort!(rows; by=first)
                steps = first.(rows)
                all(diff(steps) .== 100) || error("expected 100-step spacing")
                values = getindex.(last.(rows), metric_index)
                push!(correlations, lag_correlation(values, lag))
            end
            average = mean(correlations)
            deviation = length(correlations) > 1 ? std(correlations) : 0.0
            println(io, "$n,$noise,$lag,$name,$(length(correlations)),$average,$deviation")
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
