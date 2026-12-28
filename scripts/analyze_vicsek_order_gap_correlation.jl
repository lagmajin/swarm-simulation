module VicsekOrderGapCorrelation

using Statistics

export correlation

function correlation(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) && length(x) >= 3 ||
        throw(ArgumentError("paired series need at least three values"))
    a, b = Float64.(x), Float64.(y)
    all(isfinite, a) && all(isfinite, b) ||
        throw(ArgumentError("series must be finite"))
    da, db = a .- mean(a), b .- mean(b)
    denom = sqrt(sum(abs2,da) * sum(abs2,db))
    denom > 0 || throw(ArgumentError("series must have non-zero variance"))
    return sum(da .* db) / denom
end

end

using .VicsekOrderGapCorrelation
using Statistics

function main()
    length(ARGS) == 2 || error("usage: julia script input.csv output.csv")
    input, output = ARGS
    groups = Dict{Tuple{Int,Float64,Int},
                  Vector{Tuple{Int,NTuple{3,Float64},NTuple{4,Float64}}}}()
    starts = (35,39,43,47)
    for line in readlines(input)[2:end]
        f = split(line, ',')
        n, noise, seed, step = parse(Int,f[1]), parse(Float64,f[3]),
            parse(Int,f[4]), parse(Int,f[5])
        predictors = (parse(Float64,f[18]),parse(Float64,f[12]),parse(Float64,f[9]))
        gaps = ntuple(i -> parse(Float64,f[starts[i]]) -
                           parse(Float64,f[starts[i]+1]),4)
        push!(get!(groups,(n,noise,seed),
                   Tuple{Int,NTuple{3,Float64},NTuple{4,Float64}}[]),
              (step,predictors,gaps))
    end
    conditions = sort(unique((n,noise) for (n,noise,_) in keys(groups)))
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"n,noise,predictor,scale,seed_count,mean_within_seed_correlation,sd_seed_correlation")
        for (n,noise) in conditions, (predictor_index,predictor) in
            enumerate((("global_order",1),("low_k_power",2),("fano",3))),
            scale_index in 1:4
            values = Float64[]
            for ((nn,nn_noise,_), rows) in groups
                nn == n && nn_noise == noise || continue
                sort!(rows;by=first)
                x = [row[2][predictor[2]] for row in rows]
                gaps = [row[3][scale_index] for row in rows]
                push!(values,correlation(x,gaps))
            end
            average = mean(values)
            deviation = length(values)>1 ? std(values) : 0.0
            scale = (1,2,4,8)[scale_index]
            println(io,"$n,$noise,$(predictor[1]),$scale,$(length(values)),$average,$deviation")
            println("N=$n noise=$noise predictor=$(predictor[1]) scale=$(scale)r corr=$(round(average,digits=3))±$(round(deviation,digits=3))")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
