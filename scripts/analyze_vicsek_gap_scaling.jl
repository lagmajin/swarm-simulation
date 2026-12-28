module VicsekGapScaling

using Random
using Statistics

export loglog_slope, bootstrap_gap_exponent

function loglog_slope(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) && length(x) >= 2 ||
        throw(ArgumentError("x and y need equal lengths of at least two"))
    xx, yy = Float64.(x), Float64.(y)
    all(v -> isfinite(v) && v > 0, xx) &&
        all(v -> isfinite(v) && v > 0, yy) ||
        throw(ArgumentError("log-log values must be finite and positive"))
    lx, ly = log.(xx), log.(yy)
    dx, dy = lx .- mean(lx), ly .- mean(ly)
    denominator = sum(abs2,dx)
    denominator > 0 || throw(ArgumentError("x values must vary"))
    return sum(dx .* dy) / denominator
end

function bootstrap_gap_exponent(differences::AbstractMatrix{<:Real},
                                sizes::AbstractVector{<:Real};
                                replicates::Integer=20_000, seed::Integer=0)
    size(differences,2) == length(sizes) ||
        throw(ArgumentError("one size is required per difference column"))
    size(differences,1) >= 2 || throw(ArgumentError("at least two seeds are required"))
    replicates > 0 || throw(ArgumentError("replicates must be positive"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    all(isfinite,differences) || throw(ArgumentError("differences must be finite"))
    rng = MersenneTwister(seed)
    n = size(differences,1)
    slopes = Float64[]
    for _ in 1:replicates
        means = zeros(size(differences,2))
        for _ in 1:n
            row = rand(rng,1:n)
            means .+= differences[row,:]
        end
        means ./= n
        all(>(0),means) || continue
        push!(slopes,loglog_slope(sizes,means))
    end
    isempty(slopes) && throw(ArgumentError("no bootstrap replicate had positive size gaps"))
    sort!(slopes)
    lower = clamp(ceil(Int,0.025*length(slopes)),1,length(slopes))
    upper = clamp(ceil(Int,0.975*length(slopes)),1,length(slopes))
    return (mean_exponent=mean(slopes),lower=slopes[lower],upper=slopes[upper],
            valid_replicates=length(slopes),total_replicates=replicates)
end

end

using .VicsekGapScaling
using Statistics

function main()
    length(ARGS) >= 2 || error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS) >= 3 && tryparse(Int,ARGS[end]) !== nothing
        inputs, output = ARGS[1:end-2], ARGS[end-1]
        replicates = parse(Int,ARGS[end])
    else
        inputs, output = ARGS[1:end-1], ARGS[end]
        replicates = 20_000
    end
    starts = (35,39,43,47)
    groups = Dict{Tuple{Int,Float64,Int},Vector{NTuple{4,Float64}}}()
    for input in inputs, line in readlines(input)[2:end]
        f = split(line, ',')
        n, noise, seed = parse(Int,f[1]),parse(Float64,f[3]),parse(Int,f[4])
        gaps = ntuple(i -> parse(Float64,f[starts[i]])-parse(Float64,f[starts[i]+1]),4)
        push!(get!(groups,(n,noise,seed),NTuple{4,Float64}[]),gaps)
    end
    noises = sort(unique(noise for (_,noise,_) in keys(groups)))
    sizes = (600,1200,2400)
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,scale,seed_count,mean_gap_exponent,ci95_low,ci95_high,valid_replicates,total_replicates")
        for noise in noises, scale_index in eachindex(starts)
            seeds = sort([seed for (n,nn,seed) in keys(groups) if n==300 && nn==noise])
            length(seeds) >= 2 || continue
            differences = Matrix{Float64}(undef,length(seeds),length(sizes))
            for (row,seed) in enumerate(seeds)
                base_rows = groups[(300,noise,seed)]
                base_gap = mean(values[scale_index] for values in base_rows)
                for (column,n) in enumerate(sizes)
                    haskey(groups,(n,noise,seed)) ||
                        error("missing matched N=$n noise=$noise seed=$seed")
                    target_gap = mean(values[scale_index] for values in groups[(n,noise,seed)])
                    differences[row,column] = target_gap-base_gap
                end
            end
            result = bootstrap_gap_exponent(differences,collect(sizes);
                replicates,seed=round(Int,noise*100_000)+scale_index)
            scale = (1,2,4,8)[scale_index]
            println(io,"$noise,$scale,$(length(seeds)),$(result.mean_exponent),$(result.lower),$(result.upper),$(result.valid_replicates),$(result.total_replicates)")
            println("noise=$noise scale=$(scale)r seeds=$(length(seeds)) exponent=$(round(result.mean_exponent,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))] valid=$(result.valid_replicates)/$(result.total_replicates)")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
