include(joinpath(@__DIR__,"analyze_vicsek_size_bootstrap.jl"))
using .VicsekSizeBootstrap
using Statistics

function main()
    length(ARGS) >= 2 || error("usage: julia script input.csv output.csv [bootstrap-replicates]")
    if length(ARGS) >= 3 && tryparse(Int,ARGS[end]) !== nothing
        inputs, output = ARGS[1:end-2], ARGS[end-1]
        replicates = parse(Int,ARGS[end])
    else
        inputs, output = ARGS[1:end-1], ARGS[end]
        replicates = 20_000
    end
    starts = (35,39,43,47)
    groups = Dict{Tuple{Int,Float64,Int},Vector{Vector{Float64}}}()
    for input in inputs
        for line in readlines(input)[2:end]
            f = split(line, ',')
            n, noise, seed = parse(Int,f[1]),parse(Float64,f[3]),parse(Int,f[4])
            gaps = [parse(Float64,f[i])-parse(Float64,f[i+1]) for i in starts]
            push!(get!(groups,(n,noise,seed),Vector{Float64}[]),gaps)
        end
    end
    noises = sort(unique(noise for (_,noise,_) in keys(groups)))
    length(noises)==2 || error("input must contain exactly two noise levels")
    low_noise, high_noise = noises
    sizes = sort(unique(n for (n,_,_) in keys(groups)))
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"n,low_noise,high_noise,scale,seed_count,mean_gap_change,ci95_low,ci95_high,bootstrap_replicates")
        for n in sizes, scale_index in eachindex(starts)
            low_seeds=sort([seed for (nn,noise,seed) in keys(groups) if nn==n&&noise==low_noise])
            high_seeds=sort([seed for (nn,noise,seed) in keys(groups) if nn==n&&noise==high_noise])
            low_seeds==high_seeds || error("noise conditions must share seeds for N=$n")
            low=Float64[]; high=Float64[]
            for seed in low_seeds
                push!(low,mean(row[scale_index] for row in groups[(n,low_noise,seed)]))
                push!(high,mean(row[scale_index] for row in groups[(n,high_noise,seed)]))
            end
            result=paired_bootstrap_mean_difference(high,low;replicates,
                seed=round(Int,(low_noise+high_noise)*100_000)+n+scale_index)
            scale=(1,2,4,8)[scale_index]
            println(io,"$n,$low_noise,$high_noise,$scale,$(length(low_seeds)),$(result.mean_difference),$(result.lower),$(result.upper),$(result.replicates)")
            println("N=$n noise=$(low_noise)→$(high_noise) scale=$(scale)r Δgap=$(round(result.mean_difference,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))]")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
