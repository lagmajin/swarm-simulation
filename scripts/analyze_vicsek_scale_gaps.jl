using Statistics

function main()
    length(ARGS) == 2 || error("usage: julia script input.csv output.csv")
    input, output = ARGS
    # permutation layout: observed/null_mean/null_sd/z for 1r, 2r, 4r, 8r
    starts = (35,39,43,47)
    groups = Dict{Tuple{Int,Float64,Int},Vector{Vector{Float64}}}()
    for line in readlines(input)[2:end]
        f = split(line, ',')
        n, noise, seed = parse(Int,f[1]), parse(Float64,f[3]), parse(Int,f[4])
        gaps = [parse(Float64,f[i]) - parse(Float64,f[i+1]) for i in starts]
        all(isfinite, gaps) || error("non-finite permutation gap for seed=$seed")
        push!(get!(groups,(n,noise,seed),Vector{Float64}[]),gaps)
    end
    conditions = sort(unique((n,noise) for (n,noise,_) in keys(groups)))
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"n,noise,scale,seed_count,mean_gap,sd_seed,positive_seed_count")
        for (n,noise) in conditions, scale_index in eachindex(starts)
            per_seed = Float64[]
            for ((nn,nn_noise,_), snapshots) in groups
                nn == n && nn_noise == noise || continue
                push!(per_seed,mean(snapshot[scale_index] for snapshot in snapshots))
            end
            average = mean(per_seed)
            deviation = length(per_seed)>1 ? std(per_seed) : 0.0
            positive = count(>(0),per_seed)
            scale = (1,2,4,8)[scale_index]
            println(io,"$n,$noise,$scale,$(length(per_seed)),$average,$deviation,$positive")
            println("N=$n noise=$noise scale=$(scale)r gap=$(round(average,digits=3))±$(round(deviation,digits=3)) positive=$positive/$(length(per_seed))")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
