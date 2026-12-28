module VicsekPhiAdjustedSizeGap

using Random
using Statistics
using LinearAlgebra

export conditional_size_effects

function design_row(n::Int, phi::Float64, center::Float64)
    d600, d1200, d2400 = n == 600 ? (1.0,0.0,0.0) :
                         n == 1200 ? (0.0,1.0,0.0) :
                         n == 2400 ? (0.0,0.0,1.0) : (0.0,0.0,0.0)
    centered = phi-center
    return [1.0,d600,d1200,d2400,centered,
            centered*d600,centered*d1200,centered*d2400]
end

function fit_effects(rows, center::Float64)
    x = reduce(vcat, permutedims(design_row(row.n,row.phi,center)) for row in rows)
    y = [row.gap for row in rows]
    length(y) >= 8 || throw(ArgumentError("not enough rows for adjusted regression"))
    beta = (x' * x) \ (x' * y)
    return beta[2:4]
end

function conditional_size_effects(rows;
                                  replicates::Integer=20_000,
                                  seed::Integer=0)
    replicates > 0 || throw(ArgumentError("replicates must be positive"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    all(row -> row.n in (300,600,1200,2400) &&
               isfinite(row.phi) && isfinite(row.gap), rows) ||
        throw(ArgumentError("rows contain invalid size or non-finite values"))
    seeds = sort(unique(row.seed for row in rows))
    length(seeds) >= 2 || throw(ArgumentError("at least two seeds are required"))
    for n in (300,600,1200,2400), s in seeds
        any(row -> row.n == n && row.seed == s, rows) ||
            throw(ArgumentError("missing matched size/seed combination"))
    end
    center = mean(row.phi for row in rows)
    point = fit_effects(rows,center)
    rng = MersenneTwister(seed)
    bootstrap = Matrix{Float64}(undef,replicates,3)
    clusters = [filter(row -> row.seed == s,rows) for s in seeds]
    for b in 1:replicates
        sample = eltype(rows)[]
        for _ in eachindex(seeds)
            append!(sample,clusters[rand(rng,eachindex(seeds))])
        end
        bootstrap[b,:] = fit_effects(sample,center)
    end
    intervals = map(1:3) do j
        values = sort(bootstrap[:,j])
        (lower=values[clamp(ceil(Int,0.025*replicates),1,replicates)],
         upper=values[clamp(ceil(Int,0.975*replicates),1,replicates)])
    end
    return (sizes=(600,1200,2400),center_phi=center,effects=point,
            intervals=intervals,replicates=replicates,seed_count=length(seeds))
end

end

using .VicsekPhiAdjustedSizeGap

function main()
    length(ARGS) >= 2 ||
        error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS) >= 3 && tryparse(Int,ARGS[end]) !== nothing
        inputs, output = ARGS[1:end-2], ARGS[end-1]
        replicates = parse(Int,ARGS[end])
    else
        inputs, output = ARGS[1:end-1], ARGS[end]
        replicates = 20_000
    end
    header = split(readline(first(inputs)), ',')
    column(name) = begin
        index = findfirst(==(name),header)
        index === nothing && error("missing CSV column: $name")
        index
    end
    phi_column = column("global_order")
    observed = [column("permutation_observed_$(scale)r") for scale in (1,2,4,8)]
    nullmean = [column("permutation_null_mean_$(scale)r") for scale in (1,2,4,8)]
    weighted_observed = [column("weighted_observed_$(scale)r") for scale in (1,2,4,8)]
    weighted_nullmean = [column("weighted_null_mean_$(scale)r") for scale in (1,2,4,8)]
    parsed = Dict{String,Vector{NamedTuple{(:n,:noise,:seed,:scale,:phi,:gap),
                                           Tuple{Int,Float64,Int,Int,Float64,Float64}}}}()
    for input in inputs
        split(readline(input),',') == header || error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            row=split(line,',')
            n,noise,seed=parse(Int,row[1]),parse(Float64,row[3]),parse(Int,row[4])
            phi=parse(Float64,row[phi_column])
            for (label,obs,nulls) in (("unweighted",observed,nullmean),
                                      ("particle_weighted",weighted_observed,weighted_nullmean))
                target=get!(parsed,label,NamedTuple{(:n,:noise,:seed,:scale,:phi,:gap),
                    Tuple{Int,Float64,Int,Int,Float64,Float64}}[])
                for i in 1:4
                    gap=parse(Float64,row[obs[i]])-parse(Float64,row[nulls[i]])
                    push!(target,(n,noise,seed,(1,2,4,8)[i],phi,gap))
                end
            end
        end
    end
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,scale,statistic,seed_count,mean_phi,adjusted_N600_minus_N300,ci95_low_600,ci95_high_600,adjusted_N1200_minus_N300,ci95_low_1200,ci95_high_1200,adjusted_N2400_minus_N300,ci95_low_2400,ci95_high_2400,bootstrap_replicates")
        for noise in sort(unique(row.noise for rows in values(parsed) for row in rows)),
            scale_index in 1:4, (label,_) in (("unweighted",1),("particle_weighted",2))
            allrows=[(seed=row.seed,n=row.n,phi=row.phi,gap=row.gap)
                     for row in parsed[label]
                     if row.noise==noise && row.scale==(1,2,4,8)[scale_index]]
            result=conditional_size_effects(allrows;replicates,
                seed=round(Int,noise*100_000)+scale_index+(label=="particle_weighted" ? 20 : 0))
            scale=(1,2,4,8)[scale_index]
            intervals=result.intervals
            println(io,"$noise,$scale,$label,$(result.seed_count),$(result.center_phi),$(result.effects[1]),$(intervals[1].lower),$(intervals[1].upper),$(result.effects[2]),$(intervals[2].lower),$(intervals[2].upper),$(result.effects[3]),$(intervals[3].lower),$(intervals[3].upper),$(result.replicates)")
            println("noise=$noise scale=$(scale)r $label effects at Φ=$(round(result.center_phi,digits=3)): N600=$(round(result.effects[1],digits=3)), N1200=$(round(result.effects[2],digits=3)), N2400=$(round(result.effects[3],digits=3))")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
