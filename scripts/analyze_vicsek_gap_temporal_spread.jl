include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekGapTemporalSpread

using Statistics
using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export temporal_gap_sd, paired_temporal_spread_difference

function temporal_gap_sd(gaps::AbstractVector{<:Real})
    length(gaps)>=2 || throw(ArgumentError("at least two snapshots are required"))
    all(isfinite,gaps) || throw(ArgumentError("gap series must be finite"))
    return std(Float64.(gaps))
end

function paired_temporal_spread_difference(target::AbstractVector{<:AbstractVector},
                                           reference::AbstractVector{<:AbstractVector};
                                           replicates::Integer=20_000,
                                           seed::Integer=0)
    length(target)==length(reference) ||
        throw(ArgumentError("matched seed collections must have equal lengths"))
    length(target)>=2 || throw(ArgumentError("at least two matched seeds are required"))
    target_sd=temporal_gap_sd.(target)
    reference_sd=temporal_gap_sd.(reference)
    return paired_bootstrap_mean_difference(target_sd,reference_sd;
                                             replicates,seed)
end

end

using .VicsekGapTemporalSpread
using Statistics

function main()
    length(ARGS)>=2 ||
        error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS)>=3 && tryparse(Int,ARGS[end])!==nothing
        inputs,output=ARGS[1:end-2],ARGS[end-1]
        replicates=parse(Int,ARGS[end])
    else
        inputs,output=ARGS[1:end-1],ARGS[end]
        replicates=20_000
    end
    header=split(readline(first(inputs)),',')
    column(name)=begin
        i=findfirst(==(name),header)
        i===nothing && error("missing CSV column: $name")
        i
    end
    uobs=[column("permutation_observed_$(s)r") for s in (1,2,4,8)]
    unull=[column("permutation_null_mean_$(s)r") for s in (1,2,4,8)]
    wobs=[column("weighted_observed_$(s)r") for s in (1,2,4,8)]
    wnull=[column("weighted_null_mean_$(s)r") for s in (1,2,4,8)]
    grouped=Dict{Tuple{Int,Float64,Int,Int},Vector{Tuple{Int,Float64,Float64}}}()
    for input in inputs
        split(readline(input),',')==header || error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            isempty(line) && continue
            row=split(line,',')
            n,noise,seed,step=parse(Int,row[1]),parse(Float64,row[3]),
                parse(Int,row[4]),parse(Int,row[5])
            for i in 1:4
                u=parse(Float64,row[uobs[i]])-parse(Float64,row[unull[i]])
                w=parse(Float64,row[wobs[i]])-parse(Float64,row[wnull[i]])
                push!(get!(grouped,(n,noise,seed,(1,2,4,8)[i]),
                            Tuple{Int,Float64,Float64}[]),(step,u,w))
            end
        end
    end
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,scale,statistic,n,seed_count,mean_temporal_gap_sd,reference_mean_temporal_gap_sd,difference,ci95_low,ci95_high,snapshots,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            scale in (1,2,4,8), metric in (("unweighted",2),("particle_weighted",3)),
            n in (600,1200,2400)
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            refseeds=sort([key[3] for key in keys(grouped)
                          if key[1]==300&&key[2]==noise&&key[4]==scale])
            seeds==refseeds || error("N=$n and N=300 must have matching seeds")
            series(size,seed)=begin
                rows=sort(grouped[(size,noise,seed,scale)];by=first)
                steps=first.(rows)
                length(unique(steps))==length(steps) || error("duplicate snapshot step")
                [row[metric[2]] for row in rows]
            end
            target=[series(n,s) for s in seeds]
            reference=[series(300,s) for s in seeds]
            target_sd=VicsekGapTemporalSpread.temporal_gap_sd.(target)
            reference_sd=VicsekGapTemporalSpread.temporal_gap_sd.(reference)
            result=VicsekGapTemporalSpread.paired_temporal_spread_difference(
                target,reference;replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            println(io,"$noise,$scale,$(metric[1]),$n,$(length(seeds)),$(mean(target_sd)),$(mean(reference_sd)),$(result.mean_difference),$(result.lower),$(result.upper),$(length(first(target))),$(result.replicates)")
            println("noise=$noise scale=$(scale)r $(metric[1]) N=$n temporal-SD Δ=$(round(result.mean_difference,digits=4)) CI=[$(round(result.lower,digits=4)),$(round(result.upper,digits=4))]")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
