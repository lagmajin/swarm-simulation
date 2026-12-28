include(joinpath(@__DIR__, "analyze_vicsek_autocorrelation.jl"))
include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekGapPersistence

using ..VicsekAutocorrelation: lag_one_correlation
using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export series_lag1, paired_persistence_difference

series_lag1(values::AbstractVector{<:Real}) = lag_one_correlation(values)

function paired_persistence_difference(target::AbstractVector{<:AbstractVector},
                                       reference::AbstractVector{<:AbstractVector};
                                       replicates::Integer=20_000,
                                       seed::Integer=0)
    length(target)==length(reference) ||
        throw(ArgumentError("matched seed collections must have equal lengths"))
    length(target)>=2 || throw(ArgumentError("at least two matched seeds are required"))
    target_rho=series_lag1.(target)
    reference_rho=series_lag1.(reference)
    return paired_bootstrap_mean_difference(target_rho,reference_rho;
                                             replicates,seed)
end

end

using .VicsekGapPersistence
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
                ugap=parse(Float64,row[uobs[i]])-parse(Float64,row[unull[i]])
                wgap=parse(Float64,row[wobs[i]])-parse(Float64,row[wnull[i]])
                push!(get!(grouped,(n,noise,seed,(1,2,4,8)[i]),
                            Tuple{Int,Float64,Float64}[]),(step,ugap,wgap))
            end
        end
    end
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,scale,statistic,n,seed_count,mean_lag1,reference_mean_lag1,lag1_difference,ci95_low,ci95_high,series_length,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            scale in (1,2,4,8), metric in (("unweighted",2),("particle_weighted",3)),
            n in (600,1200,2400)
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            reference_seeds=sort([key[3] for key in keys(grouped)
                                  if key[1]==300&&key[2]==noise&&key[4]==scale])
            seeds==reference_seeds || error("N=$n and N=300 must have matching seeds")
            series(size,seed)=begin
                rows=sort(grouped[(size,noise,seed,scale)];by=first)
                steps=first.(rows)
                all(diff(steps).==diff(steps)[1]) || error("nonuniform snapshot spacing")
                [row[metric[2]] for row in rows]
            end
            target=[series(n,s) for s in seeds]
            reference=[series(300,s) for s in seeds]
            target_rho=VicsekGapPersistence.series_lag1.(target)
            reference_rho=VicsekGapPersistence.series_lag1.(reference)
            result=VicsekGapPersistence.paired_persistence_difference(
                target,reference;replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            println(io,"$noise,$scale,$(metric[1]),$n,$(length(seeds)),$(mean(target_rho)),$(mean(reference_rho)),$(result.mean_difference),$(result.lower),$(result.upper),$(length(first(target))),$(result.replicates)")
            println("noise=$noise scale=$(scale)r $(metric[1]) N=$n lag1Δ=$(round(result.mean_difference,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))]")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
