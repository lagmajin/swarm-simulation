include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekGapTimeSlopes

using Statistics
using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export linear_time_slope, paired_slope_contrast

function linear_time_slope(steps::AbstractVector{<:Real},
                           gaps::AbstractVector{<:Real})
    length(steps)==length(gaps) && length(steps)>=3 ||
        throw(ArgumentError("at least three paired timepoints are required"))
    t,g=Float64.(steps),Float64.(gaps)
    all(isfinite,t) && all(isfinite,g) ||
        throw(ArgumentError("timepoints and gaps must be finite"))
    centered=t .- mean(t)
    denominator=sum(abs2,centered)
    denominator>0 || throw(ArgumentError("timepoints must vary"))
    return sum(centered .* (g .- mean(g))) / denominator
end

paired_slope_contrast(target::AbstractVector{<:Real},
                      reference::AbstractVector{<:Real};
                      replicates::Integer=20_000,seed::Integer=0) =
    paired_bootstrap_mean_difference(target,reference;replicates,seed)

end

using .VicsekGapTimeSlopes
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
        index=findfirst(==(name),header)
        index===nothing && error("missing CSV column: $name")
        index
    end
    unweighted_obs=[column("permutation_observed_$(scale)r") for scale in (1,2,4,8)]
    unweighted_null=[column("permutation_null_mean_$(scale)r") for scale in (1,2,4,8)]
    weighted_obs=[column("weighted_observed_$(scale)r") for scale in (1,2,4,8)]
    weighted_null=[column("weighted_null_mean_$(scale)r") for scale in (1,2,4,8)]
    grouped=Dict{Tuple{Int,Float64,Int,Int},Vector{Tuple{Float64,Float64,Float64}}}()
    for input in inputs
        split(readline(input),',')==header || error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            isempty(line) && continue
            row=split(line,',')
            n,noise,seed,step=parse(Int,row[1]),parse(Float64,row[3]),
                parse(Int,row[4]),parse(Int,row[5])
            for i in 1:4
                unweighted=parse(Float64,row[unweighted_obs[i]])-
                           parse(Float64,row[unweighted_null[i]])
                weighted=parse(Float64,row[weighted_obs[i]])-
                         parse(Float64,row[weighted_null[i]])
                push!(get!(grouped,(n,noise,seed,(1,2,4,8)[i]),
                            Tuple{Float64,Float64,Float64}[]),
                      (step,unweighted,weighted))
            end
        end
    end
    noises=sort(unique(key[2] for key in keys(grouped)))
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,scale,statistic,size,seed_count,mean_slope,reference_mean_slope,slope_difference,ci95_low,ci95_high,bootstrap_replicates")
        for noise in noises, scale in (1,2,4,8), metric in (("unweighted",2),("particle_weighted",3)),
            n in (600,1200,2400)
            target_seeds=sort([key[3] for key in keys(grouped)
                               if key[1]==n&&key[2]==noise&&key[4]==scale])
            reference_seeds=sort([key[3] for key in keys(grouped)
                                  if key[1]==300&&key[2]==noise&&key[4]==scale])
            target_seeds==reference_seeds ||
                error("N=$n and N=300 must have the same seeds for scale=$scale")
            slopes(n,seeds)=begin
                [begin
                    series=sort(grouped[(n,noise,seed,scale)];by=first)
                    reference_steps=[p[1] for p in series]
                    length(unique(reference_steps))==length(reference_steps) ||
                        error("duplicate snapshot step for seed=$seed")
                    VicsekGapTimeSlopes.linear_time_slope(
                        reference_steps,[p[metric[2]] for p in series])
                 end for seed in seeds]
            end
            target=slopes(n,target_seeds)
            reference=slopes(300,reference_seeds)
            result=paired_slope_contrast(target,reference;replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            println(io,"$noise,$scale,$(metric[1]),$n,$(length(target_seeds)),$(mean(target)),$(mean(reference)),$(result.mean_difference),$(result.lower),$(result.upper),$(result.replicates)")
            println("noise=$noise scale=$(scale)r $(metric[1]) N=$n slopeΔ=$(round(result.mean_difference,digits=7)) CI=[$(round(result.lower,digits=7)),$(round(result.upper,digits=7))]")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
