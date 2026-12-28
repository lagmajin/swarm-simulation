include(joinpath(@__DIR__, "analyze_vicsek_size_bootstrap.jl"))

module VicsekPhiGapCrossCorrelation

using Statistics
using ..VicsekSizeBootstrap: paired_bootstrap_mean_difference

export lagged_correlation, bootstrap_seed_mean, bootstrap_seed_difference

function lagged_correlation(phi::AbstractVector{<:Real},
                            gap::AbstractVector{<:Real},
                            lag::Integer)
    length(phi)==length(gap) || throw(ArgumentError("series lengths must match"))
    abs(lag)<length(phi) || throw(ArgumentError("lag must be shorter than the series"))
    if lag>=0
        x,y=phi[1:end-lag],gap[1+lag:end]
    else
        x,y=phi[1-lag:end],gap[1:end+lag]
    end
    length(x)>=3 || throw(ArgumentError("at least three aligned pairs are required"))
    a,b=Float64.(x),Float64.(y)
    all(isfinite,a)&&all(isfinite,b) || throw(ArgumentError("series must be finite"))
    da,db=a.-mean(a),b.-mean(b)
    denominator=sqrt(sum(abs2,da)*sum(abs2,db))
    denominator>0 || throw(ArgumentError("aligned series must vary"))
    return sum(da.*db)/denominator
end

function bootstrap_seed_mean(values::AbstractVector{<:Real};
                             replicates::Integer=20_000,seed::Integer=0)
    return paired_bootstrap_mean_difference(values,zeros(length(values));
                                              replicates,seed)
end

function bootstrap_seed_difference(a::AbstractVector{<:Real},
                                   b::AbstractVector{<:Real};
                                   replicates::Integer=20_000,seed::Integer=0)
    return paired_bootstrap_mean_difference(a,b;replicates,seed)
end

end

using .VicsekPhiGapCrossCorrelation
using Statistics

function main()
    length(ARGS)>=2 ||
        error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
    if length(ARGS)>=3&&tryparse(Int,ARGS[end])!==nothing
        inputs,output=ARGS[1:end-2],ARGS[end-1]
        replicates=parse(Int,ARGS[end])
    else
        inputs,output=ARGS[1:end-1],ARGS[end]
        replicates=20_000
    end
    header=split(readline(first(inputs)),',')
    column(name)=begin
        i=findfirst(==(name),header)
        i===nothing&&error("missing CSV column: $name")
        i
    end
    phi_col=column("global_order")
    uobs=[column("permutation_observed_$(s)r") for s in (1,2,4,8)]
    unull=[column("permutation_null_mean_$(s)r") for s in (1,2,4,8)]
    wobs=[column("weighted_observed_$(s)r") for s in (1,2,4,8)]
    wnull=[column("weighted_null_mean_$(s)r") for s in (1,2,4,8)]
    grouped=Dict{Tuple{Int,Float64,Int,Int},
        Vector{Tuple{Int,Float64,Float64,Float64}}}()
    for input in inputs
        split(readline(input),',')==header||error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            isempty(line)&&continue
            row=split(line,',')
            n,noise,seed,step=parse(Int,row[1]),parse(Float64,row[3]),
                parse(Int,row[4]),parse(Int,row[5])
            phi=parse(Float64,row[phi_col])
            for i in 1:4
                u=parse(Float64,row[uobs[i]])-parse(Float64,row[unull[i]])
                w=parse(Float64,row[wobs[i]])-parse(Float64,row[wnull[i]])
                push!(get!(grouped,(n,noise,seed,(1,2,4,8)[i]),
                            Tuple{Int,Float64,Float64,Float64}[]),(step,phi,u,w))
            end
        end
    end
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"noise,n,scale,statistic,lag,seed_count,mean_seed_correlation,ci95_low,ci95_high,delta_vs_lag0,delta_ci95_low,delta_ci95_high,pairs_per_seed,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in (300,600,1200,2400),scale in (1,2,4,8),
            metric in (("unweighted",3),("particle_weighted",4))
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            lagged=Dict{Int,Vector{Float64}}()
            for lag in (-1,0,1)
                values=Float64[]
                for seed in seeds
                    rows=sort(grouped[(n,noise,seed,scale)];by=first)
                    length(unique(first.(rows)))==length(rows)||
                        error("duplicate timepoint for seed=$seed")
                    phi=[row[2] for row in rows]
                    gap=[row[metric[2]] for row in rows]
                    push!(values,lagged_correlation(phi,gap,lag))
                end
                lagged[lag]=values
            end
            for lag in (-1,0,1)
                result=bootstrap_seed_mean(lagged[lag];replicates,
                    seed=round(Int,noise*100_000)+n+scale+metric[2]+lag+1)
                delta=lag==0 ? (mean_difference=0.0,lower=0.0,upper=0.0) :
                    bootstrap_seed_difference(lagged[lag],lagged[0];replicates,
                        seed=round(Int,noise*100_000)+n+scale+metric[2]+lag+5)
                pairs=length(grouped[(n,noise,first(seeds),scale)])-abs(lag)
                println(io,"$noise,$n,$scale,$(metric[1]),$lag,$(length(seeds)),$(result.mean_difference),$(result.lower),$(result.upper),$(delta.mean_difference),$(delta.lower),$(delta.upper),$pairs,$replicates")
                println("N=$n scale=$(scale)r $(metric[1]) lag=$lag corr=$(round(result.mean_difference,digits=3)) Δvs0=$(round(delta.mean_difference,digits=3))")
            end
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
