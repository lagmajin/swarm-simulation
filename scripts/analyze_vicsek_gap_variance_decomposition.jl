module VicsekGapVarianceDecomposition

using Random
using Statistics

export paired_components, matched_matrices

function matched_matrices(target, reference, metric::Integer)
    seeds=sort(collect(keys(target)))
    seeds==sort(collect(keys(reference))) ||
        throw(ArgumentError("seed IDs must match"))
    length(seeds)>=2 || throw(ArgumentError("at least two matched seeds are required"))
    expected=sort(first.(reference[first(seeds)]))
    length(expected)>=2 && all(diff(expected).>0) ||
        throw(ArgumentError("snapshot steps must be unique with at least two points"))
    function matrix(collection)
        reduce(vcat, [begin
            rows=sort(collection[s];by=first)
            first.(rows)==expected ||
                throw(ArgumentError("snapshot steps differ or repeat for seed=$s"))
            permutedims(Float64[row[metric] for row in rows])
        end for s in seeds])
    end
    return matrix(target),matrix(reference)
end

between_seed_spread(values)=std(vec(mean(values;dims=2)))
mean_within_seed_spread(values)=mean(vec(std(values;dims=2)))

function paired_components(target::AbstractMatrix{<:Real},
                           reference::AbstractMatrix{<:Real};
                           replicates::Integer=20_000,seed::Integer=0)
    size(target)==size(reference)||throw(ArgumentError("matched matrices must have equal sizes"))
    n,k=size(target)
    n>=2&&k>=2||throw(ArgumentError("need at least two seeds and snapshots"))
    replicates>0||throw(ArgumentError("replicates must be positive"))
    seed>=0||throw(ArgumentError("seed must be non-negative"))
    all(isfinite,target)&&all(isfinite,reference)||
        throw(ArgumentError("gap values must be finite"))
    points=(between_seed_spread(target)-between_seed_spread(reference),
            mean_within_seed_spread(target)-mean_within_seed_spread(reference))
    rng=MersenneTwister(seed)
    boot=Matrix{Float64}(undef,replicates,2)
    for b in 1:replicates
        rows=rand(rng,1:n,n)
        t,r=target[rows,:],reference[rows,:]
        boot[b,1]=between_seed_spread(t)-between_seed_spread(r)
        boot[b,2]=mean_within_seed_spread(t)-mean_within_seed_spread(r)
    end
    intervals=map(1:2) do j
        x=sort(boot[:,j])
        (lower=x[clamp(ceil(Int,0.025*replicates),1,replicates)],
         upper=x[clamp(ceil(Int,0.975*replicates),1,replicates)])
    end
    return (between=(difference=points[1],interval=intervals[1]),
            within=(difference=points[2],interval=intervals[2]),
            seed_count=n,snapshot_count=k,replicates=replicates)
end

end

using .VicsekGapVarianceDecomposition
using Statistics

function main()
    length(ARGS)>=2||error("usage: julia script input.csv [input2.csv ...] output.csv [bootstrap-replicates]")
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
    uobs=[column("permutation_observed_$(s)r") for s in (1,2,4,8)]
    unull=[column("permutation_null_mean_$(s)r") for s in (1,2,4,8)]
    wobs=[column("weighted_observed_$(s)r") for s in (1,2,4,8)]
    wnull=[column("weighted_null_mean_$(s)r") for s in (1,2,4,8)]
    grouped=Dict{Tuple{Int,Float64,Int,Int},Vector{Tuple{Int,Float64,Float64}}}()
    for input in inputs
        split(readline(input),',')==header||error("CSV headers differ in $input")
        for line in Iterators.drop(eachline(input),1)
            isempty(line)&&continue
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
        println(io,"noise,n,scale,statistic,component,target_mean,reference_mean,difference,ci95_low,ci95_high,seed_count,snapshot_count,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in (600,1200,2400),scale in (1,2,4,8),
            metric in (("unweighted",2),("particle_weighted",3))
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            refseeds=sort([key[3] for key in keys(grouped)
                          if key[1]==300&&key[2]==noise&&key[4]==scale])
            seeds==refseeds||error("N=$n and N=300 must have matched seeds")
            target,reference=matched_matrices(
                Dict(s=>grouped[(n,noise,s,scale)] for s in seeds),
                Dict(s=>grouped[(300,noise,s,scale)] for s in refseeds),
                metric[2])
            result=VicsekGapVarianceDecomposition.paired_components(
                target,reference;replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            target_between=std(vec(mean(target;dims=2)))
            ref_between=std(vec(mean(reference;dims=2)))
            target_within=mean(vec(std(target;dims=2)))
            ref_within=mean(vec(std(reference;dims=2)))
            for (label,a,b,item) in (("between_seed_mean",target_between,ref_between,result.between),
                                     ("within_seed_temporal_sd",target_within,ref_within,result.within))
                println(io,"$noise,$n,$scale,$(metric[1]),$label,$a,$b,$(item.difference),$(item.interval.lower),$(item.interval.upper),$(result.seed_count),$(result.snapshot_count),$(result.replicates)")
                println("N=$n scale=$(scale)r $(metric[1]) $label Δ=$(round(item.difference,digits=4)) CI=[$(round(item.interval.lower,digits=4)),$(round(item.interval.upper,digits=4))]")
            end
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
