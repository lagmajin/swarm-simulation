using Random
using Statistics

module VicsekGapSeedReliability

using Random
using Statistics

export icc1, bootstrap_icc1, bootstrap_icc1_window_difference

function icc1(values::AbstractMatrix{<:Real})
    n,k=size(values)
    n>=2&&k>=2 || throw(ArgumentError("need at least two seeds and two snapshots"))
    x=Float64.(values)
    all(isfinite,x)||throw(ArgumentError("values must be finite"))
    grand=mean(x)
    seed_means=vec(mean(x;dims=2))
    ss_between=k*sum(abs2,seed_means .- grand)
    ss_within=sum((x .- seed_means).^2)
    ms_between=ss_between/(n-1)
    ms_within=ss_within/(n*(k-1))
    denominator=ms_between+(k-1)*ms_within
    denominator>0||throw(ArgumentError("series must have non-zero variance"))
    return (icc=(ms_between-ms_within)/denominator,
            mean_square_between=ms_between,mean_square_within=ms_within)
end

function bootstrap_icc1(values::AbstractMatrix{<:Real};
                        replicates::Integer=20_000,seed::Integer=0)
    replicates>0||throw(ArgumentError("replicates must be positive"))
    seed>=0||throw(ArgumentError("seed must be non-negative"))
    point=icc1(values).icc
    n=size(values,1)
    rng=MersenneTwister(seed)
    estimates=Float64[]
    attempts=0
    while length(estimates)<replicates
        attempts+=1
        attempts<=100*replicates||
            error("too many degenerate seed bootstrap resamples")
        sampled=rand(rng,1:n,n)
        try
            push!(estimates,icc1(values[sampled,:]).icc)
        catch err
            err isa ArgumentError||rethrow()
        end
    end
    sort!(estimates)
    lower=clamp(ceil(Int,0.025*replicates),1,replicates)
    upper=clamp(ceil(Int,0.975*replicates),1,replicates)
    return (icc=point,lower=estimates[lower],upper=estimates[upper],
            replicates=length(estimates),requested_replicates=replicates)
end

function bootstrap_icc1_window_difference(values::AbstractMatrix{<:Real};
                                          splitindex::Integer,
                                          replicates::Integer=20_000,
                                          seed::Integer=0)
    n,k=size(values)
    n>=2&&2<=splitindex<k-1||
        throw(ArgumentError("both windows need at least two snapshots"))
    replicates>0||throw(ArgumentError("replicates must be positive"))
    seed>=0||throw(ArgumentError("seed must be non-negative"))
    early=icc1(values[:,1:splitindex]).icc
    late=icc1(values[:,splitindex+1:end]).icc
    rng=MersenneTwister(seed)
    differences=Float64[]
    attempts=0
    while length(differences)<replicates
        attempts+=1
        attempts<=100*replicates||error("too many degenerate window bootstrap resamples")
        sampled=rand(rng,1:n,n)
        try
            early_boot=icc1(values[sampled,1:splitindex]).icc
            late_boot=icc1(values[sampled,splitindex+1:end]).icc
            push!(differences,late_boot-early_boot)
        catch err
            err isa ArgumentError||rethrow()
        end
    end
    sort!(differences)
    lower=clamp(ceil(Int,0.025*replicates),1,replicates)
    upper=clamp(ceil(Int,0.975*replicates),1,replicates)
    return (early_icc=early,late_icc=late,difference=late-early,
            lower=differences[lower],upper=differences[upper],
            replicates=length(differences),requested_replicates=replicates)
end

end

using .VicsekGapSeedReliability

function main()
    length(ARGS)>=2||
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
        println(io,"noise,n,scale,statistic,seed_count,snapshot_count,icc1,ci95_low,ci95_high,mean_square_between,mean_square_within,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in (300,600,1200,2400),scale in (1,2,4,8),
            metric in (("unweighted",2),("particle_weighted",3))
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            series=Vector{Vector{Float64}}()
            expected_steps=nothing
            for seed in seeds
                rows=sort(grouped[(n,noise,seed,scale)];by=first)
                steps=first.(rows)
                expected_steps===nothing ? (expected_steps=steps) :
                    (steps==expected_steps||error("snapshot steps differ for N=$n"))
                push!(series,[row[metric[2]] for row in rows])
            end
            matrix=reduce(vcat,permutedims.(series))
            result=VicsekGapSeedReliability.bootstrap_icc1(matrix;replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            components=VicsekGapSeedReliability.icc1(matrix)
            println(io,"$noise,$n,$scale,$(metric[1]),$(length(seeds)),$(size(matrix,2)),$(result.icc),$(result.lower),$(result.upper),$(components.mean_square_between),$(components.mean_square_within),$(result.replicates)")
            println("N=$n scale=$(scale)r $(metric[1]) ICC1=$(round(result.icc,digits=3)) CI=[$(round(result.lower,digits=3)),$(round(result.upper,digits=3))]")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
