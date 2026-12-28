include(joinpath(@__DIR__, "analyze_vicsek_gap_seed_reliability.jl"))

using .VicsekGapSeedReliability
using Statistics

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
        println(io,"noise,n,scale,statistic,seed_count,early_steps,late_steps,early_icc1,late_icc1,late_minus_early,ci95_low,ci95_high,bootstrap_replicates")
        for noise in sort(unique(key[2] for key in keys(grouped))),
            n in (300,600,1200,2400),scale in (1,2,4,8),
            metric in (("unweighted",2),("particle_weighted",3))
            seeds=sort([key[3] for key in keys(grouped)
                        if key[1]==n&&key[2]==noise&&key[4]==scale])
            matrix=reduce(vcat,begin
                rows=sort(grouped[(n,noise,s,scale)];by=first)
                permutedims([row[metric[2]] for row in rows])
            end for s in seeds)
            result=VicsekGapSeedReliability.bootstrap_icc1_window_difference(
                matrix;splitindex=4,replicates,
                seed=round(Int,noise*100_000)+n+scale+metric[2])
            first_rows=sort(grouped[(n,noise,first(seeds),scale)];by=first)
            early_steps="$(first(first_rows)[1])-$(first(first_rows[4])[1])"
            late_steps="$(first(first_rows[5])[1])-$(first(last(first_rows))[1])"
            println(io,"$noise,$n,$scale,$(metric[1]),$(length(seeds)),$early_steps,$late_steps,$(result.early_icc),$(result.late_icc),$(result.difference),$(result.lower),$(result.upper),$(result.replicates)")
            println("N=$n scale=$(scale)r $(metric[1]) ICC early=$(round(result.early_icc,digits=3)) late=$(round(result.late_icc,digits=3)) Δ=$(round(result.difference,digits=3))")
        end
    end
    println("wrote ",output)
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main()
end
