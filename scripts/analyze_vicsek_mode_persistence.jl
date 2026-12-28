module VicsekModePersistence

export canonical_mode, orientation_class, mode_switch_count, peak_is_ambiguous

function canonical_mode(mx::Integer, my::Integer)
    mx < 0 || (mx == 0 && my < 0) ? (-Int(mx), -Int(my)) : (Int(mx), Int(my))
end

function orientation_class(mode::Tuple{Int,Int})
    mx, my = abs(mode[1]), abs(mode[2])
    mx == my ? :diagonal : (mx == 0 || my == 0 ? :axis : :other)
end

function mode_switch_count(modes::AbstractVector{<:Tuple{Int,Int}})
    isempty(modes) && throw(ArgumentError("at least one mode is required"))
    return count(i -> modes[i] != modes[i - 1], 2:length(modes))
end

function peak_is_ambiguous(ratio::Real; threshold=1.1)
    isfinite(ratio) && ratio >= 1 || throw(ArgumentError("peak ratio must be finite and at least 1"))
    isfinite(threshold) && threshold >= 1 ||
        throw(ArgumentError("ambiguity threshold must be finite and at least 1"))
    return ratio < threshold
end

end

using .VicsekModePersistence
using Statistics

function main()
    length(ARGS) >= 2 || error("usage: julia script output.csv input1.csv [input2.csv ...]")
    output = ARGS[1]
    groups = Dict{Tuple{Int,Float64,Int},Vector{Tuple{Int,Tuple{Int,Int},Float64}}}()
    for input in ARGS[2:end]
        lines = readlines(input)
        header = split(first(lines), ',')
        ix = findfirst(==("peak_mode_x"), header)
        iy = findfirst(==("peak_mode_y"), header)
        ir = findfirst(==("low_k_peak_ratio"), header)
        any(isnothing, (ix,iy,ir)) &&
            error("$input is missing peak mode/ratio columns")
        for line in lines[2:end]
            f = split(line, ',')
            n, noise, seed, step = parse(Int, f[1]), parse(Float64, f[3]),
                parse(Int, f[4]), parse(Int, f[5])
            mode = canonical_mode(parse(Int, f[ix]), parse(Int, f[iy]))
            ratio = parse(Float64, f[ir])
            push!(get!(groups, (n,noise,seed), Tuple{Int,Tuple{Int,Int},Float64}[]),
                  (step,mode,ratio))
        end
    end
    conditions = sort(unique((n,noise) for (n,noise,_) in keys(groups)))
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,noise,seeds,snapshots,exact_mode_stable,mean_mode_switches,orientation_class_stable,mean_peak_ratio,ambiguous_peak_fraction")
        for (n,noise) in conditions
            stable, class_stable, switches = 0, 0, Int[]
            ratios = Float64[]
            seed_count = 0
            for ((nn,nn_noise,_), rows) in groups
                nn == n && nn_noise == noise || continue
                sort!(rows; by=first)
                length(rows) == 3 && length(unique(first.(rows))) == 3 ||
                    error("expected three unique snapshots for N=$n noise=$noise")
                modes = getindex.(rows, 2)
                changes = mode_switch_count(modes)
                push!(switches, changes)
                append!(ratios, last.(rows))
                stable += changes == 0
                class_stable += length(unique(orientation_class.(modes))) == 1
                seed_count += 1
            end
            mean_switches = mean(switches)
            ambiguous_fraction = count(ratio -> peak_is_ambiguous(ratio), ratios) / length(ratios)
            mean_ratio = mean(ratios)
            println(io, "$n,$noise,$seed_count,3,$stable,$mean_switches,$class_stable,$mean_ratio,$ambiguous_fraction")
            println("N=$n noise=$noise seeds=$seed_count exact_mode_stable=$stable/$seed_count mean_switches=$(round(mean_switches,digits=2))/2 orientation_class_stable=$class_stable/$seed_count ambiguous_peak=$(round(ambiguous_fraction,digits=3))")
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
