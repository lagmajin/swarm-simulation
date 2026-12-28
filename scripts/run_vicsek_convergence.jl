# Compare block-mean polarization over time near the estimated transition.
# Usage: julia scripts/run_vicsek_convergence.jl [output.csv] [steps] [block] [seed-count] [conditions] [seed-start]
# conditions format: "300:1.5,300:1.6,600:1.5,600:1.6,1200:1.3,1200:1.4"
include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel

function main()
    output = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "convergence.csv")
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 800
    block = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 100
    seed_count = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5
    seed_start = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 0
    steps > 0 && block > 0 && seed_count > 0 && steps % block == 0 ||
        error("steps, block and seed-count must be positive; steps must be divisible by block")
    seed_start >= 0 || error("seed-start must be non-negative")

    # Approximate finite-size crossings from the fine sweep. Optional conditions
    # let a focused run measure points on both sides of each crossing.
    conditions = if length(ARGS) >= 5
        map(split(ARGS[5], ',')) do item
            parts = split(item, ':')
            length(parts) == 2 || error("invalid condition: $item")
            (parse(Int, parts[1]), parse(Float64, parts[2]))
        end
    else
        [(300, 1.55), (600, 1.55), (1200, 1.35)]
    end
    seeds = seed_start:(seed_start + seed_count - 1)
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,density,noise,seed,block_start,block_end,phi_mean")
        for (n, noise) in conditions
            side = sqrt(n / 0.03)
            params = VicsekParams(n=n, width=side, height=side, noise=noise)
            for seed in seeds
                sim = VicsekSim(params; seed=seed)
                total = 0.0
                for step in 1:steps
                    step!(sim)
                    total += order_parameter(sim)
                    if step % block == 0
                        first_step = step - block + 1
                        mean_phi = total / block
                        println(io, "$n,0.03,$noise,$seed,$first_step,$step,$mean_phi")
                        println("N=$n noise=$noise seed=$seed block=$first_step-$step Phi=$(round(mean_phi, digits=4))")
                        total = 0.0
                    end
                end
            end
        end
    end
    println("wrote ", output)
end

main()
