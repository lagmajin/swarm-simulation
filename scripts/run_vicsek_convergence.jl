# Compare block-mean polarization over time near the estimated transition.
# Usage: julia scripts/run_vicsek_convergence.jl [output.csv] [steps] [block]
include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel

function main()
    output = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "convergence.csv")
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 800
    block = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 100
    steps > 0 && block > 0 && steps % block == 0 ||
        error("steps and block must be positive and steps divisible by block")

    # Approximate finite-size crossings from the fine sweep.
    conditions = [(300, 1.55), (600, 1.55), (1200, 1.35)]
    seeds = 0:4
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
