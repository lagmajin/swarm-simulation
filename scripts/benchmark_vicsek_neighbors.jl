# Compare the periodic cell-list step with the original all-pairs reference.
# Usage: julia scripts/benchmark_vicsek_neighbors.jl [n] [steps]
include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel

function all_pairs_step!(sim::VicsekSim)
    p, pos, angles = sim.params, sim.positions, sim.angles
    next_angles = similar(angles)
    for i in 1:p.n
        sine_sum = cosine_sum = 0.0
        for j in 1:p.n
            dx = VicsekModel.wrap_delta(pos[j, 1] - pos[i, 1], p.width)
            dy = VicsekModel.wrap_delta(pos[j, 2] - pos[i, 2], p.height)
            if dx * dx + dy * dy <= p.radius^2
                sine_sum += sin(angles[j]); cosine_sum += cos(angles[j])
            end
        end
        noise = p.noise > 0 ? (rand(sim.rng) - 0.5) * p.noise : 0.0
        next_angles[i] = atan(sine_sum, cosine_sum) + noise
    end
    sim.angles = next_angles
    for i in 1:p.n
        pos[i, 1] = mod(pos[i, 1] + p.speed * cos(next_angles[i]) * p.dt, p.width)
        pos[i, 2] = mod(pos[i, 2] + p.speed * sin(next_angles[i]) * p.dt, p.height)
    end
    sim.steps += 1
    return sim
end

function main()
    n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1200
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20
    n > 0 && steps > 0 || error("n and steps must be positive")
    side = sqrt(n / 0.03)
    params = VicsekParams(n=n, width=side, height=side, radius=5.0, noise=1.35)

    fast = VicsekSim(params; seed=17)
    reference = VicsekSim(params; seed=17)
    for _ in 1:3
        step!(fast); all_pairs_step!(reference)
    end
    fast.positions == reference.positions && fast.angles == reference.angles ||
        error("cell-list result differs from all-pairs reference")

    # Fresh seeded instances ensure both timings start from equivalent states.
    fast = VicsekSim(params; seed=17)
    reference = VicsekSim(params; seed=17)
    step!(fast); all_pairs_step!(reference) # compile before timing
    fast = VicsekSim(params; seed=17)
    reference = VicsekSim(params; seed=17)
    GC.gc()
    cell_seconds = @elapsed for _ in 1:steps; step!(fast); end
    GC.gc()
    all_pairs_seconds = @elapsed for _ in 1:steps; all_pairs_step!(reference); end
    fast.positions == reference.positions && fast.angles == reference.angles ||
        error("timed results differ")
    println("N=$n density=0.03 steps=$steps")
    println("cell-list seconds=$cell_seconds")
    println("all-pairs seconds=$all_pairs_seconds")
    println("speedup=$(all_pairs_seconds / cell_seconds)x")
end

main()
