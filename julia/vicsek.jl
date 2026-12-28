module VicsekModel

using Random

export VicsekParams, VicsekSim, step!, order_parameter

struct VicsekParams
    n::Int
    width::Float64
    height::Float64
    speed::Float64
    radius::Float64
    noise::Float64
    dt::Float64

    function VicsekParams(; n=300, width=100.0, height=100.0, speed=1.0,
                         radius=5.0, noise=0.5, dt=1.0)
        n isa Integer && !(n isa Bool) && n >= 1 ||
            throw(ArgumentError("n must be a positive integer"))
        for (name, v) in (("width", width), ("height", height), ("speed", speed),
                          ("radius", radius), ("dt", dt))
            (v isa Real) && !(v isa Bool) && isfinite(v) && v > 0 ||
                throw(ArgumentError("$name must be a finite positive number"))
        end
        (noise isa Real) && !(noise isa Bool) && isfinite(noise) && noise >= 0 ||
            throw(ArgumentError("noise must be a finite non-negative number"))
        new(Int(n), Float64(width), Float64(height), Float64(speed),
            Float64(radius), Float64(noise), Float64(dt))
    end
end

mutable struct VicsekSim
    params::VicsekParams
    rng::MersenneTwister
    positions::Matrix{Float64}  # (n, 2)
    angles::Vector{Float64}
    steps::Int
end

function VicsekSim(params::VicsekParams=VicsekParams(); seed::Union{Nothing,Integer}=nothing)
    seed === nothing || seed >= 0 ||
        throw(ArgumentError("seed must be non-negative"))
    rng = MersenneTwister(seed === nothing ? rand(UInt32) : Int(seed))
    sim = VicsekSim(params, rng,
                    params.n .* rand(rng, params.n, 2) .* [params.width params.height],
                    2π .* rand(rng, params.n), 0)
    return sim
end

# Shortest displacement on a torus of length L (mirrors the Python model).
wrap_delta(d, L) = mod(d + L / 2, L) - L / 2

function step!(sim::VicsekSim)
    p = sim.params
    pos, ang = sim.positions, sim.angles
    r2 = p.radius^2
    new_angles = similar(ang)
    for i in 1:p.n
        xi, yi = pos[i, 1], pos[i, 2]
        s = c = 0.0
        for j in 1:p.n
            dx = wrap_delta(pos[j, 1] - xi, p.width)
            dy = wrap_delta(pos[j, 2] - yi, p.height)
            if dx * dx + dy * dy <= r2
                s += sin(ang[j]); c += cos(ang[j])
            end
        end
        noise = p.noise > 0 ? (rand(sim.rng) - 0.5) * p.noise : 0.0
        new_angles[i] = atan(s, c) + noise
    end
    sim.angles = new_angles
    for i in 1:p.n
        vx = p.speed * cos(new_angles[i]); vy = p.speed * sin(new_angles[i])
        pos[i, 1] = mod(pos[i, 1] + vx * p.dt, p.width)
        pos[i, 2] = mod(pos[i, 2] + vy * p.dt, p.height)
    end
    sim.steps += 1
    return sim
end

function order_parameter(sim::VicsekSim)
    s = sum(sin, sim.angles) / sim.params.n
    c = sum(cos, sim.angles) / sim.params.n
    return hypot(s, c)
end

end
