module VicsekSpatialDensity

using Statistics

export spatial_density_metrics

function spatial_density_metrics(positions::AbstractMatrix{<:Real},
                                 width::Real, height::Real;
                                 bin_length::Real=10.0)
    size(positions, 2) == 2 || throw(ArgumentError("positions must have two columns"))
    size(positions, 1) > 0 || throw(ArgumentError("at least one position is required"))
    all(isfinite, positions) || throw(ArgumentError("positions must be finite"))
    all(isfinite, (width, height, bin_length)) &&
        width > 0 && height > 0 && bin_length > 0 ||
        throw(ArgumentError("box dimensions and bin length must be finite and positive"))
    nx, ny = max(1, floor(Int, width / bin_length)), max(1, floor(Int, height / bin_length))
    counts = zeros(Int, nx * ny)
    dx, dy = width / nx, height / ny
    for i in axes(positions, 1)
        x = mod(positions[i, 1], width)
        y = mod(positions[i, 2], height)
        ix = min(nx, floor(Int, x / dx) + 1)
        iy = min(ny, floor(Int, y / dy) + 1)
        counts[ix + nx * (iy - 1)] += 1
    end
    mean_count = mean(counts)
    fano = mean_count > 0 ? mean((counts .- mean_count) .^ 2) / mean_count : 0.0
    return (nx=nx, ny=ny, mean_count=mean_count, fano=fano,
            empty_fraction=count(iszero, counts) / length(counts),
            max_bin_fraction=maximum(counts) / size(positions, 1))
end

end

using .VicsekSpatialDensity

if !isdefined(@__MODULE__, :VicsekModel)
    include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
end
using .VicsekModel

function main()
    output = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "spatial-density.csv")
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1600
    seed_start = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 30
    seed_count = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
    snapshots = (800, 1200, 1600)
    steps >= last(snapshots) && seed_start >= 0 && seed_count > 0 ||
        error("steps must reach the last snapshot; seed-start must be non-negative and seed-count positive")
    conditions = ((600, 1.65), (600, 1.75), (1200, 1.65), (1200, 1.75))
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,density,noise,seed,step,nx,ny,mean_count,fano,empty_fraction,max_bin_fraction")
        for (n, noise) in conditions
            side = sqrt(n / 0.03)
            params = VicsekParams(n=n, width=side, height=side, noise=noise)
            for seed in seed_start:(seed_start + seed_count - 1)
                sim = VicsekSim(params; seed)
                for step in 1:steps
                    step!(sim)
                    if step in snapshots
                        m = spatial_density_metrics(sim.positions, side, side;
                                                    bin_length=2 * params.radius)
                        println(io, "$n,0.03,$noise,$seed,$step,$(m.nx),$(m.ny),$(m.mean_count),$(m.fano),$(m.empty_fraction),$(m.max_bin_fraction)")
                    end
                end
            end
            println("completed N=$n noise=$noise")
        end
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
