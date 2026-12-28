module VicsekSpatialDensity

using Statistics

export spatial_density_metrics, low_wavenumber_power

function low_wavenumber_power(positions::AbstractMatrix{<:Real},
                              width::Real, height::Real; max_mode=2)
    size(positions, 2) == 2 || throw(ArgumentError("positions must have two columns"))
    size(positions, 1) > 0 || throw(ArgumentError("at least one position is required"))
    isfinite(width) && isfinite(height) && width > 0 && height > 0 ||
        throw(ArgumentError("box dimensions must be finite and positive"))
    max_mode >= 1 || throw(ArgumentError("max-mode must be positive"))
    powers = Float64[]
    peak_power = -Inf
    second_peak_power = -Inf
    peak_mode = (0, 0)
    for mx in -max_mode:max_mode, my in -max_mode:max_mode
        (mx == 0 && my == 0) && continue
        mx^2 + my^2 <= max_mode^2 || continue
        amplitude = sum(exp(-2π * im *
                            (mx * positions[i,1] / width + my * positions[i,2] / height))
                        for i in axes(positions,1))
        power = abs2(amplitude) / size(positions,1)
        push!(powers, power)
        # Compare only one representative from each ±k pair; those powers
        # are identical and must not masquerade as a runner-up peak.
        if !(mx < 0 || (mx == 0 && my < 0))
            if power > peak_power
                second_peak_power = peak_power
                peak_power, peak_mode = power, (mx,my)
            elseif power > second_peak_power
                second_peak_power = power
            end
        end
    end
    return (mean_power=mean(powers), peak_power=peak_power,
            second_peak_power=second_peak_power,
            peak_ratio=peak_power <= eps(Float64) ? 1.0 :
                peak_power / max(second_peak_power, eps(Float64)),
            peak_mode_x=peak_mode[1], peak_mode_y=peak_mode[2])
end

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
    # Usage: script output.csv steps seed-start seed-count ["N:noise,..."]
    output = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "spatial-density.csv")
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1600
    seed_start = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 30
    seed_count = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
    snapshots = (800, 1200, 1600)
    steps >= last(snapshots) && seed_start >= 0 && seed_count > 0 ||
        error("steps must reach the last snapshot; seed-start must be non-negative and seed-count positive")
    conditions = if length(ARGS) >= 5
        map(split(ARGS[5], ',')) do item
            fields = split(item, ':')
            length(fields) == 2 || error("invalid condition: $item")
            (parse(Int, fields[1]), parse(Float64, fields[2]))
        end
    else
        ((600, 1.65), (600, 1.75), (1200, 1.65), (1200, 1.75))
    end
    mkpath(dirname(output))
    open(output, "w") do io
        println(io, "n,density,noise,seed,step,nx,ny,mean_count,fano,empty_fraction,max_bin_fraction,low_k_mean_power,low_k_peak_power,low_k_second_peak_power,low_k_peak_ratio,peak_mode_x,peak_mode_y")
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
                        k = low_wavenumber_power(sim.positions, side, side)
                        println(io, "$n,0.03,$noise,$seed,$step,$(m.nx),$(m.ny),$(m.mean_count),$(m.fano),$(m.empty_fraction),$(m.max_bin_fraction),$(k.mean_power),$(k.peak_power),$(k.second_peak_power),$(k.peak_ratio),$(k.peak_mode_x),$(k.peak_mode_y)")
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
