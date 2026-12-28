module VicsekSpatialDensity

using Statistics
using Random

export spatial_density_metrics, low_wavenumber_power, local_alignment_metrics
export density_alignment_coupling, random_local_order_baseline, random_local_order_null_stats
export spatial_permutation_null
const RANDOM_ORDER_BASELINE_CACHE =
    Dict{Tuple{Int,Int},NamedTuple{(:mean,:sd),Tuple{Float64,Float64}}}()

function random_local_order_null_stats(count::Integer; replicates::Integer=20_000,
                                       seed::Integer=0)
    count > 0 || throw(ArgumentError("count must be positive"))
    replicates > 0 || throw(ArgumentError("replicates must be positive"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    rng = MersenneTwister(seed + count)
    total = total_squared = 0.0
    for _ in 1:replicates
        sx = sy = 0.0
        for _ in 1:count
            θ = 2π * rand(rng)
            sx += cos(θ)
            sy += sin(θ)
        end
        order = hypot(sx, sy) / count
        total += order
        total_squared += order^2
    end
    average = total / replicates
    deviation = sqrt(max(0.0, (total_squared - replicates * average^2) /
                              (replicates - 1)))
    return (mean=average, sd=deviation)
end

function random_local_order_baseline(count::Integer; replicates::Integer=20_000,
                                     seed::Integer=0)
    return random_local_order_null_stats(count; replicates, seed).mean
end

function cached_random_local_order_null(count::Int; replicates::Int=4_000)
    get!(RANDOM_ORDER_BASELINE_CACHE, (count,replicates)) do
        random_local_order_null_stats(count; replicates)
    end
end

function density_alignment_coupling(positions::AbstractMatrix{<:Real},
                                    angles::AbstractVector{<:Real},
                                    width::Real, height::Real;
                                    bin_length::Real=10.0)
    size(positions, 2) == 2 || throw(ArgumentError("positions must have two columns"))
    size(positions, 1) == length(angles) && !isempty(angles) ||
        throw(ArgumentError("positions and non-empty angles must have the same length"))
    all(isfinite, positions) && all(isfinite, angles) ||
        throw(ArgumentError("positions and angles must be finite"))
    all(isfinite, (width, height, bin_length)) &&
        width > 0 && height > 0 && bin_length > 0 ||
        throw(ArgumentError("box dimensions and bin length must be finite and positive"))
    nx, ny = max(1, floor(Int, width / bin_length)), max(1, floor(Int, height / bin_length))
    counts = zeros(Int, nx * ny)
    sx, sy = zeros(nx * ny), zeros(nx * ny)
    dx, dy = width / nx, height / ny
    for i in eachindex(angles)
        x, y = mod(positions[i,1], width), mod(positions[i,2], height)
        cell = min(nx, floor(Int, x / dx) + 1) + nx * (min(ny, floor(Int, y / dy) + 1) - 1)
        counts[cell] += 1
        sx[cell] += cos(angles[i])
        sy[cell] += sin(angles[i])
    end
    occupied = findall(>(0), counts)
    local_order = [hypot(sx[i], sy[i]) / counts[i] for i in occupied]
    bin_counts = Float64.(counts[occupied])
    null_stats = [cached_random_local_order_null(counts[i]) for i in occupied]
    corrected_order = [(local_order[i] - null_stats[i].mean) /
                       max(null_stats[i].sd, eps(Float64))
                       for i in eachindex(occupied)]
    count_sd, order_sd = std(bin_counts), std(local_order)
    correlation = if length(occupied) >= 2 && count_sd > 0 && order_sd > 0
        sum((bin_counts .- mean(bin_counts)) .* (local_order .- mean(local_order))) /
        ((length(occupied) - 1) * count_sd * order_sd)
    else
        0.0
    end
    corrected_sd = std(corrected_order)
    corrected_correlation = if length(occupied) >= 2 && count_sd > 0 && corrected_sd > 0
        sum((bin_counts .- mean(bin_counts)) .*
            (corrected_order .- mean(corrected_order))) /
        ((length(occupied) - 1) * count_sd * corrected_sd)
    else
        0.0
    end
    return (occupied_bins=length(occupied), correlation=correlation,
            mean_order_low_density=mean(local_order[bin_counts .<= median(bin_counts)]),
            mean_order_high_density=mean(local_order[bin_counts .> median(bin_counts)]),
            median_bin_count=median(bin_counts),
            null_z_correlation=corrected_correlation,
            mean_null_z=mean(corrected_order))
end

function spatial_permutation_null(positions::AbstractMatrix{<:Real},
                                  angles::AbstractVector{<:Real},
                                  width::Real, height::Real;
                                  bin_length::Real=10.0, replicates::Integer=500,
                                  seed::Integer=0)
    size(positions, 2) == 2 || throw(ArgumentError("positions must have two columns"))
    size(positions, 1) == length(angles) && !isempty(angles) ||
        throw(ArgumentError("positions and non-empty angles must have the same length"))
    all(isfinite, positions) && all(isfinite, angles) ||
        throw(ArgumentError("positions and angles must be finite"))
    all(isfinite, (width, height, bin_length)) &&
        width > 0 && height > 0 && bin_length > 0 ||
        throw(ArgumentError("box dimensions and bin length must be finite and positive"))
    replicates > 1 || throw(ArgumentError("replicates must be greater than one"))
    seed >= 0 || throw(ArgumentError("seed must be non-negative"))
    nx, ny = max(1, floor(Int, width / bin_length)), max(1, floor(Int, height / bin_length))
    n = length(angles)
    cell_ids = Vector{Int}(undef, n)
    counts = zeros(Int, nx * ny)
    for i in 1:n
        x, y = mod(positions[i,1], width), mod(positions[i,2], height)
        cell = min(nx, floor(Int, x / (width / nx)) + 1) +
               nx * (min(ny, floor(Int, y / (height / ny)) + 1) - 1)
        cell_ids[i] = cell
        counts[cell] += 1
    end
    occupied = findall(>(0), counts)
    function local_statistics(angle_indices)
        sx, sy = zeros(nx * ny), zeros(nx * ny)
        for i in 1:n
            cell, θ = cell_ids[i], angles[angle_indices[i]]
            sx[cell] += cos(θ)
            sy[cell] += sin(θ)
        end
        magnitudes = [hypot(sx[cell], sy[cell]) for cell in occupied]
        local_order = mean(magnitudes[i] / counts[cell]
                           for (i,cell) in enumerate(occupied))
        weighted_order = sum(magnitudes) / n
        return local_order, weighted_order
    end
    observed, weighted_observed = local_statistics(1:n)
    rng = MersenneTwister(seed)
    permutation = collect(1:n)
    null_values = Vector{Float64}(undef, replicates)
    weighted_null_values = similar(null_values)
    for rep in 1:replicates
        shuffle!(rng, permutation)
        null_values[rep], weighted_null_values[rep] = local_statistics(permutation)
    end
    null_mean, null_sd = mean(null_values), std(null_values)
    weighted_null_mean, weighted_null_sd = mean(weighted_null_values), std(weighted_null_values)
    return (observed=observed, null_mean=null_mean, null_sd=null_sd,
            z=null_sd > eps(Float64) ? (observed - null_mean) / null_sd : 0.0,
            weighted_observed=weighted_observed,
            weighted_null_mean=weighted_null_mean, weighted_null_sd=weighted_null_sd,
            weighted_z=weighted_null_sd > eps(Float64) ?
                (weighted_observed-weighted_null_mean)/weighted_null_sd : 0.0)
end

function local_alignment_metrics(positions::AbstractMatrix{<:Real},
                                 angles::AbstractVector{<:Real},
                                 width::Real, height::Real;
                                 bin_length::Real=10.0)
    size(positions, 2) == 2 || throw(ArgumentError("positions must have two columns"))
    size(positions, 1) == length(angles) ||
        throw(ArgumentError("positions and angles must have the same number of agents"))
    isempty(angles) && throw(ArgumentError("at least one angle is required"))
    all(isfinite, positions) && all(isfinite, angles) ||
        throw(ArgumentError("positions and angles must be finite"))
    all(isfinite, (width, height, bin_length)) &&
        width > 0 && height > 0 && bin_length > 0 ||
        throw(ArgumentError("box dimensions and bin length must be finite and positive"))
    nx, ny = max(1, floor(Int, width / bin_length)), max(1, floor(Int, height / bin_length))
    counts = zeros(Int, nx * ny)
    sx, sy = zeros(nx * ny), zeros(nx * ny)
    dx, dy = width / nx, height / ny
    for i in eachindex(angles)
        x, y = mod(positions[i,1], width), mod(positions[i,2], height)
        cell = min(nx, floor(Int, x / dx) + 1) + nx * (min(ny, floor(Int, y / dy) + 1) - 1)
        counts[cell] += 1
        sx[cell] += cos(angles[i])
        sy[cell] += sin(angles[i])
    end
    occupied = findall(>(0), counts)
    local_order = [hypot(sx[i], sy[i]) / counts[i] for i in occupied]
    global_order = hypot(sum(cos, angles), sum(sin, angles)) / length(angles)
    weighted_local = sum(hypot(sx[i], sy[i]) for i in occupied) / length(angles)
    return (global_order=global_order, occupied_bins=length(occupied),
            mean_local_order=mean(local_order), weighted_local_order=weighted_local,
            high_order_bin_fraction=count(>=(0.8), local_order) / length(local_order))
end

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
    # Usage: script output.csv steps seed-start seed-count ["N:noise,..."] [snapshot-start] [snapshot-stride] [permutation-replicates]
    output = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "spatial-density.csv")
    steps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1600
    seed_start = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 30
    seed_count = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
    snapshot_start = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 800
    snapshot_stride = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 400
    permutation_replicates = length(ARGS) >= 8 ? parse(Int, ARGS[8]) : 0
    steps >= snapshot_start && seed_start >= 0 && seed_count > 0 &&
        snapshot_start > 0 && snapshot_stride > 0 && permutation_replicates >= 0 ||
        error("steps must reach snapshot-start; seeds and snapshot settings must be positive")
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
        println(io, "n,density,noise,seed,step,nx,ny,mean_count,fano,empty_fraction,max_bin_fraction,low_k_mean_power,low_k_peak_power,low_k_second_peak_power,low_k_peak_ratio,peak_mode_x,peak_mode_y,global_order,occupied_bins,mean_local_order,weighted_local_order,high_order_bin_fraction,local_order_1r,local_order_2r,local_order_4r,high_bin_fraction_1r,high_bin_fraction_2r,high_bin_fraction_4r,density_local_order_corr,low_density_local_order,high_density_local_order,median_occupied_count,density_local_order_null_z_corr,mean_local_order_null_z,permutation_observed_1r,permutation_null_mean_1r,permutation_null_sd_1r,permutation_z_1r,permutation_observed_2r,permutation_null_mean_2r,permutation_null_sd_2r,permutation_z_2r,permutation_observed_4r,permutation_null_mean_4r,permutation_null_sd_4r,permutation_z_4r,permutation_observed_8r,permutation_null_mean_8r,permutation_null_sd_8r,permutation_z_8r,weighted_observed_1r,weighted_null_mean_1r,weighted_null_sd_1r,weighted_z_1r,weighted_observed_2r,weighted_null_mean_2r,weighted_null_sd_2r,weighted_z_2r,weighted_observed_4r,weighted_null_mean_4r,weighted_null_sd_4r,weighted_z_4r,weighted_observed_8r,weighted_null_mean_8r,weighted_null_sd_8r,weighted_z_8r")
        for (n, noise) in conditions
            side = sqrt(n / 0.03)
            params = VicsekParams(n=n, width=side, height=side, noise=noise)
            for seed in seed_start:(seed_start + seed_count - 1)
                sim = VicsekSim(params; seed)
                for step in 1:steps
                    step!(sim)
                    if step >= snapshot_start && (step - snapshot_start) % snapshot_stride == 0
                        m = spatial_density_metrics(sim.positions, side, side;
                                                    bin_length=2 * params.radius)
                        k = low_wavenumber_power(sim.positions, side, side)
                        local_scales = [local_alignment_metrics(sim.positions, sim.angles,
                                                                side, side;
                                                                bin_length=scale * params.radius)
                                        for scale in (1, 2, 4)]
                        coupling = density_alignment_coupling(sim.positions, sim.angles,
                                                              side, side;
                                                              bin_length=2 * params.radius)
                        permutations = permutation_replicates > 1 ?
                            [spatial_permutation_null(sim.positions, sim.angles, side, side;
                                bin_length=scale * params.radius,
                                replicates=permutation_replicates,
                                seed=seed * 100_000 + step * 10 + scale)
                             for scale in (1,2,4,8)] :
                            fill((observed=NaN, null_mean=NaN, null_sd=NaN, z=NaN,
                                  weighted_observed=NaN, weighted_null_mean=NaN,
                                  weighted_null_sd=NaN, weighted_z=NaN), 4)
                        a = local_scales[2]
                        permutation_columns = join((string(x) for p in permutations
                            for x in (p.observed,p.null_mean,p.null_sd,p.z)), ',')
                        weighted_columns = join((string(x) for p in permutations
                            for x in (p.weighted_observed,p.weighted_null_mean,
                                      p.weighted_null_sd,p.weighted_z)), ',')
                        println(io, "$n,0.03,$noise,$seed,$step,$(m.nx),$(m.ny),$(m.mean_count),$(m.fano),$(m.empty_fraction),$(m.max_bin_fraction),$(k.mean_power),$(k.peak_power),$(k.second_peak_power),$(k.peak_ratio),$(k.peak_mode_x),$(k.peak_mode_y),$(a.global_order),$(a.occupied_bins),$(a.mean_local_order),$(a.weighted_local_order),$(a.high_order_bin_fraction),$(local_scales[1].mean_local_order),$(local_scales[2].mean_local_order),$(local_scales[3].mean_local_order),$(local_scales[1].high_order_bin_fraction),$(local_scales[2].high_order_bin_fraction),$(local_scales[3].high_order_bin_fraction),$(coupling.correlation),$(coupling.mean_order_low_density),$(coupling.mean_order_high_density),$(coupling.median_bin_count),$(coupling.null_z_correlation),$(coupling.mean_null_z),$permutation_columns,$weighted_columns")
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
