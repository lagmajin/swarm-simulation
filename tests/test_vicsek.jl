using Test
using Statistics

include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_autocorrelation.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_size_bootstrap.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_order_gap_correlation.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_scaling.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_weighted_gap_bootstrap.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_null_spread_bootstrap.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_phi_adjusted_size_gap.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_time_slopes.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_persistence.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_positive_gap_persistence.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_temporal_spread.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_phi_gap_crosscorr.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_seed_reliability.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_gap_variance_decomposition.jl"))
include(joinpath(@__DIR__, "..", "scripts", "experiment_vicsek_neural_surrogate.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_order_runs.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_spatial_density.jl"))
include(joinpath(@__DIR__, "..", "scripts", "analyze_vicsek_mode_persistence.jl"))

function brute_force_step!(sim::VicsekSim)
    p, pos, angles = sim.params, sim.positions, sim.angles
    next_angles = similar(angles)
    for i in 1:p.n
        sine_sum = cosine_sum = 0.0
        for j in 1:p.n
            dx = VicsekModel.wrap_delta(pos[j, 1] - pos[i, 1], p.width)
            dy = VicsekModel.wrap_delta(pos[j, 2] - pos[i, 2], p.height)
            if dx * dx + dy * dy <= p.radius^2
                sine_sum += sin(angles[j])
                cosine_sum += cos(angles[j])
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

@testset "Vicsek params validation" begin
    @test_throws ArgumentError VicsekParams(n=0)
    @test_throws ArgumentError VicsekParams(width=0.0)
    @test_throws ArgumentError VicsekParams(noise=-0.1)
    @test_throws ArgumentError VicsekParams(noise=NaN)
    @test_throws ArgumentError VicsekSim(seed=-1)
end

@testset "cell-list step matches all-pairs reference" begin
    for radius in (0.2, 2.5, 100.0)
        p = VicsekParams(n=37, width=13.0, height=7.0, radius=radius, noise=0.7)
        cell_sim = VicsekSim(p; seed=42)
        reference_sim = VicsekSim(p; seed=42)
        for _ in 1:8
            step!(cell_sim)
            brute_force_step!(reference_sim)
            @test cell_sim.positions == reference_sim.positions
            @test cell_sim.angles == reference_sim.angles
        end
    end
end

@testset "seed reproduces trajectory" begin
    p = VicsekParams(n=16, width=20.0, height=20.0, radius=3.0, noise=0.4)
    a, b = VicsekSim(p; seed=123), VicsekSim(p; seed=123)
    for _ in 1:5
        step!(a); step!(b)
    end
    @test a.positions == b.positions
    @test a.angles == b.angles
    @test order_parameter(a) == order_parameter(b)
end

@testset "periodic positions" begin
    p = VicsekParams(n=24, width=10.0, height=10.0, radius=2.0, noise=0.3)
    sim = VicsekSim(p; seed=7)
    for _ in 1:30
        step!(sim)
    end
    @test sim.steps == 30
    @test all(0 .<= sim.positions[:, 1] .< p.width)
    @test all(0 .<= sim.positions[:, 2] .< p.height)
end

@testset "aligned zero noise keeps perfect order" begin
    p = VicsekParams(n=8, width=10.0, height=10.0, radius=1e6, noise=0.0)
    sim = VicsekSim(p; seed=0)
    sim.angles .= 0.0
    step!(sim)
    @test all(sim.angles .== 0.0)
    @test order_parameter(sim) ≈ 1.0 atol=1e-9
end

@testset "order parameter in [0, 1]" begin
    sim = VicsekSim(VicsekParams(n=20, noise=0.8); seed=3)
    for _ in 1:10
        step!(sim)
        @test 0.0 <= order_parameter(sim) <= 1.0
    end
end

@testset "Vicsek block autocorrelation" begin
    @test VicsekAutocorrelation.lag_one_correlation([1.0, -1.0, 1.0, -1.0]) ≈ -0.75
    @test VicsekAutocorrelation.integrated_autocorrelation_time([1.0, -1.0, 1.0, -1.0]) == 1.0
    @test VicsekAutocorrelation.integrated_autocorrelation_time([1.0, 2.0, 3.0, 4.0]) > 1.0
    @test_throws ArgumentError VicsekAutocorrelation.integrated_autocorrelation_time([2.0, 2.0])
end

@testset "neural surrogate learns a smooth response" begin
    x = reshape(collect(range(-1.0, 1.0; length=80)), 1, :)
    y = 0.25 .+ 0.4 .* vec(x)
    model = VicsekNeuralSurrogate.train_surrogate(x, y; hidden=8, epochs=100, seed=2)
    @test mean(abs.(VicsekNeuralSurrogate.predict(model, x) .- y)) < 0.03
    @test_throws ArgumentError VicsekNeuralSurrogate.train_surrogate(zeros(2, 0), Float64[])
end

@testset "Vicsek order run metrics" begin
    metrics = VicsekOrderRuns.order_run_metrics([0.6, 0.7, 0.2, 0.8, 0.9, 0.7])
    @test metrics.occupancy ≈ 5 / 6
    @test metrics.longest_run == 3
    @test metrics.transitions == 2
    @test metrics.low_run_count == 1
    @test metrics.longest_low_run == 1
    low = VicsekOrderRuns.order_run_metrics([0.1, 0.2, 0.6, 0.1, 0.3])
    @test low.low_run_count == 2
    @test low.longest_low_run == 2
    @test_throws ArgumentError VicsekOrderRuns.order_run_metrics(Float64[])
    @test_throws ArgumentError VicsekOrderRuns.order_run_metrics([0.5]; threshold=1.1)
end

@testset "Vicsek spatial density metrics" begin
    positions = [0.1 0.1; 0.2 0.2; 2.1 2.1; 2.2 2.2]
    metrics = VicsekSpatialDensity.spatial_density_metrics(positions, 4.0, 4.0;
                                                           bin_length=2.0)
    @test (metrics.nx, metrics.ny) == (2, 2)
    @test metrics.mean_count == 1.0
    @test metrics.fano == 1.0
    @test metrics.empty_fraction == 0.5
    @test metrics.max_bin_fraction == 0.5
    @test_throws ArgumentError VicsekSpatialDensity.spatial_density_metrics(zeros(0, 2), 4, 4)
    lattice = reduce(vcat, ([x y] for y in (0.5,1.5,2.5,3.5)
                               for x in (0.5,1.5,2.5,3.5)))
    spectral = VicsekSpatialDensity.low_wavenumber_power(lattice, 4.0, 4.0)
    @test spectral.mean_power < 1e-25
    @test spectral.peak_power < 1e-25
    @test spectral.second_peak_power <= spectral.peak_power
    @test spectral.peak_ratio >= 1.0
    @test_throws ArgumentError VicsekSpatialDensity.low_wavenumber_power(lattice, 4.0, 4.0; max_mode=0)
    aligned = VicsekSpatialDensity.local_alignment_metrics(positions, zeros(4), 4.0, 4.0;
                                                            bin_length=2.0)
    @test aligned.global_order ≈ 1.0
    @test aligned.mean_local_order ≈ 1.0
    @test aligned.weighted_local_order ≈ 1.0
    @test aligned.high_order_bin_fraction == 1.0
    opposed = VicsekSpatialDensity.local_alignment_metrics(positions, [0.0, π, 0.0, π],
                                                            4.0, 4.0; bin_length=2.0)
    @test opposed.global_order ≈ 0.0 atol=1e-12
    @test opposed.mean_local_order ≈ 0.0 atol=1e-12
    @test_throws ArgumentError VicsekSpatialDensity.local_alignment_metrics(positions, [0.0], 4, 4)
    dense_aligned = [0.1 0.1; 0.2 0.2; 0.3 0.3; 2.1 0.1; 2.2 0.2]
    coupling = VicsekSpatialDensity.density_alignment_coupling(
        dense_aligned, [0.0, 0.0, 0.0, 0.0, π], 4.0, 4.0; bin_length=2.0)
    @test coupling.correlation ≈ 1.0
    @test coupling.mean_order_low_density ≈ 0.0 atol=1e-12
    @test coupling.mean_order_high_density ≈ 1.0
    @test coupling.null_z_correlation ≈ 1.0
    @test VicsekSpatialDensity.random_local_order_baseline(1; replicates=100) ≈ 1.0
    @test VicsekSpatialDensity.random_local_order_baseline(2; replicates=20_000) ≈ 2/π atol=0.02
    @test VicsekSpatialDensity.random_local_order_null_stats(3; replicates=200).sd > 0
    @test_throws ArgumentError VicsekSpatialDensity.random_local_order_baseline(0)
    shuffled = VicsekSpatialDensity.spatial_permutation_null(
        [0.1 0.1; 0.2 0.2; 2.1 0.1; 2.2 0.2], [0.0, 0.0, π, π],
        4.0, 4.0; bin_length=2.0, replicates=100, seed=7)
    repeated = VicsekSpatialDensity.spatial_permutation_null(
        [0.1 0.1; 0.2 0.2; 2.1 0.1; 2.2 0.2], [0.0, 0.0, π, π],
        4.0, 4.0; bin_length=2.0, replicates=100, seed=7)
    @test shuffled.observed ≈ 1.0
    @test shuffled.z == repeated.z
    @test shuffled.null_sd > 0
    @test shuffled.z > 0
    @test shuffled.weighted_observed ≈ 1.0
    @test shuffled.weighted_null_sd > 0
    @test shuffled.weighted_z > 0
    @test_throws ArgumentError VicsekSpatialDensity.spatial_permutation_null(
        positions, zeros(4), 4, 4; replicates=1)
    @test_throws ArgumentError VicsekSpatialDensity.density_alignment_coupling(positions, [0.0], 4, 4)
end

@testset "Vicsek low-k mode persistence" begin
    @test VicsekModePersistence.canonical_mode(-1, 0) == (1, 0)
    @test VicsekModePersistence.canonical_mode(0, -1) == (0, 1)
    @test VicsekModePersistence.orientation_class((1, 0)) == :axis
    @test VicsekModePersistence.orientation_class((1, 1)) == :diagonal
    @test VicsekModePersistence.mode_switch_count([(1,0),(1,0),(0,1)]) == 1
    @test VicsekModePersistence.peak_is_ambiguous(1.05)
    @test !VicsekModePersistence.peak_is_ambiguous(1.2)
    @test_throws ArgumentError VicsekModePersistence.peak_is_ambiguous(0.9)
    @test_throws ArgumentError VicsekModePersistence.mode_switch_count(Tuple{Int,Int}[])
end

@testset "Vicsek arbitrary-lag autocorrelation" begin
    series = [1.0, 2, 3, 4, 5]
    @test VicsekAutocorrelation.lag_correlation(series, 1) ≈
          VicsekAutocorrelation.lag_one_correlation(series)
    @test VicsekAutocorrelation.lag_correlation(series, 2) ≈ -0.1
    @test_throws ArgumentError VicsekAutocorrelation.lag_correlation(series, 0)
    @test_throws ArgumentError VicsekAutocorrelation.lag_correlation(series, 5)
    @test_throws ArgumentError VicsekAutocorrelation.lag_correlation(ones(5), 1)
    @test_throws ArgumentError VicsekAutocorrelation.lag_correlation([1.0, NaN], 1)
end

@testset "Vicsek paired size bootstrap" begin
    result = VicsekSizeBootstrap.paired_bootstrap_mean_difference(
        [2.0,3,4,5], [1.0,2,3,4]; replicates=200, seed=17)
    @test result.mean_difference == 1.0
    @test result.lower == 1.0
    @test result.upper == 1.0
    @test result.replicates == 200
    @test result == VicsekSizeBootstrap.paired_bootstrap_mean_difference(
        [2.0,3,4,5], [1.0,2,3,4]; replicates=200, seed=17)
    @test_throws ArgumentError VicsekSizeBootstrap.paired_bootstrap_mean_difference([1.0], [0.0])
    @test_throws ArgumentError VicsekSizeBootstrap.paired_bootstrap_mean_difference([1.0,2], [0.0])
    @test_throws ArgumentError VicsekSizeBootstrap.paired_bootstrap_mean_difference([1.0,NaN], [0.0,1])
end

@testset "Vicsek order-gap correlation" begin
    @test VicsekOrderGapCorrelation.correlation([1.0,2,3,4], [2.0,4,6,8]) ≈ 1.0
    @test VicsekOrderGapCorrelation.correlation([1.0,2,3,4], [8.0,6,4,2]) ≈ -1.0
    @test_throws ArgumentError VicsekOrderGapCorrelation.correlation([1.0,2], [3.0,4])
    @test_throws ArgumentError VicsekOrderGapCorrelation.correlation([1.0,2,3], [1.0,1,1])
    @test_throws ArgumentError VicsekOrderGapCorrelation.correlation([1.0,2,NaN], [3.0,2,1])
end

@testset "Vicsek gap scaling bootstrap" begin
    @test VicsekGapScaling.loglog_slope([1.0,2,4], [2.0,8,32]) ≈ 2.0
    @test_throws ArgumentError VicsekGapScaling.loglog_slope([1.0,0], [1.0,2])
    @test_throws ArgumentError VicsekGapScaling.loglog_slope([1.0,2], [1.0])
    differences = [1.0 2.0 4.0; 2.0 4.0 8.0; 3.0 6.0 12.0; 4.0 8.0 16.0]
    result = VicsekGapScaling.bootstrap_gap_exponent(
        differences, [600.0,1200,2400]; replicates=500, seed=11)
    @test result.mean_exponent ≈ 1.0
    @test result.lower ≈ 1.0
    @test result.upper ≈ 1.0
    @test result.valid_replicates == 500
end

@testset "Vicsek weighted-gap sensitivity bootstrap" begin
    result = VicsekWeightedGapBootstrap.paired_weighting_gap_difference(
        [0.2,0.3,0.4], [0.1,0.1,0.1],
        [0.4,0.5,0.6], [0.2,0.2,0.2];
        replicates=200, seed=19)
    @test result.mean_difference ≈ 0.1
    @test result.lower ≈ 0.1
    @test result.upper ≈ 0.1
    @test result.replicates == 200
    @test_throws ArgumentError VicsekWeightedGapBootstrap.paired_weighting_gap_difference(
        [0.2], [0.1], [0.4], [0.2])
    @test_throws ArgumentError VicsekWeightedGapBootstrap.paired_weighting_gap_difference(
        [0.2,NaN], [0.1,0.1], [0.4,0.5], [0.2,0.2])
end

@testset "Vicsek permutation null-spread bootstrap" begin
    result = VicsekNullSpreadBootstrap.paired_null_spread_difference(
        [0.4,0.5,0.6], [0.1,0.2,0.3]; replicates=200, seed=23)
    @test result.mean_difference ≈ 0.3
    @test result.lower ≈ 0.3
    @test result.upper ≈ 0.3
    @test result.replicates == 200
end

@testset "Vicsek Phi-adjusted size-gap bootstrap" begin
    rows = [(seed=s,n=n,phi=phi,gap=(n==300 ? 0.0 : n==600 ? 0.1 :
            n==1200 ? 0.2 : 0.3)-0.4*phi) for s in 1:5
            for n in (300,600,1200,2400) for phi in (0.2,0.4,0.6)]
    result = VicsekPhiAdjustedSizeGap.conditional_size_effects(
        rows; replicates=300, seed=29)
    @test result.effects ≈ [0.1,0.2,0.3]
    @test all(interval.lower ≈ interval.upper
              for interval in result.intervals)
    @test result.seed_count == 5
    @test_throws ArgumentError VicsekPhiAdjustedSizeGap.conditional_size_effects(
        filter(row -> !(row.n==1200 && row.seed==1),rows); replicates=10)
end

@testset "Vicsek gap temporal-slope contrast" begin
    @test VicsekGapTimeSlopes.linear_time_slope([800,1200,1600], [0.1,0.3,0.5]) ≈ 0.0005
    @test_throws ArgumentError VicsekGapTimeSlopes.linear_time_slope([1,2], [1.0,2.0])
    @test_throws ArgumentError VicsekGapTimeSlopes.linear_time_slope([1,1,1], [1.0,2,3])
    result=VicsekGapTimeSlopes.paired_slope_contrast(
        [0.1,0.2,0.3], [0.05,0.15,0.25]; replicates=200,seed=31)
    @test result.mean_difference ≈ 0.05
    @test result.lower ≈ 0.05
    @test result.upper ≈ 0.05
end

@testset "Vicsek gap temporal persistence" begin
    @test VicsekGapPersistence.series_lag1([1.0,2,3,4,5]) ≈ 0.4
    target=[[1.0,2,3,4,5],[2.0,4,6,8,10],[1.0,3,2,4,3]]
    reference=[[1.0,1,2,2,3],[2.0,2,4,4,6],[1.0,2,1,3,2]]
    result=VicsekGapPersistence.paired_persistence_difference(
        target,reference;replicates=300,seed=37)
    @test isfinite(result.mean_difference)
    @test result.lower<=result.mean_difference<=result.upper
    @test result.replicates==300
    @test_throws ArgumentError VicsekGapPersistence.paired_persistence_difference(
        target,reference[1:2];replicates=20)
end

@testset "Vicsek positive-gap persistence fraction" begin
    @test VicsekPositiveGapPersistence.positive_gap_fraction([-1.0,0.2,0.0,0.4]) == 0.5
    @test_throws ArgumentError VicsekPositiveGapPersistence.positive_gap_fraction(Float64[])
    @test_throws ArgumentError VicsekPositiveGapPersistence.positive_gap_fraction([0.1,NaN])
    target=[[0.1,0.2,-0.1],[0.2,0.3,0.4],[-0.1,0.0,0.2]]
    reference=[[0.1,-0.2,-0.3],[0.1,0.2,0.3],[-0.2,-0.1,0.2]]
    result=VicsekPositiveGapPersistence.paired_positive_fraction_difference(
        target,reference;replicates=300,seed=41)
    @test isfinite(result.mean_difference)
    @test result.lower<=result.mean_difference<=result.upper
    @test result.replicates==300
end

@testset "Vicsek temporal gap spread" begin
    @test VicsekGapTemporalSpread.temporal_gap_sd([1.0,2,3]) ≈ 1.0
    @test_throws ArgumentError VicsekGapTemporalSpread.temporal_gap_sd([1.0])
    @test_throws ArgumentError VicsekGapTemporalSpread.temporal_gap_sd([1.0,NaN])
    target=[[1.0,2,3],[2.0,4,6],[1.0,4,7]]
    reference=[[1.0,1.5,2],[2.0,3,4],[1.0,3,5]]
    result=VicsekGapTemporalSpread.paired_temporal_spread_difference(
        target,reference;replicates=300,seed=43)
    @test result.mean_difference>0
    @test result.lower<=result.mean_difference<=result.upper
    @test result.replicates==300
end

@testset "Vicsek Phi-gap lagged cross-correlation" begin
    @test VicsekPhiGapCrossCorrelation.lagged_correlation(
        [1.0,2,3,4,5], [0.0,1,2,3,4], 1) ≈ 1.0
    @test VicsekPhiGapCrossCorrelation.lagged_correlation(
        [0.0,1,2,3,4], [1.0,2,3,4,5], -1) ≈ 1.0
    @test_throws ArgumentError VicsekPhiGapCrossCorrelation.lagged_correlation(
        [1.0,2,3], [1.0,2,3], 2)
    @test_throws ArgumentError VicsekPhiGapCrossCorrelation.lagged_correlation(
        [1.0,1,1,1], [1.0,2,3,4], 0)
    result=VicsekPhiGapCrossCorrelation.bootstrap_seed_difference(
        [0.2,0.3,0.4], [0.1,0.2,0.3];replicates=200,seed=47)
    @test result.mean_difference≈0.1
    @test result.lower≈0.1
    @test result.upper≈0.1
end

@testset "Vicsek gap seed reliability" begin
    values=[1.0 1 1 1; 2 2 2 2; 3 3 3 3; 4 4 4 4]
    result=VicsekGapSeedReliability.icc1(values)
    @test result.icc≈1.0
    @test result.mean_square_within≈0.0
    boot=VicsekGapSeedReliability.bootstrap_icc1(values;replicates=300,seed=53)
    @test boot.icc≈1.0
    @test boot.lower≈1.0
    @test boot.upper≈1.0
    windows=VicsekGapSeedReliability.bootstrap_icc1_window_difference(
        values;splitindex=2,replicates=300,seed=59)
    @test windows.early_icc≈1.0
    @test windows.late_icc≈1.0
    @test windows.difference≈0.0
    @test windows.lower≈0.0
    @test windows.upper≈0.0
    @test_throws ArgumentError VicsekGapSeedReliability.icc1(ones(3,4))
    @test_throws ArgumentError VicsekGapSeedReliability.icc1(ones(1,4))
    @test_throws ArgumentError VicsekGapSeedReliability.bootstrap_icc1_window_difference(
        values;splitindex=1,replicates=20)
end

@testset "Vicsek gap variance decomposition" begin
    series=Dict(1=>[(800,1.0),(1000,2.0)],2=>[(1000,4.0),(800,3.0)])
    a,b=VicsekGapVarianceDecomposition.matched_matrices(series,series,2)
    @test a==b==[1.0 2.0;3.0 4.0]
    shifted=merge(series,Dict(2=>[(800,3.0),(1200,4.0)]))
    @test_throws ArgumentError VicsekGapVarianceDecomposition.matched_matrices(series,shifted,2)
    repeated=merge(series,Dict(2=>[(800,3.0),(800,4.0)]))
    @test_throws ArgumentError VicsekGapVarianceDecomposition.matched_matrices(repeated,series,2)
    @test_throws ArgumentError VicsekGapVarianceDecomposition.matched_matrices(series,Dict(1=>series[1]),2)
    reference=[0.0 1 0; 1 2 1; 2 3 2; 3 4 3]
    target=reference .+ reshape([0.0,0.2,0.4,0.6],:,1)
    result=VicsekGapVarianceDecomposition.paired_components(
        target,reference;replicates=300,seed=61)
    @test result.between.difference>0
    @test result.within.difference≈0.0 atol=1e-12
    @test result.between.interval.lower<=result.between.difference<=result.between.interval.upper
    @test result.within.interval.lower≈0.0 atol=1e-12
    @test result.within.interval.upper≈0.0 atol=1e-12
    @test_throws ArgumentError VicsekGapVarianceDecomposition.paired_components(
        ones(1,3),ones(1,3);replicates=10)
end
