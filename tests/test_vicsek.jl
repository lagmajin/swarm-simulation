using Test

include(joinpath(@__DIR__, "..", "julia", "vicsek.jl"))
using .VicsekModel

@testset "Vicsek params validation" begin
    @test_throws ArgumentError VicsekParams(n=0)
    @test_throws ArgumentError VicsekParams(width=0.0)
    @test_throws ArgumentError VicsekParams(noise=-0.1)
    @test_throws ArgumentError VicsekParams(noise=NaN)
    @test_throws ArgumentError VicsekSim(seed=-1)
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
