using Test
include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake

render(;kw...)=begin
    io=IOBuffer()
    bake(io;n=4,frames=3,noise=0.0,kw...)
    String(take!(io))
end

@testset "Motion graphics point bake" begin
    xy=render(seed=17,fps=25.0)
    @test xy==render(seed=17,fps=25.0)
    rows=[parse.(Float64,split(line,',')) for line in split(chomp(xy),'\n')[2:end]]
    @test length(rows)==12
    @test [r[3] for r in rows]==repeat(collect(1:4),3)
    @test [r[2] for r in rows]==repeat([0.0,0.04,0.08];inner=4)
    @test all(r->0<=r[4]<100 && 0<=r[5]<100 && r[6]==0,rows)
    @test all(r->sum(abs2,r[7:9])≈1,rows)
    xz=[parse.(Float64,split(line,',')) for line in
        split(chomp(render(seed=17,fps=25.0,plane=:xz,scale=2.0,offset=7.0)),'\n')[2:end]]
    @test all(i->xz[i][4:6]≈[2rows[i][4],7.0,2rows[i][5]],eachindex(rows))
    @test all(i->xz[i][7:9]≈rows[i][[7,9,8]],eachindex(rows))
    # Zero angular noise keeps speed constant; periodic displacement matches dt.
    for id in 1:4
        displacement=mod.(rows[id+4][4:5].-rows[id][4:5].+50,100).-50
        @test displacement≈(10/25).*rows[id+4][7:8]
    end
    @test_throws ArgumentError render(plane=:invalid)
    @test_throws ArgumentError render(fps=0)
    @test_throws ArgumentError render(substeps=0)
end
