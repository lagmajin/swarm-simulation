using Test
include(joinpath(@__DIR__,"..","scripts","bake_motion_swarm.jl"))

@testset "Checkpoint restart across Julia processes" begin
    mktempdir() do directory
        worker=joinpath(@__DIR__,"checkpoint_restart_worker.jl")
        julia=Base.julia_cmd()
        for dimension in (2,3)
            baseline=joinpath(directory,"baseline$dimension.csv")
            resumed=joinpath(directory,"resumed$dimension.csv")
            route=dimension==2 ? "waypoints=25,25;75,75" :
                                 "waypoints=25,25,25;75,75,75"
            options=[baseline,"dimension=$dimension","n=7","seed=3901",
                     "noise=0.37","substeps=3","frames=11","chunk_frames=3",
                     "waypoint_turn_rate=2.1","waypoint_loop=true",
                     "waypoint_dwells=0.15;0.25",route]
            main(options)

            run(`$julia --startup-file=no $worker checkpoint $resumed $dimension`)
            @test isfile(resumed*".partial")
            @test isfile(resumed*".checkpoint")
            run(`$julia --startup-file=no $worker resume $resumed $dimension`)
            @test read(resumed)==read(baseline)
            @test !isfile(resumed*".partial")
            @test !isfile(resumed*".checkpoint")
        end
    end
end
