using Test
include(joinpath(@__DIR__,"..","scripts","bake_motion_swarm.jl"))

@testset "Waypoint file CLI" begin
    mktempdir() do directory
        route2d=joinpath(directory,"route2d.csv")
        write(route2d,"x,y\n# authored route\n\n20,25\n70,60\n")
        output2d=joinpath(directory,"bake2d.csv")
        main([output2d,"n=1","frames=2","seed=11","noise=0",
              "waypoints_file=$route2d","waypoint_turn_rate=2"])
        baseline2d=joinpath(directory,"baseline2d.csv")
        main([baseline2d,"n=1","frames=2","seed=11","noise=0"])
        rows2d=readlines(output2d)
        @test length(rows2d)==3
        @test rows2d[1]=="frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z"
        @test rows2d!=readlines(baseline2d)

        route_with_radii=joinpath(directory,"route_radii.csv")
        write(route_with_radii,"x,y,radius\n20,25,2\n70,60,8\n")
        @test read_waypoints_file(route_with_radii,2).radii==[2.0,8.0]
        output_with_radii=joinpath(directory,"bake_radii.csv")
        main([output_with_radii,"n=1","frames=2","seed=11","noise=0",
              "waypoints_file=$route_with_radii","waypoint_turn_rate=2"])
        @test length(readlines(output_with_radii))==3
        inline_radii=joinpath(directory,"inline_radii.csv")
        main([inline_radii,"n=1","frames=2","seed=11","noise=0",
              "waypoints=20,25;70,60","waypoint_radii=2;8",
              "waypoint_turn_rate=2"])
        @test length(readlines(inline_radii))==3
        @test_throws ErrorException main([
            joinpath(directory,"radius_conflict.csv"),"n=1","frames=2","seed=11",
            "waypoints_file=$route_with_radii","waypoint_radii=2;8"])

        route3d=joinpath(directory,"route3d.csv")
        write(route3d,"x,y,z\n10,20,30\n60,70,40\n")
        output3d=joinpath(directory,"bake3d.csv")
        main([output3d,"dimension=3","n=1","frames=2","seed=11","noise=0",
              "waypoints_file=$route3d","waypoint_turn_rate=2"])
        @test length(readlines(output3d))==3

        malformed=joinpath(directory,"malformed.csv")
        write(malformed,"x,y\n10,20,30\n")
        @test_throws ErrorException main([
            joinpath(directory,"bad.csv"),"n=1","frames=2","seed=11",
            "waypoints_file=$malformed","waypoint_turn_rate=2"])
        @test !isfile(joinpath(directory,"bad.csv"))
        @test_throws ErrorException main([
            joinpath(directory,"conflict.csv"),"n=1","frames=2","seed=11",
            "waypoints=10,20;30,40","waypoints_file=$route2d"])
    end
end
