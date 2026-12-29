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
        write(route_with_radii,"x,y,radius,speed,dwell\n20,25,2,3,0.2\n70,60,8,7,0\n")
        parsed_route=read_waypoints_file(route_with_radii,2)
        @test parsed_route.radii==[2.0,8.0]
        @test parsed_route.speeds==[3.0,7.0]
        @test parsed_route.dwells==[0.2,0.0]
        output_with_radii=joinpath(directory,"bake_radii.csv")
        main([output_with_radii,"n=1","frames=2","seed=11","noise=0",
              "waypoints_file=$route_with_radii","waypoint_turn_rate=2"])
        @test length(readlines(output_with_radii))==3
        inline_radii=joinpath(directory,"inline_radii.csv")
        main([inline_radii,"n=1","frames=2","seed=11","noise=0",
              "waypoints=20,25;70,60","waypoint_radii=2;8","waypoint_speeds=3;7",
              "waypoint_dwells=0.2;0",
              "waypoint_turn_rate=2","waypoint_transition_distance=5",
              "waypoint_easing=smootherstep"])
        @test length(readlines(inline_radii))==3
        @test_throws ErrorException main([
            joinpath(directory,"radius_conflict.csv"),"n=1","frames=2","seed=11",
            "waypoints_file=$route_with_radii","waypoint_radii=2;8"])
        @test_throws ErrorException main([
            joinpath(directory,"dwell_conflict.csv"),"n=1","frames=2","seed=11",
            "waypoints_file=$route_with_radii","waypoint_dwells=0.2;0"])

        route3d=joinpath(directory,"route3d.csv")
        write(route3d,"x,y,z,speed,dwell\n10,20,30,3,0.2\n60,70,40,7,0\n")
        @test read_waypoints_file(route3d,3).speeds==[3.0,7.0]
        @test read_waypoints_file(route3d,3).dwells==[0.2,0.0]
        output3d=joinpath(directory,"bake3d.csv")
        main([output3d,"dimension=3","n=1","frames=2","seed=11","noise=0",
              "waypoints_file=$route3d","waypoint_turn_rate=2",
              "waypoint_transition_distance=5","waypoint_easing=smoothstep"])
        @test length(readlines(output3d))==3
        @test_throws ErrorException main([
            joinpath(directory,"speed_conflict.csv"),"dimension=3","n=1",
            "frames=2","seed=11","waypoints_file=$route3d","waypoint_speeds=3;7"])
        invalid_dwell=joinpath(directory,"invalid_dwell.csv")
        write(invalid_dwell,"x,y,dwell\n10,20,-0.1\n")
        @test_throws ErrorException read_waypoints_file(invalid_dwell,2)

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

@testset "Persistent CLI checkpoint and resume" begin
    mktempdir() do directory
        for dimension in (2,3)
            suffix=string(dimension)
            baseline=joinpath(directory,"baseline$suffix.csv")
            resumed=joinpath(directory,"resumed$suffix.csv")
            common=["dimension=$dimension","n=5","frames=8","chunk_frames=3",
                    "seed=913","noise=0.4","substeps=2",
                    "waypoint_turn_rate=2","waypoint_loop=true",
                    "waypoint_dwells=0.2;0.1"]
            route=dimension==2 ? "waypoints=25,25;75,75" :
                                 "waypoints=25,25,25;75,75,75"
            push!(common,route)
            dimension==2 && filter!(arg->arg!="dimension=2",common)
            main([baseline,common...])

            waypoint_values=dimension==2 ? [(25.0,25.0),(75.0,75.0)] :
                                           [(25.0,25.0,25.0),(75.0,75.0,75.0)]
            options=Dict{Symbol,Any}(:n=>5,:seed=>913,:noise=>0.4,:substeps=>2,
                :waypoints=>waypoint_values,:waypoint_turn_rate=>2.0,
                :waypoint_loop=>true,:waypoint_dwells=>[0.2,0.1])
            @test !run_resumable_bake(resumed,options,dimension,8,3;stop_after_chunks=1)
            @test isfile(resumed*".partial")
            @test isfile(resumed*".checkpoint")
            open(resumed*".partial","a") do io
                write(io,"torn-write-that-must-be-truncated")
            end
            wrong=["dimension=$dimension","n=5","frames=8","chunk_frames=3",
                   "seed=914","noise=0.4","substeps=2",
                   "waypoint_turn_rate=2","waypoint_loop=true",
                   "waypoint_dwells=0.2;0.1",route,"resume=true"]
            dimension==2 && filter!(arg->arg!="dimension=2",wrong)
            @test_throws ErrorException main([resumed,wrong...])

            correct=["dimension=$dimension","n=5","frames=8","chunk_frames=3",
                     "seed=913","noise=0.4","substeps=2",
                     "waypoint_turn_rate=2","waypoint_loop=true",
                     "waypoint_dwells=0.2;0.1",route,"resume=true"]
            dimension==2 && filter!(arg->arg!="dimension=2",correct)
            main([resumed,correct...])
            @test read(resumed)==read(baseline)
            @test !isfile(resumed*".partial")
            @test !isfile(resumed*".checkpoint")
        end

        corrupted=joinpath(directory,"corrupted.csv")
        options=Dict{Symbol,Any}(:n=>3,:seed=>21,:noise=>0.2)
        @test !run_resumable_bake(corrupted,options,2,6,2;stop_after_chunks=1)
        open(corrupted*".partial","r+") do io
            write(io,UInt8('X'))
        end
        @test_throws ErrorException run_resumable_bake(
            corrupted,options,2,6,2;resume=true)
    end
end
