include(joinpath(@__DIR__,"..","scripts","bake_motion_swarm.jl"))

mode=ARGS[1]
output=ARGS[2]
dimension=parse(Int,ARGS[3])
route=dimension==2 ? [(25.0,25.0),(75.0,75.0)] :
                     [(25.0,25.0,25.0),(75.0,75.0,75.0)]

if mode=="checkpoint"
    options=Dict{Symbol,Any}(
        :n=>7,:seed=>3901,:noise=>0.37,:substeps=>3,
        :waypoints=>route,:waypoint_turn_rate=>2.1,:waypoint_loop=>true,
        :waypoint_dwells=>[0.15,0.25])
    completed=run_resumable_bake(output,options,dimension,11,3;
                                 stop_after_chunks=1)
    completed && error("checkpoint worker unexpectedly completed the full bake")
    open(output*".partial","a") do io
        write(io,"uncommitted-crash-tail")
    end
elseif mode=="resume"
    route_arg=dimension==2 ? "waypoints=25,25;75,75" :
                             "waypoints=25,25,25;75,75,75"
    args=[output,"dimension=$dimension","n=7","seed=3901","noise=0.37",
          "substeps=3","frames=11","chunk_frames=3","waypoint_turn_rate=2.1",
          "waypoint_loop=true","waypoint_dwells=0.15;0.25",route_arg,"resume=true"]
    main(args)
elseif mode=="crash"
    marker=ARGS[4]
    options=Dict{Symbol,Any}(
        :n=>7,:seed=>3901,:noise=>0.37,:substeps=>3,
        :waypoints=>route,:waypoint_turn_rate=>2.1,:waypoint_loop=>true,
        :waypoint_dwells=>[0.15,0.25])
    run_resumable_bake(output,options,dimension,11,3;
        after_partial_write=(partial,start,count)->begin
            write(marker,"partial=$partial frame=$start count=$count\n")
            while true
                sleep(1)
            end
        end)
else
    error("unknown worker mode: $mode")
end
