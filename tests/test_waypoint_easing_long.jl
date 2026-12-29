using Test
using Statistics
include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake

const LONG_FPS=30.0
const LONG_MINUTES=parse(Int,get(ENV,"SWARM_EASING_MINUTES","6"))
LONG_MINUTES>0 || error("SWARM_EASING_MINUTES must be a positive integer")
const LONG_FRAMES=LONG_MINUTES*60*Int(LONG_FPS)
const LONG_SUBSTEPS=2
const LONG_COUNT=24
const LONG_SEEDS=(7,19,41,73,101,203,307,509,887,997,1601,2711,3203)
const ROUTE_2D=[(20.0,20.0),(80.0,20.0),(80.0,80.0),(20.0,80.0)]
const ROUTE_3D=[(20.0,20.0,20.0),(80.0,20.0,20.0),
                (80.0,80.0,80.0),(20.0,80.0,20.0)]

function long_step_metrics(dimension,seed,transition_distance)
    dt=1.0/LONG_FPS/LONG_SUBSTEPS
    route=dimension==2 ? ROUTE_2D : ROUTE_3D
    options=(waypoint_turn_rate=18.0,waypoint_radius=5.0,waypoint_loop=true,
        waypoint_speeds=[8.0,16.0,6.0,12.0],
        waypoint_transition_distance=transition_distance,waypoint_easing=:smoothstep)
    if dimension==2
        model=MotionBake.VicsekModel
        sim=model.VicsekSim(model.VicsekParams(n=LONG_COUNT,width=100.0,height=100.0,
            speed=10.0,noise=0.15,radius=5.0,dt=dt);seed)
        sim.positions[:,1].=mod.(sim.positions[:,1],100.0)
        sim.positions[:,2].=mod.(sim.positions[:,2],100.0)
        dims=(100.0,100.0)
    else
        model=MotionBake.Model3D
        sim=model.Vicsek3DSim(model.Vicsek3DParams(n=LONG_COUNT,width=100.0,
            height=100.0,depth=100.0,speed=10.0,noise=0.15,radius=5.0,dt=dt);seed)
        dims=(100.0,100.0,100.0)
    end
    speeds=Float64[]
    jumps=Float64[]
    previous=fill(NaN,LONG_COUNT)
    arrivals=0
    for _ in 1:(LONG_FRAMES-1)*LONG_SUBSTEPS
        before=copy(sim.positions)
        before_index=copy(sim.waypoint_index)
        model.step!(sim;waypoints=route,options...)
        arrivals+=count(before_index .!= sim.waypoint_index)
        for id in 1:LONG_COUNT
            delta=[model.wrap_delta(sim.positions[id,axis]-before[id,axis],dims[axis])
                   for axis in 1:length(dims)]
            speed=hypot(delta...)/dt
            push!(speeds,speed)
            isfinite(previous[id]) && push!(jumps,abs(speed-previous[id]))
            previous[id]=speed
        end
    end
    return (arrivals=arrivals,finite=all(isfinite,speeds),
        speed_min=minimum(speeds),speed_max=maximum(speeds),
        max_speed_jump=maximum(jumps),p95_speed_jump=quantile(jumps,0.95))
end

function check_long_bake(dimension,seed)
    io=IOBuffer()
    common=(n=LONG_COUNT,frames=LONG_FRAMES,fps=LONG_FPS,substeps=LONG_SUBSTEPS,
        seed=seed,width=100.0,height=100.0,speed=10.0,noise=0.15,radius=5.0,
        waypoint_turn_rate=18.0,waypoint_radius=5.0,waypoint_loop=true,
        waypoint_speeds=[8.0,16.0,6.0,12.0],
        waypoint_transition_distance=20.0,waypoint_easing=:smoothstep)
    if dimension==2
        bake(io;common...,waypoints=ROUTE_2D)
    else
        bake3d(io;common...,depth=100.0,waypoints=ROUTE_3D)
    end
    lines=split(chomp(String(take!(io))),'\n')
    @test length(lines)==LONG_FRAMES*LONG_COUNT+1
    max_direction_error=0.0
    for line in @view lines[2:end]
        fields=parse.(Float64,split(line,','))
        @test all(isfinite,fields)
        max_direction_error=max(max_direction_error,abs(hypot(fields[7:9]...)-1.0))
    end
    @test max_direction_error<1e-12
end

@testset "Long multi-seed waypoint transition easing" begin
    println("minutes=$LONG_MINUTES frames=$LONG_FRAMES seeds=$(length(LONG_SEEDS))")
    for dimension in (2,3), seed in LONG_SEEDS
        legacy=long_step_metrics(dimension,seed,0.0)
        eased=long_step_metrics(dimension,seed,20.0)
        @test legacy.finite && eased.finite
        @test legacy.arrivals>100
        @test eased.arrivals>=0.75*legacy.arrivals
        @test legacy.max_speed_jump>5.0
        @test eased.max_speed_jump<0.3
        @test eased.speed_min≈6.0 atol=1e-10
        @test eased.speed_max≈16.0 atol=1e-10
        println("dimension=$dimension seed=$seed arrivals=$(legacy.arrivals)=>$(eased.arrivals), ",
                "max speed jump=$(round(legacy.max_speed_jump,digits=3))=>",
                "$(round(eased.max_speed_jump,digits=3)), eased p95=",
                "$(round(eased.p95_speed_jump,digits=3))")
    end
    check_long_bake(2,7)
    check_long_bake(3,7)
end
