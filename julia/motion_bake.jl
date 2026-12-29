module MotionBake

include("vicsek.jl")
using .VicsekModel
include("vicsek3d.jl")
using .VicsekModel3D: Vicsek3DParams
const Model3D = VicsekModel3D

export bake, bake3d

"""Bake a periodic 2D flock to frame-indexed XYZ points on a chosen plane.
Frame zero is the initial state; time is in seconds. IDs remain stable.
"""
function bake(io::IO; n=300, frames=120, fps=24.0, substeps=2,
              seed=0, width=100.0, height=100.0, speed=10.0,
              radius=5.0, noise=0.5, plane=:xy, scale=1.0, offset=0.0,
              target_x=nothing, target_y=nothing, turn_rate=0.0,
              region_xmin=nothing, region_xmax=nothing,
              region_ymin=nothing, region_ymax=nothing, region_turn_rate=0.0,
              flow_x=nothing, flow_y=nothing, flow_turn_rate=0.0, flow_radius=Inf,
              obstacle_x=nothing, obstacle_y=nothing, obstacle_radius=nothing,
              obstacle_margin=0.0, obstacle_turn_rate=0.0,
              obstacles=nothing, obstacle_radii=nothing,
              waypoints=nothing, waypoint_turn_rate=0.0, waypoint_radius=5.0,
              waypoint_loop=false, waypoint_radii=nothing, waypoint_speeds=nothing,
              waypoint_dwells=nothing, waypoint_transition_distance=0.0,
              waypoint_easing=:smoothstep)
    for (name,value) in (("frames",frames),("substeps",substeps))
        value isa Integer && !(value isa Bool) && value>0 ||
            throw(ArgumentError("$name must be a positive integer"))
    end
    seed isa Integer && !(seed isa Bool) && seed>=0 ||
        throw(ArgumentError("seed must be a non-negative integer"))
    all(v->v isa Real && !(v isa Bool) && isfinite(v) && v>0,(fps,scale)) ||
        throw(ArgumentError("fps and scale must be finite and positive"))
    offset isa Real && isfinite(offset) || throw(ArgumentError("offset must be finite"))
    plane in (:xy,:xz,:yz) || throw(ArgumentError("plane must be xy, xz or yz"))
    isfinite(turn_rate) && turn_rate>=0 ||
        throw(ArgumentError("turn_rate must be finite and non-negative"))
    target=if target_x===nothing && target_y===nothing
        turn_rate==0 || throw(ArgumentError("turn_rate requires target_x and target_y"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(target_x,target_y)) ||
            throw(ArgumentError("target_x and target_y must both be finite"))
        (target_x,target_y)
    end
    isfinite(region_turn_rate) && region_turn_rate>=0 ||
        throw(ArgumentError("region_turn_rate must be finite and non-negative"))
    bounds=[region_xmin,region_xmax,region_ymin,region_ymax]
    region=if all(isnothing,bounds)
        region_turn_rate==0 || throw(ArgumentError("region_turn_rate requires a region"))
        nothing
    else
        all(v->v isa Real && isfinite(v),bounds) ||
            throw(ArgumentError("region_xmin, region_xmax, region_ymin and region_ymax must all be finite"))
        ((Float64(region_xmin),Float64(region_xmax)),
         (Float64(region_ymin),Float64(region_ymax)))
    end
    isfinite(flow_turn_rate) && flow_turn_rate>=0 ||
        throw(ArgumentError("flow_turn_rate must be finite and non-negative"))
    flow_center=if flow_x===nothing && flow_y===nothing
        flow_turn_rate==0 || throw(ArgumentError("flow_turn_rate requires flow_x and flow_y"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(flow_x,flow_y)) ||
            throw(ArgumentError("flow_x and flow_y must both be finite"))
        (flow_x,flow_y)
    end
    obstacle=if obstacle_x===nothing && obstacle_y===nothing
        obstacle_radius===nothing || throw(ArgumentError("obstacle_radius requires obstacle_x and obstacle_y"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(obstacle_x,obstacle_y)) ||
            throw(ArgumentError("obstacle_x and obstacle_y must both be finite"))
        (obstacle_x,obstacle_y)
    end
    dt=1.0/fps/substeps
    sim=VicsekSim(VicsekParams(;n,width,height,speed,radius,noise,dt);seed)
    # Normalize the existing model's initial coordinates into its periodic domain.
    sim.positions[:,1].=mod.(sim.positions[:,1],width)
    sim.positions[:,2].=mod.(sim.positions[:,2],height)
    embed(a,b,c)=plane==:xy ? (a,b,c) : plane==:xz ? (a,c,b) : (c,a,b)
    println(io,"frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z")
    for frame in 0:frames-1
        for id in 1:n
            a,b=sim.positions[id,:].*scale
            xyz=embed(a,b,offset)
            direction=embed(cos(sim.angles[id]),sin(sim.angles[id]),0.0)
            println(io,join((frame,frame/fps,id,xyz...,direction...),','))
        end
        if frame<frames-1
            for _ in 1:substeps
                step!(sim;target,turn_rate,region,region_turn_rate,
                      flow_center,flow_turn_rate,flow_radius,
                      obstacle,obstacle_radius,obstacle_margin,obstacle_turn_rate,
                      obstacles,obstacle_radii,
                      waypoints,waypoint_turn_rate,waypoint_radius,waypoint_loop,
                      waypoint_radii,waypoint_speeds,waypoint_dwells,
                      waypoint_transition_distance,waypoint_easing)
            end
        end
    end
    return nothing
end

"""Bake a periodic 3D flock to frame-indexed XYZ points with 3D unit directions."""
function bake3d(io::IO; n=300, frames=120, fps=24.0, substeps=2,
                seed=0, width=100.0, height=100.0, depth=100.0, speed=10.0,
                radius=5.0, noise=0.5, scale=1.0, offset=0.0,
                target_x=nothing, target_y=nothing, target_z=nothing,
                turn_rate=0.0,
                region_xmin=nothing, region_xmax=nothing,
                region_ymin=nothing, region_ymax=nothing,
                region_zmin=nothing, region_zmax=nothing, region_turn_rate=0.0,
                flow_x=nothing, flow_y=nothing, flow_z=nothing,
                flow_turn_rate=0.0, flow_radius=Inf,
                obstacle_x=nothing, obstacle_y=nothing, obstacle_z=nothing,
                obstacle_radius=nothing, obstacle_margin=0.0, obstacle_turn_rate=0.0,
                obstacles=nothing, obstacle_radii=nothing,
                waypoints=nothing, waypoint_turn_rate=0.0, waypoint_radius=5.0,
                waypoint_loop=false, waypoint_radii=nothing, waypoint_speeds=nothing,
                waypoint_dwells=nothing, waypoint_transition_distance=0.0,
                waypoint_easing=:smoothstep)
    for (name,value) in (("frames",frames),("substeps",substeps))
        value isa Integer && !(value isa Bool) && value>0 ||
            throw(ArgumentError("$name must be a positive integer"))
    end
    all(v->v isa Real && !(v isa Bool) && isfinite(v) && v>0,(fps,scale)) ||
        throw(ArgumentError("fps and scale must be finite and positive"))
    offset isa Real && isfinite(offset) || throw(ArgumentError("offset must be finite"))
    isfinite(turn_rate) && turn_rate>=0 ||
        throw(ArgumentError("turn_rate must be finite and non-negative"))
    target=if target_x===nothing && target_y===nothing && target_z===nothing
        turn_rate==0 || throw(ArgumentError("turn_rate requires target_x, target_y, target_z"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(target_x,target_y,target_z)) ||
            throw(ArgumentError("target_x, target_y and target_z must all be finite"))
        (target_x,target_y,target_z)
    end
    isfinite(region_turn_rate) && region_turn_rate>=0 ||
        throw(ArgumentError("region_turn_rate must be finite and non-negative"))
    bounds=[region_xmin,region_xmax,region_ymin,region_ymax,region_zmin,region_zmax]
    region=if all(isnothing,bounds)
        region_turn_rate==0 || throw(ArgumentError("region_turn_rate requires a region"))
        nothing
    else
        all(v->v isa Real && isfinite(v),bounds) ||
            throw(ArgumentError("region xmin/xmax/ymin/ymax/zmin/zmax must all be finite"))
        ((Float64(region_xmin),Float64(region_xmax)),
         (Float64(region_ymin),Float64(region_ymax)),
         (Float64(region_zmin),Float64(region_zmax)))
    end
    isfinite(flow_turn_rate) && flow_turn_rate>=0 ||
        throw(ArgumentError("flow_turn_rate must be finite and non-negative"))
    flow_center=if flow_x===nothing && flow_y===nothing && flow_z===nothing
        flow_turn_rate==0 ||
            throw(ArgumentError("flow_turn_rate requires flow_x, flow_y and flow_z"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(flow_x,flow_y,flow_z)) ||
            throw(ArgumentError("flow_x, flow_y and flow_z must all be finite"))
        (flow_x,flow_y,flow_z)
    end
    obstacle=if obstacle_x===nothing && obstacle_y===nothing && obstacle_z===nothing
        obstacle_radius===nothing ||
            throw(ArgumentError("obstacle_radius requires obstacle_x, obstacle_y, obstacle_z"))
        nothing
    else
        all(v->v isa Real && isfinite(v),(obstacle_x,obstacle_y,obstacle_z)) ||
            throw(ArgumentError("obstacle_x, obstacle_y and obstacle_z must all be finite"))
        (obstacle_x,obstacle_y,obstacle_z)
    end
    dt=1.0/fps/substeps
    sim=Model3D.Vicsek3DSim(Vicsek3DParams(;n,width,height,depth,speed,radius,noise,dt);seed)
    println(io,"frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z")
    for frame in 0:frames-1
        for id in 1:n
            xyz=sim.positions[id,:].*scale
            xyz[3]+=offset
            println(io,join((frame,frame/fps,id,xyz...,sim.directions[id,:]...),','))
        end
        if frame<frames-1
            for _ in 1:substeps
                Model3D.step!(sim;target,turn_rate,region,region_turn_rate,
                              flow_center,flow_turn_rate,flow_radius,
                              obstacle,obstacle_radius,obstacle_margin,obstacle_turn_rate,
                              obstacles,obstacle_radii,
                              waypoints,waypoint_turn_rate,waypoint_radius,waypoint_loop,
                              waypoint_radii,waypoint_speeds,waypoint_dwells,
                              waypoint_transition_distance,waypoint_easing)
            end
        end
    end
    return nothing
end

end
