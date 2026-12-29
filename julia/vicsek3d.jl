module VicsekModel3D

using Random

export Vicsek3DParams, Vicsek3DSim, step!, order_parameter

struct Vicsek3DParams
    n::Int
    width::Float64
    height::Float64
    depth::Float64
    speed::Float64
    radius::Float64
    noise::Float64
    dt::Float64

    function Vicsek3DParams(; n=300, width=100.0, height=100.0, depth=100.0,
                            speed=1.0, radius=5.0, noise=0.5, dt=1.0)
        n isa Integer && !(n isa Bool) && n >= 1 ||
            throw(ArgumentError("n must be a positive integer"))
        for (name, v) in (("width", width), ("height", height), ("depth", depth),
                          ("speed", speed), ("radius", radius), ("dt", dt))
            (v isa Real) && !(v isa Bool) && isfinite(v) && v > 0 ||
                throw(ArgumentError("$name must be a finite positive number"))
        end
        (noise isa Real) && !(noise isa Bool) && isfinite(noise) && noise >= 0 ||
            throw(ArgumentError("noise must be a finite non-negative number"))
        new(Int(n), Float64(width), Float64(height), Float64(depth),
            Float64(speed), Float64(radius), Float64(noise), Float64(dt))
    end
end

mutable struct Vicsek3DSim
    params::Vicsek3DParams
    rng::MersenneTwister
    positions::Matrix{Float64}  # columns are x, y, z
    directions::Matrix{Float64} # unit vectors
    waypoint_index::Vector{Int}
    waypoint_dwell_remaining::Vector{Float64}
    waypoint_finished::BitVector
    steps::Int
end

random_unit_directions(rng,n)=begin
    dirs=randn(rng,n,3)
    for i in 1:n
        norm=hypot(dirs[i,1],dirs[i,2],dirs[i,3])
        if norm<=eps(Float64)
            dirs[i,:]=[1.0,0.0,0.0]
        else
            dirs[i,:]./=norm
        end
    end
    dirs
end

function Vicsek3DSim(params::Vicsek3DParams=Vicsek3DParams();
                     seed::Union{Nothing,Integer}=nothing)
    seed===nothing || seed>=0 || throw(ArgumentError("seed must be non-negative"))
    rng=MersenneTwister(seed===nothing ? rand(UInt32) : Int(seed))
    dims=[params.width,params.height,params.depth]
    positions=rand(rng,params.n,3) .* permutedims(dims)
    return Vicsek3DSim(params,rng,positions,
                       random_unit_directions(rng,params.n),ones(Int,params.n),
                       zeros(params.n),falses(params.n),0)
end

wrap_delta(d,L)=mod(d+L/2,L)-L/2

function _periodic_segment_hit_fraction(delta, displacement, dims, radius)
    ranges=ntuple(axis->begin
        lower=min(0.0,displacement[axis])-radius
        upper=max(0.0,displacement[axis])+radius
        first_image=ceil(Int,(lower-delta[axis])/dims[axis])
        last_image=floor(Int,(upper-delta[axis])/dims[axis])
        first_image:last_image
    end,length(dims))
    any(isempty,ranges) && return nothing
    segment_length_squared=sum(abs2,displacement)
    best=nothing
    for image in Iterators.product(ranges...)
        target=[delta[axis]+image[axis]*dims[axis] for axis in eachindex(dims)]
        if segment_length_squared==0
            sum(abs2,target)<=radius^2 && return 0.0
            continue
        end
        projection=sum(target[axis]*displacement[axis] for axis in eachindex(dims))
        discriminant=projection^2-segment_length_squared*(sum(abs2,target)-radius^2)
        discriminant<0 && continue
        root=sqrt(max(0.0,discriminant))
        entry=(projection-root)/segment_length_squared
        exit=(projection+root)/segment_length_squared
        if exit>=0 && entry<=1
            hit=clamp(entry,0.0,1.0)
            best=best===nothing ? hit : min(best,hit)
        end
    end
    return best
end

function _advance_waypoint!(sim::Vicsek3DSim,particle,index,count,loop,dwell)
    if dwell>0
        sim.waypoint_dwell_remaining[particle]=dwell
        if index<count
            sim.waypoint_index[particle]=index+1
        elseif loop
            sim.waypoint_index[particle]=1
        else
            sim.waypoint_finished[particle]=true
        end
    else
        sim.waypoint_index[particle]=index<count ? index+1 : (loop ? 1 : index)
    end
end

_waypoint_ease(progress,style) = style===:linear ? progress :
    style===:smoothstep ? progress^2*(3-2progress) :
    progress^3*(progress*(6progress-15)+10)

function _blend_waypoint_direction(incoming,outgoing,progress)
    cosine=clamp(sum(incoming.*outgoing),-1.0,1.0)
    angle=acos(cosine)
    angle<=eps(Float64) && return incoming
    if cosine<=-1+1e-12
        reference=abs(incoming[1])<0.8 ? [1.0,0.0,0.0] : [0.0,1.0,0.0]
        orthogonal=[incoming[2]*reference[3]-incoming[3]*reference[2],
                    incoming[3]*reference[1]-incoming[1]*reference[3],
                    incoming[1]*reference[2]-incoming[2]*reference[1]]
        orthogonal./=hypot(orthogonal...)
        return cos(π*progress).*incoming .+ sin(π*progress).*orthogonal
    end
    sine=sin(angle)
    blend=(sin((1-progress)*angle)/sine).*incoming .+
          (sin(progress*angle)/sine).*outgoing
    return blend./hypot(blend...)
end

function _cell_count(length,radius,max_cells)
    ratio=length/radius
    return !isfinite(ratio)||ratio>=max_cells ? max_cells : max(1,floor(Int,ratio))
end

function _steer_toward(current,desired,maximum_turn)
    cosine=clamp(sum(current .* desired),-1.0,1.0)
    angle=acos(cosine)
    angle<=eps(Float64) && return current
    angle<=maximum_turn && return desired
    tangent=desired .- (cosine .* current)
    tnorm=hypot(tangent...)
    tnorm<=eps(Float64) && return current
    tangent./=tnorm
    return (cos(maximum_turn) .* current) .+ (sin(maximum_turn) .* tangent)
end

function step!(sim::Vicsek3DSim; target=nothing, turn_rate=0.0,
               region=nothing, region_turn_rate=0.0,
               flow_center=nothing, flow_turn_rate=0.0, flow_radius=Inf,
               obstacle=nothing, obstacle_radius=nothing, obstacle_margin=0.0,
               obstacle_turn_rate=0.0, obstacles=nothing, obstacle_radii=nothing,
               waypoints=nothing, waypoint_turn_rate=0.0, waypoint_radius=5.0,
               waypoint_loop=false, waypoint_radii=nothing, waypoint_speeds=nothing,
               waypoint_dwells=nothing, waypoint_transition_distance=0.0,
               waypoint_easing=:smoothstep)
    p=sim.params
    isfinite(turn_rate) && turn_rate>=0 ||
        throw(ArgumentError("turn_rate must be finite and non-negative"))
    isfinite(region_turn_rate) && region_turn_rate>=0 ||
        throw(ArgumentError("region_turn_rate must be finite and non-negative"))
    target===nothing || (length(target)==3 && all(isfinite,target)) ||
        throw(ArgumentError("target must contain three finite coordinates"))
    turn_rate==0 || target!==nothing ||
        throw(ArgumentError("positive turn_rate requires a target"))
    region===nothing || (length(region)==3 && all(i->length(region[i])==2 &&
        all(isfinite,region[i]) && 0<=region[i][1]<region[i][2]<=
        (p.width,p.height,p.depth)[i],1:3)) ||
        throw(ArgumentError("region must be ((xmin,xmax),(ymin,ymax),(zmin,zmax)) inside the domain"))
    region_turn_rate==0 || region!==nothing ||
        throw(ArgumentError("positive region_turn_rate requires a region"))
    isfinite(waypoint_turn_rate) && waypoint_turn_rate>=0 ||
        throw(ArgumentError("waypoint_turn_rate must be finite and non-negative"))
    waypoints===nothing || (length(waypoints)>=1 &&
        all(w->length(w)==3 && all(isfinite,w),waypoints)) ||
        throw(ArgumentError("waypoints must be a non-empty list of finite 3D points"))
    waypoint_turn_rate==0 || waypoints!==nothing ||
        throw(ArgumentError("positive waypoint_turn_rate requires waypoints"))
    (waypoint_radius isa Real && isfinite(waypoint_radius) && waypoint_radius>0) ||
        throw(ArgumentError("waypoint_radius must be finite and positive"))
    if waypoint_radii!==nothing
        (waypoint_radii isa AbstractVector || waypoint_radii isa Tuple) ||
            throw(ArgumentError("waypoint_radii must be a vector or tuple"))
        waypoints!==nothing && length(waypoint_radii)==length(waypoints) &&
            all(r->r isa Real && isfinite(r) && r>0,waypoint_radii) ||
            throw(ArgumentError("waypoint_radii must contain one finite positive radius per waypoint"))
    end
    if waypoint_speeds!==nothing
        (waypoint_speeds isa AbstractVector || waypoint_speeds isa Tuple) ||
            throw(ArgumentError("waypoint_speeds must be a vector or tuple"))
        waypoints!==nothing && waypoint_turn_rate>0 &&
            length(waypoint_speeds)==length(waypoints) &&
            all(v->v isa Real && !(v isa Bool) && isfinite(v) && v>0,waypoint_speeds) ||
            throw(ArgumentError("waypoint_speeds requires active waypoint steering and one finite positive speed per waypoint"))
    end
    if waypoint_dwells!==nothing
        (waypoint_dwells isa AbstractVector || waypoint_dwells isa Tuple) ||
            throw(ArgumentError("waypoint_dwells must be a vector or tuple"))
        waypoints!==nothing && waypoint_turn_rate>0 &&
            length(waypoint_dwells)==length(waypoints) &&
            all(t->t isa Real && !(t isa Bool) && isfinite(t) && t>=0,waypoint_dwells) ||
            throw(ArgumentError("waypoint_dwells requires active waypoint steering and one finite non-negative dwell per waypoint"))
    end
    (waypoint_transition_distance isa Real && !(waypoint_transition_distance isa Bool) &&
     isfinite(waypoint_transition_distance) && waypoint_transition_distance>=0) ||
        throw(ArgumentError("waypoint_transition_distance must be finite and non-negative"))
    waypoint_easing in (:linear,:smoothstep,:smootherstep) ||
        throw(ArgumentError("waypoint_easing must be :linear, :smoothstep, or :smootherstep"))
    waypoint_transition_distance>0 && (waypoints===nothing || waypoint_turn_rate<=0) &&
        throw(ArgumentError("positive waypoint_transition_distance requires active waypoint steering"))
    waypoint_loop isa Bool ||
        throw(ArgumentError("waypoint_loop must be true or false"))
    isfinite(flow_turn_rate) && flow_turn_rate>=0 ||
        throw(ArgumentError("flow_turn_rate must be finite and non-negative"))
    flow_center===nothing || (length(flow_center)==3 && all(isfinite,flow_center)) ||
        throw(ArgumentError("flow_center must contain three finite coordinates"))
    flow_turn_rate==0 || flow_center!==nothing ||
        throw(ArgumentError("positive flow_turn_rate requires a flow_center"))
    (flow_radius===Inf || (flow_radius isa Real && isfinite(flow_radius) && flow_radius>0)) ||
        throw(ArgumentError("flow_radius must be positive, finite, or Inf"))
    obstacle===nothing || (length(obstacle)==3 && all(isfinite,obstacle)) ||
        throw(ArgumentError("obstacle must contain three finite coordinates"))
    if obstacle!==nothing
        (obstacle_radius isa Real && isfinite(obstacle_radius) && obstacle_radius>0) ||
            throw(ArgumentError("obstacle_radius must be finite and positive"))
    end
    isfinite(obstacle_margin) && obstacle_margin>=0 ||
        throw(ArgumentError("obstacle_margin must be finite and non-negative"))
    isfinite(obstacle_turn_rate) && obstacle_turn_rate>=0 ||
        throw(ArgumentError("obstacle_turn_rate must be finite and non-negative"))
    obstacle_centers,obstacle_lengths=if obstacles!==nothing
        obstacle===nothing || throw(ArgumentError("use either obstacle or obstacles"))
        length(obstacles)>=1 && obstacle_radii!==nothing &&
            length(obstacle_radii)==length(obstacles) ||
            throw(ArgumentError("obstacles and obstacle_radii must have equal non-zero lengths"))
        all(c->length(c)==3 && all(isfinite,c),obstacles) ||
            throw(ArgumentError("each obstacle must contain three finite coordinates"))
        all(r->r isa Real && isfinite(r) && r>0,obstacle_radii) ||
            throw(ArgumentError("obstacle_radii must be finite and positive"))
        (obstacles,obstacle_radii)
    elseif obstacle!==nothing
        ([obstacle],[obstacle_radius])
    else
        ([],[])
    end
    pos,dirs=sim.positions,sim.directions
    r2=p.radius^2
    max_cells=max(1,ceil(Int,round(Int,cbrt(p.n))))
    nx=_cell_count(p.width,p.radius,max_cells)
    ny=_cell_count(p.height,p.radius,max_cells)
    nz=_cell_count(p.depth,p.radius,max_cells)
    cw,ch,cd=p.width/nx,p.height/ny,p.depth/nz
    cells=[Int[] for _ in 1:nx*ny*nz]
    cell_index(x,y,z)=begin
        cx=mod(floor(Int,x/cw),nx); cy=mod(floor(Int,y/ch),ny); cz=mod(floor(Int,z/cd),nz)
        cx+nx*cy+nx*ny*cz+1
    end
    for axis in 1:p.n
        push!(cells[cell_index(pos[axis,1],pos[axis,2],pos[axis,3])],axis)
    end
    new_directions=similar(dirs)
    waypoint_step_speeds=waypoint_speeds===nothing ? fill(p.speed,p.n) :
        [waypoint_speeds[sim.waypoint_index[i]] for i in 1:p.n]
    for i in 1:p.n
        xi,yi,zi=pos[i,1],pos[i,2],pos[i,3]
        cx=mod(floor(Int,xi/cw),nx); cy=mod(floor(Int,yi/ch),ny); cz=mod(floor(Int,zi/cd),nz)
        xs=unique!(sort!([mod(cx+o,nx) for o in -1:1]))
        ys=unique!(sort!([mod(cy+o,ny) for o in -1:1]))
        zs=unique!(sort!([mod(cz+o,nz) for o in -1:1]))
        candidates=Int[]
        for zc in zs, yc in ys, xc in xs
            append!(candidates,cells[xc+nx*yc+nx*ny*zc+1])
        end
        sx=sy=sz=0.0
        for j in unique!(sort!(candidates))
            dx=wrap_delta(pos[j,1]-xi,p.width)
            dy=wrap_delta(pos[j,2]-yi,p.height)
            dz=wrap_delta(pos[j,3]-zi,p.depth)
            if dx*dx+dy*dy+dz*dz<=r2
                sx+=dirs[j,1]; sy+=dirs[j,2]; sz+=dirs[j,3]
            end
        end
        norm=hypot(sx,sy,sz)
        if norm<=eps(Float64)
            vx,vy,vz=dirs[i,1],dirs[i,2],dirs[i,3]
        else
            vx,vy,vz=sx/norm,sy/norm,sz/norm
        end
        if p.noise>0
            vx+=p.noise*randn(sim.rng)
            vy+=p.noise*randn(sim.rng)
            vz+=p.noise*randn(sim.rng)
            norm=hypot(vx,vy,vz)
            if norm<=eps(Float64)
                vx,vy,vz=dirs[i,1],dirs[i,2],dirs[i,3]
            else
                vx,vy,vz=vx/norm,vy/norm,vz/norm
            end
        end
        steer_to(point,rate)=begin
            delta=[wrap_delta(point[1]-xi,p.width),
                   wrap_delta(point[2]-yi,p.height),
                   wrap_delta(point[3]-zi,p.depth)]
            dist=hypot(delta...)
            dist>eps(Float64) ?
                _steer_toward([vx,vy,vz],delta./dist,rate*p.dt) : [vx,vy,vz]
        end
        if waypoints!==nothing && waypoint_turn_rate>0 &&
           !sim.waypoint_finished[i] && sim.waypoint_dwell_remaining[i]<=0
            index=sim.waypoint_index[i]
            point=waypoints[index]
            arrival_radius=waypoint_radii===nothing ? waypoint_radius : waypoint_radii[index]
            delta=[wrap_delta(point[1]-xi,p.width),wrap_delta(point[2]-yi,p.height),
                   wrap_delta(point[3]-zi,p.depth)]
            if hypot(delta...)<=arrival_radius
                dwell=waypoint_dwells===nothing ? 0.0 : waypoint_dwells[index]
                _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
            end
            waypoint_speeds===nothing ||
                (waypoint_step_speeds[i]=waypoint_speeds[sim.waypoint_index[i]])
            if sim.waypoint_dwell_remaining[i]<=0 && !sim.waypoint_finished[i]
                index=sim.waypoint_index[i]
                point=waypoints[index]
                delta=[wrap_delta(point[1]-xi,p.width),
                       wrap_delta(point[2]-yi,p.height),
                       wrap_delta(point[3]-zi,p.depth)]
                distance=hypot(delta...)
                next_index=index<length(waypoints) ? index+1 :
                    (waypoint_loop ? 1 : index)
                desired=distance>eps(Float64) ? delta./distance : [vx,vy,vz]
                if waypoint_transition_distance>0 && next_index!=index
                    next=waypoints[next_index]
                    outgoing=[wrap_delta(next[1]-point[1],p.width),
                              wrap_delta(next[2]-point[2],p.height),
                              wrap_delta(next[3]-point[3],p.depth)]
                    outgoing_length=hypot(outgoing...)
                    if outgoing_length>eps(Float64)
                        radius=waypoint_radii===nothing ? waypoint_radius : waypoint_radii[index]
                        progress=clamp((radius+waypoint_transition_distance-distance)/
                                       waypoint_transition_distance,0.0,1.0)
                        progress=_waypoint_ease(progress,waypoint_easing)
                        next_speed=waypoint_speeds===nothing ? p.speed : waypoint_speeds[next_index]
                        current_speed=waypoint_speeds===nothing ? p.speed : waypoint_speeds[index]
                        waypoint_step_speeds[i]=(1-progress)*current_speed+progress*next_speed
                        heading_progress=0.25*progress
                        desired=_blend_waypoint_direction(
                            desired,outgoing./outgoing_length,heading_progress)
                    end
                end
                vx,vy,vz=distance>eps(Float64) ?
                    _steer_toward([vx,vy,vz],desired,waypoint_turn_rate*p.dt) : [vx,vy,vz]
            end
        end
        if target!==nothing && turn_rate>0
            vx,vy,vz=steer_to(target,turn_rate)
        end
        if flow_center!==nothing && flow_turn_rate>0
            dx=wrap_delta(xi-flow_center[1],p.width)
            dy=wrap_delta(yi-flow_center[2],p.height)
            radial=hypot(dx,dy)
            if radial>eps(Float64) && radial<=flow_radius
                vx,vy,vz=_steer_toward([vx,vy,vz],[-dy/radial,dx/radial,0.0],
                                       flow_turn_rate*p.dt)
            end
        end
        if obstacle_turn_rate>0
            for (center,radius) in zip(obstacle_centers,obstacle_lengths)
                delta=[wrap_delta(xi-center[1],p.width),
                       wrap_delta(yi-center[2],p.height),
                       wrap_delta(zi-center[3],p.depth)]
                dist=hypot(delta...)
                if dist>eps(Float64) && dist<=radius+obstacle_margin
                    vx,vy,vz=_steer_toward([vx,vy,vz],delta./dist,obstacle_turn_rate*p.dt)
                end
            end
        end
        if region!==nothing && region_turn_rate>0 &&
           !(region[1][1]<=xi<=region[1][2] && region[2][1]<=yi<=region[2][2] &&
             region[3][1]<=zi<=region[3][2])
            center=[(region[i][1]+region[i][2])/2 for i in 1:3]
            vx,vy,vz=steer_to(center,region_turn_rate)
        end
        new_directions[i,:]=[vx,vy,vz]
    end
    sim.directions=new_directions
    dims=[p.width,p.height,p.depth]
    for i in 1:p.n
        if sim.waypoint_dwell_remaining[i]>0
            sim.waypoint_dwell_remaining[i]=max(0.0,sim.waypoint_dwell_remaining[i]-p.dt)
            continue
        end
        sim.waypoint_finished[i] && continue
        agent_speed=waypoint_step_speeds[i]
        hold_for_dwell=false
        if waypoints!==nothing && waypoint_turn_rate>0
            index=sim.waypoint_index[i]
            point=waypoints[index]
            arrival_radius=waypoint_radii===nothing ? waypoint_radius : waypoint_radii[index]
            delta=[wrap_delta(point[1]-pos[i,1],p.width),
                   wrap_delta(point[2]-pos[i,2],p.height),
                   wrap_delta(point[3]-pos[i,3],p.depth)]
            displacement=agent_speed*p.dt.*new_directions[i,:]
            hit_fraction=_periodic_segment_hit_fraction(delta,displacement,dims,arrival_radius)
            if hit_fraction!==nothing
                dwell=waypoint_dwells===nothing ? 0.0 : waypoint_dwells[index]
                if dwell>0
                    _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
                    sim.waypoint_dwell_remaining[i]=
                        max(0.0,dwell-(1.0-hit_fraction)*p.dt)
                    for axis in 1:3
                        pos[i,axis]=mod(pos[i,axis]+displacement[axis]*hit_fraction,dims[axis])
                    end
                    hold_for_dwell=true
                else
                    _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
                end
            end
        end
        for axis in 1:3
            if !hold_for_dwell
                pos[i,axis]=mod(pos[i,axis]+agent_speed*new_directions[i,axis]*p.dt,dims[axis])
            end
            if region!==nothing
                pos[i,axis]=clamp(pos[i,axis],region[axis][1],region[axis][2])
            end
        end
        for (center,radius) in zip(obstacle_centers,obstacle_lengths)
            delta=[wrap_delta(pos[i,1]-center[1],p.width),
                   wrap_delta(pos[i,2]-center[2],p.height),
                   wrap_delta(pos[i,3]-center[3],p.depth)]
            dist=hypot(delta...)
            if dist<radius
                direction=dist>eps(Float64) ? delta./dist : [1.0,0.0,0.0]
                dims=[p.width,p.height,p.depth]
                for axis in 1:3
                    pos[i,axis]=mod(center[axis]+direction[axis]*radius,dims[axis])
                end
            end
        end
    end
    sim.steps+=1
    return sim
end

function order_parameter(sim::Vicsek3DSim)
    s=[sum(sim.directions[:,axis]) for axis in 1:3]./sim.params.n
    return hypot(s...)
end

end
