module VicsekModel

using Random

export VicsekParams, VicsekSim, step!, order_parameter

struct VicsekParams
    n::Int
    width::Float64
    height::Float64
    speed::Float64
    radius::Float64
    noise::Float64
    dt::Float64

    function VicsekParams(; n=300, width=100.0, height=100.0, speed=1.0,
                         radius=5.0, noise=0.5, dt=1.0)
        n isa Integer && !(n isa Bool) && n >= 1 ||
            throw(ArgumentError("n must be a positive integer"))
        for (name, v) in (("width", width), ("height", height), ("speed", speed),
                          ("radius", radius), ("dt", dt))
            (v isa Real) && !(v isa Bool) && isfinite(v) && v > 0 ||
                throw(ArgumentError("$name must be a finite positive number"))
        end
        (noise isa Real) && !(noise isa Bool) && isfinite(noise) && noise >= 0 ||
            throw(ArgumentError("noise must be a finite non-negative number"))
        new(Int(n), Float64(width), Float64(height), Float64(speed),
            Float64(radius), Float64(noise), Float64(dt))
    end
end

mutable struct VicsekSim
    params::VicsekParams
    rng::MersenneTwister
    positions::Matrix{Float64}  # (n, 2)
    angles::Vector{Float64}
    waypoint_index::Vector{Int}
    waypoint_dwell_remaining::Vector{Float64}
    waypoint_finished::BitVector
    steps::Int
end

function VicsekSim(params::VicsekParams=VicsekParams(); seed::Union{Nothing,Integer}=nothing)
    seed === nothing || seed >= 0 ||
        throw(ArgumentError("seed must be non-negative"))
    rng = MersenneTwister(seed === nothing ? rand(UInt32) : Int(seed))
    sim = VicsekSim(params, rng,
                    params.n .* rand(rng, params.n, 2) .* [params.width params.height],
                    2π .* rand(rng, params.n), ones(Int,params.n),
                    zeros(params.n), falses(params.n), 0)
    return sim
end

# Shortest displacement on a torus of length L (mirrors the Python model).
wrap_delta(d, L) = mod(d + L / 2, L) - L / 2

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

function _advance_waypoint!(sim::VicsekSim,particle,index,count,loop,dwell)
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
    start_angle=atan(incoming[2],incoming[1])
    turn=wrap_delta(atan(outgoing[2],outgoing[1])-start_angle,2π)
    angle=start_angle+progress*turn
    return [cos(angle),sin(angle)]
end

function cell_axis_count(length, radius, max_cells)
    ratio = length / radius
    !isfinite(ratio) || ratio >= max_cells ? max_cells : max(1, floor(Int, ratio))
end

function step!(sim::VicsekSim; target=nothing, turn_rate=0.0,
               region=nothing, region_turn_rate=0.0,
               flow_center=nothing, flow_turn_rate=0.0, flow_radius=Inf,
               obstacle=nothing, obstacle_radius=nothing, obstacle_margin=0.0,
               obstacle_turn_rate=0.0, obstacles=nothing, obstacle_radii=nothing,
               waypoints=nothing, waypoint_turn_rate=0.0, waypoint_radius=5.0,
               waypoint_loop=false, waypoint_radii=nothing, waypoint_speeds=nothing,
               waypoint_dwells=nothing, waypoint_transition_distance=0.0,
               waypoint_easing=:smoothstep)
    p = sim.params
    isfinite(turn_rate) && turn_rate>=0 ||
        throw(ArgumentError("turn_rate must be finite and non-negative"))
    isfinite(region_turn_rate) && region_turn_rate>=0 ||
        throw(ArgumentError("region_turn_rate must be finite and non-negative"))
    target===nothing || (length(target)==2 && all(isfinite,target)) ||
        throw(ArgumentError("target must contain two finite coordinates"))
    turn_rate==0 || target!==nothing ||
        throw(ArgumentError("positive turn_rate requires a target"))
    region===nothing || (length(region)==2 && all(i->length(region[i])==2 &&
        all(isfinite,region[i]) && 0<=region[i][1]<region[i][2]<=
        (p.width,p.height)[i],1:2)) ||
        throw(ArgumentError("region must be ((xmin,xmax),(ymin,ymax)) inside the domain"))
    region_turn_rate==0 || region!==nothing ||
        throw(ArgumentError("positive region_turn_rate requires a region"))
    isfinite(waypoint_turn_rate) && waypoint_turn_rate>=0 ||
        throw(ArgumentError("waypoint_turn_rate must be finite and non-negative"))
    waypoints===nothing || (length(waypoints)>=1 &&
        all(w->length(w)==2 && all(isfinite,w),waypoints)) ||
        throw(ArgumentError("waypoints must be a non-empty list of finite 2D points"))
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
    flow_center===nothing || (length(flow_center)==2 && all(isfinite,flow_center)) ||
        throw(ArgumentError("flow_center must contain two finite coordinates"))
    flow_turn_rate==0 || flow_center!==nothing ||
        throw(ArgumentError("positive flow_turn_rate requires a flow_center"))
    (flow_radius===Inf || (flow_radius isa Real && isfinite(flow_radius) && flow_radius>0)) ||
        throw(ArgumentError("flow_radius must be positive, finite, or Inf"))
    obstacle===nothing || (length(obstacle)==2 && all(isfinite,obstacle)) ||
        throw(ArgumentError("obstacle must contain two finite coordinates"))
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
        all(c->length(c)==2 && all(isfinite,c),obstacles) ||
            throw(ArgumentError("each obstacle must contain two finite coordinates"))
        all(r->r isa Real && isfinite(r) && r>0,obstacle_radii) ||
            throw(ArgumentError("obstacle_radii must be finite and positive"))
        (obstacles,obstacle_radii)
    elseif obstacle!==nothing
        ([obstacle],[obstacle_radius])
    else
        ([],[])
    end
    pos, ang = sim.positions, sim.angles
    r2 = p.radius^2
    max_cells = max(1, ceil(Int, sqrt(p.n)))
    nx = cell_axis_count(p.width, p.radius, max_cells)
    ny = cell_axis_count(p.height, p.radius, max_cells)
    cell_width, cell_height = p.width / nx, p.height / ny
    cells = [Int[] for _ in 1:(nx * ny)]
    for j in 1:p.n
        cx = mod(floor(Int, pos[j, 1] / cell_width), nx)
        cy = mod(floor(Int, pos[j, 2] / cell_height), ny)
        push!(cells[cx + nx * cy + 1], j)
    end

    new_angles = similar(ang)
    waypoint_step_speeds=waypoint_speeds===nothing ? fill(p.speed,p.n) :
        [waypoint_speeds[sim.waypoint_index[i]] for i in 1:p.n]
    for i in 1:p.n
        xi, yi = pos[i, 1], pos[i, 2]
        s = c = 0.0
        cx = mod(floor(Int, xi / cell_width), nx)
        cy = mod(floor(Int, yi / cell_height), ny)
        xcells = unique!(sort!([mod(cx + offset, nx) for offset in -1:1]))
        ycells = unique!(sort!([mod(cy + offset, ny) for offset in -1:1]))
        candidates = Int[]
        for cell_y in ycells, cell_x in xcells
            append!(candidates, cells[cell_x + nx * cell_y + 1])
        end
        sort!(unique!(candidates))
        for j in candidates
            dx = wrap_delta(pos[j, 1] - xi, p.width)
            dy = wrap_delta(pos[j, 2] - yi, p.height)
            if dx * dx + dy * dy <= r2
                s += sin(ang[j]); c += cos(ang[j])
            end
        end
        noise = p.noise > 0 ? (rand(sim.rng) - 0.5) * p.noise : 0.0
        new_angles[i] = atan(s, c) + noise
        if target!==nothing && turn_rate>0
            dx=wrap_delta(target[1]-xi,p.width)
            dy=wrap_delta(target[2]-yi,p.height)
            if hypot(dx,dy)>eps(Float64)
                desired=atan(dy,dx)
                correction=wrap_delta(desired-new_angles[i],2π)
                new_angles[i]+=clamp(correction,-turn_rate*p.dt,turn_rate*p.dt)
            end
        end
        if waypoints!==nothing && waypoint_turn_rate>0 &&
           !sim.waypoint_finished[i] && sim.waypoint_dwell_remaining[i]<=0
            index=sim.waypoint_index[i]
            point=waypoints[index]
            arrival_radius=waypoint_radii===nothing ? waypoint_radius : waypoint_radii[index]
            if hypot(wrap_delta(point[1]-xi,p.width),wrap_delta(point[2]-yi,p.height))<=arrival_radius
                dwell=waypoint_dwells===nothing ? 0.0 : waypoint_dwells[index]
                _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
            end
            waypoint_speeds===nothing ||
                (waypoint_step_speeds[i]=waypoint_speeds[sim.waypoint_index[i]])
            if sim.waypoint_dwell_remaining[i]<=0 && !sim.waypoint_finished[i]
                index=sim.waypoint_index[i]
                point=waypoints[index]
                dx=wrap_delta(point[1]-xi,p.width); dy=wrap_delta(point[2]-yi,p.height)
                distance=hypot(dx,dy)
                desired_delta=distance>eps(Float64) ? [dx/distance,dy/distance] : [0.0,0.0]
                next_index=index<length(waypoints) ? index+1 :
                    (waypoint_loop ? 1 : index)
                if waypoint_transition_distance>0 && next_index!=index
                    next=waypoints[next_index]
                    outgoing=[wrap_delta(next[1]-point[1],p.width),
                              wrap_delta(next[2]-point[2],p.height)]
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
                        desired_delta=_blend_waypoint_direction(
                            desired_delta,outgoing./outgoing_length,heading_progress)
                    end
                end
                if distance>eps(Float64)
                    desired=atan(desired_delta[2],desired_delta[1])
                    correction=wrap_delta(desired-new_angles[i],2π)
                    limit=waypoint_turn_rate*p.dt
                    new_angles[i]+=clamp(correction,-limit,limit)
                end
            end
        end
        if flow_center!==nothing && flow_turn_rate>0
            dx=wrap_delta(xi-flow_center[1],p.width)
            dy=wrap_delta(yi-flow_center[2],p.height)
            radial=hypot(dx,dy)
            if radial>eps(Float64) && radial<=flow_radius
                desired=atan(dx,-dy)
                correction=wrap_delta(desired-new_angles[i],2π)
                limit=flow_turn_rate*p.dt
                new_angles[i]+=clamp(correction,-limit,limit)
            end
        end
        if obstacle_turn_rate>0
            for (center,radius) in zip(obstacle_centers,obstacle_lengths)
                dx=wrap_delta(xi-center[1],p.width)
                dy=wrap_delta(yi-center[2],p.height)
                dist=hypot(dx,dy)
                if dist<=radius+obstacle_margin && dist>eps(Float64)
                    desired=atan(dy,dx)
                    correction=wrap_delta(desired-new_angles[i],2π)
                    limit=obstacle_turn_rate*p.dt
                    new_angles[i]+=clamp(correction,-limit,limit)
                end
            end
        end
        if region!==nothing && region_turn_rate>0 &&
           !(region[1][1]<=xi<=region[1][2] && region[2][1]<=yi<=region[2][2])
            center=[(region[1][1]+region[1][2])/2,(region[2][1]+region[2][2])/2]
            dx=wrap_delta(center[1]-xi,p.width)
            dy=wrap_delta(center[2]-yi,p.height)
            if hypot(dx,dy)>eps(Float64)
                desired=atan(dy,dx)
                correction=wrap_delta(desired-new_angles[i],2π)
                limit=region_turn_rate*p.dt
                new_angles[i]+=clamp(correction,-limit,limit)
            end
        end
    end
    sim.angles = new_angles
    for i in 1:p.n
        if sim.waypoint_dwell_remaining[i]>0
            sim.waypoint_dwell_remaining[i]=max(0.0,sim.waypoint_dwell_remaining[i]-p.dt)
            continue
        end
        sim.waypoint_finished[i] && continue
        agent_speed=waypoint_step_speeds[i]
        vx = agent_speed * cos(new_angles[i]); vy = agent_speed * sin(new_angles[i])
        hold_for_dwell=false
        if waypoints!==nothing && waypoint_turn_rate>0
            index=sim.waypoint_index[i]
            point=waypoints[index]
            arrival_radius=waypoint_radii===nothing ? waypoint_radius : waypoint_radii[index]
            delta=[wrap_delta(point[1]-pos[i,1],p.width),
                   wrap_delta(point[2]-pos[i,2],p.height)]
            displacement=[vx*p.dt,vy*p.dt]
            hit_fraction=_periodic_segment_hit_fraction(delta,displacement,
                    (p.width,p.height),arrival_radius)
            if hit_fraction!==nothing
                dwell=waypoint_dwells===nothing ? 0.0 : waypoint_dwells[index]
                if dwell>0
                    _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
                    sim.waypoint_dwell_remaining[i]=
                        max(0.0,dwell-(1.0-hit_fraction)*p.dt)
                    pos[i,1]=mod(pos[i,1]+displacement[1]*hit_fraction,p.width)
                    pos[i,2]=mod(pos[i,2]+displacement[2]*hit_fraction,p.height)
                    hold_for_dwell=true
                else
                    _advance_waypoint!(sim,i,index,length(waypoints),waypoint_loop,dwell)
                end
            end
        end
        if !hold_for_dwell
            pos[i, 1] = mod(pos[i, 1] + vx * p.dt, p.width)
            pos[i, 2] = mod(pos[i, 2] + vy * p.dt, p.height)
        end
        for (center,radius) in zip(obstacle_centers,obstacle_lengths)
            dx=wrap_delta(pos[i,1]-center[1],p.width)
            dy=wrap_delta(pos[i,2]-center[2],p.height)
            dist=hypot(dx,dy)
            if dist<radius
                if dist>eps(Float64)
                    ux,uy=dx/dist,dy/dist
                else
                    ux,uy=1.0,0.0
                end
                pos[i,1]=mod(center[1]+ux*radius,p.width)
                pos[i,2]=mod(center[2]+uy*radius,p.height)
            end
        end
        if region!==nothing
            pos[i,1]=clamp(pos[i,1],region[1][1],region[1][2])
            pos[i,2]=clamp(pos[i,2],region[2][1],region[2][2])
        end
    end
    sim.steps += 1
    return sim
end

function order_parameter(sim::VicsekSim)
    s = sum(sin, sim.angles) / sim.params.n
    c = sum(cos, sim.angles) / sim.params.n
    return hypot(s, c)
end

end
