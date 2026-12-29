include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake

function read_waypoints_file(path,dimension)
    isfile(path) || error("waypoints file not found: $path")
    lines=filter(readlines(path)) do line
        value=strip(line)
        !isempty(value) && !startswith(value,"#")
    end
    expected=dimension==2 ? ["x","y"] : ["x","y","z"]
    isempty(lines) && error("waypoints file is empty: $path")
    header=lowercase.(strip.(split(lines[1],',')))
    length(header)>=dimension && header[1:dimension]==expected ||
        error("waypoints file header must begin with $(join(expected,',')): $path")
    extras=header[length(expected)+1:end]
    canonical=[name for name in ("radius","speed","dwell") if name in extras]
    extras==canonical ||
        error("waypoints file header must be $(join(expected,',')) with optional radius, speed, dwell columns in that order: $path")
    length(lines)>1 || error("waypoints file contains no points: $path")
    points=Tuple{Vararg{Float64}}[]
    radii=Float64[]
    speeds=Float64[]
    dwells=Float64[]
    for (line_number,line) in enumerate(lines[2:end])
        fields=strip.(split(line,','))
        expected_columns=dimension+length(extras)
        length(fields)==expected_columns ||
            error("waypoints file line $(line_number+1) must contain $expected_columns values")
        values=parse.(Float64,fields)
        point=values[1:dimension]
        all(isfinite,point) ||
            error("waypoints file line $(line_number+1) contains a non-finite coordinate")
        push!(points,Tuple(point))
        for (column,name) in enumerate(extras)
            value=values[dimension+column]
            if name=="radius"
                isfinite(value) && value>0 ||
                    error("waypoints file line $(line_number+1) radius must be finite and positive")
                push!(radii,value)
            elseif name=="speed"
                isfinite(value) && value>0 ||
                    error("waypoints file line $(line_number+1) speed must be finite and positive")
                push!(speeds,value)
            else
                isfinite(value) && value>=0 ||
                    error("waypoints file line $(line_number+1) dwell must be finite and non-negative")
                push!(dwells,value)
            end
        end
    end
    return (waypoints=points,radii="radius" in extras ? radii : nothing,
            speeds="speed" in extras ? speeds : nothing,
            dwells="dwell" in extras ? dwells : nothing)
end

function main(args=ARGS)
    isempty(args) && error("usage: julia scripts/bake_motion_swarm.jl output.csv [name=value ...]")
    options=Dict{Symbol,Any}()
    integer_keys=(:n,:frames,:substeps,:seed,:dimension)
    real_keys=(:fps,:width,:height,:depth,:speed,:radius,:noise,:scale,:offset,
               :target_x,:target_y,:target_z,:turn_rate,
               :region_xmin,:region_xmax,:region_ymin,:region_ymax,
               :region_zmin,:region_zmax,:region_turn_rate,
               :flow_x,:flow_y,:flow_z,:flow_turn_rate,:flow_radius,
               :obstacle_x,:obstacle_y,:obstacle_z,:obstacle_radius,
               :obstacle_margin,:obstacle_turn_rate,
               :waypoint_turn_rate,:waypoint_radius,:waypoint_transition_distance)
    for arg in args[2:end]
        parts=split(arg,'=';limit=2)
        length(parts)==2 || error("expected name=value: $arg")
        key=Symbol(parts[1])
        haskey(options,key) && error("duplicate option: $key")
        options[key]=if key in (:obstacles,:waypoints)
            [Tuple(parse.(Float64,split(center,','))) for center in split(parts[2],';')]
        elseif key==:waypoints_file
            parts[2]
        elseif key==:waypoint_radii
            parse.(Float64,split(parts[2],';'))
        elseif key==:waypoint_speeds
            parse.(Float64,split(parts[2],';'))
        elseif key==:waypoint_dwells
            parse.(Float64,split(parts[2],';'))
        elseif key==:waypoint_easing
            Symbol(parts[2])
        elseif key==:waypoint_loop
            parts[2]=="true" ? true : parts[2]=="false" ? false :
                error("waypoint_loop must be true or false")
        elseif key==:obstacle_radii
            parse.(Float64,split(parts[2],';'))
        elseif key in integer_keys
            parse(Int,parts[2])
        elseif key in real_keys
            parse(Float64,parts[2])
        elseif key==:plane
            Symbol(parts[2])
        else
            error("unknown option: $key")
        end
    end
    output=abspath(args[1])
    ispath(output) && error("output already exists: $output")
    mkpath(dirname(output))
    temporary,io=mktemp(dirname(output))
    dimension=get(options,:dimension,2)
    delete!(options,:dimension)
    dimension in (2,3) || error("dimension must be 2 or 3")
    if dimension==2 && haskey(options,:depth)
        error("depth requires dimension=3")
    end
    if dimension==2 && haskey(options,:target_z)
        error("target_z requires dimension=3")
    end
    if dimension==2 && (haskey(options,:region_zmin) || haskey(options,:region_zmax))
        error("region_zmin/region_zmax require dimension=3")
    end
    if dimension==2 && haskey(options,:flow_z)
        error("flow_z requires dimension=3")
    end
    if dimension==2 && haskey(options,:obstacle_z)
        error("obstacle_z requires dimension=3")
    end
    if dimension==3
        for key in (:plane,)
            haskey(options,key) && error("$key is not supported with dimension=3")
        end
    end
    try
        if haskey(options,:waypoints_file)
            haskey(options,:waypoints) && error("use either waypoints or waypoints_file")
            path=pop!(options,:waypoints_file)
            route=read_waypoints_file(path,dimension)
            options[:waypoints]=route.waypoints
            if route.radii!==nothing
                haskey(options,:waypoint_radii) &&
                    error("route CSV radius column conflicts with waypoint_radii")
                options[:waypoint_radii]=route.radii
            end
            if route.speeds!==nothing
                haskey(options,:waypoint_speeds) &&
                    error("route CSV speed column conflicts with waypoint_speeds")
                options[:waypoint_speeds]=route.speeds
            end
            if route.dwells!==nothing
                haskey(options,:waypoint_dwells) &&
                    error("route CSV dwell column conflicts with waypoint_dwells")
                options[:waypoint_dwells]=route.dwells
            end
        end
        dimension==3 ? bake3d(io;options...) : bake(io;options...)
        close(io)
        mv(temporary,output)
    finally
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
    end
    println("wrote $output")
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && main()
