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
    lowercase.(strip.(split(lines[1],',')))==expected ||
        error("waypoints file header must be $(join(expected,',')): $path")
    length(lines)>1 || error("waypoints file contains no points: $path")
    points=Tuple{Vararg{Float64}}[]
    for (line_number,line) in enumerate(lines[2:end])
        fields=strip.(split(line,','))
        length(fields)==dimension ||
            error("waypoints file line $(line_number+1) must contain $dimension coordinates")
        point=parse.(Float64,fields)
        all(isfinite,point) ||
            error("waypoints file line $(line_number+1) contains a non-finite coordinate")
        push!(points,Tuple(point))
    end
    return points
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
               :waypoint_turn_rate,:waypoint_radius)
    for arg in args[2:end]
        parts=split(arg,'=';limit=2)
        length(parts)==2 || error("expected name=value: $arg")
        key=Symbol(parts[1])
        haskey(options,key) && error("duplicate option: $key")
        options[key]=if key in (:obstacles,:waypoints)
            [Tuple(parse.(Float64,split(center,','))) for center in split(parts[2],';')]
        elseif key==:waypoints_file
            parts[2]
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
            options[:waypoints]=read_waypoints_file(path,dimension)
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
