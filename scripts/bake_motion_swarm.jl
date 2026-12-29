include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake
using Serialization
using SHA

const BAKE_CHECKPOINT_VERSION=2

function bake_fingerprint(options,dimension,frames,chunk_frames)
    entries=sort!(collect(options);by=first)
    settings=join(("$(key)=$(repr(value))" for (key,value) in entries),"\n")
    bytes2hex(sha256(codeunits("v=$BAKE_CHECKPOINT_VERSION\ndimension=$dimension\nframes=$frames\nchunk_frames=$chunk_frames\n$settings")))
end

function save_bake_checkpoint(path,checkpoint)
    temporary,io=mktemp(dirname(path))
    try
        serialize(io,checkpoint)
        flush(io)
        close(io)
        mv(temporary,path;force=true)
    finally
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
    end
end

function verify_checkpoint_chunks(partial,checkpoint)
    length(checkpoint.chunk_offsets)==length(checkpoint.chunk_hashes) ||
        error("checkpoint chunk metadata is inconsistent")
    previous=0
    open(partial,"r") do io
        for (ending,expected_hash) in zip(checkpoint.chunk_offsets,checkpoint.chunk_hashes)
            ending>=previous || error("checkpoint chunk offsets are not ordered")
            seek(io,previous)
            bytes=read(io,ending-previous)
            length(bytes)==ending-previous ||
                error("partial CSV is shorter than checkpoint chunk metadata")
            bytes2hex(sha256(bytes))==expected_hash ||
                error("partial CSV does not match checkpoint data")
            previous=ending
        end
    end
    previous==checkpoint.byte_offset ||
        error("checkpoint byte offset does not match chunk metadata")
end

function run_resumable_bake(output,options,dimension,frames,chunk_frames;
                            resume=false,stop_after_chunks=typemax(Int),
                            after_partial_write=nothing)
    partial=output*".partial"
    checkpoint_path=output*".checkpoint"
    fingerprint=bake_fingerprint(options,dimension,frames,chunk_frames)
    checkpoint=nothing
    if resume && isfile(output)
        isfile(checkpoint_path) ||
            error("output already exists and has no completion checkpoint: $output")
        published=open(deserialize,checkpoint_path)
        published.version==BAKE_CHECKPOINT_VERSION &&
        published.fingerprint==fingerprint &&
            published.next_frame==frames &&
            published.next_frame==min(length(published.chunk_hashes)*chunk_frames,frames) &&
            filesize(output)==published.byte_offset ||
            error("existing output does not match a completed checkpoint")
        verify_checkpoint_chunks(output,published)
        rm(checkpoint_path)
        return true
    end
    if resume && isfile(checkpoint_path)
        isfile(partial) || error("checkpoint exists but partial CSV is missing: $partial")
        checkpoint=open(deserialize,checkpoint_path)
        checkpoint.version==BAKE_CHECKPOINT_VERSION ||
            error("unsupported checkpoint version: $(checkpoint.version)")
        checkpoint.fingerprint==fingerprint ||
            error("resume settings do not match checkpoint")
        checkpoint.frames==frames && checkpoint.chunk_frames==chunk_frames ||
            error("resume frame settings do not match checkpoint")
        checkpoint.next_frame==min(length(checkpoint.chunk_hashes)*chunk_frames,frames) ||
            error("checkpoint frame and chunk counts are inconsistent")
        filesize(partial)>=checkpoint.byte_offset ||
            error("partial CSV is shorter than checkpoint byte offset")
        verify_checkpoint_chunks(partial,checkpoint)
        open(partial,"r+") do io
            truncate(io,checkpoint.byte_offset)
        end
    elseif resume
        (isfile(partial) || isfile(checkpoint_path)) &&
            error("incomplete resume files exist without a valid checkpoint")
        open(partial,"w") do io
            flush(io)
        end
        checkpoint=(version=BAKE_CHECKPOINT_VERSION,fingerprint,frames,chunk_frames,
                    next_frame=0,byte_offset=0,chunk_offsets=Int[],
                    chunk_hashes=String[],state=nothing)
        save_bake_checkpoint(checkpoint_path,checkpoint)
    else
        (isfile(partial) || isfile(checkpoint_path)) &&
            error("resume files already exist; rerun with resume=true")
        open(partial,"w") do io
            flush(io)
        end
        checkpoint=(version=BAKE_CHECKPOINT_VERSION,fingerprint,frames,chunk_frames,
                    next_frame=0,byte_offset=0,chunk_offsets=Int[],
                    chunk_hashes=String[],state=nothing)
        save_bake_checkpoint(checkpoint_path,checkpoint)
    end

    completed_chunks=0
    while checkpoint.next_frame<frames
        start=checkpoint.next_frame
        count=min(chunk_frames,frames-start)
        buffer=IOBuffer()
        bake_options=copy(options)
        bake_options[:frames]=count
        bake_options[:frame_start]=start
        bake_options[:state]=checkpoint.state
        bake_options[:include_header]=(start==0)
        bake_options[:advance_after_last]=(start+count<frames)
        bake_options[:return_state]=true
        next_state=dimension==3 ? bake3d(buffer;bake_options...) :
                                  bake(buffer;bake_options...)
        chunk=take!(buffer)
        open(partial,"a") do io
            write(io,chunk)
            flush(io)
        end
        after_partial_write===nothing ||
            after_partial_write(partial,start,count)
        byte_offset=filesize(partial)
        checkpoint=(version=BAKE_CHECKPOINT_VERSION,fingerprint,frames,chunk_frames,
                    next_frame=start+count,byte_offset,
                    chunk_offsets=[checkpoint.chunk_offsets;byte_offset],
                    chunk_hashes=[checkpoint.chunk_hashes;bytes2hex(sha256(chunk))],
                    state=next_state)
        save_bake_checkpoint(checkpoint_path,checkpoint)
        completed_chunks+=1
        completed_chunks>=stop_after_chunks && checkpoint.next_frame<frames &&
            return false
    end

    mv(partial,output)
    rm(checkpoint_path;force=true)
    return true
end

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
    integer_keys=(:n,:frames,:substeps,:seed,:dimension,:chunk_frames)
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
        elseif key==:resume
            parts[2]=="true" ? true : parts[2]=="false" ? false :
                error("resume must be true or false")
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
    resume=get(options,:resume,false)
    delete!(options,:resume)
    chunk_frames=get(options,:chunk_frames,120)
    delete!(options,:chunk_frames)
    chunk_frames>0 || error("chunk_frames must be positive")
    frames=get(options,:frames,120)
    delete!(options,:frames)
    frames>0 || error("frames must be positive")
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
    if !resume && ispath(output)
        error("output already exists: $output")
    end
    mkpath(dirname(output))
    completed=run_resumable_bake(output,options,dimension,frames,chunk_frames;resume)
    println(completed ? "wrote $output" : "checkpointed $(output).partial")
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && main()
