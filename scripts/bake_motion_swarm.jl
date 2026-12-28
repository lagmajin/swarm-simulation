include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake

function main(args=ARGS)
    isempty(args) && error("usage: julia scripts/bake_motion_swarm.jl output.csv [name=value ...]")
    options=Dict{Symbol,Any}()
    integer_keys=(:n,:frames,:substeps,:seed)
    real_keys=(:fps,:width,:height,:speed,:radius,:noise,:scale,:offset,
               :target_x,:target_y,:turn_rate)
    for arg in args[2:end]
        parts=split(arg,'=';limit=2)
        length(parts)==2 || error("expected name=value: $arg")
        key=Symbol(parts[1])
        haskey(options,key) && error("duplicate option: $key")
        options[key]=key in integer_keys ? parse(Int,parts[2]) :
            key in real_keys ? parse(Float64,parts[2]) :
            key==:plane ? Symbol(parts[2]) : error("unknown option: $key")
    end
    output=abspath(args[1])
    ispath(output) && error("output already exists: $output")
    mkpath(dirname(output))
    temporary,io=mktemp(dirname(output))
    try
        bake(io;options...)
        close(io)
        mv(temporary,output)
    finally
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
    end
    println("wrote $output")
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && main()
