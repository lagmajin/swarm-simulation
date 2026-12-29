using Test
using LinearAlgebra
include(joinpath(@__DIR__,"..","julia","motion_bake.jl"))
using .MotionBake

render(;kw...)=begin
    io=IOBuffer()
    bake(io;n=4,frames=3,noise=0.0,kw...)
    String(take!(io))
end

@testset "Motion graphics point bake" begin
    xy=render(seed=17,fps=25.0)
    @test xy==render(seed=17,fps=25.0)
    rows=[parse.(Float64,split(line,',')) for line in split(chomp(xy),'\n')[2:end]]
    @test length(rows)==12
    @test [r[3] for r in rows]==repeat(collect(1:4),3)
    @test [r[2] for r in rows]==repeat([0.0,0.04,0.08];inner=4)
    @test all(r->0<=r[4]<100 && 0<=r[5]<100 && r[6]==0,rows)
    @test all(r->sum(abs2,r[7:9])≈1,rows)
    xz=[parse.(Float64,split(line,',')) for line in
        split(chomp(render(seed=17,fps=25.0,plane=:xz,scale=2.0,offset=7.0)),'\n')[2:end]]
    @test all(i->xz[i][4:6]≈[2rows[i][4],7.0,2rows[i][5]],eachindex(rows))
    @test all(i->xz[i][7:9]≈rows[i][[7,9,8]],eachindex(rows))
    # Zero angular noise keeps speed constant; periodic displacement matches dt.
    for id in 1:4
        displacement=mod.(rows[id+4][4:5].-rows[id][4:5].+50,100).-50
        @test displacement≈(10/25).*rows[id+4][7:8]
    end
    @test_throws ArgumentError render(plane=:invalid)
    @test_throws ArgumentError render(fps=0)
    @test_throws ArgumentError render(substeps=0)
    @test xy==render(seed=17,fps=25.0,target_x=10.0,target_y=20.0,turn_rate=0.0)
    directed=render(seed=17,target_x=50.0,target_y=50.0,turn_rate=2.0)
    @test directed==render(seed=17,target_x=50.0,target_y=50.0,turn_rate=2.0)
    @test directed!=render(seed=17)
    @test_throws ArgumentError render(target_x=10.0)
    @test_throws ArgumentError render(turn_rate=1.0)
    @test_throws ArgumentError render(target_x=10.0,target_y=20.0,turn_rate=-1.0)
    region_kw=(region_xmin=40.0,region_xmax=60.0,region_ymin=40.0,region_ymax=60.0,region_turn_rate=2.0)
    @test render(;seed=17,region_kw...)==render(;seed=17,region_kw...)
    @test render(;seed=17,region_kw...)!=render(seed=17)
    clamped=[parse.(Float64,split(line,',')) for line in
        split(chomp(render(seed=17,region_xmin=40.0,region_xmax=60.0,
        region_ymin=40.0,region_ymax=60.0)),'\n')[2:end]]
    @test all(r->r[1]<1 || (40<=r[4]<=60 && 40<=r[5]<=60),clamped)
    @test_throws ArgumentError render(region_xmin=40.0)
    @test_throws ArgumentError render(region_turn_rate=1.0)
    @test_throws ArgumentError render(;region_kw...,region_xmax=140.0)
    flow_kw=(flow_x=50.0,flow_y=50.0,flow_turn_rate=2.0,flow_radius=30.0)
    @test render(;seed=17,flow_kw...)==render(;seed=17,flow_kw...)
    @test render(;seed=17,flow_kw...)!=render(seed=17)
    @test_throws ArgumentError render(flow_x=50.0)
    @test_throws ArgumentError render(flow_turn_rate=1.0)
    @test_throws ArgumentError render(;flow_kw...,flow_radius=0.0)
    obstacle_kw=(obstacle_x=50.0,obstacle_y=50.0,obstacle_radius=10.0,
                 obstacle_margin=5.0,obstacle_turn_rate=2.0)
    @test render(;seed=17,obstacle_kw...)==render(;seed=17,obstacle_kw...)
    @test_throws ArgumentError render(obstacle_x=50.0)
    @test_throws ArgumentError render(obstacle_radius=10.0)
    @test_throws ArgumentError render(;obstacle_kw...,obstacle_radius=0.0)
    waypoint_kw=(waypoints=[(50.0,50.0),(60.0,50.0)],waypoint_turn_rate=2.0,
                 waypoint_radius=6.0,waypoint_loop=true)
    @test render(;seed=17,waypoint_kw...)==render(;seed=17,waypoint_kw...)
    @test render(;seed=17,waypoint_kw...)!=render(seed=17)
    waypoint_radii_kw=(waypoints=[(50.0,50.0),(60.0,50.0)],
                       waypoint_turn_rate=2.0,waypoint_radii=[6.0,2.0])
    @test render(;seed=17,waypoint_radii_kw...)==render(;seed=17,waypoint_radii_kw...)
    waypoint_speeds_kw=(waypoints=[(50.0,50.0),(60.0,50.0)],
                        waypoint_turn_rate=2.0,waypoint_speeds=[3.0,7.0])
    @test render(;seed=17,waypoint_speeds_kw...)==render(;seed=17,waypoint_speeds_kw...)
    @test render(;seed=17,waypoint_speeds_kw...)!=render(seed=17)
    waypoint_dwells_kw=(waypoints=[(50.0,50.0),(60.0,50.0)],
                        waypoint_turn_rate=2.0,waypoint_dwells=[0.2,0.0])
    @test render(;seed=17,waypoint_dwells_kw...)==render(;seed=17,waypoint_dwells_kw...)
    waypoint_transition_kw=(waypoints=[(50.0,50.0),(60.0,50.0)],
        waypoint_turn_rate=2.0,waypoint_speeds=[3.0,7.0],
        waypoint_transition_distance=10.0,waypoint_easing=:smootherstep)
    @test render(;seed=17,waypoint_transition_kw...)==
          render(;seed=17,waypoint_transition_kw...)
    @test MotionBake.VicsekModel._waypoint_ease(0.25,:linear)==0.25
    @test MotionBake.VicsekModel._waypoint_ease(0.25,:smoothstep)≈0.15625
    @test MotionBake.VicsekModel._waypoint_ease(0.25,:smootherstep)≈0.103515625
    @test_throws ArgumentError render(waypoint_turn_rate=1.0)
    @test_throws ArgumentError render(;waypoint_kw...,waypoint_radius=0.0)
    @test_throws ArgumentError render(;waypoint_kw...,waypoint_loop=1)
    @test_throws ArgumentError render(;waypoint_radii_kw...,waypoint_radii=[6.0])
    @test_throws ArgumentError render(;waypoint_radii_kw...,waypoint_radii=[6.0,0.0])
    @test_throws ArgumentError render(;waypoint_radii_kw...,waypoint_radii=2.0)
    @test_throws ArgumentError render(;waypoint_speeds_kw...,waypoint_speeds=[3.0])
    @test_throws ArgumentError render(;waypoint_speeds_kw...,waypoint_speeds=[3.0,0.0])
    @test_throws ArgumentError render(;waypoint_speeds_kw...,waypoint_speeds=(3.0,true))
    @test_throws ArgumentError render(waypoint_speeds=[3.0,7.0])
    @test_throws ArgumentError render(;waypoint_dwells_kw...,waypoint_dwells=[0.2])
    @test_throws ArgumentError render(;waypoint_dwells_kw...,waypoint_dwells=[0.2,-0.1])
    @test_throws ArgumentError render(waypoint_dwells=[0.2,0.0])
    @test_throws ArgumentError render(;waypoint_transition_kw...,
        waypoint_transition_distance=-1.0)
    @test_throws ArgumentError render(;waypoint_transition_kw...,waypoint_easing=:cubic)
    @test_throws ArgumentError render(waypoint_transition_distance=1.0)
end

@testset "Resumable 2D/3D bake chunks" begin
    options=(n=4,fps=24.0,substeps=2,seed=731,noise=0.35,
             waypoints=[(25.0,25.0),(70.0,70.0)],
             waypoint_turn_rate=1.7,waypoint_radius=90.0,
             waypoint_dwells=[0.12,0.08],waypoint_loop=true)

    full_io=IOBuffer()
    bake(full_io;options...,frames=7)
    full=String(take!(full_io))

    first_io=IOBuffer()
    state=bake(first_io;options...,frames=2,advance_after_last=true,return_state=true)
    second_io=IOBuffer()
    state=bake(second_io;options...,frames=3,frame_start=2,state,
               include_header=false,advance_after_last=true,return_state=true)
    third_io=IOBuffer()
    bake(third_io;options...,frames=2,frame_start=5,state,
         include_header=false,return_state=true)
    @test String(take!(first_io))*String(take!(second_io))*String(take!(third_io))==full
    @test state.steps==options.substeps*(7-1)
    @test_throws ArgumentError bake(IOBuffer();options...,frames=1,frame_start=1)
    @test_throws ArgumentError bake(IOBuffer();options...,frames=1,frame_start=5,state)

    full3_io=IOBuffer()
    bake3d(full3_io;n=4,frames=7,fps=24.0,substeps=2,seed=731,noise=0.35,
           waypoints=[(25.0,25.0,25.0),(70.0,70.0,70.0)],
           waypoint_turn_rate=1.7,waypoint_radius=90.0,
           waypoint_dwells=[0.12,0.08],waypoint_loop=true)
    full3=String(take!(full3_io))
    options3=(n=4,fps=24.0,substeps=2,seed=731,noise=0.35,
              waypoints=[(25.0,25.0,25.0),(70.0,70.0,70.0)],
              waypoint_turn_rate=1.7,waypoint_radius=90.0,
              waypoint_dwells=[0.12,0.08],waypoint_loop=true)
    first3_io=IOBuffer()
    state3=bake3d(first3_io;options3...,frames=2,advance_after_last=true,
                  return_state=true)
    second3_io=IOBuffer()
    state3=bake3d(second3_io;options3...,frames=3,frame_start=2,state=state3,
                  include_header=false,advance_after_last=true,return_state=true)
    third3_io=IOBuffer()
    bake3d(third3_io;options3...,frames=2,frame_start=5,state=state3,
           include_header=false)
    @test String(take!(first3_io))*String(take!(second3_io))*String(take!(third3_io))==full3
end

@testset "True 3D point bake" begin
    render3d(;kw...)=begin
        io=IOBuffer()
        bake3d(io;n=5,frames=3,noise=0.0,kw...)
        String(take!(io))
    end
    out=render3d(seed=23,fps=25.0,depth=80.0)
    @test out==render3d(seed=23,fps=25.0,depth=80.0)
    rows=[parse.(Float64,split(line,',')) for line in split(chomp(out),'\n')[2:end]]
    @test length(rows)==15
    @test [r[3] for r in rows]==repeat(collect(1:5),3)
    @test all(r->0<=r[4]<100 && 0<=r[5]<100 && 0<=r[6]<80,rows)
    @test all(r->sum(abs2,r[7:9])≈1,rows)
    for id in 1:5
        displacement=[mod(rows[id+5][axis]-rows[id][axis]+50,100)-50 for axis in 4:5]
        push!(displacement,mod(rows[id+5][6]-rows[id][6]+40,80)-40)
        @test displacement≈(10/25).*rows[id+5][7:9]
    end
    @test_throws ArgumentError render3d(depth=0.0)
    @test_throws ArgumentError render3d(scale=0.0)

    model=MotionBake.Model3D
    sim=model.Vicsek3DSim(model.Vicsek3DParams(n=2,width=20.0,height=20.0,
        depth=20.0,noise=0.0,speed=1.0,dt=0.25,radius=100.0);seed=3)
    sim.directions .= [1.0 0.0 0.0; 0.0 1.0 0.0]
    sim.positions .= [10.0 10.0 10.0; 10.0 10.0 10.0]
    model.step!(sim)
    expected=normalize!([1.0,1.0,0.0])
    @test sim.directions[1,:]≈expected
    @test sim.directions[2,:]≈expected

    steer=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=1.0,dt=0.1,radius=1.0);seed=1)
    steer.positions[1,:]=[50.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    model.step!(steer;target=(50.0,60.0,50.0),turn_rate=1.0)
    @test steer.directions[1,:]≈[cos(0.1),sin(0.1),0.0]

    steer.directions[1,:]=[1.0,0.0,0.0]
    steer.positions[1,:]=[99.0,50.0,50.0]
    model.step!(steer;target=(1.0,50.0,50.0),turn_rate=100.0)
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12
    @test_throws ArgumentError model.step!(steer;turn_rate=1.0)

    steer.positions[1,:]=[50.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    model.step!(steer;region=((40.0,60.0),(40.0,60.0),(40.0,60.0)),region_turn_rate=100.0)
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12

    steer.positions[1,:]=[50.0,40.0,50.0]
    steer.directions[1,:]=[0.0,1.0,0.0]
    model.step!(steer;region=((60.0,80.0),(40.0,60.0),(40.0,60.0)),region_turn_rate=100.0)
    @test steer.directions[1,:]≈normalize!([20.0,10.0,0.0])
    @test steer.positions[1,1]==60.0
    @test_throws ArgumentError model.step!(steer;region_turn_rate=1.0)
    @test_throws ArgumentError model.step!(steer;
        region=((40.0,140.0),(40.0,60.0),(40.0,60.0)),region_turn_rate=1.0)

    steer.positions[1,:]=[60.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    model.step!(steer;flow_center=(50.0,50.0,50.0),flow_turn_rate=100.0,flow_radius=20.0)
    @test steer.directions[1,:]≈[0.0,1.0,0.0] atol=1e-12

    steer.directions[1,:]=[1.0,0.0,0.0]
    model.step!(steer;flow_center=(50.0,50.0,50.0),flow_turn_rate=100.0,flow_radius=5.0)
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12

    steer.positions[1,:]=[55.0,50.0,50.0]
    steer.directions[1,:]=[-1.0,0.0,0.0]
    model.step!(steer;obstacle=(50.0,50.0,50.0),obstacle_radius=10.0,
        obstacle_margin=5.0,obstacle_turn_rate=100.0)
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12
    @test steer.positions[1,:]≈[60.0,50.0,50.0]
    @test_throws ArgumentError model.step!(steer;obstacle=(50.0,50.0,50.0))

    steer.positions[1,:]=[75.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    model.step!(steer;obstacles=[(50.0,50.0,50.0),(80.0,50.0,50.0)],
        obstacle_radii=[10.0,10.0],obstacle_turn_rate=0.0)
    @test steer.positions[1,:]≈[70.0,50.0,50.0]

    steer.positions[1,:]=[50.0,50.0,50.0]
    steer.directions[1,:]=[0.0,0.0,1.0]
    steer.waypoint_index[1]=1
    model.step!(steer;waypoints=[(50.0,50.0,55.0),(60.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=6.0)
    @test steer.waypoint_index[1]==2
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12
    steer.positions[1,:]=[50.0,50.0,50.0]
    steer.directions[1,:]=[0.0,0.0,1.0]
    steer.waypoint_index[1]=1
    model.step!(steer;waypoints=[(50.0,50.0,55.0),(60.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_radii=[6.0,1.0])
    @test steer.waypoint_index[1]==2
    steer.positions[1,:]=[60.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    steer.waypoint_index[1]=2
    model.step!(steer;waypoints=[(50.0,50.0,50.0),(60.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_loop=true)
    @test steer.waypoint_index[1]==1
    @test steer.directions[1,:]≈[-1.0,0.0,0.0] atol=1e-12
    steer.positions[1,:]=[60.0,50.0,50.0]
    steer.directions[1,:]=[1.0,0.0,0.0]
    steer.waypoint_index[1]=2
    model.step!(steer;waypoints=[(50.0,50.0,50.0),(60.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_loop=false)
    @test steer.waypoint_index[1]==2
    @test steer.directions[1,:]≈[1.0,0.0,0.0] atol=1e-12

    crossing=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=100.0,dt=0.1,radius=1.0);seed=4)
    crossing.positions[1,:]=[45.0,50.0,50.0]
    crossing.directions[1,:]=[1.0,0.0,0.0]
    model.step!(crossing;waypoints=[(50.0,50.0,50.0),(80.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0)
    @test crossing.waypoint_index[1]==2
    crossing.positions[1,:]=[98.0,50.0,50.0]
    crossing.directions[1,:]=[1.0,0.0,0.0]
    crossing.waypoint_index[1]=1
    model.step!(crossing;waypoints=[(2.0,50.0,50.0),(40.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0)
    @test crossing.waypoint_index[1]==2

    profile=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=7)
    profile.positions[1,:]=[20.0,50.0,50.0]
    profile.directions[1,:]=[1.0,0.0,0.0]
    route=[(40.0,50.0,50.0),(80.0,50.0,50.0)]
    model.step!(profile;waypoints=route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_speeds=[3.0,7.0])
    @test profile.positions[1,:]≈[20.3,50.0,50.0]
    profile.positions[1,:]=[60.0,50.0,50.0]
    profile.directions[1,:]=[1.0,0.0,0.0]
    profile.waypoint_index[1]=2
    model.step!(profile;waypoints=route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_speeds=[3.0,7.0])
    @test profile.positions[1,:]≈[60.7,50.0,50.0]

    dwell=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=8)
    dwell.positions[1,:]=[20.0,50.0,50.0]
    dwell.directions[1,:]=[1.0,0.0,0.0]
    dwell_route=[(20.0,50.0,50.0),(40.0,50.0,50.0)]
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.waypoint_index[1]==2
    @test dwell.positions[1,:]≈[20.0,50.0,50.0]
    @test dwell.waypoint_dwell_remaining[1]≈0.1
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.positions[1,:]≈[20.0,50.0,50.0]
    @test dwell.waypoint_dwell_remaining[1]==0
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.positions[1,1]≈20.2

    terminal=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=9)
    terminal.positions[1,:]=[30.0,30.0,30.0]
    for _ in 1:4
        model.step!(terminal;waypoints=[(30.0,30.0,30.0)],
            waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_dwells=[0.2])
    end
    @test terminal.waypoint_finished[1]
    @test terminal.positions[1,:]≈[30.0,30.0,30.0]

    crossing_dwell=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=100.0,dt=0.1,radius=1.0);seed=13)
    crossing_dwell.positions[1,:]=[45.0,50.0,50.0]
    crossing_dwell.directions[1,:]=[1.0,0.0,0.0]
    model.step!(crossing_dwell;waypoints=[(50.0,50.0,50.0),(80.0,50.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test crossing_dwell.waypoint_index[1]==2
    @test crossing_dwell.positions[1,:]≈[49.0,50.0,50.0]
    @test crossing_dwell.waypoint_dwell_remaining[1]≈0.14

    eased3d=model.Vicsek3DSim(model.Vicsek3DParams(n=1,width=100.0,height=100.0,
        depth=100.0,noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=15)
    eased3d.positions[1,:]=[49.0,50.0,50.0]
    eased3d.directions[1,:]=[1.0,0.0,0.0]
    smooth_progress=0.55^2*(3-2*0.55)
    speed3d=2.0+(6.0-2.0)*smooth_progress
    heading3d=[cos(0.125π*smooth_progress),sin(0.125π*smooth_progress),0.0]
    model.step!(eased3d;waypoints=[(50.0,50.0,50.0),(50.0,60.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=0.1,waypoint_speeds=[2.0,6.0],
        waypoint_transition_distance=2.0,waypoint_easing=:smoothstep)
    @test eased3d.directions[1,:]≈heading3d
    @test eased3d.positions[1,:]≈[49.0,50.0,50.0].+0.1speed3d.*heading3d
    opposite3d=model._blend_waypoint_direction([1.0,0.0,0.0],[-1.0,0.0,0.0],0.5)
    @test all(isfinite,opposite3d)
    @test hypot(opposite3d...)≈1.0
end

@testset "Target steering geometry" begin
    model=MotionBake.VicsekModel
    sim=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1);seed=1)
    sim.positions[1,:]=[50.0,50.0]
    sim.angles[1]=0.0
    model.step!(sim;target=(50.0,60.0),turn_rate=1.0)
    @test sim.angles[1]≈0.1
    @test sim.positions[1,:]≈[50+0.2cos(0.1),50+0.2sin(0.1)]
    sim.positions[1,:]=[99.0,50.0]
    sim.angles[1]=π/2
    model.step!(sim;target=(1.0,50.0),turn_rate=20.0)
    @test sim.angles[1]≈0.0 atol=1e-12
    @test sim.positions[1,:]≈[99.2,50.0]

    sim.positions[1,:]=[50.0,50.0]
    sim.angles[1]=0.0
    model.step!(sim;region=((40.0,60.0),(40.0,60.0)),region_turn_rate=100.0)
    @test sim.angles[1]≈0.0 atol=1e-12

    sim.positions[1,:]=[30.0,50.0]
    sim.angles[1]=π/2
    model.step!(sim;region=((40.0,60.0),(40.0,60.0)),region_turn_rate=1.0)
    @test sim.angles[1]≈π/2-0.1
    @test sim.positions[1,1]==40.0
    @test_throws ArgumentError model.step!(sim;region_turn_rate=1.0)

    sim.positions[1,:]=[60.0,50.0]
    sim.angles[1]=0.0
    model.step!(sim;flow_center=(50.0,50.0),flow_turn_rate=100.0,flow_radius=20.0)
    @test sim.angles[1]≈π/2 atol=1e-12

    sim.positions[1,:]=[90.0,50.0]
    sim.angles[1]=0.0
    model.step!(sim;flow_center=(50.0,50.0),flow_turn_rate=100.0,flow_radius=20.0)
    @test sim.angles[1]≈0.0 atol=1e-12
    @test_throws ArgumentError model.step!(sim;flow_turn_rate=1.0)

    sim.positions[1,:]=[55.0,50.0]
    sim.angles[1]=π
    model.step!(sim;obstacle=(50.0,50.0),obstacle_radius=10.0,
        obstacle_margin=5.0,obstacle_turn_rate=100.0)
    @test sim.angles[1]≈0.0 atol=1e-12
    @test sim.positions[1,:]≈[60.0,50.0]

    sim.positions[1,:]=[70.0,50.0]
    sim.angles[1]=π
    model.step!(sim;obstacle=(50.0,50.0),obstacle_radius=10.0,
        obstacle_margin=5.0,obstacle_turn_rate=100.0)
    @test sim.angles[1]≈π atol=1e-12

    sim.positions[1,:]=[75.0,50.0]
    sim.angles[1]=0.0
    model.step!(sim;obstacles=[(50.0,50.0),(80.0,50.0)],obstacle_radii=[10.0,10.0],
        obstacle_turn_rate=0.0)
    @test sim.positions[1,:]≈[70.0,50.0]
    @test_throws ArgumentError model.step!(sim;
        obstacles=[(50.0,50.0)],obstacle_radii=[10.0,5.0])
    @test_throws ArgumentError model.step!(sim;
        obstacle=(50.0,50.0),obstacle_radius=10.0,
        obstacles=[(50.0,50.0)],obstacle_radii=[10.0])

    sim.positions[1,:]=[50.0,50.0]
    sim.angles[1]=π/2
    sim.waypoint_index[1]=1
    model.step!(sim;waypoints=[(50.0,55.0),(60.0,50.0)],waypoint_turn_rate=100.0,
        waypoint_radius=6.0)
    @test sim.waypoint_index[1]==2
    @test sim.angles[1]≈0.0 atol=1e-12
    sim.positions[1,:]=[50.0,50.0]
    sim.angles[1]=π/2
    sim.waypoint_index[1]=1
    model.step!(sim;waypoints=[(50.0,55.0),(60.0,50.0)],waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_radii=[6.0,1.0])
    @test sim.waypoint_index[1]==2
    sim.positions[1,:]=[60.0,50.0]
    sim.angles[1]=0.0
    sim.waypoint_index[1]=2
    model.step!(sim;waypoints=[(50.0,50.0),(60.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_loop=true)
    @test sim.waypoint_index[1]==1
    @test abs(abs(sim.angles[1])-π)<1e-12
    sim.positions[1,:]=[60.0,50.0]
    sim.angles[1]=0.0
    sim.waypoint_index[1]=2
    model.step!(sim;waypoints=[(50.0,50.0),(60.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_loop=false)
    @test sim.waypoint_index[1]==2
    @test sim.angles[1]≈0.0 atol=1e-12
    @test_throws ArgumentError model.step!(sim;waypoint_turn_rate=1.0)

    crossing=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=100.0,dt=0.1,radius=1.0);seed=5)
    crossing.positions[1,:]=[45.0,50.0]
    crossing.angles[1]=0.0
    model.step!(crossing;waypoints=[(50.0,50.0),(80.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0)
    @test crossing.waypoint_index[1]==2
    crossing.positions[1,:]=[98.0,50.0]
    crossing.angles[1]=0.0
    crossing.waypoint_index[1]=1
    model.step!(crossing;waypoints=[(2.0,50.0),(40.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0)
    @test crossing.waypoint_index[1]==2

    profile=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=6)
    profile.positions[1,:]=[20.0,20.0]
    profile.angles[1]=0.0
    route=[(40.0,20.0),(80.0,20.0)]
    model.step!(profile;waypoints=route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_speeds=[3.0,7.0])
    @test profile.positions[1,:]≈[20.3,20.0]
    profile.positions[1,:]=[60.0,20.0]
    profile.angles[1]=0.0
    profile.waypoint_index[1]=2
    model.step!(profile;waypoints=route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_speeds=[3.0,7.0])
    @test profile.positions[1,:]≈[60.7,20.0]

    eased=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=16)
    eased.positions[1,:]=[49.0,50.0]
    eased.angles[1]=0.0
    linear_progress=0.55
    smooth_progress_2d=linear_progress^2*(3-2linear_progress)
    speed_linear=2.0+(6.0-2.0)*linear_progress
    heading_linear=[cos(0.125π*linear_progress),-sin(0.125π*linear_progress)]
    model.step!(eased;waypoints=[(50.0,50.0),(50.0,40.0)],
        waypoint_turn_rate=100.0,waypoint_radius=0.1,waypoint_speeds=[2.0,6.0],
        waypoint_transition_distance=2.0,waypoint_easing=:linear)
    @test [cos(eased.angles[1]),sin(eased.angles[1])]≈heading_linear
    @test eased.positions[1,:]≈[49.0,50.0].+0.1speed_linear.*heading_linear

    eased_smooth=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=17)
    eased_smooth.positions[1,:]=[49.0,50.0]
    eased_smooth.angles[1]=0.0
    model.step!(eased_smooth;waypoints=[(50.0,50.0),(50.0,40.0)],
        waypoint_turn_rate=100.0,waypoint_radius=0.1,waypoint_speeds=[2.0,6.0],
        waypoint_transition_distance=2.0,waypoint_easing=:smoothstep)
    @test [cos(eased_smooth.angles[1]),sin(eased_smooth.angles[1])]≈
          [cos(0.125π*smooth_progress_2d),-sin(0.125π*smooth_progress_2d)]
    @test eased_smooth.positions[1,1]≈49.0+0.1*(2.0+4.0*smooth_progress_2d)*
          cos(eased_smooth.angles[1])
    opposite2d=model._blend_waypoint_direction([1.0,0.0],[-1.0,0.0],0.5)
    @test opposite2d≈[0.0,-1.0] atol=1e-12

    dwell=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=10)
    dwell.positions[1,:]=[20.0,20.0]
    dwell.angles[1]=0.0
    dwell_route=[(20.0,20.0),(40.0,20.0)]
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.waypoint_index[1]==2
    @test dwell.positions[1,:]≈[20.0,20.0]
    @test dwell.waypoint_dwell_remaining[1]≈0.1
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.positions[1,:]≈[20.0,20.0]
    @test dwell.waypoint_dwell_remaining[1]==0
    model.step!(dwell;waypoints=dwell_route,waypoint_turn_rate=100.0,
        waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test dwell.positions[1,1]≈20.2

    loop_dwell=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=2.0,dt=0.1,radius=1.0);seed=14)
    loop_dwell.positions[1,:]=[30.0,30.0]
    loop_dwell.angles[1]=0.0
    for _ in 1:3
        model.step!(loop_dwell;waypoints=[(30.0,30.0)],waypoint_turn_rate=100.0,
            waypoint_radius=1.0,waypoint_loop=true,waypoint_dwells=[0.2])
    end
    @test loop_dwell.waypoint_index[1]==1
    @test loop_dwell.waypoint_dwell_remaining[1]≈0.1
    @test loop_dwell.positions[1,:]≈[30.0,30.0]

    crossing_dwell=model.VicsekSim(model.VicsekParams(n=1,width=100.0,height=100.0,
        noise=0.0,speed=100.0,dt=0.1,radius=1.0);seed=12)
    crossing_dwell.positions[1,:]=[45.0,50.0]
    crossing_dwell.angles[1]=0.0
    model.step!(crossing_dwell;waypoints=[(50.0,50.0),(80.0,50.0)],
        waypoint_turn_rate=100.0,waypoint_radius=1.0,waypoint_dwells=[0.2,0.0])
    @test crossing_dwell.waypoint_index[1]==2
    @test crossing_dwell.positions[1,:]≈[49.0,50.0]
    @test crossing_dwell.waypoint_dwell_remaining[1]≈0.14
end
