# Validate the Blender API adapter's input contract without a Blender installation.
using Test

@testset "Blender bake CSV validation without bpy" begin
    root=normpath(joinpath(@__DIR__,".."))
    python=joinpath(root,".venv","Scripts","python.exe")
    isfile(python) || error("Python runtime required for Blender integration validation: $python")
    code=raw"""
import importlib.util, pathlib, tempfile, math
spec=importlib.util.spec_from_file_location("adapter","scripts/blender_import_motion_bake.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
header="frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z\n"
body="0,0,1,1,2,3,2,0,0\n1,0.04,1,2,3,4,0,0,3\n"
with tempfile.TemporaryDirectory() as temp:
    path=pathlib.Path(temp)/"bake.csv"
    path.write_text(header+body)
    frames,fps=m.load_bake(path)
    assert fps==25 and frames[0]["points"][1][1]==(1,0,0)
    assert frames[1]["points"][1][0]==[2,3,4]
    invalid=[
        header+body+body.splitlines()[-1]+"\n",
        header+body.replace("0.04","0"),
        header+body.replace("1,0.04,1","2,0.04,1"),
        header+body.replace("1,0.04,1","1,0.04,2"),
        header+body.replace("2,0,0","0,0,0"),
        header+body.replace("2,0,0","nan,0,0"),
        header+body.replace("1,2,3","1,,3"),
        header+body.replace("1,2,3","1,2,3,4"),
        header+body.replace("0,0,1","0,0,1.5"),
        header+body.splitlines()[0]+"\n",
        header+body+"2,0.09,1,2,3,4,0,0,1\n",
    ]
    for i,text in enumerate(invalid):
        path.write_text(text)
        try: m.load_bake(path)
        except ValueError: pass
        else: raise AssertionError(f"invalid case {i} accepted")
print("PASS: valid normalization and 11 invalid CSV cases")
"""
    @test success(Cmd(`$python -c $code`;dir=root))
end
