import solidcraft as sc, json, os, sys
OUT=os.path.abspath(os.environ.get("OUT","out")); d=sc.headless(f"{OUT}/tripod.sc"); C=d.cmd
meta=json.load(open(f"{OUT}/meta.json"))
for p in("urdf/meshes","vis"): os.makedirs(f"{OUT}/{p}",exist_ok=True)
if sys.argv[1]=="a":
    r=C.file.export(path=f"{OUT}/urdf/tripod.urdf",chord=0.1,mesh_prefix="meshes/",place_meshes=True); print("warnings",r.get("warnings"))
    C.file.export(path=f"{OUT}/tripod.step")
else:
    for b in meta["info"]: C.file.export(path=f"{OUT}/vis/{b.replace(' ','_')}.stl",bodies=[b],chord=0.1)
