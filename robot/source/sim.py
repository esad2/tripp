import json, os, shutil, numpy as np, mujoco
OUT=os.path.abspath(os.environ.get("OUT","out")); meta=json.load(open(f"{OUT}/meta.json"))
PK=f"{OUT}/robot"; shutil.rmtree(PK,ignore_errors=True); os.makedirs(PK+"/meshes")
sp=mujoco.MjSpec.from_file(f"{OUT}/urdf/tripod.urdf"); sp.compiler.fusestatic=False
m=sp.compile(); dd=mujoco.MjData(m); mujoco.mj_forward(m,dd)
info,joints=meta["info"],meta["joints"]
anchor={"Body":[0,0,0]}; par={}; ch={}
for nm,a,b,p,z,l in joints: anchor[b]=p; par[b]=(nm,a,z,l); ch.setdefault(a,[]).append(b)
f=lambda x:" ".join(f"{q:.6g}" for q in x)
def rgba(h): return f([int(h[i:i+2],16)/255 for i in(1,3,5)]+[1])
def loc(p,b): return f([(p[i]-anchor[b][i])/1000 for i in range(3)])
def near(a,b,k): return [a[i]+k*(b[i]-a[i]) for i in range(3)]
Kn={b:p for _,_,b,p,_,_ in joints}
FT={g:[146*np.cos(np.radians(a)),146*np.sin(np.radians(a)),12] for g,a in dict(BL=float(os.environ.get("PAIR",115)),BR=-float(os.environ.get("PAIR",115)),F=0).items()}
def col(b):
    o=[]; c='class="col"'
    if b=="Body": o.append(f'<geom {c} type="capsule" size=".074" fromto="0 0 .206 0 0 .230"/>'); o.append(f'<geom {c} type="cylinder" size=".07" fromto="0 0 .132 0 0 .206"/>')
    if b.startswith("Thigh"):
        s="Shin_"+b[6:]; o.append(f'<geom {c} type="capsule" size=".018" fromto="{loc(near(Kn[b],Kn[s],.25),b)} {loc(near(Kn[b],Kn[s],.95),b)}"/>')
    if b.startswith("Shin"):
        g=b[5:]; o.append(f'<geom {c} type="capsule" size=".009" fromto="{loc(near(Kn[b],FT[g],.25),b)} {loc(near(Kn[b],FT[g],.85),b)}"/>')
        o.append(f'<geom name="foot_{g}" class="foot" type="sphere" size=".012" pos="{loc(FT[g],b)}"/>')
    if b.startswith("Upper"): 
        y=anchor["Forearm_"+b[-1]][1]; o.append(f'<geom {c} type="capsule" size=".018" fromto="{loc([0,y,229],b)} {loc([0,y,192],b)}"/>')
    if b.startswith("Forearm"):
        y=anchor[b][1]; o.append(f'<geom {c} type="capsule" size=".014" fromto="{loc([0,y,170],b)} {loc([0,y,148],b)}"/>')
    return o
def body(b,ind):
    I=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b); pa=par.get(b); s="  "*ind
    pos=f([(anchor[b][i]-(anchor[pa[1]][i] if pa else 0))/1000 for i in range(3)])
    q=np.zeros(4); mujoco.mju_mat2Quat(q,dd.ximat[I])
    L=[f'{s}<body name="{b}" pos="{pos}">']
    if pa: L.append(f'{s}  <joint name="{pa[0]}" axis="{f(pa[2])}" range="{f(pa[3])}"/>')
    else: L+= [f'{s}  <freejoint name="root"/>',f'{s}  <site name="imu" pos="0 0 .18"/>',f'{s}  <camera name="track" mode="trackcom" pos=".75 -.5 .32" xyaxes=".55 .83 0 -.2 .13 .97"/>']
    L.append(f'{s}  <inertial pos="{f(dd.xipos[I]-np.array(anchor[b])/1000)}" quat="{f(q)}" mass="{m.body_mass[I]:.6g}" diaginertia="{f(m.body_inertia[I])}"/>')
    for k,(c,h) in info.items():
        if c==b: 
            n=k.replace(" ","_"); L.append(f'{s}  <geom class="vis" mesh="{n}" rgba="{rgba(h)}" pos="{loc([0,0,0],b)}"/>')
    L+=[s+"  "+x for x in col(b)]
    for c in ch.get(b,[]): L+=body(c,ind+1)
    return L+[f"{s}</body>"]
for k in info: shutil.copy(f"{OUT}/vis/{k.replace(' ','_')}.stl",PK+"/meshes/")
ex="".join(f'\n    <exclude body1="Body" body2="Thigh_{g}"/>' for g in FT)+"".join(f'\n    <exclude body1="Body" body2="{b}_{g}"/>' for g in "LR" for b in("Upper_arm",))
xml=f'''<mujoco model="tripod">
  <!-- Three-legged, two-armed robot. Zero pose = the standing pose it was designed in. Motors: 13x Feetech STS3215 (12 V).
       Actuator control = target joint angle in radians. Motor gains, damping, friction and armature are estimates. -->
  <compiler angle="degree" meshdir="meshes" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint type="hinge" damping="0.6" frictionloss="0.05" armature="0.028"/>
    <position kp="20" forcerange="-2.94 2.94" inheritrange="1"/>
    <default class="vis"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="col"><geom group="3" mass="0" friction="0.6"/></default>
    <default class="foot"><geom group="3" mass="0" friction="1 0.02 0.001" condim="4" solref="0.006 1"/></default>
  </default>
  <asset>
{chr(10).join(f'    <mesh name="{k.replace(" ","_")}" file="{k.replace(" ","_")}.stl" scale="0.001 0.001 0.001"/>' for k in info)}
  </asset>
  <worldbody>
{chr(10).join(body("Body",2))}
  </worldbody>
  <contact>{ex}
  </contact>
  <actuator>
{chr(10).join(f'    <position name="{j[0]}" joint="{j[0]}"/>' for j in joints)}
  </actuator>
  <keyframe><key name="home" qpos="0 0 0.001 1 0 0 0 {" ".join(["0"]*13)}" ctrl="{" ".join(["0"]*13)}"/></keyframe>
  <sensor><framequat name="orientation" objtype="site" objname="imu"/><gyro name="gyro" site="imu"/><velocimeter name="velocity" site="imu"/></sensor>
</mujoco>'''
open(PK+"/tripod.xml","w").write(xml)
open(PK+"/scene.xml","w").write('''<mujoco model="tripod scene">
  <include file="tripod.xml"/>
  <statistic center="0 0 .16" extent=".45"/>
  <visual><headlight diffuse=".45 .45 .45" ambient=".35 .35 .35" specular=".1 .1 .1"/><global offwidth="1400" offheight="1000" azimuth="150" elevation="-15"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".93 .95 .98" rgb2=".75 .82 .9" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".80 .84 .88" rgb2=".74 .79 .84" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="10 10" texuniform="true"/>
  </asset>
  <worldbody><light pos=".6 -.6 1.6" dir="-.35 .35 -1" directional="true" castshadow="true"/><geom name="floor" type="plane" size="5 5 .05" material="grid" friction="1"/></worldbody>
</mujoco>''')
