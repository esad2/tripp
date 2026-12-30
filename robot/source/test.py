import os; os.environ["MUJOCO_GL"]="egl"
import mujoco, numpy as np
m=mujoco.MjModel.from_xml_path("v112/robot/scene.xml"); d=mujoco.MjData(m); A=lambda n:m.actuator(n).id
print("nq",m.nq,"nu",m.nu,"mass",m.body_mass.sum()); mujoco.mj_forward(m,d); print("com",d.subtree_com[1]); print("contacts@0",[(m.geom(c.geom1).name,m.geom(c.geom2).name,m.body(m.geom_bodyid[c.geom1]).name,m.body(m.geom_bodyid[c.geom2]).name,round(c.dist,4)) for c in d.contact])
up=lambda:d.body("Body").xmat[8]
def run(T,fn=None,rec=None):
    pk=np.zeros(m.nu); mn=1
    for i in range(int(T/m.opt.timestep)):
        if fn: fn(i*m.opt.timestep)
        mujoco.mj_step(m,d); pk=np.maximum(pk,abs(d.actuator_force)); mn=min(mn,up())
    return pk,mn
pk,mn=run(5); print("stand: z",d.qpos[2],"min up",mn,"steady torque",np.abs(d.actuator_force).max(),"drift",d.qpos[:2])
def squat(t):
    s=.5-.5*np.cos(2*np.pi*t/2)
    for g in("BL","BR","F"): d.ctrl[A(g+"_hip_pitch")]=.45*s; d.ctrl[A(g+"_knee")]=-.55*s
z=[]; pk,mn=run(4,lambda t:(squat(t),z.append(d.qpos[2]))); print("squat z",min(z),max(z),"peak Nm",pk.max(),"up",mn)
def wave(t):
    k=min(t/1,1); d.ctrl[A("L_shoulder")]=2.9*k; d.ctrl[A("L_elbow")]=k*(.7+.5*np.sin(2*np.pi*1.5*t))
pk,mn=run(4,wave); print("wave peak",pk.max(),"up",mn); d.ctrl[:]=0; run(2)
# shove
for F in(2,4,6,8,10):
  for ang in(0,90,180,230):
    mujoco.mj_resetData(m,d); run(1); d.xfrc_applied[1,:2]=F*np.cos(np.radians(ang)),F*np.sin(np.radians(ang)); 
    run(.2); d.xfrc_applied[:]=0; pk,mn=run(3); print("push",F,"N",ang,"ok" if up()>.95 else "FELL",end="; ")
print()
for T in(.1,.15,.2,.3,1):
  for g in("BL","F"):
    mujoco.mj_resetData(m,d); run(1); h=[]
    def lift(t):
        on=t<T; d.ctrl[A(g+"_hip_pitch")]=.5*on; h.append(d.geom("foot_"+g).xpos[2]-.012)
    run(2.5,lift); print("lift",g,T,"s peak foot height mm",round(max(h)*1000),"ok" if up()>.95 else "FELL")
