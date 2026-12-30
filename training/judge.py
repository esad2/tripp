"""Measures a walking brain: speed, foot lift, slip, torque. python judge.py BRAIN.npz"""
import sys
import numpy as np
from robot import Robot
F=("BL","BR","F")
def judge(path):
    b=Robot(path); m,d=b.model,b.data
    g=[m.geom(f"foot_{f}").id for f in F]; r=m.geom_size[g[0],0]
    tot=0
    for name,s in [("stand",[0,0,0]),("fwd",[1,0,0]),("half",[.5,0,0]),("back",[-1,0,0]),("left",[0,1,0]),("right",[0,-1,0]),("turn",[0,0,1]),("fwd+turn",[.7,0,.7])]:
        b.reset(); c=np.array(s)*b.max_command; V=[];Z=[];T=[];S=[];P=[];up=1
        for i in range(int(6/b.dt)):
            b.step(c); up=min(up,b.upright)
            if i<100: continue
            V.append([*d.sensor("local_linvel").data[:2],d.sensor("gyro").data[2]])
            Z.append(d.geom_xpos[g,2]-r); T.append(d.actuator_force[:9].copy()); P.append(d.geom_xpos[g,:2].copy())
        Z,T,P=map(np.array,(Z,T,P)); sp=np.linalg.norm(np.diff(P,axis=0),axis=-1)/b.dt
        on=Z[1:]<.002
        slip=[(sp[:,k][on[:,k]].mean() if on[:,k].any() else 0) for k in range(3)]
        steps=[int(((Z[1:,k]>.005)&(Z[:-1,k]<=.005)).sum()) for k in range(3)]
        print(f"{name:9} ask {np.round(c,2)} got {np.round(np.mean(V,0),2)} up {up:.2f} lift_mm {np.round(Z.max(0)*1000).astype(int)} steps/4s {steps} air% {np.round((~on).mean(0)*100).astype(int)} slip {np.round(slip,2)} rmsT {np.sqrt((T**2).mean(0)).max():.2f} over% {(abs(T)>.98).mean()*100:.0f} sat% {(abs(T)>2.9).mean()*100:.1f}")
judge(sys.argv[1])
