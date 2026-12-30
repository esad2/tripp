import mujoco, numpy as np, time, multiprocessing as mp
m=mujoco.MjModel.from_xml_path("v112/robot/scene.xml")
J=["BL_hip_yaw","BL_hip_pitch","BL_knee","BR_hip_yaw","BR_hip_pitch","BR_knee","F_hip_yaw","F_hip_pitch","F_knee"]
I=[m.actuator(j).id for j in J]; FEET=[m.geom("foot_"+g).id for g in("BL","BR","F")]; bid=m.body("Body").id
# params: freq; front amp/phase x3 (yaw mirrored); back pitch,knee amp/phase; offsets
def ctrl(p,t):
    w=2*np.pi*(1.2+1.6/(1+np.exp(-p[0])))*t; k=min(t,1); c=np.zeros(9)
    for s,o in((1,0),(-1,3)):
        ph=w+(0 if s>0 else p[17])
        c[o]=s*(.2*p[1]*np.sin(ph+p[2])+.1*p[11]); c[o+1]=.2*p[3]*np.sin(ph+p[4])+.1*p[12]; c[o+2]=.2*p[5]*np.sin(ph+p[6])+.1*p[13]
    c[6]=.2*p[16]*np.sin(w); c[7]=.2*p[7]*np.sin(w+p[8])+.1*p[14]; c[8]=.2*p[9]*np.sin(w+p[10])+.1*p[15]
    return c*k
def roll(p,T=5,cb=None):
    d=mujoco.MjData(m); mn=1
    for i in range(int(T/.002)):
        if i%10==0: d.ctrl[I]=ctrl(p,i*.002)
        mujoco.mj_step(m,d)
        if cb: cb(d)
        u=d.xmat[bid][8]; mn=min(mn,u)
        if u<.75: return -1+i*.002/T*.5+d.qpos[0]*.2
    yaw=np.arctan2(d.xmat[bid][3],d.xmat[bid][0])
    return d.qpos[0]-abs(d.qpos[1])*.5-.2*abs(yaw)-.3*(1-mn)
if __name__=="__main__":
    rng=np.random.default_rng(0); mu=np.zeros(18); sd=np.ones(18)*1.2; t0=time.time(); best=(-9,None)
    with mp.Pool(4) as pool:
        g=0
        while time.time()-t0<55:
            X=mu+sd*rng.standard_normal((64,18)); s=np.array(pool.map(roll,X)); e=X[np.argsort(-s)[:10]]
            if s.max()>best[0]: best=(s.max(),X[s.argmax()])
            mu=.3*mu+.7*e.mean(0); sd=np.maximum(.3*sd+.7*e.std(0),.05); g+=1
            if g%8==0: print(g,round(s.max(),3),round(s.mean(),3),flush=True)
    np.save("gait.npy",best[1]); h=[]
    roll(best[1],10,lambda d:h.append([d.geom_xpos[f][2]-.012 for f in FEET]+[d.xmat[bid][8],d.qpos[0],d.qpos[1],abs(d.actuator_force).max()]))
    h=np.array(h); print("best",best[0],"10s: x,y",h[-1,4:6],"min up",h[:,3].min(),"max foot lift mm",h[500:,:3].max(0)*1000,"fraction lifted>2mm",(h[500:,:3]>.002).mean(0),"torque p95",np.percentile(h[:,6],95))
