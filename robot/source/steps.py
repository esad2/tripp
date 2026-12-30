# Same search on the old and new layout, rewarding steps by every foot.
import mujoco, numpy as np, time, sys, multiprocessing as mp
path,names=sys.argv[1],sys.argv[2].split(",")
m=mujoco.MjModel.from_xml_path(path); bid=m.body("Body").id
I=[m.actuator(f"{g}_{j}").id for g in names for j in("hip_yaw","hip_pitch","knee")]; FEET=[m.geom("foot_"+g).id for g in names]
def ctrl(p,t):  # each leg: own phase; the two paired legs share amplitudes, mirrored yaw
    w=2*np.pi*(1.0+1.5/(1+np.exp(-p[0])))*t; c=np.zeros(9)
    for k,(ph,a) in enumerate(((0,1),(p[1],1),(p[2],9))):
        q=p[a+2 if a==1 else a:]; q=p[3:9] if k<2 else p[9:15]; o=p[15:18] if k<2 else p[18:21]; s=-1 if k==1 else 1
        for j in range(3): c[3*k+j]=(s if j==0 else 1)*(.25*q[2*j]*np.sin(w+ph+q[2*j+1])+.1*o[j])
    return c*min(t,1)
def roll(p,T=6,full=False):
    d=mujoco.MjData(m); h=[]
    for i in range(int(T/.002)):
        if i%10==0:
            d.ctrl[I]=ctrl(p,i*.002); h.append([d.geom_xpos[f][2]-.012 for f in FEET])
        mujoco.mj_step(m,d)
        if d.xmat[bid][8]<.75: return (-1+i*.002/T,None)
    h=np.array(h[60:]); air=(h>.008).mean(0); yaw=np.arctan2(d.xmat[bid][3],d.xmat[bid][0])
    sc=min(d.qpos[0],2.0)-abs(d.qpos[1])*.5-.2*abs(yaw)+6*min(air.min(),.2)
    return (sc,(d.qpos[0],air,h.max(0)*1000)) 
def score(p): return roll(p)[0]
if __name__=="__main__":
    best=(-9,None)
    for seed in(0,1):
        rng=np.random.default_rng(seed); mu=np.zeros(21); sd=np.ones(21)*1.3; t0=time.time()
        with mp.Pool(2) as pool:
            while time.time()-t0<80:
                X=mu+sd*rng.standard_normal((64,21)); s=np.array(pool.map(score,X)); e=X[np.argsort(-s)[:10]]
                if s.max()>best[0]: best=(s.max(),X[s.argmax()])
                mu=.3*mu+.7*e.mean(0); sd=np.maximum(.3*sd+.7*e.std(0),.06)
    s,(x,air,hi)=roll(best[1]); print(names,"score %.2f forward %.2f m in 6 s"%(s,x),"time in air",dict(zip(names,air.round(2))),"max lift mm",dict(zip(names,hi.round())))
