"""How each early brain behaves. early.py KIND FILE..."""
import sys,shutil,os,tempfile; sys.path.insert(0,'/tmp/r/x')
import numpy as np, robot as R, mujoco
def load(kind,f):
    t=tempfile.mkdtemp(); shutil.copy('/tmp/r/x/tripod_brain.npz',t)
    shutil.copy(f,t+{'walk':'/tripod_brain.npz','getup':'/tripod_getup.npz','dance':'/tripod_dance.npz'}[kind]); r=R.Robot(t+'/tripod_brain.npz'); shutil.rmtree(t); return r
def heap(r,seed):
    g=np.random.default_rng(seed); r.reset(); d=r.data; q=g.normal(size=4); d.qpos[3:7]=q/np.linalg.norm(q); d.qpos[2]=.25
    d.ctrl[:]=g.uniform(*r.model.actuator_ctrlrange.T)*.5
    for _ in range(300): mujoco.mj_step(r.model,d)
def noisy(r,kind,std,seed):
    g=np.random.default_rng(seed); b=r.skills[kind] if kind!='walk' else r.walk
    def think(obs):
        x=np.clip((obs-b.mean)/b.std,-10,10)
        for w,c in b.layers[:-1]: x=x@w+c; x=x/(1+np.exp(-x))
        w,c=b.layers[-1]; return np.tanh((x@w+c)[:b.num_actions]+std*g.normal(size=b.num_actions))
    b.think=think
STD=dict(walk={0:.5,344:.48,540:.47,884:.46,1474:.42,2506:.37},getup={},dance={0:.2,344:.2,540:.19,884:.18,1474:.17,2506:.14})
if __name__=='__main__':
    k=sys.argv[1]
    for f in sys.argv[2:]:
        r=load(k,f); out=[]; n=int(f.split('_')[-1][:-5]); std=0 if '-q' in os.environ.get('Q','') else STD[k].get(n,.6)
        for s in range(8):
            noisy(r,k,std,s)
            if k=='getup': heap(r,s); r.use(k)
            else: r.reset(); 
            if k=='walk': r.data.qvel[:2]=np.random.default_rng(s).uniform(-.15,.15,2)
            if k=='dance': r.use(k); r.data.qvel[:2]=np.random.default_rng(s).uniform(-.1,.1,2)
            lo=1; fell=None
            for i in range(300 if k!='dance' else 700):
                r.step(np.array([.35,0,0])); lo=min(lo,r.upright)
                if fell is None and r.upright<.5: fell=round(i*r.dt,1)
                if k=='dance' and r.brain.finished: break
            out.append((round(float(lo),2),fell,round(float(r.upright),2),round(float(r.data.qpos[0]),2)))
        print(f.split('/')[-1],out,flush=True)
