"""Obstacle runs with Tripp's full look. obs.py test"""
import sys,os,shutil,tempfile,time; sys.path[:0]=['/tmp/r/x','/tmp/r/ob']
import mujoco,numpy as np,robot as R,clutter
from course import COURSES,across
def lay(things):
    def f(spec):
        for i,(kind,x,y,yaw,a,b,h) in enumerate(things):
            g=spec.worldbody.add_geom(name=f'thing{i}',type=mujoco.mjtGeom.mjGEOM_BOX,size=[a,b,h/2],pos=[x,y,h/2],quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
            g.rgba=[.937,.90,.847,1] if kind==clutter.CABLE else ([.68,.25,.27,1] if h<=.0101 else [.42,.35,.28,1])
            g.contype,g.conaffinity,g.priority,g.condim=1,0,1,3; g.friction[0]=.8
    return f
def load(brain,things,scenery=None):
    t=tempfile.mkdtemp(); shutil.copy(brain,t+'/tripod_brain.npz')
    r=R.Robot(t+'/tripod_brain.npz',scenery=lambda s:(lay(things)(s),scenery and scenery(s))); shutil.rmtree(t); return r
def start(r,seed):
    r.reset(); g=np.random.default_rng(seed); r.data.qpos[7:16]+=g.uniform(-.05,.05,9); r.data.qpos[1]+=g.uniform(-.05,.05)
def ahead(r):
    M=r.data.xmat[r.body]; return np.array([.35,0,np.clip(-2*np.arctan2(M[3],M[0]),-.5,.5)])
SHOW=across(.008,clutter.CABLE)+[(0,.70,0,0,.2,.35,.008)]+[(clutter.CABLE,1.15,0,np.pi/2+.35,.5,.004,.008)]+[(0,1.45,.0,.3,.03,.3,.008)]
if __name__=='__main__':
    part=int(sys.argv[1]); jobs=[(b,n,c) for b in ('x/tripod_brain.npz','ob/tripod_brain.npz') for n,c in list(COURSES.items())+[('show',SHOW)]]+[(f'ob/early/climb_000{k}M.npz','show',SHOW) for k in('0.3','0.5','0.9','1.5','2.6','8.0')]
    for b,n,c in jobs[part::4]:
        r=load(b,c); D=[];F=[]
        for s in range(8):
            start(r,s); fell=None
            for i in range(400 if n!='show' else 700):
                r.step(ahead(r))
                if r.upright<.5: fell=round(i*.02,1); break
            D.append(r.data.qpos[0]); F.append(fell)
        print(b.split('/')[0]+'/'+b.split('/')[-1],n,round(float(np.mean(D)),2),'m',[round(float(q),2) for q in D] if n=='show' else '','falls',sum(f is not None for f in F),F if n=='show' else '',flush=True)
