import sys,os; sys.path.insert(0,'/tmp/r/tw')
import mujoco,numpy as np,robot as R,town_world as W
from town_mind import TownMind
from navigator import BEAMS,RANGE
class Run:
    def __init__(s,seed,brain='/tmp/r/tw/tripod_street.npz',extra=None):
        s.r=r=R.Robot('/tmp/r/tw/tripod_brain.npz',scenery=lambda q:(W.furnish(q),extra and extra(q)))
        s.town=W.Town(r.model,r.data,seed); r.reset(-.52,-.52); s.mind=TownMind(r,s.town,brain,seed); s.cmd=np.zeros(3); s.down=None; s.steady=0
        m=r.model; s.mine=set(np.where(m.body_rootid==m.body_rootid[r.body])[0]); s.last={}; s.bumps=[]; s.falls=[]
    def tick(s):
        r=s.r; d=r.data; want=s.mind.think(); s.cmd=want if r.doing!='walk' else s.cmd+(want-s.cmd)*.15
        r.step(s.cmd); now=d.time
        if r.doing=='getup':
            s.steady=s.steady+1 if r.standing else 0
            if s.steady>10: s.down=None; r.use('walk')
        elif r.upright>.5: s.down=None
        elif s.down is None: s.down=now; s.falls.append(round(now,1))
        elif now-s.down>.4: s.down,s.steady=now,0; r.use('getup')
        for c in d.contact:
            a,b=(r.model.geom_bodyid[g] in s.mine for g in c.geom)
            if a!=b:
                g=c.geom[1] if a else c.geom[0]; n=r.model.body(r.model.geom_bodyid[g]).name or 'wall'
                if n=='world' : 
                    if d.geom_xpos[g][2]<.02: continue
                    n='wall/post'
                if now-s.last.get(n,-9)>1: s.bumps.append((round(now,1),n))
                s.last[n]=now
