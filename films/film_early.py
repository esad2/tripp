"""Films early training attempts in the portfolio's colours. film_early.py walk|getup|dance
Needs early.py beside it and part-trained brains in t/s (made with practice.py, snapshots during the first 4 minutes)."""
import sys,subprocess,re; what=sys.argv[1]
from early import *
from render2dress import dressed
real=mujoco.MjModel
R.mujoco=type('M',(),{k:getattr(mujoco,k) for k in dir(mujoco) if not k.startswith('__')}); R.mujoco.MjModel=type('MM',(),{'from_xml_string':staticmethod(lambda x,a: dressed(real,x,a))})
W,H=640,480
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-crf','24','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',f'o2/early-{what}.mp4'],stdin=subprocess.PIPE)
def take(f,seed,sec,std,cmd=(0,0,0),start=None):
    r=load(what,f); m,d=r.model,r.data; start(r) if start else r.reset(); noisy(r,what,std,seed)
    if what!='walk': r.use(what)
    look=np.array([*d.xpos[r.body][:2],.13]); c=mujoco.MjvCamera(); c.azimuth,c.elevation,c.distance=212,-14,.85
    with mujoco.Renderer(m,H,W) as ren:
        for i in range(round(sec/r.dt)):
            r.step(np.array(cmd)); look[:2]+=.12*(d.xpos[r.body][:2]-look[:2]); c.lookat[:]=look
            if i%2==0: ren.update_scene(d,c); p.stdin.write(ren.render().tobytes())
    print(what,f,seed,'end upright',round(float(r.upright),2),'moved',d.qpos[:2].round(2),flush=True)
if what=='walk':
    take('t/s/walk_344k.npz',1,3,.48,(.35,0,0))
    take('t/s/walk_2506k.npz',19,3.8,.37,(-.35,.2,-1)); take('t/s/walk_2506k.npz',12,2.8,.37,(-.35,.2,-1))
elif what=='getup':
    for s in (0,3): take('t/s/getup_344k.npz',s,4.6,.51,start=lambda r:heap(r,s))
else: take('t/s/dance_0k.npz',2,11,.2)
p.stdin.close(); p.wait()
