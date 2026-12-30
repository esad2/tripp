"""Films Tripp in the portfolio's colours. python render2.py still|drive|dance  (needs robot-driver's robot.py and tripod_*.npz in SRC)"""
import sys, os, subprocess; SRC=os.environ.get('SRC','/tmp/r/n'); OUT=os.environ.get('OUT','/tmp/r/o2'); sys.path.insert(0,SRC)
import mujoco, numpy as np, re
from PIL import Image
import robot as R
load=mujoco.MjModel.from_xml_string
def dressed(xml,assets):
    xml=re.sub(r'<texture type="skybox"[^>]*/>','<texture type="skybox" builtin="flat" rgb1=".0235 .0196 .0157" rgb2=".0235 .0196 .0157" width="64" height="64"/>',xml)
    xml,n=re.subn(r'(<texture name="grid"[^>]*?)rgb1="[^"]*" rgb2="[^"]*" markrgb="[^"]*"',r'\1rgb1=".075 .064 .053" rgb2=".098 .084 .070" markrgb=".20 .17 .14"',xml); assert n==1
    xml=xml.replace('<visual>','<visual><rgba haze=".0235 .0196 .0157 1"/><global offwidth="2400" offheight="2400"/><quality shadowsize="'+('8192' if sys.argv[1]=='still' else '3072')+'" offsamples="'+('8' if sys.argv[1]=='still' else '4')+'"/>',1)
    return load(xml,assets)
class MM: from_xml_string=staticmethod(dressed)
R.mujoco=type('M',(),{k:getattr(mujoco,k) for k in dir(mujoco) if not k.startswith('__')}); R.mujoco.MjModel=MM
b=R.Robot(SRC+'/tripod_brain.npz'); m,d=b.model,b.data; opt=mujoco.MjvOption()
def cam(az,el,dist,look):
    c=mujoco.MjvCamera(); c.azimuth,c.elevation,c.distance=az,el,dist; c.lookat[:]=look; return c
def shot(name,c):
    with mujoco.Renderer(m,1200,1200) as r:
        r.update_scene(d,c,opt); Image.fromarray(r.render()).save(f'{OUT}/{name}.jpg',quality=88,optimize=True,progressive=True)
def settle(arms):
    b.reset()
    for _ in range(80): b.arms[:]=arms; b.step(np.zeros(3))
what=sys.argv[1]
if what=='still':
    settle([0,0,2.6,.9]); shot('cover',cam(212,-10,.64,[0,0,.165]))
    settle([0,0,0,0]); shot('front',cam(180,-8,.62,[0,0,.155])); shot('side',cam(90,-8,.62,[0,0,.155]))
    m.geom_rgba[[i for i in range(m.ngeom) if m.geom_dataid[i]>=0 and 'hell' in m.mesh(m.geom_dataid[i]).name],3]=.13; shot('inside',cam(215,-10,.62,[0,0,.155]))
else:
    W,H=1280,720; f=f'{OUT}/{what}.mp4'
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-crf','24','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',f],stdin=subprocess.PIPE)
    look=np.array([0,0,.16]); k=0; b.reset()
    with mujoco.Renderer(m,H,W) as r:
        def go(s,c=(0,0,0),wave=False):
            global k
            for _ in range(round(s/b.dt)):
                if b.doing=='walk':
                    goal=np.array([0,0,2.6,.7+.6*np.sin(9*d.time)]) if wave else np.zeros(4); b.arms+=np.clip(goal-b.arms,-.08,.08)
                b.step(np.array(c)*b.max_command); look[:2]+=.12*(d.xpos[b.body][:2]-look[:2])
                if k%2==0: r.update_scene(d,cam(212,-13,.8,look),opt); p.stdin.write(r.render().tobytes())
                k+=1
        if what=='drive':
            go(1.4,wave=True); go(4,(1,0,0)); go(3,(0,0,1)); go(2.4,(0,1,0)); go(2.1,(0,0,-1)); go(.9,(0,0,-1)); go(.6)
            save=[x.copy() for x in (d.qpos,d.qvel,d.ctrl)]; last=b.brain.last_action.copy()
            def put(): d.qpos[:],d.qvel[:],d.ctrl[:]=save; d.xfrc_applied[:]=0; d.qacc_warmstart[:]=0; b.brain.last_action=last.copy(); mujoco.mj_forward(m,d)
            def shove(v,ang,adv):
                f=m.body_subtreemass[b.body]*v/(5*b.dt); d.xfrc_applied[b.body,:2]=f*np.cos(ang),f*np.sin(ang); adv(.1); d.xfrc_applied[:]=0; adv(1.0)
            def quiet(sec):
                for _ in range(round(sec/b.dt)): b.step(np.zeros(3))
            for v,ang in [(v,g) for v in (1.2,1.4,1.7,2) for g in np.arange(0,6.28,.52)]:
                put(); shove(v,ang,quiet)
                if b.upright<.3: break
            put(); print('push',v,round(ang,2)); shove(v,ang,go); go(-1) if False else None
            print('after the push, upright',round(b.upright,2)); b.use('getup'); t=n=0
            while n<=10 and t<5: go(b.dt); t+=b.dt; n=n+1 if b.standing else 0
            print('up after',round(t,2),'s'); b.use('walk'); go(.4)
            yaw=lambda: np.arctan2(d.xmat[b.body][3],d.xmat[b.body][0])-.3
            w=0
            while abs((yaw()+np.pi)%(2*np.pi)-np.pi)>.15 and w<5: go(b.dt,(0,0,-np.sign((yaw()+np.pi)%(2*np.pi)-np.pi))); w+=b.dt
            go(.4); go(2.2,wave=True)
        else:
            go(.6); b.use('dance')
            while not b.brain.finished: go(b.dt)
            b.use('walk'); go(1)
        print(what,'end upright',round(b.upright,2))
    p.stdin.close(); p.wait()
