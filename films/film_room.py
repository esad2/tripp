"""Films Tripp exploring on its own. film_room.py scan N | film SEED START SECONDS | falls SEED FALLTIME CAPTION (real falls, close up, normal speed)   (SRC = robot-driver folder)"""
import sys, os, subprocess; SRC=os.environ.get('SRC','/tmp/r/x'); OUT=os.environ.get('OUT','/tmp/r/o2'); sys.path.insert(0,SRC)
import warnings; warnings.filterwarnings('ignore')
import mujoco, numpy as np, re, types
import robot as R, world
from mind import Mind, BEAMS, RANGE
close=sys.argv[1]=='falls'; film=sys.argv[1]=='film' or close
if film:
    def pal(spec):
        world.furnish(spec)
        for t in spec.textures:
            if t.type==mujoco.mjtTexture.mjTEXTURE_SKYBOX: t.builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT; t.rgb1=t.rgb2=[.0235,.0196,.0157]
            elif t.name=='grid': t.rgb1,t.rgb2,t.markrgb=[.075,.064,.053],[.098,.084,.070],[.20,.17,.14]
        v=spec.visual; v.rgba.haze=[.0235,.0196,.0157,1]; v.global_.offwidth,v.global_.offheight=1280,720; v.quality.shadowsize=3072
else: pal=world.furnish
r=R.Robot(SRC+'/tripod_brain.npz',scenery=pal); d,m=r.data,r.model
class Run:
    def __init__(s,seed):
        r.reset(-.2,-.2); s.mind=Mind(r,seed); s.cmd=np.zeros(3); s.down=None; s.steady=0
    def tick(s):
        want=s.mind.think()
        if r.doing!='walk': s.cmd=want
        else: s.cmd=s.cmd+(want-s.cmd)*.15; s.cmd[abs(s.cmd)<.01]=0
        r.step(s.cmd); now=d.time
        if r.doing=='dance' and r.brain.finished: r.use('walk')
        elif r.doing!='dance' or r.upright<.5:
            if r.doing=='getup':
                s.steady=s.steady+1 if r.standing else 0
                if s.steady>10: s.down=None; r.use('walk')
            elif r.upright>.5: s.down=None
            elif s.down is None: s.down=now
            elif now-s.down>.4: s.down,s.steady=now,0; r.use('getup')
if not film:
    for seed in range(int(sys.argv[2]),int(sys.argv[3])):
        q=Run(seed); last=None; out=[]
        for _ in range(int(110/r.dt)):
            q.tick()
            if q.mind.thought!=last: last=q.mind.thought; out.append(f'{d.time:.0f}:{last[:22]}')
        print(seed,' | '.join(out),flush=True)
else:
    from PIL import Image, ImageDraw, ImageFont
    from fontTools.ttLib import TTFont
    f=TTFont('fonts/spline-sans-mono-latin-400-normal.woff2'); f.flavor=None; f.save('/tmp/r/f.ttf'); font=ImageFont.truetype('/tmp/r/f.ttf',28)
    seed,a,n=int(sys.argv[2]),float(sys.argv[3]),0 if close else float(sys.argv[4]); SPEED=1 if close else 2; NAME=f'/fall{seed}.mp4' if close else '/room.mp4'
    if close: a,n=a-2.4,5.6
    q=Run(seed); k=0; W,H=1280,720
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-crf','25','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',OUT+NAME],stdin=subprocess.PIPE)
    c=mujoco.MjvCamera(); c.distance,c.elevation,c.azimuth=(1.15,-24,float(os.environ.get('AZ',100))) if close else (2.35,-38,100); look=None
    with mujoco.Renderer(m,H,W) as ren:
        while d.time<a+n:
            q.tick()
            if d.time<a: continue
            pos=.75*d.xpos[r.body]; look=pos.copy() if look is None else look+(pos-look)*(.08 if close else .03)
            if k%(2*SPEED)==0:
                c.lookat[:]=[look[0],look[1],.08]; ren.update_scene(d,c)
                for ang,far in zip(BEAMS+q.mind.heading,q.mind.seen):
                    g=ren.scene.geoms[ren.scene.ngeom]; e=q.mind.eye+far*np.array([np.cos(ang),np.sin(ang),0]); near=1-far/RANGE
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([1,.54,.24,.12+.6*near],np.float32))
                    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0012,q.mind.eye,e); ren.scene.ngeom+=1
                im=Image.fromarray(ren.render()); ImageDraw.Draw(im).text((36,H-64),'> '+(sys.argv[4] if close else q.mind.thought.lower()),font=font,fill=(239,230,216)); p.stdin.write(im.tobytes())
            k+=1
    p.stdin.close(); p.wait(); print('done')
