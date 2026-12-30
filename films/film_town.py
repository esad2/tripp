"""film_town.py walk|early : Tripp in town, site colours (uses town.py)"""
import subprocess; from town import *; from PIL import Image,ImageDraw,ImageFont
what=sys.argv[1]; big=what=='walk'; W_,H=(1280,720) if big else (640,480)
MAP={(.45,.62,.40):(.10,.125,.085),(.74,.73,.70):(.235,.215,.19),(.23,.24,.26):(.07,.062,.056),(.95,.95,.95):(.62,.58,.53),(.98,.85,.3):(.55,.42,.16)}
def dress(spec):
    for t in spec.textures:
        if t.type==mujoco.mjtTexture.mjTEXTURE_SKYBOX: t.builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT; t.rgb1=t.rgb2=[.0235,.0196,.0157]
        elif t.name=='grid': t.rgb1,t.rgb2,t.markrgb=[.075,.064,.053],[.098,.084,.070],[.20,.17,.14]
    v=spec.visual; v.rgba.haze=[.0235,.0196,.0157,1]; v.global_.offwidth,v.global_.offheight=W_,H; v.quality.shadowsize=3072
    for g in spec.worldbody.geoms:
        for k,c in MAP.items():
            if g.group==1 and np.allclose(g.rgba[:3],k,atol=.004): g.rgba[:3]=c
seed,a,b,speed=(11,35.5,62,2) if big else (int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),1)
q=Run(seed,'/tmp/r/tw/tripod_street.npz' if big else '/tmp/r/tw/early/nav_early0.npz',dress); r=q.r; d=r.data
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W_}x{H}','-r','25','-i','-','-c:v','libx264','-crf','25','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',f'o2/{"town" if big else "early-town"}.mp4'],stdin=subprocess.PIPE)
font=ImageFont.truetype('/tmp/r/f.ttf',28); c=mujoco.MjvCamera(); c.azimuth,c.elevation,c.distance=(90,-38,2.3) if big else (100,-32,1.35); look=None; k=0
with mujoco.Renderer(r.model,H,W_) as ren:
    while d.time<b:
        q.tick()
        if d.time<a: continue
        pos=d.xpos[r.body]; look=pos.copy() if look is None else look+(pos-look)*.04
        if k%(2*speed)==0:
            c.lookat[:]=[look[0],look[1],.1]; ren.update_scene(d,c)
            if big:
                for ang,far in zip(BEAMS+q.mind.heading,q.mind.seen):
                    g=ren.scene.geoms[ren.scene.ngeom]; e=q.mind.eye+far*np.array([np.cos(ang),np.sin(ang),0])
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([1,.54,.24,.2+.6*(1-far/RANGE)],np.float32)); mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0025,q.mind.eye,e); ren.scene.ngeom+=1
            im=Image.fromarray(ren.render())
            if big:
                D=ImageDraw.Draw(im); t='> '+q.mind.thought.lower(); D.rectangle((24,H-76,24+D.textlength(t,font=font)+24,H-24),fill=(6,5,4)); D.text((36,H-68),t,font=font,fill=(239,230,216))
            p.stdin.write(im.tobytes())
        k+=1
p.stdin.close(); p.wait(); print(what,'falls',q.falls,'bumps',[x for x in q.bumps if x[0]>=a],'visits',q.mind.visits)
