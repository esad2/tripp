"""film_obs.py cross|trip : obstacle clips in the site's colours"""
import subprocess; from obs import *; what=sys.argv[1]
W,H=(1280,720) if what=='cross' else (640,480)
def dress(spec):
    for t in spec.textures:
        if t.type==mujoco.mjtTexture.mjTEXTURE_SKYBOX: t.builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT; t.rgb1=t.rgb2=[.0235,.0196,.0157]
        elif t.name=='grid': t.rgb1,t.rgb2,t.markrgb=[.075,.064,.053],[.098,.084,.070],[.20,.17,.14]
    v=spec.visual; v.rgba.haze=[.0235,.0196,.0157,1]; v.global_.offwidth,v.global_.offheight=W,H; v.quality.shadowsize=3072
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-crf','24','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',f'/tmp/r/o2/{"obstacles" if what=="cross" else "early-obstacles"}.mp4'],stdin=subprocess.PIPE)
def take(brain,things,seed,sec,az,el,dist):
    r=load(brain,things,dress); m,d=r.model,r.data; start(r,seed); c=mujoco.MjvCamera(); c.azimuth,c.elevation,c.distance=az,el,dist; look=np.array([d.qpos[0],0,.12]); fell=None
    with mujoco.Renderer(m,H,W) as ren:
        i=0
        while i<sec/r.dt and (fell is None or i<fell+60):
            r.step(ahead(r)); look[:2]+=.1*(d.xpos[r.body][:2]-look[:2]); c.lookat[:]=look
            if fell is None and r.upright<.5: fell=i
            if i%2==0: ren.update_scene(d,c); p.stdin.write(ren.render().tobytes())
            i+=1
    print(what,seed,'x',round(float(d.qpos[0]),2),'fell',fell and round(fell*.02,1),flush=True)
if what=='cross': take('ob/tripod_brain.npz',SHOW,5,14,150,-16,.95)
else:
    for n,s in (('step 20 mm',0),('step 15 mm',int(sys.argv[2]))): take('x/tripod_brain.npz',COURSES[n],s,8,212,-14,.85)
p.stdin.close(); p.wait()
