"""film_ball.py check BRAIN | scan BRAIN | film push|early SEED START SECONDS : ball pushing in the site's colours"""
import sys,subprocess,shutil,tempfile; sys.path[:0]=['/tmp/r/x','/tmp/r/ob']
import mujoco,numpy as np,robot as R,steer
W_,H=1280,720
def scene(spec):
    b=spec.worldbody.add_body(name='ball',pos=[.4,0,.04]); b.add_freejoint(name='ball')
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[.04,0,0],mass=.05,condim=6,friction=[.8,.005,.0006],contype=1,conaffinity=1,rgba=[.9,.2,.1,1])
    t=spec.worldbody.add_body(name='target',mocap=True,pos=[9,9,.001])
    for x,l,y,yaw in ((.36,.24,0,0),(.55,.075,.045,-.75),(.55,.075,-.045,.75)): t.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,size=[l,.012,.0004],pos=[x,y,0],quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)],contype=0,conaffinity=0,rgba=[1,.54,.24,1],mass=0)
    for t in spec.textures:
        if t.type==mujoco.mjtTexture.mjTEXTURE_SKYBOX: t.builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT; t.rgb1=t.rgb2=[.0235,.0196,.0157]
        elif t.name=='grid': t.rgb1,t.rgb2,t.markrgb=[.075,.064,.053],[.098,.084,.070],[.20,.17,.14]
    v=spec.visual; v.rgba.haze=[.0235,.0196,.0157,1]; v.global_.offwidth,v.global_.offheight=1280,720; v.quality.shadowsize=3072
tmp=tempfile.mkdtemp(); shutil.copy('/tmp/r/ob/tripod_brain.npz',tmp); r=R.Robot(tmp+'/tripod_brain.npz',scenery=scene); d,m=r.data,r.model
j=m.body('ball').jntadr[0]; qa,va=m.jnt_qposadr[j],m.jnt_dofadr[j]
class Go:
    """One run. With targets, the asked direction is always from the ball to the ring."""
    def __init__(s,brain,seed,targets):
        s.g=np.random.default_rng(seed); r.reset(); s.st=steer.Steer(brain); s.cmd=np.zeros(3); s.i=0; s.hits=[]; s.t=targets
        f,a=s.g.uniform(.25,.7) if not targets else .45,s.g.uniform(-np.pi,np.pi); d.qpos[qa:qa+2]=f*np.cos(a),f*np.sin(a)
        if not targets: b=s.g.uniform(-np.pi,np.pi); s.aim=np.array([np.cos(b),np.sin(b)])
        mujoco.mj_forward(m,d); s.s0=d.qpos[qa:qa+2].copy(); s.new()
    def new(s):
        if s.t:
            a=s.g.uniform(-np.pi,np.pi); s.goal=d.qpos[qa:qa+2]+.75*np.array([np.cos(a),np.sin(a)]); d.mocap_pos[0][:2]=s.goal
    def tick(s):
        ball=d.qpos[qa:qa+2]
        if s.t:
            w=s.goal-ball; n=np.linalg.norm(w)
            if n<.11: s.hits.append(round(d.time,1)); s.new(); w=s.goal-ball; n=np.linalg.norm(w)
            s.aim=w/n
        if s.i%steer.HOLD==0:
            M=d.xmat[r.body]; s.cmd=s.st.command(d.qpos[:2],np.arctan2(M[3],M[0]),d.qvel[:2],d.qvel[5],ball,d.qvel[va:va+2],s.aim)
        r.step(s.cmd); s.i+=1
if __name__=='__main__':
    w=sys.argv[1]
    if w=='check':
        ok=f=0; T=[]
        for k in range(40):
            q=Go(sys.argv[2],k,False)
            for _ in range(1000):
                q.tick()
                if r.upright<.5: f+=1; break
                if (d.qpos[qa:qa+2]-q.s0)@q.aim>.5: ok+=1; T.append(d.time); break
        print(sys.argv[2],'ok',ok,'/40 falls',f,'median s',T and round(float(np.median(T)),1),flush=True)
    elif w=='scan':
        for k in range(100,124):
            q=Go(sys.argv[2],k,False); t=None; best=0
            for _ in range(600):
                q.tick(); v=d.qpos[qa:qa+2]-q.s0; best=max(best,v@q.aim)
                if v@q.aim>.5: t=round(d.time,1); break
            print(sys.argv[2].split('/')[-1],k,'done',t,'off by deg',round(float(np.degrees(np.arccos(np.clip(v@q.aim/max(np.linalg.norm(v),1e-6),-1,1))))),'moved',round(float(np.linalg.norm(v)),2),flush=True)
    else:
        kind=sys.argv[2]; seeds=[int(x) for x in sys.argv[3].split(',')]; big=kind=='push'; cap=float(sys.argv[4])
        if not big: W_,H=640,480
        p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W_}x{H}','-r','25','-i','-','-c:v','libx264','-crf','24','-preset','slow','-pix_fmt','yuv420p','-movflags','+faststart','-an',f'/tmp/r/o2/{"ball" if big else "early-ball"}.mp4'],stdin=subprocess.PIPE)
        c=mujoco.MjvCamera(); c.elevation,c.distance=-30,1.45 if big else 1.6
        with mujoco.Renderer(m,H,W_) as ren:
            for k in seeds:
                q=Go('/tmp/r/ob/tripod_ball.npz' if big else '/tmp/r/ob/early/push_0000.3M.npz',k,False)
                y=np.arctan2(q.aim[1],q.aim[0]); d.mocap_pos[0][:]=[*q.s0,.001]; d.mocap_quat[0]=[np.cos(y/2),0,0,np.sin(y/2)]; mujoco.mj_forward(m,d)
                mid=q.s0*.6+q.aim*.2; c.lookat[:]=[*mid,.06]; c.azimuth=np.degrees(y)+75; i=0; end=None
                while d.time<cap and (end is None or d.time<end):
                    q.tick()
                    if end is None and (d.qpos[qa:qa+2]-q.s0)@q.aim>.5: end=d.time+.9
                    if i%2==0: ren.update_scene(d,c); p.stdin.write(ren.render().tobytes())
                    i+=1
                print(kind,k,'pushed 0.5 m by',end and round(end-.9,1),flush=True)
        p.stdin.close(); p.wait()
