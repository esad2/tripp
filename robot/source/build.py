import math, json, os, sys
import solidcraft as sc
OUT=os.path.abspath(os.environ.get("OUT","out")); os.makedirs(OUT,exist_ok=True)
d=sc.headless(); C=d.cmd
PLA=1.24e-6
ORANGE,CREAM,DARK,GREY,TEAL,PINK="#ff8a4c","#fff3df","#1d2430","#3a4250","#5ff2e0","#ff8fa8"
info={}   # body -> (component,color)
n=[0]
def v(a,b,k=1): return [a[i]+k*b[i] for i in range(3)]
class F:  # frame at rotation ang about Z, local (r,t,z)
    def __init__(s,deg): s.a=math.radians(deg)
    def d(s,p): c,q=math.cos(s.a),math.sin(s.a); return [c*p[0]-q*p[1], q*p[0]+c*p[1], p[2]]
def sk(o,x,y):
    n[0]+=1; nm=f"S{n[0]}"; C.sketch.create(plane={"origin":o,"x_dir":x,"y_dir":y},name=nm); return nm
def poly(p): C.sketch.line(points=[list(map(float,q)) for q in p],closed=True)
def rrect(x0,y0,x1,y1,r): C.sketch.rectangle.rounded(p0=[x0,y0],p1=[x1,y1],radius=r)
def stadium(L,r,x0=0,ang=0):
    N=20; P=[(x0+L+r*math.cos(a),r*math.sin(a)) for a in [(-.5+i/N)*math.pi for i in range(N+1)]]
    P+=[(x0+r*math.cos(a),r*math.sin(a)) for a in [(.5+i/N)*math.pi for i in range(N+1)]]
    poly(P)
def ext(shape,o,x,y,a,b,op="new",name=None,targets=None):
    """extrude `shape` drawn on plane (o,x,y) from a to b along x cross y"""
    nn=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
    sk(v(o,nn,a),x,y); shape(); C.sketch.finish()
    kw=dict(distance=b-a,operation=op)
    if name: kw["body_name"]=name
    if targets: kw["targets"]=targets
    return C.solid.extrude(**kw)
def cyl(o,ax,r,h,name=None,op="new",targets=None):
    kw=dict(radius=r,height=h,base=o,axis=ax,operation=op)
    if name: kw["body_name"]=name
    if targets: kw["targets"]=targets
    C.solid.cylinder(**kw)
def join(t,tools,op="join"): C.solid.combine(target=t,tools=tools,operation=op)
def servo(name,o,back,ax,comp):
    """STS3215 envelope: o = output axis point at mid height, back = unit dir to the long end, ax = shaft axis"""
    y=[ax[1]*back[2]-ax[2]*back[1],ax[2]*back[0]-ax[0]*back[2],ax[0]*back[1]-ax[1]*back[0]]
    ext(lambda:rrect(-10.2,-12.35,35,12.35,2),o,back,y,-15,15,name=name)
    for s in(-1,1):
        h=f"{name} horn {'A' if s>0 else 'B'}"
        cyl(v(o,ax,15*s),[s*q for q in ax],10,2.5,name=h); info[h]=(comp,"#c9ced6")
    info[name]=(comp,DARK)
def pocket(target,o,back,ax,c=.3,far=35,near=-10.2,half=15.2):
    y=[ax[1]*back[2]-ax[2]*back[1],ax[2]*back[0]-ax[0]*back[2],ax[0]*back[1]-ax[1]*back[0]]
    ext(lambda:poly([(near-c,-12.35-c),(far+c,-12.35-c),(far+c,12.35+c),(near-c,12.35+c)]),o,back,y,-half,half,op="cut",targets=[target])

R,ZB,ZT=76,130,230
def layer(ro,ri,name,z0=ZB):
    """dome-shaped skin between offsets ro and ri"""
    sk([0,0,0],[1,0,0],[0,0,1])
    if z0==ZB:   # full closed shell
        w=ro-ri; f=8
        P=[(0,ZB),(ro-f,ZB)]+[(ro-f+f*math.cos(a),ZB+f+f*math.sin(a)) for a in [(-.5+i/12)*math.pi for i in range(1,7)]]
        P+=[(ro*math.cos(a),ZT+ro*math.sin(a)) for a in [i/48*math.pi for i in range(0,24)]]+[(0,ZT+ro)]
        g=f-w
        Q=[(0,ZT+ri)]+[(ri*math.cos(a),ZT+ri*math.sin(a)) for a in [i/48*math.pi for i in range(23,-1,-1)]]
        Q+=[(ri-g+g*math.cos(a),ZB+w+g+g*math.sin(a)) for a in [(-.5+i/12)*math.pi for i in range(6,0,-1)]]+[(ri-g,ZB+w),(0,ZB+w)]
        poly(P+Q)
    else:
        A=[i/48*math.pi for i in range(0,22)]
        poly([(ro,z0)]+[(ro*math.cos(a),ZT+ro*math.sin(a)) for a in A]+[(ri*math.cos(a),ZT+ri*math.sin(a)) for a in A[::-1]]+[(ri,z0)])
    C.sketch.finish(); C.solid.revolve(axis="Z",angle=360,operation="new",body_name=name)
def patch(name,ro,ri,shape,color):
    layer(ro,ri,name,z0=145); ext(shape,[0,0,0],[0,1,0],[0,0,1],20,100,name="tmp"); join(name,["tmp"],"intersect"); info[name]=("Body",color)
def ell(cy,cz,a,b): return lambda: poly([(cy+a*math.cos(t),cz+b*math.sin(t)) for t in [i/32*2*math.pi for i in range(32)]])

# ---------- body ----------
layer(R,R-2.4,"Shell"); info["Shell"]=("Body",CREAM)
def visor(): rrect(-45,220,45,270,23)
patch("Visor",R+1.2,R-.5,visor,DARK)
for s,nm in((1,"L"),(-1,"R")):
    patch(f"Eye {nm}",R+2.4,R+1.2,ell(s*18,250,7,10),TEAL)
    patch(f"Cheek {nm}",R+2.2,R+1.2,ell(s*31,236,4.5,3),PINK)
def smile():
    A=[math.radians(q) for q in range(205,336,10)]
    poly([(11*math.cos(a),241+11*math.sin(a)) for a in A]+[(8.2*math.cos(a),241+8.2*math.sin(a)) for a in A[::-1]])
patch("Smile",R+2.4,R+1.2,smile,TEAL)
cyl([0,0,ZT+R-2],[0,0,1],2.2,24,"Antenna"); info["Antenna"]=("Body",GREY)
C.solid.sphere(center=[0,0,ZT+R+26],radius=7,operation="new",body_name="Antenna ball"); info["Antenna ball"]=("Body",ORANGE)
ext(lambda:rrect(-37.5,-17,37.5,17,3),[0,0,0],[1,0,0],[0,1,0],170,196,name="Battery"); info["Battery"]=("Body","#4a6fa5")
ext(lambda:rrect(-32.5,-15,32.5,15,2),[0,0,0],[1,0,0],[0,1,0],205,219,name="Electronics"); info["Electronics"]=("Body","#2f8f5b")

joints=[]
def J(name,a,b,p,z,lim): joints.append((name,a,b,p,z,lim))
# ---------- legs ----------
PAIR=float(os.environ.get("PAIR",115))
LEGS={"BL":PAIR,"BR":-PAIR,"F":0}
th=math.radians(-20); P=(74,110); L1=66
K=(P[0]+L1*math.cos(th),P[1]+L1*math.sin(th)); Ft=(146,12)
for g,ang in LEGS.items():
    f=F(ang); D=f.d; hip,thg,shn=f"Hip_{g}",f"Thigh_{g}",f"Shin_{g}"
    t=D([0,1,0]); r=D([1,0,0]); back=[-q for q in r]; up=[0,0,1]
    o=D([52,0,144.5]); servo(f"Servo yaw {g}",o,back,up,"Body"); pocket("Shell",o,back,up)
    # hip bracket: C-shaped block hugging the hip servo
    o=D([P[0],0,P[1]]); hb=f"Hip bracket {g}"
    y2=[0,0,1]
    ext(lambda:rrect(35,93.5,63,127,5),[0,0,0],r,y2,-16.5,16.5,name=hb); info[hb]=(hip,GREY)
    servo(f"Servo hip {g}",o,back,t,hip); pocket(hb,o,back,t,half=20)
    # thigh, frame u along the bone, w perpendicular
    u=D([math.cos(th),0,math.sin(th)]); w=D([-math.sin(th),0,math.cos(th)])
    tb=f"Thigh shell {g}"
    ext(lambda:rrect(18.5,-15.3,46,15.3,6),o,u,w,-21.8,21.8,name=tb); info[tb]=(thg,ORANGE)
    for a,b in((17.8,21.8),(-21.8,-17.8)): ext(lambda:stadium(30,13),o,u,w,a,b,op="join",targets=[tb])
    k=D([K[0],0,K[1]]); ub=[-q for q in u]
    servo(f"Servo knee {g}",k,ub,t,thg); pocket(tb,k,ub,t)
    # shin
    dl=math.hypot(Ft[0]-K[0],Ft[1]-K[1]); c,s=(Ft[0]-K[0])/dl,(Ft[1]-K[1])/dl
    m=D([c,0,s]); q=D([-s,0,c]); sb=f"Shin shell {g}"
    ext(lambda:rrect(19,-13,34,13,5),k,m,q,-21.8,21.8,name=sb); info[sb]=(shn,CREAM)
    for a,b in((17.8,21.8),(-21.8,-17.8)): ext(lambda:stadium(27,13),k,m,q,a,b,op="join",targets=[sb])
    C.solid.cone(radius=12.5,top_radius=8,height=dl-30,base=v(k,m,30),axis=m,operation="join",targets=[sb])
    fb=f"Foot {g}"; C.solid.sphere(center=v(k,m,dl),radius=12,operation="new",body_name=fb); info[fb]=(shn,DARK)
    ext(lambda:stadium(0.01,8.05),v(k,m,dl-12.5),q,t,0,12.5,op="cut",targets=[fb]) if False else None
    join_cut=dict(target=sb,tools=[fb],operation="cut",keep_tools=True); C.solid.combine(**join_cut)
    nt=[-x for x in t]
    J(f"{g}_hip_yaw","Body",hip,D([52,0,127]),up,(-25,25))
    J(f"{g}_hip_pitch",hip,thg,o,nt,(-50,35))
    J(f"{g}_knee",thg,shn,k,nt,(-45,60))
# ---------- arms ----------
for g,s in(("L",1),("R",-1)):
    ua,fa=f"Upper_arm_{g}",f"Forearm_{g}"; Y=[0,s,0]; X=[1,0,0]; Zd=[0,0,-1]; Zu=[0,0,1]
    o=[0,s*59.5,230]; servo(f"Servo shoulder {g}",o,Zd,Y,"Body"); pocket("Shell",o,Zd,Y,half=20)
    ab=f"Upper arm shell {g}"; yc=s*96
    e=[0,yc,192]
    # drawn in y-z, extruded along x
    ext(lambda:rrect(yc-15.3,209,yc+15.3,247,12),[0,0,0],[0,1,0],[0,0,1],-21.8,21.8,name=ab); info[ab]=(ua,ORANGE)
    cyl([0,s*77.2,230],Y,16,8,op="join",targets=[ab])
    servo(f"Servo elbow {g}",e,Zu,X,ua); pocket(ab,e,Zu,X)
    fb=f"Forearm shell {g}"
    ext(lambda:rrect(yc-13,163,yc+13,173,4),[0,0,0],[0,1,0],[0,0,1],-21.8,21.8,name=fb); info[fb]=(fa,CREAM)
    for a,b in((17.8,21.8),(-21.8,-17.8)): ext(lambda:stadium(22,13),e,Zd,[0,1,0],a,b,op="join",targets=[fb])
    C.solid.cone(radius=12.5,top_radius=9,height=12,base=[0,yc,167],axis=Zd,operation="join",targets=[fb])
    h=f"Hand {g}"; C.solid.sphere(center=[0,yc,148],radius=14,operation="new",body_name=h); info[h]=(fa,ORANGE)
    cyl([6,yc,150],[.8,0,.6],5,14,op="join",targets=[h]); C.solid.sphere(center=[17.2,yc,158.4],radius=5,operation="join",targets=[h])
    C.solid.combine(target=fb,tools=[h],operation="cut",keep_tools=True)
    J(f"{g}_shoulder","Body",ua,[0,s*77,230],[0,-1,0],(-60,190))
    J(f"{g}_elbow",ua,fa,e,[s,0,0],(-3,115))

# ---------- masses, colours, components ----------
meas={b["name"]:b for b in d.measure()["bodies"]}
json.dump(meas,open(f"{OUT}/measure.json","w"),default=str)
assert set(meas)==set(info),(set(meas)^set(info))
key=[k for k in meas["Shell"] if "vol" in k][0]; print("vol key",key)
mass={}
for b,(c,col) in info.items():
    if b.startswith("Servo"): m=0.0 if "horn" in b else 0.055
    elif b=="Battery": m=.100
    elif b=="Electronics": m=.060
    else: m=meas[b][key]*PLA
    mass[b]=m
    if m: C.body.mass(body=b,mass=m)
    else: C.body.mass(body=b,include=False)
    C.appearance.assign(bodies=[b],color=col)
comps=["Body"]+[c for c in dict.fromkeys(c for c,_ in info.values()) if c!="Body"]
for c in comps:
    C.component.create(name=c,parent="root",activate=False)
    C.component.move_bodies(bodies=[b for b,(k,_) in info.items() if k==c],component=c)
C.occurrence.ground(occurrence="Body:1",grounded=True)
for nm,a,b,p,z,lim in joints:
    r=C.joint.as_built(type="revolute",a=a,b=b,at={"occurrence":a,"point":p,"z":z},name=nm,limits=[list(lim)])
    C.joint.dynamics(joint=nm,effort=2.94,velocity=4.71,damping=.6,friction=.05,armature=.028)
json.dump(dict(info=info,mass=mass,joints=joints),open(f"{OUT}/meta.json","w"))
print("mass kg",sum(mass.values()))
C.file.save(path=f"{OUT}/tripod.sc")
print([(i["a"],i["b"],round(i["volume_mm3"])) for i in C.inspect.interference()["interferences"]])
