import solidcraft as sc,sys
j,lo,hi,occ=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4].split(",")
d=sc.headless("out/tripod.sc")
d.cmd.joint.limits(joint=j,min=lo,max=hi)
for to in (lo,hi):
    r=d.cmd.joint.sweep(**{"joint":j,"from_":0,"to":to,"occurrences":occ,"against":sys.argv[5].split(",")})
    print(j,to,"stopped_at",r.get("stopped_at"),str(r.get("stopped_by"))[:260], "budget" if r.get("budget_exceeded") else "")
