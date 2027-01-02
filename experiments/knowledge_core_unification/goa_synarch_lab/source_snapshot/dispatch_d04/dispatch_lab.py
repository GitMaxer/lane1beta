import sys, pathlib, itertools, math, time, json
from dataclasses import replace
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'operator_lab'))
from factored_count_adapter import *
METHODS=(("separator_adaptive","support_keys"),("separator","full_cartesian"),("enumerate","full_cartesian"),("enumerate_independent","full_cartesian"))
FAMILIES=("path3","path4","triangle","square")
REGIMES=("sparse","mid","dense","skew")
CAPS=(16384,65536,262144,10000000)
LIMITS=FactorizedBudget(pattern=PatternBudget(max_rows=32768,max_rows_per_slot=1024,max_nodes=8192,max_slots=2048,max_patterns=8192))

def fixture(rng,family,regime,n,shift=False):
    names=tuple("abc" if family in ("path3","triangle") else "abcd")
    edges=tuple(zip(names,names[1:]+(names[:1] if family in ("triangle","square") else ())))
    sep={"path3":("b",),"path4":("b","c"),"triangle":("a","b"),"square":("a","c")}[family]
    lengths={v:n for v in names}
    if shift: lengths={v:max(3,n-(i%3)*max(1,n//5)) for i,v in enumerate(names)}
    domains={v:tuple(f"{v}{i:03}" for i in range(lengths[v])) for v in names}
    facts=[];roles=[];density={"sparse":.08,"mid":.32,"dense":.88,"skew":.18}[regime]
    for e,(x,y) in enumerate(edges):
        roles.append(core.Role(x+y,x.upper(),y.upper(),False))
        for i,j in itertools.product(range(lengths[x]),range(lengths[y])):
            p=density
            if regime=="skew":p=.90 if i<max(1,lengths[x]//5) else .06
            if shift and e%2:p=min(.98,p*2.7)
            if rng.random()<p:
                facts.append(core.Fact(f"{x}{y}:{i}:{j}","scope",domains[x][i],x+y,domains[y][j],"source"))
    w=core.Map({a:v.upper() for v,ds in domains.items() for a in ds},tuple(roles),tuple(facts))
    p=PatternIntent("detached",w.version,"scope",w.scope_versions.get("scope","none"),tuple(PatternVariable(v,v.upper(),domains[v])for v in names),tuple(PatternAtom(x,x+y,y)for x,y in edges))
    return w,CountRequest(p,sep,CountPurpose.COUNT)

def oracle(w,q):
    p=q.pattern;names=[v.name for v in p.variables];d=[v.subjects for v in p.variables]
    # independent finite Cartesian reference: raw observation membership only.
    rel={(f.subject,f.role,f.obj) for f in w.facts if f.scope==p.context}
    ix=[(names.index(a.left),a.role,names.index(a.right))for a in p.atoms]
    return sum(all((t[i],r,t[j]) in rel for i,r,j in ix)for t in itertools.product(*d))

def features(w,q):
    start=time.perf_counter_ns();p=q.pattern;d={v.name:v.subjects for v in p.variables};work=0
    densities=[];empty=[];skew=[]
    # Complete indexed slots. Degree count uses len, no row content inspected.
    for a in p.atoms:
        deg=[]
        for x in d[a.left]:
            rows=w.lookup(p.context,x,a.role);work+=1+len(rows) # conservatively charge all returned rows
            deg.append(len(rows))
        work+=5*len(deg)+8 # explicit arithmetic feature proxy
        densities.append(float(np.mean(deg)/len(d[a.right])))
        empty.append(float(np.mean(np.asarray(deg)==0)))
        skew.append(float(np.std(deg)/(1+np.mean(deg))))
    size=[len(v)for v in d.values()];work+=20
    f=np.array([math.log1p(max(size)),math.log1p(np.prod(size)),np.mean(densities),min(densities),max(densities),np.mean(empty),np.mean(skew)])
    return f,work,time.perf_counter_ns()-start

def call(binding,w,q,mi,cap):
    method,qual=METHODS[mi];start=time.perf_counter_ns()
    r=dispatch_count(binding,w,q,expected_owner="detached",work_budget=cap,limits=LIMITS,method=method,qualification=qual)
    wall=time.perf_counter_ns()-start
    assert r.work_units<=cap and not r.global_fact_completeness and not r.logical_proof and not r.execution_permitted and not r.write_permitted
    return dict(count=r.pattern_count,status=r.status,verified=r.count_independently_verified,work=r.work_units,wall_ns=wall)

def panel(seed,reps,shift=False):
    rng=np.random.default_rng(seed)
    for family in FAMILIES:
        for reg in REGIMES:
            for i in range(reps):
                n=int(rng.choice((4,8,12,16) if not shift else (20,24,28,32)))
                w,q=fixture(rng,family,reg,n,shift)
                # valid scope requires at least one observation; extremely sparse empty world simply skip
                if "scope" not in w.scope_versions:continue
                yield family,reg,n,w,q

def fit(binding):
    rows=[]
    for i,(family,reg,n,w,q) in enumerate(panel(2027010266,3)):
        f,fee,ns=features(w,q);ref=oracle(w,q);r={}
        for m in ((i+j)%4 for j in range(4)):
            z=call(binding,w,q,m,CAPS[-1]);assert z["verified"] and z["count"]==ref;r[m]=z
        rows.append(dict(family=family,regime=reg,n=n,f=f.tolist(),fee=fee,work=[r[m]["work"] for m in range(4)]))
    return rows

def select(f,family,rows):
    start=time.perf_counter_ns();fitrows=[r for r in rows if r["family"]==family];x=np.array([r["f"]for r in fitrows]);y=np.array([r["work"]for r in fitrows])
    scale=x.std(0)+1e-6;dist=np.linalg.norm((x-f)/scale,axis=1);order=np.argsort(dist,kind="stable")[:5];costs=np.average(np.log1p(y[order]),axis=0,weights=1/(.1+dist[order]))
    # explicit OOD feature boundary (FIT min/max expanded 10% range)
    lo=x.min(0);hi=x.max(0);ood=bool(np.any(f<lo-.1*(hi-lo)-1e-6)or np.any(f>hi+.1*(hi-lo)+1e-6))
    result=0 if ood else int(np.argmin(costs));work=100+len(x)*len(f)*8+len(x)*max(1,len(x).bit_length())+len(order)*4*4
    return result,ood,work,time.perf_counter_ns()-start

def run():
    verify_sources();binding=bind_hkb_read(core.read);fitrows=fit(binding);global_best=int(np.argmin(np.sum([x["work"] for x in fitrows],axis=0)))
    family_best={f:int(np.argmin(np.sum([x["work"]for x in fitrows if x["family"]==f],axis=0)))for f in FAMILIES}
    rows=[]
    for panel_name,seed,reps,shift in (("held",2027010267,3,False),("shift",2027010268,2,True)):
        for i,(family,reg,n,w,q) in enumerate(panel(seed,reps,shift)):
            f,fee,ftime=features(w,q);ref=oracle(w,q);mi,ood,planner,ptime=select(f,family,fitrows)
            rule_start=time.perf_counter_ns();rule=3 if f[2]<.12 else 0;rule_ns=time.perf_counter_ns()-rule_start
            policies={"internal_adaptive":(0,0,0),"separator":(1,0,0),"enumerate":(2,0,0),"independent_enum":(3,0,0),
                      "global_fit":(global_best,0,0),"family_fit":(family_best[family],0,0),"density_rule":(rule,fee+2,ftime+rule_ns),"learned_guard":(mi,fee+planner,ftime+ptime)}
            # Evaluate all unique (method, remaining cap), alternating method order case+cap.
            for c,cap in enumerate(CAPS):
                tasks=sorted(set((m,max(0,cap-cost)) for m,cost,_ in policies.values()),key=lambda z:((z[0]-i-c)%4,z[1]))
                got={}
                for m,remaining in tasks:
                    z=call(binding,w,q,m,remaining)
                    if z["verified"]:assert z["count"]==ref
                    else:assert z["count"] is None
                    got[m,remaining]=z
                for name,(m,cost,ns) in policies.items():
                    if cap<cost:
                        z=dict(count=None,status="planner_cap",verified=False,work=0,wall_ns=0);charged=cap
                    else:z=got[m,cap-cost];charged=cost+z["work"]
                    assert charged<=cap
                    rows.append(dict(panel=panel_name,world=i,family=family,regime=reg,n=n,expected=ref,cap=cap,policy=name,method=m,feature_work=fee if name in ("density_rule","learned_guard")else 0,planner_work=cost-fee if name in ("density_rule","learned_guard")else 0,planner_ns=ns,ood=ood if name=="learned_guard"else None,charged=charged,**z))
    # Scope adversary
    w,q=fixture(np.random.default_rng(77),"triangle","dense",4);w2=w.revise(retract=(w.facts[0].key,))
    stale=call(binding,w2,q,0,100000);assert not stale["verified"] and stale["count"] is None
    return dict(fit=fitrows,global_best=global_best,family_best=family_best,rows=rows,stale=stale)

if __name__=="__main__":
    r=run();pathlib.Path("result.json").write_text(json.dumps(r,indent=2));print(len(r["fit"]),len(r["rows"]),r["global_best"],r["family_best"])
