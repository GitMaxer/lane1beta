import sys,pathlib,random,json,time
from collections import defaultdict
from itertools import product
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'multiway_d08'))
from multiway_lab import Scope,Query,Meter,Limit,build,intersect,emit,oracle
FAMILIES=("path4","triangle","square")
ARMS=("binary","multiway_natural","multiway_degree")
CAPS=(16384,65536,10000000)

def fixture(rng,family,n,kind):
    k=3 if family=="triangle" else 4
    ds=tuple(n if kind!="shift"else max(4,n-(i%3)*max(1,n//5))for i in range(k))
    edge=list(zip(range(k-1),range(1,k)))+([(0,k-1)]if family!="path4"else [])
    rows=[]
    for ei,(a,b)in enumerate(edge):
        r=[]
        for x,y in product(range(ds[a]),range(ds[b])):
            if kind=="stationary":p=.32
            elif a==0:
                # changing root-local support with contiguous blocks; no hidden optimum labels.
                group=(x//max(1,n//4))%4
                p=(.08,.82,.22,.68)[group]
                if kind=="shift":p=(.85,.06,.65,.16)[group]
                if b==k-1 and ei%2:p=min(.95,p*1.4)
            else:
                p=.7 if x<max(1,ds[a]//5)else .15
                if kind=="shift" and ei%2:p=.5 if y%3==0 else .06
            if rng.random()<p:r.append((x,y))
        rows.append((a,b,tuple(r)))
    return Scope("scope",ds,tuple(rows))

def setup(s,m,active=ARMS):
    idx,unary=build(s,m);n=len(s.domains);neighbors={a:tuple(sorted(b for x,b in idx if x==a))for a in range(n)}
    # Shared index; fixed controls pay only their needed static plan,
    # adaptive choices pay all potentially selected plan construction.
    m.pay("plan",sum(len(v)for v in neighbors.values()))
    deg_order=None;plan=[]
    if "multiway_degree" in active:
        m.pay("plan",n*n)
        deg_order=tuple(sorted(range(1,n),key=lambda a:(min(len(unary[a,b])for b in neighbors[a]),-len(neighbors[a]),a)))
    if "binary" in active:
        rem=list(s.relations);bound={0}
        m.pay("plan",len(rem)*len(rem))
        while rem:
            def key(r):
                a,b,rows=r;nb=int(a in bound)+int(b in bound)
                avg=len(rows)/max(1,len(idx[a,b])if a in bound else len(idx[b,a]))
                return (-nb,avg,len(rows),a,b)
            nxt=min(rem,key=key);rem.remove(nxt);plan.append(nxt);bound.update(nxt[:2])
    return idx,unary,neighbors,deg_order,plan

def root_feature(s,ctx,root,m):
    idx,unary,neighbors,_,_=ctx;deg=[]
    for v in neighbors[0]:m.pay("plan",2);deg.append(len(idx[0,v].get(root,())))
    m.pay("plan",3+len(deg));scale=1+sum(deg);bucket="high"if sum(deg)>=sum(s.domains[v]for v in neighbors[0])/2 else "low"
    return scale,bucket

def partition(s,ctx,root,arm,m):
    idx,unary,neighbors,deg_order,plan=ctx;n=len(s.domains);assignment=[-1]*n;assignment[0]=root;out=[];start=m.work;t=time.perf_counter_ns()
    if arm.startswith("multiway"):
        order=tuple(range(1,n))if arm=="multiway_natural"else deg_order
        def visit(depth):
            m.pay("join")
            if depth==len(order):emit(assignment,"all",out,m);return
            v=order[depth];sets=[]
            for u in neighbors[v]:
                m.pay("join");sets.append(idx[u,v].get(assignment[u],set())if assignment[u]>=0 else unary[v,u])
            for x in intersect(sets,m):assignment[v]=x;visit(depth+1)
            assignment[v]=-1
        visit(0)
    else:
        def visit(i):
            m.pay("join")
            if i==len(plan):emit(assignment,"all",out,m);return
            a,b,rows=plan[i];x,y=assignment[a],assignment[b]
            if x>=0 and y>=0:
                m.pay("intersection")
                if y in idx[a,b].get(x,set()):visit(i+1)
            elif x>=0 or y>=0:
                u,v,val=(a,b,x)if x>=0 else(b,a,y);m.pay("join")
                for z in idx[u,v].get(val,()):m.pay("join");assignment[v]=z;visit(i+1)
                assignment[v]=-1
            else:raise AssertionError("connected plan lost root")
        visit(0)
    return out,m.work-start,time.perf_counter_ns()-t

def fit():
    rng=random.Random(2027010276);total={f:defaultdict(int)for f in FAMILIES};stats=defaultdict(list)
    for f in FAMILIES:
        for i in range(4):
            s=fixture(rng,f,rng.choice((10,14,18)),"stationary"if i%2==0 else"heterogeneous");m=Meter(10000000);ctx=setup(s,m)
            for root in range(s.domains[0]):
                scale,bucket=root_feature(s,ctx,root,m)
                for a in ARMS:
                    out,c,_=partition(s,ctx,root,a,m);total[f][a]+=c;stats[f,bucket,a].append(c/scale)
    fam={f:min(ARMS,key=lambda a:(total[f][a],ARMS.index(a))) for f in FAMILIES}
    glob=min(ARMS,key=lambda a:(sum(total[f][a]for f in FAMILIES),ARMS.index(a)))
    priors={}
    for f in FAMILIES:
        for bucket in ("low","high"):
            for a in ARMS:
                v=stats[f,bucket,a] or stats[f,"high"if bucket=="low"else"low",a]
                priors[f,bucket,a]=sum(v)/len(v)
    return fam,glob,priors

def run_policy(s,q,family,policy,cap,fam,glob,priors):
    m=Meter(cap);start=time.perf_counter_ns();records=[];out=[];explore=0;counts=defaultdict(int);means={}
    k=3 if family=="triangle"else 4
    expected_edges=set(zip(range(k-1),range(1,k)))|({(0,k-1)}if family!="path4"else set())
    if family not in FAMILIES or len(s.domains)!=k or {(a,b)for a,b,_ in s.relations}!=expected_edges or policy not in ARMS+("fixed_family","fixed_global","cheap_rule","online")or (q.context,q.version,q.purpose)!=(s.context,s.version,"all"):return dict(status="refused",count=None,work=0,records=[])
    try:
        active=(policy,)if policy in ARMS else (fam[family],)if policy=="fixed_family"else (glob,)if policy=="fixed_global"else ("binary","multiway_degree")if policy=="cheap_rule"else ARMS
        ctx=setup(s,m,active);setup_work=m.work
        for root in range(s.domains[0]):
            m.pay("plan");plan_start=m.work;plan_t=time.perf_counter_ns();scale=1;bucket=None
            if policy in ARMS:arm=policy
            elif policy=="fixed_family":arm=fam[family]
            elif policy=="fixed_global":arm=glob
            else:
                scale,bucket=root_feature(s,ctx,root,m)
                if policy=="cheap_rule":
                    m.pay("plan");arm="multiway_degree"if family!="path4"and bucket=="high"else"binary"
                elif policy=="online":
                    m.pay("plan",2*len(ARMS))
                    # At most 6 exploratory root partitions, one per arm/context if encountered.
                    unseen=[a for a in ARMS if counts[bucket,a]==0]
                    if unseen and explore<6:arm=unseen[0];explore+=1
                    else:arm=min(ARMS,key=lambda a:(means.get((bucket,a),priors[family,bucket,a]),ARMS.index(a)))
                else:raise ValueError(policy)
            prep=m.work-plan_start;plan_ns=time.perf_counter_ns()-plan_t
            z,c,ns=partition(s,ctx,root,arm,m);m.pay("output",len(z));out.extend(z)
            if policy=="online":
                update_t=time.perf_counter_ns();m.pay("plan",5);k=(bucket,arm);counts[k]+=1
                # One FIT pseudo-observation, then only actual chosen completed work.
                old=means.get(k,priors[family,bucket,arm]);means[k]=old+(c/scale-old)/(counts[k]+1)
                prep+=5;plan_ns+=time.perf_counter_ns()-update_t
            records.append(dict(root=root,arm=arm,work=c,plan_work=prep,count=len(z),wall_ns=ns,plan_ns=plan_ns))
        assert len({r["root"]for r in records})==len(records)==s.domains[0]
        return dict(status="exact_finite_observed",count=len(out),tuples=tuple(out),work=m.work,cost=m.c,records=records,setup_work=setup_work,explore=explore,wall_ns=time.perf_counter_ns()-start)
    except Limit:return dict(status="deferred",count=None,tuples=None,work=m.work,cost=m.c,records=records,setup_work=locals().get("setup_work"),explore=explore,wall_ns=time.perf_counter_ns()-start)

def run():
    fam,glob,priors=fit();rows=[];ceil=[]
    for name,seed,reps,kind in (("stationary",2027010277,4,"stationary"),("heterogeneous",2027010278,4,"heterogeneous"),("shift",2027010279,2,"shift")):
        rng=random.Random(seed)
        for f in FAMILIES:
            for i in range(reps):
                s=fixture(rng,f,rng.choice((12,16,20)if kind!="shift"else(22,26)),kind);q=Query(s.context,s.version,"all");expected=oracle(s);all_full={}
                policies=list(ARMS)+["fixed_family","fixed_global","cheap_rule","online"]
                for j,cap in enumerate(CAPS):
                    k=(i+j)%len(policies)
                    for policy in policies[k:]+policies[:k]:
                        r=run_policy(s,q,f,policy,cap,fam,glob,priors)
                        if r["status"]=="exact_finite_observed":assert r["count"]==len(expected) and len(set(r["tuples"]))==len(expected) and set(r["tuples"])==set(expected)
                        else:assert r["count"]is None and r["tuples"]is None
                        assert r["work"]<=cap and r["explore"]<=6
                        r.pop("tuples");row=dict(panel=name,family=f,world=i,root_count=s.domains[0],expected=len(expected),cap=cap,policy=policy,**r);rows.append(row)
                        if cap==CAPS[-1]and policy in ARMS:all_full[policy]=r
                # Non-actionable offline ceiling: same shared setup/root visit cost,
                # choose exact cheapest measured arm per completed root partition.
                assert all(len(r["records"])==s.domains[0]for r in all_full.values())
                opt=sum(min(all_full[a]["records"][root]["work"]for a in ARMS)for root in range(s.domains[0]))
                setup=min(r["setup_work"]for r in all_full.values())
                ceil.append(dict(panel=name,family=f,world=i,oracle_work=setup+s.domains[0]+opt+len(expected)))
    return dict(fixed_family=fam,fixed_global=glob,priors={str(k):v for k,v in priors.items()},rows=rows,oracle_ceiling=ceil)
if __name__=="__main__":
    r=run();pathlib.Path("result.json").write_text(json.dumps(r,indent=2));print(r["fixed_family"],r["fixed_global"],len(r["rows"]))
