"""Independent actual source dev/cal guard for inherited feature17.
No refit and no held error threshold tuning. Conservative per-domain alpha
interval under exchangeability assumption; failure means refusal.
"""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from time import perf_counter
from itertools import product,combinations
import math,json
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import World,Sample,SCHEMA,request,coordinates
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import train,predict,HistoryIndex,route
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_active_calibration_jan01.fixture import select_domain,filter_rule
from ..purple_hkb_patch_bank_jan01.bank import heap
from .domains import DOMAINS,D,slot,slots
EPS=1e-6;DELTA=.10;N=16
def rule_formula(seed,cell):
    rng=np.random.default_rng(seed)
    for n in SHAPE:rng.uniform(-np.pi,np.pi,n);rng.choice([-1,1],n)
    a=.10*rng.uniform(-1,1,4);b=.08*rng.uniform(-1,1,4);c=.10*rng.uniform(-1,1,(4,4));d=.06*rng.uniform(-1,1,(4,2))
    return .5+a[cell[0]]+b[cell[1]]+c[cell[2],cell[4]]+d[cell[3],cell[5]]
def plan(seed,occupied):
    rng=np.random.default_rng(seed+88001);out={"fit":[],"validate":[]}
    for i,b in enumerate(DOMAINS):
        pool=[c for c in product(*map(range,SHAPE))if b.contains(c) and c not in occupied]
        pool=[pool[int(j)]for j in rng.permutation(len(pool))]
        # Independently partition the candidate addresses before selecting
        # exact categorical support; never use values or model errors.
        for part,items in (("fit",pool[::2]),("validate",pool[1::2])):
            selected=[]
            for _ in range(N):
                def score(v):
                    missing=sum(not any(x[k]==v[k]for x in selected)for k in range(len(SHAPE)))
                    pairs=sum(not any(x[k]==v[k]and x[j]==v[j]for x in selected)for k,j in combinations(range(len(SHAPE)),2))
                    return missing,pairs
                c=max(items,key=score);items.remove(c);selected.append(c)
            out[part]+=selected
    assert len({c for v in out.values()for c in v})==2*D*N
    return out
def author(seed,cell,part):
    k=int(np.ravel_multi_index(cell,SHAPE));rng=np.random.default_rng(seed*4096+k+30000000)
    def state():
        p=np.roll(np.array([.62,.26,.12]),int(rng.integers(3)))+rng.uniform(-.015,.015,3)
        return {17:tuple(map(float,p/p.sum()))}
    p0,p1,p2=state(),state(),state();p=np.asarray(p2[17]);a=rule_formula(seed,cell);q={17:tuple(map(float,(1-a)*p+a*np.roll(p,1)))}
    tag=f"guard-{'dev'if part=='fit'else'cal'}-{k}"
    return Sample(cell,tuple(f"{tag}-{j}"for j in range(4)),f"ctx-{cell[1]}",(700 if part=="fit"else 900)+cell[0]+4*(k%5),part,(p0,p1,p2,q),tag)
WIRE=Struct("<BHHdd32s")
@dataclass(frozen=True,slots=True)
class Guard:
    inherited:object
    tape:object
    source_token:object
    source_proof:bytes
    table:bytes
    def current(self):
        return self.inherited.current()and self.tape.current()and self.tape.token is self.source_token and self.tape.roots_for(17)[1]==self.source_proof
    def allows(self,cell):
        return self.current()and bool(WIRE.unpack_from(self.table,slot(cell)*WIRE.size)[0])
def calibration(inherited,tape):
    require(inherited.current() and inherited.feature==17 and tape.current() and inherited.tape.owner is not tape.owner,"independent guard source")
    data,groups=tape.arrays(17)
    require(not set(groups)&set(inherited.groups),"guard groups overlap training")
    oldents=inherited.tape._entities;newents=tape._entities
    require(not set(oldents)&set(newents),"guard entities overlap training")
    rows=[];result=[]
    for i in range(D):
        errors=[];ns=[];full=[];sample=[]
        for part in ("fit","validate"):
            x,y=data[part];m=slots(x)==i;x=x[m];y=y[m];pred=inherited.spec.predict(x);e=np.abs(pred-y);errors.append(e);ns.append(len(x))
            full.append(all(set(map(int,np.unique(x[:,k])))==set(v)for k,v in enumerate(DOMAINS[i].levels())))
            sample.extend((part,tuple(map(int,c)),float(v).hex())for c,v in zip(x,y,strict=True))
        dev,cal=errors;n=len(cal);rank=int(math.ceil((n+1)*(1-DELTA)));q=float(np.sort(cal)[rank-1])if 0<rank<=n else float("inf")
        worst=float(dev.max())if len(dev)else float("inf")
        ok=bool(min(ns)>=12 and all(full)and np.isfinite(dev).all()and np.isfinite(cal).all()and worst<=EPS and q<=EPS)
        proof=sha256(encode([tape.roots_for(17)[1].hex(),i,sorted(sample)])).digest()
        rows.append((int(ok),ns[0],ns[1],worst,q,proof));result.append(dict(i=i,active=ok,dev=ns[0],cal=ns[1],support=full,dev_max=worst,cal_quantile=q,rank=rank))
    g=Guard(inherited,tape,tape.token,tape.roots_for(17)[1],b"".join(WIRE.pack(*r)for r in rows))
    return g,result
def run(seed):
    w=World(seed);block,_=select_domain([s.cell for s in w.fit],[s.cell for s in w.cal])
    if block:
        w.fit=[filter_rule(s,block)for s in w.fit];w.cal=[filter_rule(s,block)for s in w.cal];w.held=[filter_rule(s,block)for s in w.held]
    w.initial();w.extend();PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration);_,reports,laws,_,_=train(g.tape,seed)
    assert 17 in laws;inherited=laws[17]
    # Verify correct synthetic oracle on actual existing source fit
    # (does not select/modify inherited model).
    data,_=g.tape.arrays(17);x,y=data["fit"];assert max(abs(rule_formula(seed,c)-v)for c,v in zip(x,y,strict=True))<1e-8
    selected=plan(seed,{s.cell for s in w.fit+w.cal+w.held})
    samples={part:[author(seed,c,part)for c in cs]for part,cs in selected.items()}
    o=KnowledgeBody(f"rule-guard-{seed}",[i for group in samples.values()for s in group for i in s.ids],SCHEMA,deep_limit=2048)
    t=perf_counter();w.install(o,samples["fit"],(0,1,2),"guard-dev");w.install(o,samples["validate"],(0,1,2),"guard-cal");PersistentAtlas.attach(o);tg=TapeGate(o);source_ms=(perf_counter()-t)*1000
    t=perf_counter();guard,metrics=calibration(inherited,tg.tape);guard_ms=(perf_counter()-t)*1000
    assert guard.current()
    joint=heap((inherited,guard),{id(g.tape),id(tg.tape),id(tg.tape.token)})
    require(joint<=4096,"combined inherited rule+guard cap")
    held=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    _,_,_,_,truth=law_facts(w,held);history=HistoryIndex.issue(w.prefix)
    pred=near=retained=retained_near=0;worst=0.;rw=0.
    # Held truth or inherited held errors have never been used above.
    for i,s in enumerate(w.held):
        req=request(s);r=predict(held,req,17,inherited,history)
        if r.status!="hypothesis":continue
        pred+=1;e=float(np.max(np.abs(np.asarray(r.weights)-truth[i])));worst=max(worst,e);near+=e<1e-6
        a=route(w.prefix,req.first);b=route(w.prefix,req.second);cell=coordinates(a.row,b.row,req.target,w.prefix.roles)
        if guard.allows(cell):retained+=1;retained_near+=e<1e-6;rw=max(rw,e)
    baseline_check=exact_tape(tg.tape,True);source_memory=tape_memory(tg)
    # Independent guard receipt removal invalidates only this guard, not
    # inherited training-source law. Reacquire same values at next revision;
    # old guard token remains stale, explicit fresh guard must be issued.
    s=samples["validate"][0];sid=s.tag+"-event-2.guard-cal-red";old_sem=tg.tape.roots_for(17)[0]
    tg.transact([Revoke(_receipt(o._active[sid][0]))]);assert not guard.current()and inherited.current()
    tg.transact([Write(paired(s.tag+"-event-2","guard-cal-red","validate",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                              place=("lab",s.context,s.time),revision=1),0)])
    assert tg.tape.roots_for(17)[0]==old_sem and not guard.current()
    new_guard,new_metrics=calibration(inherited,tg.tape);assert new_guard.current()and new_metrics==metrics and not guard.current()
    aba=dict(old_guard_stale=True,semantic_restored=True,new_provenance=new_guard.source_proof!=guard.source_proof,
             identical_admission=True,source_check=exact_tape(tg.tape,True))
    return dict(seed=seed,inherited_family=inherited.spec.family,inherited_rank=inherited.spec.rank,guard=metrics,
                independent_source_chains=2*D*N,source_receipts=2*D*N*6,source_ms=source_ms,guard_ms=guard_ms,
                source_check=baseline_check,source_memory=source_memory,aba=aba,joint_rule_guard_heap=joint,extra_guard_heap=heap(guard,{id(inherited),id(tg.tape),id(tg.tape.token)}),
                inherited_heap=heap(inherited,{id(g.tape)}),held=dict(inherited_pred=pred,inherited_near=near,inherited_max=worst,
                retained=retained,retained_near=retained_near,retained_max=rw,refused=pred-retained),same_inherited_spec=True,
                interval=dict(eps=EPS,delta=DELTA,exchangeability_only=True,not_simultaneous=True))
if __name__=="__main__":
    import sys
    for seed in (277203,278211,278213):
        if len(sys.argv)>1 and seed!=int(sys.argv[1]):continue
        print(json.dumps(run(seed)),flush=True)
