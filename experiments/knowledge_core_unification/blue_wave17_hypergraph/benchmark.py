"""Independent real HKB owner cohorts; synthetic source facts, no native ticks."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from .hypergraph import fit,observations,predict
FACETS=(8,9,17,27,35,43)

def sample(seed,n,kind):
    rng=np.random.default_rng(seed);x=rng.integers(0,3,size=(n,6));order=rng.permutation(6)
    if kind in ('parity','parity-noisy'):
        for a,b,c in (order[:3],order[3:]):x[:,c]=(x[:,a]+x[:,b])%3
        if kind=='parity-noisy':
            for c in (order[2],order[5]):
                bad=rng.random(n)<.15;x[bad,c]=(x[bad,c]+rng.integers(1,3,size=bad.sum()))%3
    elif kind=='pair':
        for a,b in order.reshape(3,2):x[:,b]=(x[:,a]+1)%3
    elif kind=='dense':
        a,b,c,d,e,f=order;x[:,c]=(x[:,a]+x[:,b])%3;x[:,d]=(x[:,b]+x[:,c])%3;x[:,e]=(x[:,c]+x[:,d])%3;x[:,f]=(x[:,d]+x[:,e])%3
    elif kind!='null':raise ValueError(kind)
    return x,order

def fixture(seed,kind,n=120,m=48,h=72):
    x,order=sample(seed,n+m+h,kind);rng=np.random.default_rng(seed+107);ids=[f"entity-{i:08x}" for i in rng.permutation(n+m+h)]
    def make(start,stop):
        b=KnowledgeBody('observed-cohort',ids[start:stop]+['sensor'],{'sense':ROLES},deep_limit=4096)
        q=[]
        for i in range(start,stop):
            who=ids[i];state={f:tuple(float(j==int(z)) for j in range(3)) for f,z in zip(FACETS,x[i])}
            part='fit' if i<n else 'validate'
            for k in ('a','b'):
                group=f"source-{who}-{k}";b.write(paired('event-'+who,group,part,who,'sense','sensor',{},state))
            q.append(read_packet(who))
        return ExperienceCore(b,'joint-source',scope=HOME[0]),tuple(q)
    owner,queries=make(0,n+m);held,hq=make(n+m,n+m+h)
    return owner,queries[:n],queries[n:],held,hq,order

def run(seed,kind,n=120,m=48,h=72):
    t=time.perf_counter();owner,fq,cq,held,hq,order=fixture(seed,kind,n,m,h);construction=time.perf_counter()-t
    t=time.perf_counter();chosen,models,cal=fit(owner,fq,cq,FACETS);fit_seconds=time.perf_counter()-t
    y=observations(held,hq,FACETS,'validate');rows={k:dict(correct=0,total=0,refused=0,nll=0.,nll_with_uniform_refusal=0.,parameters=v.parameters) for k,v in models.items()}
    for i,r in enumerate(y):
        # independently select one withheld facet; no target identity or correct missing label passed to prediction.
        z=int((i*5+seed)%len(FACETS));cue={f:v for j,(f,v) in enumerate(zip(FACETS,r.labels)) if j!=z}
        for k,model in models.items():
            a=rows[k];status,p=predict(owner,model,cue,location=r.location);a['total']+=1
            if p is None:a['refused']+=1;a['nll_with_uniform_refusal']+=float(np.log(3));continue
            v=p[FACETS[z]];target=r.labels[z];a['correct']+=int(np.argmax(v)==target);a['nll']-=float(np.log(v[target]));a['nll_with_uniform_refusal']-=float(np.log(v[target]))
    return dict(seed=seed,kind=kind,chosen=chosen.method,order=order.tolist(),cal=cal,held=rows,fit_rows=n,cal_rows=m,held_rows=h,actual_hkb_sources=2*(n+m+h),construction_s=construction,fit_s=fit_seconds,source_digest=chosen.source_digest,owner=owner.digest(),native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();rows=[]
    for seed in ((11003,) if a.quick else (11003,11027,11047)):
        for kind in ('parity','pair','null','dense'):
            r=run(seed,kind,72 if a.quick else 120,36 if a.quick else 48,36 if a.quick else 72);rows.append(r);print(seed,kind,r['chosen'],{k:(v['correct'],v['refused']) for k,v in r['held'].items()},flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
