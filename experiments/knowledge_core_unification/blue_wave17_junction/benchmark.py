import argparse,json,time
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.benchmark import FACETS,sample
from ..blue_wave17_hypergraph.hypergraph import observations
from .junction import fit,infer

def fixture(seed,kind,n=144,m=72,h=96):
    rng=np.random.default_rng(seed);dims=rng.permutation(len(FACETS));x=rng.integers(0,3,size=(n+m+h,len(FACETS)))
    if kind in ('overlap','overlap-noisy'):
        for a,b,c in zip(dims[:-2],dims[1:-1],dims[2:]):
            x[:,c]=(x[:,a]+x[:,b])%3
            if kind=='overlap-noisy':
                bad=rng.random(len(x))<.12;x[bad,c]=(x[bad,c]+rng.integers(1,3,size=bad.sum()))%3
    elif kind=='disjoint':x,dims=sample(seed,len(x),'parity')
    elif kind!='null':raise ValueError(kind)
    ids=[f'entity-{i:08x}' for i in rng.permutation(len(x))]
    def make(start,stop):
        body=KnowledgeBody('overlap-observed',ids[start:stop]+['sensor'],{'sense':ROLES},deep_limit=4096);q=[]
        for i in range(start,stop):
            who=ids[i];state={f:tuple(float(j==int(z)) for j in range(3)) for f,z in zip(FACETS,x[i])};part='fit' if i<n else 'validate'
            for k in ('a','b'):body.write(paired('event-'+who,f'source-{who}-{k}',part,who,'sense','sensor',{},state))
            q.append(read_packet(who))
        return ExperienceCore(body,'overlap-source',scope=HOME[0]),tuple(q)
    owner,q=make(0,n+m);held,hq=make(n+m,n+m+h)
    return owner,q[:n],q[n:],held,hq,dims

def run(seed,kind,cal_slack=0.,exact=False):
    owner,fq,cq,held,hq,dims=fixture(seed,kind);t=time.perf_counter();model,models,cal=fit(owner,fq,cq,FACETS,cal_slack=cal_slack,exact=exact);elapsed=time.perf_counter()-t
    rows=observations(held,hq,FACETS,'validate');rng=np.random.default_rng(seed+981);metrics={k:dict(correct=0,topset_correct=0,ties=0,refused=0,nll=0.,nll_with_uniform_refusal=0.,peak=0,times=[]) for k in models}
    for i,r in enumerate(rows):
        hidden=tuple(sorted(map(int,rng.choice(len(FACETS),1+i%3,replace=False))));targets=tuple(FACETS[j] for j in hidden);cue={f:v for j,(f,v) in enumerate(zip(FACETS,r.labels)) if j not in hidden};y=tuple(r.labels[j] for j in hidden)
        for k,m in models.items():
            t=time.perf_counter();st,q,receipt=infer(owner,m,cue,targets,location=r.location);a=metrics[k];a['times'].append((time.perf_counter()-t)*1e3)
            if q is None:a['refused']+=1;a['nll_with_uniform_refusal']+=len(hidden)*float(np.log(3));continue
            v=float(q[y]);a['nll']-=float(np.log(v));a['nll_with_uniform_refusal']-=float(np.log(v));top=np.isclose(q,q.max(),rtol=0,atol=1e-12);a['ties']+=int(top.sum()>1);a['topset_correct']+=int(top[y]);a['correct']+=int(top[y] and top.sum()==1);a['peak']=max(a['peak'],receipt['peak_tensor_cells'])
    for a in metrics.values():a['median_ms']=float(np.median(a.pop('times')));a['total']=len(rows)
    return dict(seed=seed,kind=kind,chosen=model.method,cal_slack=cal_slack,exact_search=exact,actual_source_records=624,fit_s=elapsed,cal=cal,held=metrics,hidden_order=dims.tolist(),native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--fresh',action='store_true');p.add_argument('--exact',action='store_true');a=p.parse_args();rows=[]
    for seed in ((11369,11383,11393) if a.exact else (11329,11351,11353) if a.fresh else (11311,11317,11321)):
        for kind in ('overlap','overlap-noisy','disjoint','null'):
            r=run(seed,kind,.01 if a.fresh else 0.,a.exact);rows.append(r);print(seed,kind,r['chosen'],{k:(v['correct'],v['refused'],round(v['nll_with_uniform_refusal'],1),v['peak'])for k,v in r['held'].items()},flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
