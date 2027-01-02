"""G58 actual controlled HKB and held motion partial-query simulated reads."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .role_refinement import refine_roles
from .test_shared_query_star import world_partial_query
from .benchmark_mhealth_context import load,SOURCE_SHA,DEVICES
from .benchmark_observed_facet_bounds import simplex
from .prepared_facet_metric import PreparedFacetMetric
from .shared_query_star import upper_star
from .star_improvement_ceiling import observed_ceiling

def comparable(r):
    return replace(r,pairwise_comparisons=0,pairwise_reused=0,pairwise_ceiling_bytes=0,pairwise_ceiling_skipped=0)
def controlled():
    rows=[]
    for seed in (23041,23043,23047):
        for n in (8,32,64,128):
            for weighted in (False,True):
                body,z=world_partial_query(seed,n);ns=body._owner.namespace
                if weighted:z=(replace(z[0],weights=(8.,8.)),*z[1:])
                before=body.dumps();budget=3*(n+1)
                for cap in (4096,65536):
                    out={};ms={}
                    for ceiling in (False,True):
                        t=perf_counter();r=refine_roles(body,namespace=ns,blocks=z,budget=budget,engine='prepared',shared_query=True,star_comparison_cap=cap,star_ceiling=ceiling);ms[ceiling]=(perf_counter()-t)*1000;out[ceiling]=r
                    a,c=out[False],out[True]
                    if cap==65536:assert comparable(a)==comparable(c)
                    assert body.dumps()==before and all(x.separated_candidate in(None,z[0].candidates[0].anchor)for x in(a,c))
                    rows.append(dict(seed=seed,n=n,weighted=weighted,cap=cap,exact=int(comparable(a)==comparable(c)),reference_calls=a.hkb_calls,ceiling_calls=c.hkb_calls,reference_correct=int(a.separated_candidate==z[0].candidates[0].anchor),ceiling_correct=int(c.separated_candidate==z[0].candidates[0].anchor),reference_terms=a.pairwise_comparisons,ceiling_terms=c.pairwise_comparisons,skipped_terms=c.pairwise_ceiling_skipped,added_bytes=c.pairwise_ceiling_bytes,reference_ms=ms[False],ceiling_ms=ms[True]))
    summary={}
    for cap in (4096,65536):
        for w in (False,True):
            rr=[r for r in rows if r['cap']==cap and r['weighted']==w]
            summary[f'{cap}/{w}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('exact','reference_calls','ceiling_calls','reference_correct','ceiling_correct','reference_terms','ceiling_terms','skipped_terms')},median_speed=median(r['reference_ms']/r['ceiling_ms']for r in rr),wins=sum(r['reference_ms']>r['ceiling_ms']for r in rr))
    return dict(caveat='Actual HKB controlled source-current tests; exact high-cap parity excluding work telemetry, safe capped fallback; no authority for unread.',rows=rows,summary=summary)

def simulate(q,x,base,ceiling):
    n,B,D=x.shape[:3];plans=[PreparedFacetMetric(q[j])for j in range(B)];values=np.full_like(x,np.nan)
    lo=np.zeros((n,B));hi=np.empty((n,B));seen=np.zeros((n,B),bool);checks=skipped=0
    potential=np.zeros(n);qm=np.isnan(q).all(-1);w=np.ones(D);margin=4e-8*B*D
    for j in range(B):hi[:,j]=plans[j].evaluate(values[:1,j])[1][0]
    def read(i,j):
        values[i,j]=x[i,j];l,h,_=plans[j].evaluate(x[i:i+1,j]);lo[i,j]=l[0];hi[i,j]=h[0];seen[i,j]=True
        if ceiling:potential[i]+=observed_ceiling(qm[j],x[i:i+1,j],w)[0]
    l,h,_=plans[base].evaluate(x[:,base]);lo[:,base]=l;hi[:,base]=h;values[:,base]=x[:,base];seen[:,base]=True;calls=B+n
    if ceiling:potential+=observed_ceiling(qm[base],x[:,base],w)
    while True:
        l=lo.sum(-1);h=hi.sum(-1);done=seen.all(-1);ids=np.flatnonzero(done);best=None;dominated=set()
        i=int(min(ids,key=lambda i:(h[i],i)))if len(ids)else None
        if i is not None:
            rival=np.array([k for k in range(n)if k!=i]);amb=rival[l[rival]<=h[i]]
            if not len(amb):best=i
            elif qm.any():
                if ceiling:
                    keep=h[i]-l[amb]<=potential[amb]+margin;skipped+=int((~keep).sum())*B;amb=amb[keep]
                u=np.zeros(len(amb))
                if len(amb):
                    for j in range(B):u+=upper_star(q[j],values[i,j],values[amb,j])
                    checks+=len(amb)*B
                dominated=set(rival[l[rival]>h[i]].tolist())|set(amb[u<0].tolist())
                if len(dominated)==n-1:best=i
        if best is not None or calls==B*(n+1):return calls,best,checks,skipped
        incumbent=min(h[done],default=np.inf)
        todo=[i for i in range(n)if not done[i]and l[i]<=incumbent and i not in dominated]
        if not todo:return calls,best,checks,skipped
        i=min(todo,key=lambda i:(l[i],i));j=min(np.flatnonzero(~seen[i]),key=lambda j:(-(hi[i,j]-lo[i,j]),j))
        read(i,j);calls+=1

def external(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((5413,5431,5449,5471,5501,5507,5521,5557),(1,3,4,6,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8)).reshape(-1,3,3,3)
        for person in p[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(48):
                qid,*cid=rng.choice(ids,13,replace=False);full=z[qid];x=z[cid]
                oracle=int(np.argmin(np.sum((full-x)**2,axis=(1,2,3))))
                mr=np.random.default_rng(seed+int(person)*20011+trial*97)
                for maskname in ('random10','whole_device'):
                    mask=mr.random((3,3))<.1 if maskname=='random10'else np.zeros((3,3),bool)
                    if maskname=='whole_device':mask[mr.integers(3)]=True
                    q=full.copy();q[mask]=np.nan
                    for base in range(3):
                        outcomes={}
                        for ceiling in (False,True):
                            t=perf_counter();calls,best,checks,skip=simulate(q,x,base,ceiling);ms=(perf_counter()-t)*1000
                            assert best is None or best==oracle
                            outcomes[ceiling]=(calls,best)
                            k=f'{maskname}/{DEVICES[base]}/{ceiling}';row=summary.setdefault(k,dict(queries=0,correct=0,calls=0,checks=0,skipped=0,ms=0.))
                            row['queries']+=1;row['correct']+=int(best==oracle);row['calls']+=calls;row['checks']+=checks;row['skipped']+=skip;row['ms']+=ms
                        assert outcomes[False]==outcomes[True]
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual motion descriptors, simulated missing query facets and candidate role reads; same G54 held folds and masks; exact scheduling parity and full unmasked oracle, not semantic or HKB source authority.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--controlled',action='store_true');a=p.parse_args()
    print(json.dumps(controlled()if a.controlled else external(load(a.mhealth)),indent=2))
