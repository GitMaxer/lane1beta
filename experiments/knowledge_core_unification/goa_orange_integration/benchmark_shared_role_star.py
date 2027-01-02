"""G54 actual HKB controlled and real descriptor simulated partial-query reads."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA,DEVICES
from .benchmark_observed_facet_bounds import simplex
from .prepared_facet_metric import PreparedFacetMetric
from .shared_query_star import upper_star
from .test_shared_query_star import world_partial_query
from .role_refinement import refine_roles

def simulated(q,x,base,policy,star):
    n,B,D=x.shape[:3];plans=[PreparedFacetMetric(q[j])for j in range(B)];values=np.full_like(x,np.nan)
    lo=np.zeros((n,B));hi=np.empty((n,B));seen=np.zeros((n,B),bool);checks=0
    for j in range(B):hi[:,j]=plans[j].evaluate(values[:1,j])[1][0]
    def read(i,j):
        values[i,j]=x[i,j];l,h,_=plans[j].evaluate(x[i:i+1,j]);lo[i,j]=l[0];hi[i,j]=h[0];seen[i,j]=True
    if policy=='full':
        for j in range(B):
            values[:,j]=x[:,j];l,h,_=plans[j].evaluate(values[:,j]);lo[:,j]=l;hi[:,j]=h;seen[:,j]=True
        calls=B*(n+1)
    else:
        l,h,_=plans[base].evaluate(x[:,base]);lo[:,base]=l;hi[:,base]=h;values[:,base]=x[:,base];seen[:,base]=True;calls=B+n
    def state():
        nonlocal checks
        l=lo.sum(-1);h=hi.sum(-1);done=seen.all(-1);ids=np.flatnonzero(done)
        i=int(min(ids,key=lambda i:(h[i],i)))if len(ids)else None
        if i is None:return l,h,done,None,set()
        rival=np.array([k for k in range(n)if k!=i]);amb=rival[l[rival]<=h[i]]
        if not len(amb):return l,h,done,i,set(rival.tolist())
        if not star or not np.isnan(q).any()or checks+len(amb)*B>4096:return l,h,done,None,set()
        u=np.zeros(len(amb))
        for j in range(B):u+=upper_star(q[j],values[i,j],values[amb,j])
        checks+=len(amb)*B
        dominated=set(rival[l[rival]>h[i]].tolist())|set(amb[u<0].tolist())
        return l,h,done,i if len(dominated)==n-1 else None,dominated
    while True:
        l,h,done,best,dominated=state()
        if best is not None or policy=='full'or calls==B*(n+1):break
        incumbent=min(h[done],default=np.inf)
        todo=[i for i in range(n)if not done[i]and l[i]<=incumbent and i not in dominated]
        if not todo:break
        i=min(todo,key=lambda i:(l[i],i));j=min(np.flatnonzero(~seen[i]),key=lambda j:(-(hi[i,j]-lo[i,j]),j))
        read(i,j);calls+=1
    return calls,best,checks,values.nbytes if star else 0

def controlled():
    rows=[]
    for seed in (22801,22807,22811):
        for n in (8,32,64):
            b,z=world_partial_query(seed,n);ns=b._owner.namespace;before=b.dumps()
            for policy in ('fixed','best_first'):
                for star in (False,True):
                    start=perf_counter();r=refine_roles(b,namespace=ns,blocks=z,budget=3*(n+1),policy=policy,engine='prepared',shared_query=star);ms=(perf_counter()-start)*1000
                    assert r.separated_candidate in (None,z[0].candidates[0].anchor)
                    assert before==b.dumps()
                    rows.append(dict(seed=seed,n=n,policy=policy,star=star,calls=r.hkb_calls,correct=int(r.separated_candidate==z[0].candidates[0].anchor),status=r.status,proofs=len(r.pairwise_proofs),comparisons=r.pairwise_comparisons,value_bytes=r.pairwise_value_bytes,ms=ms))
    return dict(rows=rows,summary={f'{p}/{s}':dict(panels=9,correct=sum(r['correct']for r in rows if r['policy']==p and r['star']==s),calls=sum(r['calls']for r in rows if r['policy']==p and r['star']==s),median_ms=median(r['ms']for r in rows if r['policy']==p and r['star']==s))for p in ('fixed','best_first')for s in (False,True)})

def external(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((5413,5431,5449,5471,5501,5507,5521,5557),(1,3,4,6,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8)).reshape(-1,3,3,3)
        for phase,people in [('CAL',p[5:7]),('HELD',p[7:])]:
            for person in people:
                ids=np.flatnonzero((actor==person)&((activity!=omitted)if phase=='CAL'else True));rng=np.random.default_rng(seed+int(person)*101)
                for trial in range(48):
                    qid,*cid=rng.choice(ids,13,replace=False);full=z[qid];x=z[cid]
                    oracle=int(np.argmin(np.sum((full-x)**2,axis=(1,2,3))))
                    mr=np.random.default_rng(seed+int(person)*20011+trial*97)
                    for maskname in ('random10','whole_device'):
                        mask=mr.random((3,3))<.1 if maskname=='random10'else np.zeros((3,3),bool)
                        if maskname=='whole_device':mask[mr.integers(3)]=True
                        q=full.copy();q[mask]=np.nan
                        for base in range(3):
                            for policy in ('full','lazy'):
                                for star in (False,True):
                                    start=perf_counter();calls,best,checks,mem=simulated(q,x,base,policy,star);ms=(perf_counter()-start)*1000
                                    if best is not None and best!=oracle:raise AssertionError('unsafe geometric separation')
                                    k=f'{phase}/{maskname}/{DEVICES[base]}/{policy}/{star}'
                                    row=summary.setdefault(k,dict(queries=0,partial_queries=0,correct=0,calls=0,checks=0,value_bytes=mem,ms=0.))
                                    row['queries']+=1;row['partial_queries']+=int(mask.any());row['correct']+=int(best==oracle);row['calls']+=calls;row['checks']+=checks;row['ms']+=ms
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual motion descriptors, simulated missing query facets and candidate role reads; repeated actor folds, no HKB source corroboration on external data. Full unmasked descriptor distance oracle tests only geometric correctness.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--controlled',action='store_true');a=p.parse_args()
    print(json.dumps(controlled()if a.controlled else external(load(a.mhealth)),indent=2))
