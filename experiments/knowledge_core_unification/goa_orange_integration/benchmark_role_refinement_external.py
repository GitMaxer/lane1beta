"""Simulated role-block reads on actual source-disjoint motion descriptors."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA,DEVICES
from .benchmark_observed_facet_bounds import simplex

def refine(q,x,base,cap,policy,priority=None):
    """No unrequested block value used by the policy; q is already read."""
    n,B=x.shape[:2];pad=3e-8
    if priority is not None and (np.shape(priority)!=(n,B)or not np.isfinite(priority).all()):raise ValueError('finite read-order priority only')
    # Lower from known distances, upper missing candidate simplex per block.
    high0=np.sum(1+np.sum(q*q,axis=-1)-2*q.min(-1),axis=-1)+pad
    low=np.zeros((n,B));high=np.broadcast_to(high0,(n,B)).copy();seen=np.zeros((n,B),bool)
    def read(i,j):
        d=float(np.sum((q[j]-x[i,j])**2));low[i,j]=max(0.,d-pad);high[i,j]=d+pad;seen[i,j]=True
    for i in range(n):read(i,base)
    calls=B+n
    def state():
        l=low.sum(-1);h=high.sum(-1);done=seen.all(-1);indices=np.flatnonzero(done)
        best=int(min(indices,key=lambda i:(h[i],i)))if len(indices)else None
        if best is not None and not np.all(h[best]<np.delete(l,best)):best=None
        return l,h,done,best
    if policy!='best_first':
        if policy=='fixed':schedule=((i,j)for j in range(B)if j!=base for i in range(n))
        else:
            indices=range(n)if policy=='candidate_fixed'else sorted(range(n),key=lambda i:(low[i,base],i))
            schedule=((i,j)for i in indices for j in range(B)if j!=base)
        for i,j in schedule:
            if calls<cap:read(i,j);calls+=1
    else:
        while calls<cap:
            l,h,done,best=state()
            if best is not None:break
            incumbent=min(h[done],default=np.inf);todo=np.flatnonzero(~done&(l<=incumbent))
            if not len(todo):break
            i=int(min(todo,key=lambda i:(l[i],i)));j=int(min(np.flatnonzero(~seen[i]),key=lambda j:(-(high[i,j]-low[i,j])if priority is None else -float(priority[i,j]),j)))
            read(i,j);calls+=1
    l,h,done,best=state()
    return calls,best,int(np.sum(l<=h.min()))

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);rows=[]
    for seed,omitted in zip((5413,5431,5449,5471,5501,5507,5521,5557),(1,3,4,6,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8)).reshape(-1,3,3,3)
        for phase,people in [('CAL',p[5:7]),('HELD',p[7:])]:
            for person in people:
                ids=np.flatnonzero((actor==person)&((activity!=omitted)if phase=='CAL'else True));rng=np.random.default_rng(seed+int(person)*101)
                for trial in range(48):
                    qid,*cid=rng.choice(ids,13,replace=False);q=z[qid];x=z[cid]
                    start=perf_counter();dist=np.sum((q-x)**2,axis=(1,2,3));oracle=int(np.argmin(dist));full_ms=(perf_counter()-start)*1000
                    for base in range(3):
                        start=perf_counter();lc,lb,ls=refine(q,x,base,39,'best_first');lm=(perf_counter()-start)*1000
                        sc,sb,ss=refine(q,x,base,lc,'fixed');oc,ob,os=refine(q,x,base,lc,'candidate_fixed');bc,bb,bs=refine(q,x,base,lc,'base_order')
                        if any(k is not None and k!=oracle for k in (lb,sb,ob,bb)):raise AssertionError('unsafe exclusion')
                        rows.append(dict(seed=seed,phase=phase,person=int(person),base=DEVICES[base],trial=trial,unseen_activity=bool(activity[qid]==omitted),full_calls=39,lazy_calls=lc,fixed_calls=sc,lazy_correct=int(lb==oracle),fixed_correct=int(sb==oracle),ordered_correct=int(ob==oracle),base_correct=int(bb==oracle),lazy_set=ls,fixed_set=ss,full_ms=full_ms,lazy_ms=lm))
    summary={}
    for phase in ('CAL','HELD'):
        for base in DEVICES:
            a=[r for r in rows if r['phase']==phase and r['base']==base]
            summary[f'{phase}/{base}']=dict(queries=len(a),**{k:sum(r[k]for r in a)for k in ('full_calls','lazy_calls','fixed_calls','lazy_correct','fixed_correct','ordered_correct','base_correct')},median_calls=median(r['lazy_calls']for r in a),mean_saved=1-sum(r['lazy_calls']for r in a)/sum(r['full_calls']for r in a),median_full_numeric_ms=median(r['full_ms']for r in a),median_lazy_numeric_ms=median(r['lazy_ms']for r in a),logical_source_value_bytes_ratio=sum(r['lazy_calls']for r in a)/sum(r['full_calls']for r in a))
    return dict(source='https://doi.org/10.24432/C5TW22',source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual motion descriptors, simulated per-device source reads. No actual HKB reader or source corroboration on external data. All query blocks and one candidate block charged; each later simulated call releases only that value. Full vectorized distance baseline. 8 repeated seeds, disjoint participants within splits, no trained selector/label.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args();print(json.dumps(run(load(a.mhealth)),indent=2))
