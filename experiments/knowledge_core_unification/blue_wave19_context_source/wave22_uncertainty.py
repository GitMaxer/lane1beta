"""Partial real source revisions and source-disjoint calibrated uncertainty.
A probability set is not a native answer; never write a predicted class to M.
Exact authority can refuse a context whose observations are genuinely mixed.
Measure whether a soft posterior beats a calibrated hard/typed comparator.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .fixture import design,source_fixture,Source
from .context_reference_lease import compile,advance,ALL
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import paired
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave18_ca3_source_gate.gate import require

def partial(owner,context,facet,rate,salt):
    _,body=owner.views();packets=[];events=set()
    for _,r in body._active.values():
        if r.context!=context:continue
        # Both corroborating groups revise together. Independent held entities
        # use the same generating policy, not the same IDs or source receipts.
        u=int(sha256(f'{salt}:{r.event}'.encode()).hexdigest()[:16],16)/2**64
        if u>=rate:continue
        a=dict(r.after);lab=a[facet].index(1.0);a[facet]=tuple(float(j==(lab+1)%3)for j in range(3));events.add(r.event)
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),a,place=(r.scope,r.context,r.time),revision=r.revision+1))
    require(len(packets)==2*len(events) and bool(events),'paired real revisions')
    for i in range(0,len(packets),256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    return len(packets)

def conformal_quantile(prob,y,alpha=.1):
    a=1-np.asarray(prob)[np.arange(len(y)),y];n=len(a);k=math.ceil((n+1)*(1-alpha))
    return float(np.sort(a)[k-1])if k<=n else 1.

def metrics(prob,y,q):
    p=np.asarray(prob);y=np.asarray(y,dtype=int);pred=p.argmax(axis=1);sets=p>=1-q-1e-12
    one=sets.sum(axis=1)==1;covered=sets[np.arange(len(y)),y];correct=pred==y
    return dict(n=len(y),nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),brier=float(((p-np.eye(3)[y])**2).sum(axis=1).mean()),top1=int(correct.sum()),covered=int(covered.sum()),singleton=int(one.sum()),singleton_correct=int((one&covered).sum()),mean_set=float(sets.sum(axis=1).mean()),q=q)

def extract(owner,queries,source,partition,c):
    out=[]
    for r in observations(owner,queries,FACETS,partition):
        x,y,z=(r.labels[FACETS.index(v)]for v in source.axes)
        out.append(((x,y,c),z,r.entity))
    return out

def evaluate(seed,rate):
    _,old,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==old.owner.digest(),'canonical M0 replica')
    ctx=seed%3;M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());n=partial(M1,old.locations[ctx][1],old.axes[2],rate,seed+89);h=partial(U1,old.locations[ctx][1],old.axes[2],rate,seed+89)
    models,fit_audit=fit(M1,C,FACETS);m=models['local_shared_theta'];require(m.topology==old.model.topology,'fixed theta under uncertainty')
    new=Source(M1,m,old.axes,m.locations);P0={k:np.asarray(old.posterior(k))for k in ALL};P1={k:np.asarray(new.posterior(k))for k in ALL}
    result=dict(seed=seed,rate=rate,context=ctx,source_revisions=n,held_revisions=h,M0=M0.digest(),M1=M1.digest(),theta_same=True,source_pin=m.source_pin,rows=[],contexts=[])
    # Exact lease refuses mixed observations. Record instead of overriding.
    try:
        g=tuple(c[2]for c in C);lease=compile(old,g,seed);advance(old,new,lease,g);result['exact_lease']='admitted'
    except ValueError as e:result['exact_lease']='refused: '+str(e)
    for c in range(3):
        F=extract(M1,C[c][0],new,'fit',c);T=extract(M1,C[c][1],new,'validate',c);G=extract(M1,C[c][2],new,'validate',c);Y=extract(U1,H[c],new,'validate',c)
        require(len(set(r[2]for r in F+T+G+Y))==len(F+T+G+Y),'source disjoint FIT/CAL/GUARD/HELD')
        counts=Counter((k,z)for k,z,_ in F);flat={key:np.asarray([counts[key,j]+1/27 for j in range(3)],float)for key in ALL if key[2]==c}
        flat={k:v/v.sum()for k,v in flat.items()}
        # Strong hard typed control: argmax per key, one common calibrated
        # confidence per context, FIT only (Laplace posterior for correctness).
        hard_conf=(1+sum(P1[k].argmax()==z for k,z,_ in F))/(2+len(F))
        hard={k:np.eye(3)[P1[k].argmax()]*hard_conf+(1-np.eye(3)[P1[k].argmax()])*(1-hard_conf)/2 for k in flat}
        model={'M1_soft':P1,'frozen_M0':P0,'typed_flat':flat,'hard_typed':hard}
        rec=dict(context=c,guard_source_gain=fit_audit['local_shared_theta'][c]['gain_lower'],calibration_count=len(T),models={})
        for name,tab in model.items():
            pro=lambda data:np.asarray([tab[k]for k,_,_ in data]);labels=lambda data:np.asarray([z for _,z,_ in data],int)
            q=conformal_quantile(pro(T),labels(T))
            rec['models'][name]={'guard':metrics(pro(G),labels(G),q),'held':metrics(pro(Y),labels(Y),q)}
        result['contexts'].append(rec)
        q=rec['models']['M1_soft']['guard']['q']
        for k in flat:
            p=P1[k];result['rows'].append(dict(key=k,p0=P0[k].tolist(),p1=p.tolist(),flat=flat[k].tolist(),protected=bool(np.array_equal(P0[k],p)),prediction_set=np.flatnonzero(p>=1-q-1e-12).tolist(),support=int(sum(counts[k,j]for j in range(3)))))
    result['protected_exact']=sum(r['protected']for r in result['rows']if r['key'][2]!=ctx)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[11401,11407,11411,11417]);a=p.parse_args()
    res=[]
    for seed in a.seeds:
        for rate in (.2,.45,.7):
            try:r=evaluate(seed,rate)
            except Exception as e:r=dict(seed=seed,rate=rate,error=type(e).__name__+': '+str(e))
            res.append(r);a.out.write_text(json.dumps(res,indent=2,allow_nan=False));print(seed,rate,r.get('exact_lease',r.get('error')),flush=True)
