"""M198 source-local rank-k update/retract of shared signed effect ridge.
Actual source caption keys and measured KIT local root effects. Exact
independent cold-reference comparison; no whole-runtime timing claim.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .signed_effect_memory import observe,SignedEffectMemory
from .intervention_geometry import _pin
from .local_dendritic_intervention import unit

def run(seed,rs,cache,native_pin):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.65*len(groups));fit=set(groups[:nf]);held=set(groups[nf:])
    fi=[i for i,r in enumerate(rs) if r['group'] in fit and any(q in cache for q in r['captions'])];he=[i for i,r in enumerate(rs) if r['group'] in held and any(q in cache for q in r['captions'])]
    if len(fi)<70 or len(he)<10:return dict(seed=seed,qualified=False,counts=[len(fi),len(he)])
    rng.shuffle(fi);rng.shuffle(he);Y=np.stack([effect(r) for r in rs]);scale=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4])
    vv=sorted({v for i in fi for q in rs[i]['captions'] if q in cache for v in features(q,'context_sparse')});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
    for i in fi:
        for t in {v for q in rs[i]['captions'] if q in cache for v in features(q,'context_sparse')}:df[vi[t]]+=1
    idf=np.log((len(fi)+1)/(df+1))+1
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).choice((-1.,1.),size=512) for t in vi])
    def cue(q,d):
        if d==64:return cache[q]['native64']
        v=np.zeros(len(vi))
        for t in features(q,'context_sparse'):
            if t in vi:v[vi[t]]+=1
        z=(v*idf)@H[:,:d]
        return unit(z) if np.linalg.norm(z)>1e-12 else None
    results={}
    for d in (64,128,256,512):
        ep=_pin(('KIT-effect-encoder',seed,d,native_pin,vv,tuple(map(float,idf)),tuple(map(float,scale))))
        obs=[]
        for i in fi:
            z=[cue(q,d) for q in rs[i]['captions'] if q in cache];z=[v for v in z if v is not None]
            if z:obs.append(observe(rs[i]['id'],rs[i]['pin'],z,Y[i]/scale,width=d))
        queries=[(i,cue(q,d)) for i in he[:20] for q in rs[i]['captions'] if q in cache]
        queries=[(i,v) for i,v in queries if v is not None][:36]
        assert len(obs)>=70 and queries
        m=SignedEffectMemory(d,ep,ridge=.2);p=m.transaction(expected=m.pin(),add=obs[:40]);active=list(obs[:40]);pending=list(obs[40:]);checks=[]
        for step in range(18):
            old=[m.query(v,expected=p,expected_encoder=ep) for i,v in queries]
            if step%3==0:
                add=(pending.pop(0),);ret=()
            elif step%3==1:
                r=active[0];ret=((r.source,r.source_pin),);add=()
            else:
                r=active[0];ret=((r.source,r.source_pin),);add=(pending.pop(0),)
            t=time.perf_counter();p2=m.transaction(expected=p,retire=ret,add=add);update=time.perf_counter()-t
            if ret:active.pop(0)
            active.extend(add)
            # Independent stacked-source cold W and inverse, not memory
            # internal cache. This is equivalent state to support next update.
            t=time.perf_counter();U=np.concatenate([np.asarray(o.cues)/np.sqrt(len(o.cues)) for o in active]);B=np.concatenate([np.repeat(np.asarray(o.effect)[None,:],len(o.cues),axis=0)/np.sqrt(len(o.cues)) for o in active]);A=.2*np.eye(d)+U.T@U;P=np.linalg.solve(A,np.eye(d));W=P@(U.T@B);cold=time.perf_counter()-t
            diag=m.diagnostics();assert np.max(abs(W-diag['weight']))<1e-9
            errors=[];deltas=[];stale=0;exact=0
            for (i,v),r0 in zip(queries,old):
                assert m.resolve(r0,v,expected=p2,expected_encoder=ep,expected_receipt=r0.digest()) is None;stale+=1
                r=m.query(v,expected=p2,expected_encoder=ep);pr=m.resolve(r,v,expected=p2,expected_encoder=ep,expected_receipt=r.digest())
                assert pr is not None and not pr.execution_permitted and pr.vector==r.field;exact+=1
                ref=unit(np.asarray(v))@W;err=float(np.max(abs(ref-np.asarray(r.field))));assert err<1e-9;errors.append(err)
                deltas.append(float(np.linalg.norm(np.asarray(r.field)-np.asarray(r0.field))))
            checks.append(dict(step=step,op='replace' if ret and add else 'retire' if ret else 'add',update_seconds=update,cold_inverse_seconds=cold,weight_error=diag['weight_error'],inverse_residual=diag['inverse_residual'],max_query_error=max(errors),exact_proof_resolves=exact,stale_rejected=stale,unrelated_held_changed=sum(v>1e-10 for v in deltas),mean_delta=float(np.mean(deltas)),fallbacks=diag['fallbacks']))
            p=p2
        results[str(d)]=dict(source_count=len(active),queries=len(queries),checks=checks)
    return dict(seed=seed,qualified=True,fit=len(fi),held=len(he),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (198101,198111,198121):
        v=run(seed,rs,cache,native.initial);panels.append(v);print(seed,{d:(len(x['checks']),max(c['weight_error'] for c in x['checks']),np.median([c['cold_inverse_seconds']/c['update_seconds'] for c in x['checks']])) for d,x in v.get('results',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source signed effect memory Woodbury add/retire/replace, complete cold reference float tolerance, current receipts only; global ridge updates may perturb unrelated held cues',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
