"""M208 actual identical caption contrast; source current context gate,
compensating withdrawal preserving qualified surviving contexts;
independent cold replay comparison. Prior odd-prefix read is not used to
train source field but may be protected on later explicit retirement.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect
from .benchmark_kit_local_effect_charts import pre
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
from .context_effect_memory import observe,ContextEffectMemory
from .intervention_geometry import _pin
def run(rs,cache,seed):
    forms=collections.defaultdict(list)
    for i,r in enumerate(rs):
        for q in r['captions']:
            if q in cache:forms[q].append(i)
    p0=np.stack([r['p0'] for r in rs]);p1=np.stack([r['p1'] for r in rs]);Y=np.stack([effect(r) for r in rs]);rng=np.random.default_rng(seed)
    P=rng.choice((-1.,1.),size=(512,p0.shape[1]))/np.sqrt(p0.shape[1]);C=rng.choice((-1.,1.),size=(512,64))/8
    results=[]
    for q,ids in forms.items():
        for k,i in enumerate(ids):
            for j in ids[:k]:
                if rs[i]['group']==rs[j]['group'] or not np.any(abs(Y[i]-Y[j])>=np.array([.35,.35,np.pi/4])):continue
                old=[v for v,r in enumerate(rs) if r['group'] not in (rs[i]['group'],rs[j]['group'])]
                if len(old)<8:continue
                mu=p0[old].mean(0);sd=np.maximum(p0[old].std(0),.05);ys=np.maximum(Y[old].std(0),[.35,.35,np.pi/4]);target=Y[[i,j]]/ys
                h=unit(C@unit(cache[q]['native64']));z0=np.stack([unit(P@((p0[v]-mu)/sd)) for v in (i,j)]);z1=np.stack([unit(P@((p1[v]-mu)/sd)) for v in (i,j)])
                ep=_pin(('KIT-context-effect-encoder',seed,rs[i]['pin'],rs[j]['pin'],tuple(map(float,mu)),tuple(map(float,sd))))
                obs=[observe(rs[v]['id'],rs[v]['pin'],h,[z0[a]],target[a],width=512) for a,v in enumerate((i,j))]
                res={}
                for mode in ('cue','physical','bound','concat'):
                    m=ContextEffectMemory(obs,ep,width=512,mode=mode,support=.8,margin=.05);p=m.pin()
                    receipts=[m.query(h,z,expected=p,expected_encoder=ep) for z in z1]
                    # Require true closest context source, no held effect at
                    # query; proof identifies actual observed source.
                    correct=sum(r is not None and r.source_hash==obs[a].digest() for a,r in enumerate(receipts))
                    qualified=sum(r is not None for r in receipts)
                    prior=[(r,h,z) for r,z in zip(receipts,z1) if r is not None]
                    before=m.infer(h,z1[1]);ret=m.retire(obs[0].source,obs[0].source_pin,expected=p,observed=prior)
                    p2=m.pin();stale=0
                    for r,z in zip(receipts,z1):
                        if r is not None:assert m.resolve(r,h,z,expected=p2,expected_encoder=ep,expected_receipt=r.digest()) is None;stale+=1
                    retired_refused=m.query(h,z1[0],expected=p2,expected_encoder=ep) is None
                    surviving=m.query(h,z1[1],expected=p2,expected_encoder=ep);after=m.infer(h,z1[1])
                    if receipts[1] is not None and receipts[1].source_hash==obs[1].digest():
                        assert np.max(abs(np.asarray(before)-np.asarray(after)))<1e-8
                    cold=ContextEffectMemory((obs[1],),ep,width=512,mode=mode,support=.8,margin=.05)
                    cold_after=cold.infer(h,z1[1]);cold_delta=float(np.linalg.norm(np.asarray(cold_after)-np.asarray(before)))
                    res[mode]=dict(qualified=qualified,correct_context=correct,retired_refused=retired_refused,surviving=surviving is not None,stale_rejected=stale,actual_protected_query_exact=bool(receipts[1] is not None and receipts[1].source_hash==obs[1].digest() and np.max(abs(np.asarray(before)-np.asarray(after)))<1e-8),cold_surviving_delta=cold_delta,**{k:v for k,v in ret.items() if k!='pin'})
                results.append(res)
    return dict(seed=seed,contrasts=len(results),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1)
        if z is not None and w is not None:r2.append(dict(r,p0=z,p1=w))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (205101,205111,205121):
        v=run(r2,cache,seed);panels.append(v);print(seed,v['contrasts'],{m:sum(r[m]['compensation_applied'] for r in v['results']) for m in ('cue','physical','bound','concat')},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual same-caption physical contrast, current observed context qualification and explicit selective compensating withdrawal preserving prior surviving measured read; not strict counterfactual erasure',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
