"""M210 same actual caption and distinct before context; explicit\nexternal correction of a simulated mispaired source effect, protects other\nmeasured context; no actual detection of false narrator.\n"""
import argparse,json,collections
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect
from .benchmark_kit_local_effect_charts import pre
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
from .context_effect_memory import observe,ContextEffectMemory
from .context_effect_revision import revise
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
                # Explicit simulator misassigns B observed effect to A;
                # corrected source from A's actual measured prior motion.
                old_pin=_pin(('simulated-mispaired-source',rs[i]['pin'],rs[j]['pin']))
                obs=[observe(rs[i]['id'],old_pin,h,[z0[0]],target[1],width=512),observe(rs[j]['id'],rs[j]['pin'],h,[z0[1]],target[1],width=512)]
                replacement=observe(rs[i]['id'],rs[i]['pin'],h,[z0[0]],target[0],width=512)
                res={}
                for mode in ('cue','physical','bound','concat'):
                    m=ContextEffectMemory(obs,ep,width=512,mode=mode,support=.8,margin=.05);p=m.pin()
                    receipts=[m.query(h,z,expected=p,expected_encoder=ep) for z in z1]
                    prior=[(r,h,z) for r,z in zip(receipts,z1) if r is not None]
                    before=m.infer(h,z1[1]);before_a=m.infer(h,z1[0])
                    ret=revise(m,obs[0].source,obs[0].source_pin,replacement,expected=p,observed=prior)
                    p2=m.pin();stale=0
                    for r,z in zip(receipts,z1):
                        if r is not None:assert m.resolve(r,h,z,expected=p2,expected_encoder=ep,expected_receipt=r.digest()) is None;stale+=1
                    new=m.query(h,z1[0],expected=p2,expected_encoder=ep);other=m.query(h,z1[1],expected=p2,expected_encoder=ep)
                    after=m.infer(h,z1[1]);after_a=m.infer(h,z1[0])
                    assert np.max(abs(np.asarray(before)-np.asarray(after)))<1e-8
                    correct=bool(new is not None and new.source_hash==replacement.digest() and np.max(abs(np.asarray(new.vector)-target[0]))<1e-7)
                    res[mode]=dict(stale_rejected=stale,correct_qualified=correct,other_qualified=other is not None,before_actual_mse=float(np.mean((np.asarray(before_a)-target[0])**2)),after_actual_mse=float(np.mean((np.asarray(after_a)-target[0])**2)),other_exact=bool(np.max(abs(np.asarray(before)-np.asarray(after)))<1e-8),**{k:v for k,v in ret.items() if k!='pin'})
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
        v=run(r2,cache,seed);panels.append(v);print(seed,v['contrasts'],{m:sum(r[m]['corrected'] for r in v['results']) for m in ('cue','physical','bound','concat')},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual identical caption across contexts, simulated mispaired source corrected to actual measured prior effect, explicit constrained update and old source decline if infeasible',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
