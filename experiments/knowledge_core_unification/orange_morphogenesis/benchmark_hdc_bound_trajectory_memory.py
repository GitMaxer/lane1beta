"""M287 actual HKB trajectory binding/bundling associative memory.
Each sequence encoded by role Hadamard binding of four isometric physical
state vectors and summed into a single hypervector. Query only prior role;
retrieve one sequence per independent FIT actor, unbind each future role.
Same actor budget and CAL k selection vs raw exact trajectory KNN. No facts
from unbound predictions, no external label, no native output claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from ..hkb.body import _receipt
from .derived_experience_field import signed

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);snapshot=owner.snapshot();_,body=owner.views();records={}
    for k in preds:
        for receipt in by_pred[k]:
            a=body._active.get(receipt[0]);assert a is not None and _receipt(a[0])==receipt and body._atlas.current(body._owner,a[0]);o=a[1]
            # Actual first-window time only; all direct horizon receipts bind
            # same actor/sequence. No first→future values reconstructed.
            if k==preds[0] and o.time%4!=0:continue
            row=records.setdefault((o.group,o.time,o.partition),{});assert k not in row;row[k]=(signed(o.before),signed(o.after))
    fit=[];cal=[];fg=[];cg=[]
    for (g,t,part),row in sorted(records.items()):
        assert set(row)==set(preds);prior=row[preds[0]][0];assert all(np.array_equal(prior,row[k][0]) for k in preds);value=np.stack([prior]+[row[k][1] for k in preds]);(fit if part=='fit' else cal).append(value);(fg if part=='fit' else cg).append(g)
    F=np.stack(fit);C=np.stack(cal);fg=np.asarray(fg);cg=np.asarray(cg);assert not set(fg)&set(cg);_,fr,fc=np.unique(cg,return_inverse=True,return_counts=True);cw=1./fc[fr]
    def loss(a,b,weights):return float(np.average(np.mean((a-b)**2,axis=(1,2)),weights=weights))
    def nearest(score,k):
        # Exactly one best observed sequence per independent FIT group.
        ids=[];seen=set()
        for i in np.argsort(-score,kind='stable'):
            if fg[i] in seen:continue
            seen.add(fg[i]);ids.append(i)
            if len(ids)>=k:break
        return ids
    def raw(query,k):
        out=[]
        for x in query:
            s=-np.sum((F[:,0]-x)**2,axis=1);out.append(F[nearest(s,k),1:].mean(0))
        return np.stack(out)
    out={};ks=(1,3,5,8)
    def choose(name,method,bytes_per):
        opts=[(loss(method(C[:,0],k),C[:,1:],cw),k) for k in ks];err,k=min(opts);p=method(q,k);out[name]=dict(cal_loss=err,k=k,held_joint=loss(p,z[:,1:],w),held_horizons=[float(np.average(np.mean((p[:,j]-z[:,j+1])**2,axis=1),weights=w)) for j in range(3)],logical_float_bytes_per_source=bytes_per)
    choose('raw_knn',raw,4*47*4)
    for width in (128,256,512,1024):
        rng=np.random.default_rng(seed+287001+width);P,_=np.linalg.qr(rng.normal(size=(width,47)),mode='reduced');roles=rng.choice((-1.,1.),size=(4,width));H=F@P.T;B=np.sum(H*roles[None,:,:],axis=1);bn=np.linalg.norm(B,axis=1)
        def query(x,k,decode):
            out=[]
            for v in x:
                h=(v@P.T)*roles[0];score=(B@h)/np.maximum(bn*np.linalg.norm(h),1e-12);ids=nearest(score,k)
                if decode:
                    pooled=B[ids].mean(0);out.append(np.clip((roles[1:]*pooled[None,:])@P,-1,1))
                else:out.append(F[ids,1:].mean(0))
            return np.stack(out)
        choose(f'bound{width}',lambda x,k:query(x,k,True),width*4)
        choose(f'bound_search_exact_payload{width}',lambda x,k:query(x,k,False),width*4+4*47*4)
    cur=q.copy();h=[]
    for j in (1,2,3):cur=models[preds[0]].predict(owner,cur,expected_generation=owner.digest());h.append(float(np.average(np.mean((cur-z[:,j])**2,axis=1),weights=w)))
    assert owner.snapshot() is snapshot
    return dict(seed=seed,fit_sequences=len(F),cal_sequences=len(C),held_sequences=len(he),fit_actor_groups=len(set(fg)),cal_actor_groups=len(set(cg)),source_receipts=len(receipts),recursive_model_horizons=h,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (287101,287111,287121,287131,287141,287151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HKB source trajectory HDC role binding/bundling, one actor vote nearest retrieval, raw KNN/equal source budget, inferred numeric predictions only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
