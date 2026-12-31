"""M292 prospective source-current active observation timing.
Equal one measured state per held real trajectory, queried only at step1 or
2. Prior-only CAL policy predicts whether early/late observation helps
remaining forecast (not a future oracle). Compare static schedule and no
observation. Source model unchanged; acquired state is a new query prior,
not silently admitted as factual knowledge. Offline matched teacher audit.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);m=models[preds[0]];g=owner.digest();snapshot=owner.snapshot();C=np.stack([seq[i]['values'] for i in ca]);G=np.asarray([seq[i]['group'] for i in ca]);_,rev,cnt=np.unique(G,return_inverse=True,return_counts=True);cw=1./cnt[rev]
    def forecast(q):
        x=q;pred=[]
        for _ in range(3):x=m.predict(owner,x,expected_generation=g);pred.append(x)
        return np.stack(pred,axis=1)
    def candidate_paths(actual):
        base=forecast(actual[:,0]);early=base.copy();early[:,1]=m.predict(owner,actual[:,1],expected_generation=g);early[:,2]=m.predict(owner,early[:,1],expected_generation=g);late=base.copy();late[:,2]=m.predict(owner,actual[:,2],expected_generation=g)
        # Predictions at each horizon are formed BEFORE observation at that
        # horizon. We never score the acquired measurement as a forecast.
        loss=lambda x:np.mean((x-actual[:,1:])**2,axis=(1,2))
        q=actual[:,0];f=base;F=np.column_stack((np.linalg.norm(q,axis=1),np.linalg.norm(f[:,0]-q,axis=1),np.linalg.norm(f[:,1]-f[:,0],axis=1),np.linalg.norm(f[:,2]-f[:,1],axis=1),np.linalg.norm(f[:,2]-q,axis=1)))
        return base,early,late,loss(base),loss(early),loss(late),F
    cb,ce,cl,cz,cel,cll,F=candidate_paths(C)
    candidates=[('early',None,None),('late',None,None)]
    for k in range(F.shape[1]):
        for value in np.quantile(F[:,k],[.25,.5,.75]):candidates.extend([('le',k,float(value)),('gt',k,float(value))])
    def mask(F,option):
        op,k,value=option
        if op=='early':return np.ones(len(F),dtype=bool)
        if op=='late':return np.zeros(len(F),dtype=bool)
        return F[:,k]<=value if op=='le' else F[:,k]>value
    def objective(option):return float(np.average(np.where(mask(F,option),cel,cll),weights=cw))
    pick=min(candidates,key=objective);static=min(candidates[:2],key=objective)
    # Held teacher used ONLY to calculate matched counterfactuals; schedule
    # uses initial prior and recursively inferred states above, no held target.
    b,e,l,nl,el,ll,H=candidate_paths(z);actual=mask(H,pick);st=mask(H,static)
    def metric(pred):return dict(joint_mse=float(np.average(np.mean((pred-z[:,1:])**2,axis=(1,2)),weights=w)),horizon=[float(np.average(np.mean((pred[:,k]-z[:,k+1])**2,axis=1),weights=w)) for k in range(3)])
    out=dict(no_observation=metric(b),always_early=metric(e),always_late=metric(l),cal_static=metric(np.where(st[:,None,None],e,l)),adaptive=metric(np.where(actual[:,None,None],e,l)),offline_oracle=metric(np.where((el<ll)[:,None,None],e,l)))
    assert owner.snapshot() is snapshot;return dict(seed=seed,held_sequences=len(he),held_groups=len(sets[2]),fit_sequences=len(fi),cal_sequences=len(ca),source_receipts=len(receipts),chosen=pick,static=static,cal_chosen=objective(pick),cal_static=objective(static),early_count=int(actual.sum()),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (292101,292111,292121,292131,292141,292151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual temporal HKB source forecast, prior-only adaptive timing of one subsequent measurement, matched offline teacher audit, unchanged model and no factual admission',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
