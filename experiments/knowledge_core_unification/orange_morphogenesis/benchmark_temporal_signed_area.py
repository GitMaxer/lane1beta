"""M297 order-sensitive source geometry: signed path area vs unordered history.
Three observed initial states of actual KIT trajectories, forecast fourth.
FIT-only eight-axis basis of physical increments; antisymmetric area flips
when two increments are swapped, while cumulative displacement stays fixed.
Compare order-insensitive absolute area, raw ordered history, current state,
all same HKB actual receipts/actor split and CAL-only ridge. Future never
enters held features. Inferred numeric model, no factual admission.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .derived_experience_field import signed
from ..hkb.body import _receipt

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq,build_models=False);snap=owner.snapshot();_,body=owner.views();records={}
    for r in by_pred[preds[0]]:
        a=body._active.get(r[0]);assert a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]);o=a[1];t=o.time//4;k=o.time%4;assert k in (0,1,2);row=records.setdefault((o.group,t,o.partition),{});assert k not in row;row[k]=(signed(o.before),signed(o.after))
    fit=[];cal=[];fg=[];cg=[]
    for (group,t,part),row in sorted(records.items()):
        assert set(row)=={0,1,2};assert np.array_equal(row[0][1],row[1][0]) and np.array_equal(row[1][1],row[2][0]);value=np.stack((row[0][0],row[0][1],row[1][1],row[2][1]));(fit if part=='fit' else cal).append(value);(fg if part=='fit' else cg).append(group)
    F=np.stack(fit);C=np.stack(cal);fg=np.asarray(fg);cg=np.asarray(cg);assert not set(fg)&set(cg);_,fr,fc=np.unique(fg,return_inverse=True,return_counts=True);fw=1./fc[fr];_,cr,cc=np.unique(cg,return_inverse=True,return_counts=True);cw=1./cc[cr]
    d1=F[:,1]-F[:,0];d2=F[:,2]-F[:,1];S=d1.T@(d1*fw[:,None])+d2.T@(d2*fw[:,None]);_,V=np.linalg.eigh(S);V=V[:,::-1][:,:8];a,b=np.triu_indices(8,k=1)
    def features(trajectory,mode,swap=False):
        x=trajectory[:,2];p=trajectory[:,1]-trajectory[:,0];q=trajectory[:,2]-trajectory[:,1];s=p+q
        if swap:p,q=q,p
        if mode=='current':return x
        if mode=='sum':return np.c_[x,s]
        if mode=='ordered':return np.c_[x,p,q]
        ap=p@V;aq=q@V;area=ap[:,a]*aq[:,b]-ap[:,b]*aq[:,a]
        if mode=='abs_area':area=abs(area)
        return np.c_[x,s,area]
    # Algebraic negative control: swapped increments leave current and sum
    # unchanged and invert signed area; absolute area is order-invariant.
    a0=features(F,'signed_area');a1=features(F,'signed_area',True);np.testing.assert_array_equal(a0[:,:2*F.shape[-1]],a1[:,:2*F.shape[-1]]);np.testing.assert_array_equal(a0[:,2*F.shape[-1]:],-a1[:,2*F.shape[-1]:]);assert owner.snapshot() is snap
    out={};target=F[:,3]-F[:,2];sw=np.sqrt(fw[:,None]);Y=target*sw
    def metric(p,t,weights):return float(np.average(np.mean((p-t)**2,axis=1),weights=weights))
    for mode in ('current','sum','ordered','abs_area','signed_area'):
        raw=features(F,mode);mu=np.average(raw,axis=0,weights=fw);sd=np.maximum(np.sqrt(np.average((raw-mu)**2,axis=0,weights=fw)),.05)
        def design(x,swap=False):v=(features(x,mode,swap)-mu)/sd;return np.c_[np.ones(len(v)),v]
        A=design(F)*sw;B=design(C);H=design(z);Hs=design(z,True);opts=[]
        for ridge in (.1,1.,10.,100.):
            W=A.T@np.linalg.solve(A@A.T+ridge*np.eye(len(A)),Y) if A.shape[1]>len(A) else np.linalg.solve(A.T@A+ridge*np.eye(A.shape[1]),A.T@Y);p=np.clip(C[:,2]+B@W,-1,1);opts.append((metric(p,C[:,3],cw),ridge,W))
        loss,ridge,W=min(opts,key=lambda x:(x[0],x[1]));pred=np.clip(z[:,2]+H@W,-1,1);swapped=np.clip(z[:,2]+Hs@W,-1,1);out[mode]=dict(cal_loss=loss,ridge=ridge,feature_width=A.shape[1],held_mse=metric(pred,z[:,3],w),swapped_held_mse=metric(swapped,z[:,3],w),prediction_swap_l2=float(np.mean(np.linalg.norm(pred-swapped,axis=1))))
    assert owner.snapshot() is snap;return dict(seed=seed,fit_sequences=len(F),cal_sequences=len(C),held_sequences=len(he),source_receipts=len(receipts),persistence=metric(z[:,2],z[:,3],w),fit_order_algebra_exact=True,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (297101,297111,297121,297131,297141,297151):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HKB three-history signed area in FIT physical plane, order-sensitive candidate vs same-width absolute area, swapped-increment audit, independent actor HELD forecast',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
