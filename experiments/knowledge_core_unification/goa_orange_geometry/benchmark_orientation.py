"""GEO04 shared orientation from effect supervision vs equal-byte random/PCA.

Controlled hidden-factor worlds contain no predetermined axis blocks. FIT
interventions return squared outcomes; CAL and HELD have disjoint source
identities and unseen contexts. Real HAPT uses future observational outcomes,
not causal intervention. No HKB/native graph operations are made.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .geometry import EffectBatch,assert_independent_batches,_fit_positive
from .learned_orientation import fit_basis,OrientedMetric
from .benchmark import _context,rmse,timings
from .benchmark_hapt import load,make_batches,HAPT_SHA

VERSION='orientation-world-v1'
RIDGES=(.0001,.01,1.,10.)
METHODS=('random','pca','effect_no_joint','effect','effect_shuffled')


def _latent(seed,width,rank):
    rng=np.random.default_rng(seed)
    q=np.linalg.qr(rng.normal(size=(width,width)))[0]
    return q[:,:rank+1],q[:,rank+1:rank+1+min(4,width-rank-1)]


def _law(rank):
    w=np.full((3,rank+1),.7)
    for k in range(3):
        w[k,(2*k)%rank]=10.; w[k,(2*k+1)%rank]=6.
    return w


def world_batch(seed,split,world,frame,nuisance,n,law,*,anchor=None,prefix=None):
    rng=np.random.default_rng(seed); width=frame.shape[0]
    left=rng.normal(size=(n,width))*.25
    delta=rng.normal(size=(n,width))*.32
    if world=='nuisance' and nuisance.shape[1]:
        delta+=rng.normal(size=(n,nuisance.shape[1]))@nuisance.T*.6
    right=left+delta
    c=_context(rng,n,split,anchor)
    projection=delta@frame; residual=delta-projection@frame.T
    if world=='flat':
        target=np.sum(delta*delta,axis=-1)*(c@np.array([.5,1.2,.27]))
    else:
        target=np.sum(projection*projection*(c@law),axis=-1)+.3*np.sum(residual*residual,axis=-1)
    target=np.maximum(0,target+rng.normal(0,.025,size=n)*max(np.mean(target),.1))
    prefix=prefix or f'{world}:{seed}:{split}'
    return EffectBatch(left,right,c,target,tuple(f'{prefix}:row:{i}' for i in range(n)),tuple(f'{prefix}:source:{i//4}' for i in range(n)),VERSION)


def predict(model,batch):
    return model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)


def fit_isotropic(fit):
    feature=np.sum((fit.left-fit.right)**2,axis=-1)
    design=fit.context*feature[:,None]; w=np.sqrt(fit.group_weights())
    return _fit_positive(design*w[:,None],fit.effect_squared*w,np.ones(design.shape[1]),.01,1e-5)


def pred_isotropic(weights,batch):
    return np.sum((batch.left-batch.right)**2,axis=-1)*(batch.context@weights)


def fit_arms(fit,cal,rank,seed):
    assert_independent_batches(fit,cal)
    arms={}
    for method in METHODS:
        t0=time.perf_counter(); basis=fit_basis(fit,rank,method,seed=seed); basis_ms=1000*(time.perf_counter()-t0)
        candidates=[]; t0=time.perf_counter()
        for ridge in RIDGES:
            model=OrientedMetric.fit(basis,fit,ridge=ridge)
            error=rmse(predict(model,cal),cal.effect_squared,cal)
            candidates.append((error,ridge,model))
        cal_error,ridge,model=min(candidates,key=lambda t:t[0]); weight_ms=1000*(time.perf_counter()-t0)
        arms[method]=(model,cal_error,ridge,basis_ms,weight_ms)
    return arms


def _subspace_match(basis,frame):
    return float(np.sum((basis.T@frame)**2)/min(basis.shape[1],frame.shape[1]))


def _combine_revised(old,new,anchor):
    ix=old.context[:,anchor]==0
    return EffectBatch(np.concatenate((old.left[ix],new.left)),np.concatenate((old.right[ix],new.right)),np.concatenate((old.context[ix],new.context)),np.concatenate((old.effect_squared[ix],new.effect_squared)),tuple(v for v,t in zip(old.evidence_ids,ix) if t)+new.evidence_ids,tuple(v for v,t in zip(old.source_groups,ix) if t)+new.source_groups,old.source_version)


def measure(fit,cal,held,rank,seed):
    assert_independent_batches(fit,cal,held)
    arms=fit_arms(fit,cal,rank,seed)
    iso=fit_isotropic(fit); iso_cal=rmse(pred_isotropic(iso,cal),cal.effect_squared,cal)
    r=dict(fit_rows=len(fit.left),cal_rows=len(cal.left),held_rows=len(held.left),fit_groups=len(set(fit.source_groups)),cal_groups=len(set(cal.source_groups)),held_groups=len(set(held.source_groups)),isotropic_cal_rmse=iso_cal,isotropic_held_rmse=rmse(pred_isotropic(iso,held),held.effect_squared,held),isotropic_numeric_nbytes=iso.nbytes,actual_hkb_calls=0)
    for label,(model,error,ridge,basis_ms,weight_ms) in arms.items():
        p=predict(model,held); a=np.sign(np.diff(p)); b=np.sign(np.diff(held.effect_squared)); good=b!=0
        r[label]=dict(cal_rmse=error,held_rmse=rmse(p,held.effect_squared,held),ridge=ridge,basis_fit_ms=basis_ms,weight_fit_ms_all=weight_ms,numeric_nbytes=model.numeric_nbytes,held_latency_ms=timings(lambda:predict(model,held)),pair_order_fraction=float(np.mean(a[good]==b[good])),joint_energy_before=model.frame.joint_energy_before,joint_energy_after=model.frame.joint_energy_after)
    # Guard by independent CAL; compact orientation is not a default when a
    # simpler isotropic arm beats it. Treat effect supervision as candidate,
    # not automatically superior to unsupervised basis.
    base=min(('random','pca'),key=lambda k:r[k]['cal_rmse'])
    effect=min(('effect','effect_no_joint'),key=lambda k:r[k]['cal_rmse'])
    selected=effect if r[effect]['cal_rmse']<.98*r[base]['cal_rmse'] else base
    if iso_cal<=r[selected]['cal_rmse']/.98: selected='isotropic'
    r['selected']=selected;r['selected_held_rmse']=r['isotropic_held_rmse'] if selected=='isotropic' else r[selected]['held_rmse']
    return r,arms


def run_panel(seed,world,width=64,rank=6,n=1800):
    true,nuisance=_latent(seed,width,rank); law=_law(rank)
    fit=world_batch(seed+1,'fit',world,true,nuisance,n,law)
    cal=world_batch(seed+2,'cal',world,true,nuisance,n//3,law)
    held=world_batch(seed+3,'held',world,true,nuisance,n//3,law)
    r,arms=measure(fit,cal,held,rank,seed)
    r.update(seed=seed,world=world,width=width,rank=rank)
    for label,(model,*_) in arms.items(): r[label]['hidden_span_fraction']=_subspace_match(model.frame.basis,true[:,:rank])
    # The effect_shuffled arm learned its basis from permuted FIT outcomes;
    # all weights were trained against the same true FIT targets. This isolates
    # the contribution of orientation supervision from weight supervision.
    if world!='flat':
        incumbent=arms['effect'][0]
        # New context law acquires a previously irrelevant, independent axis.
        revised=law.copy(); revised[1]=.7; revised[1,-1]=18.
        new=world_batch(seed+4,'fit',world,true,nuisance,n//3,revised,anchor=1,prefix=f'new-{seed}')
        newheld=world_batch(seed+5,'held',world,true,nuisance,n//3,revised,anchor=1,prefix=f'newheld-{seed}')
        old0=world_batch(seed+6,'held',world,true,nuisance,n//3,law,anchor=0,prefix=f'old0-{seed}')
        old2=world_batch(seed+7,'held',world,true,nuisance,n//3,law,anchor=2,prefix=f'old2-{seed}')
        assert_independent_batches(fit,cal,held,new,newheld,old0,old2)
        fixed=incumbent.revise_anchor(1,new,ridge=.01)
        refit_data=_combine_revised(fit,new,1)
        frame2=fit_basis(refit_data,rank,'effect',seed=seed)
        refit=OrientedMetric.fit(frame2,refit_data,ridge=.01)
        obs=np.concatenate((old0.effect_squared,old2.effect_squared))
        def old(m): return np.concatenate((predict(m,old0),predict(m,old2)))
        base,pfixed,prefit=old(incumbent),old(fixed),old(refit)
        r['revision']=dict(old_exact_fixed=int(np.sum(base==pfixed)),old_exact_refit=int(np.sum(base==prefit)),old_total=len(base),old_rmse_before=rmse(base,obs),old_rmse_fixed=rmse(pfixed,obs),old_rmse_refit=rmse(prefit,obs),new_rmse_before=rmse(predict(incumbent,newheld),newheld.effect_squared,newheld),new_rmse_fixed=rmse(predict(fixed,newheld),newheld.effect_squared,newheld),new_rmse_refit=rmse(predict(refit,newheld),newheld.effect_squared,newheld),new_axis_overlap_before=float(np.sum((incumbent.frame.basis.T@true[:,-1])**2)),new_axis_overlap_after=float(np.sum((frame2.basis.T@true[:,-1])**2)))
        if r['revision']['old_exact_fixed']!=len(base): raise AssertionError('fixed frame old context changed')
    return r


def run_hapt(path,seeds,rank=6):
    records,rejects=load(path); rows=[]
    for seed in seeds:
        fit,cal,held,groups,projection_bytes=make_batches(records,seed,(24,24,16))
        r,_=measure(fit,cal,held,rank,seed)
        r.update(seed=seed,world='HAPT',width=64,rank=rank,participants=[g.tolist() for g in groups],projection_numeric_nbytes=projection_bytes)
        rows.append(r)
    return rows,dict(archive_sha256=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',participants=len(set(r[0] for r in records)),events=len(records),rejected=rejects,observational=True)


def aggregate(rows):
    out={}
    for world,width,rank in sorted({(x['world'],x['width'],x['rank']) for x in rows}):
        rr=[r for r in rows if (r['world'],r['width'],r['rank'])==(world,width,rank)]
        report=dict(panels=len(rr),selected_counts={k:sum(r['selected']==k for r in rr) for k in (*METHODS,'isotropic')},selected_mean_held_rmse=float(np.mean([r['selected_held_rmse'] for r in rr])),isotropic_mean_held_rmse=float(np.mean([r['isotropic_held_rmse'] for r in rr])),same_budget_numeric_bytes=rr[0]['effect']['numeric_nbytes'])
        for label in METHODS:
            report[label]={f:float(np.mean([r[label][f] for r in rr])) for f in ('held_rmse','cal_rmse','basis_fit_ms','weight_fit_ms_all','held_latency_ms','pair_order_fraction','hidden_span_fraction') if all(f in r[label] for r in rr)}
        if all('revision' in r for r in rr):
            report['revision']={k:float(np.mean([r['revision'][k] for r in rr])) for k in rr[0]['revision'] if not k.startswith('old_exact') and k!='old_total'}
            report['revision'].update(old_exact_fixed=sum(r['revision']['old_exact_fixed'] for r in rr),old_exact_refit=sum(r['revision']['old_exact_refit'] for r in rr),old_total=sum(r['revision']['old_total'] for r in rr))
        out[f'{world}/{width}D/r{rank}']=report
    return out


def run(seeds=(27901,27917,27919,27931,27941,27943),worlds=('isotropic-input','nuisance','flat'),n=1800,hapt=None):
    rows=[run_panel(seed,world,n=n) for seed in seeds for world in worlds]
    hmeta=None
    if hapt:
        real,hmeta=run_hapt(hapt,(18701,18713,18719,18731,18743,18749)[:len(seeds)]);rows.extend(real)
    return dict(scope='Detached intervention simulation and optional measured HAPT observation; no native/HKB claims.',same_budget='random/PCA/effect-no-joint/effect same D,r,U,W bytes, train/cal source count and 4 weight fits. Basis methods use different fitting computation; isotropic is lower capacity. CAL never HELD selects.',hapt=hmeta,rows=rows,summary=aggregate(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO04_ORIENTATION_RESULTS.json'));p.add_argument('--hapt',type=Path);p.add_argument('--quick',action='store_true'); a=p.parse_args()
    r=run(seeds=(27901,) if a.quick else (27901,27917,27919,27931,27941,27943),n=900 if a.quick else 1800,hapt=a.hapt)
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
