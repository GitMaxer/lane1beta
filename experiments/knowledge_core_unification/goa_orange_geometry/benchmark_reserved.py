"""GEO05 fixed total rank: reserve growth vs fixed/refit paid-up rank.

Every arm reserves the same numerical payload. New intervention axes appear
in three context revisions while only two directions were reserved. All arms
see the same new evidence; refitting may additionally reuse the same prior FIT
archive. No actual HKB/native reads or facts are modified.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .geometry import EffectBatch,assert_independent_batches
from .learned_orientation import fit_basis,OrientedMetric
from .reserved_orientation import ReservedOrientation
from .benchmark import rmse,timings
from .benchmark_orientation import world_batch,_combine_revised,VERSION,RIDGES


def predict(model,batch):return model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
def score(model,batch):return rmse(predict(model,batch),batch.effect_squared,batch)


def fit_model(fit,cal,rank,seed):
    frame=fit_basis(fit,rank,'effect',seed=seed)
    models=[OrientedMetric.fit(frame,fit,ridge=r) for r in RIDGES]
    return min(models,key=lambda m:score(m,cal))


def mixed_old(seed,world,true,nuisance,n,law,anchor,prefix):
    # Independently drawn coordinates and a genuine two-anchor context excluding
    # the revised anchor. The target is computed from the separately defined
    # latent effect world, not from either learned model.
    source=world_batch(seed,'held',world,true,nuisance,n,law,prefix=prefix)
    rng=np.random.default_rng(seed+3000); c=np.zeros((n,3)); c[:,[j for j in range(3) if j!=anchor]]=rng.dirichlet(np.ones(2),size=n)
    d=source.right-source.left; z=d@true; res=d-z@true.T
    target=np.sum(z*z*(c@law),axis=-1)+.3*np.sum(res*res,axis=-1)
    target=np.maximum(0,target+rng.normal(0,.025,size=n)*max(np.mean(target),.1))
    return EffectBatch(source.left,source.right,c,target,source.evidence_ids,source.source_groups,source.source_version)


def run_panel(seed,world,n=1800,width=64,rank=6,reserve_count=2):
    rng=np.random.default_rng(seed);q=np.linalg.qr(rng.normal(size=(width,width)))[0]
    true=q[:,:rank+reserve_count+1];nuisance=q[:,rank+reserve_count+1:rank+reserve_count+5]
    law=np.full((3,true.shape[1]),.3)
    for k in range(3):law[k,2*k]=10;law[k,2*k+1]=6
    fit=world_batch(seed+1,'fit',world,true,nuisance,n,law)
    cal=world_batch(seed+2,'cal',world,true,nuisance,n//3,law)
    held=world_batch(seed+3,'held',world,true,nuisance,n//3,law)
    assert_independent_batches(fit,cal,held)
    t0=time.perf_counter();base=fit_model(fit,cal,rank,seed);base_ms=1000*(time.perf_counter()-t0)
    t0=time.perf_counter();paid=fit_model(fit,cal,rank+reserve_count,seed);paid_ms=1000*(time.perf_counter()-t0)
    reserved=ReservedOrientation.from_metric(base,fit,cal,reserve=reserve_count)
    models=dict(reserve_effect=reserved,reserve_random=reserved,fixed_paid=paid,refit_paid=paid)
    budget={m.numeric_nbytes for m in models.values()}
    if len(budget)!=1:raise AssertionError('unequal reserved payload')
    result=dict(seed=seed,world=world,width=width,initial_rank=rank,total_rank=rank+reserve_count,numeric_nbytes=budget.pop(),initial_reserved_held_rmse=score(reserved,held),initial_paid_held_rmse=score(paid,held),initial_base_fit_ms=base_ms,initial_paid_fit_ms=paid_ms,revisions=[],actual_hkb_calls=0)
    current_fit=fit; prior_batches=[fit,cal,held]
    for stage,anchor in enumerate((1,2,0)):
        law[anchor]=.3;law[anchor,rank+stage]=20.
        prefix=f'grow-{seed}-{stage}'
        nstep=n//3
        new=world_batch(seed+11+10*stage,'fit',world,true,nuisance,nstep,law,anchor=anchor,prefix=prefix+'-fit')
        newcal=world_batch(seed+12+10*stage,'cal',world,true,nuisance,nstep,law,anchor=anchor,prefix=prefix+'-cal')
        newheld=world_batch(seed+13+10*stage,'held',world,true,nuisance,nstep,law,anchor=anchor,prefix=prefix+'-held')
        old=[world_batch(seed+14+10*stage+i,'held',world,true,nuisance,nstep,law,anchor=j,prefix=prefix+f'-old{j}') for i,j in enumerate(k for k in range(3) if k!=anchor)]
        mixed=mixed_old(seed+16+10*stage,world,true,nuisance,nstep,law,anchor,prefix+'-oldmixed');old.append(mixed)
        assert_independent_batches(*prior_batches,new,newcal,newheld,*old)
        prior_batches.extend((new,newcal,newheld,*old))
        current_fit=_combine_revised(current_fit,new,anchor)
        decision={}
        next_models={}
        for key,model in models.items():
            t0=time.perf_counter();before_cal=score(model,newcal); after=None; cal_score=None
            if key.startswith('reserve'):
                d=model.grow_anchor(anchor,new,newcal,method='effect' if key=='reserve_effect' else 'random',seed=seed+stage)
                after=d.model;cal_score=score(after,newcal)
                decision[key]=dict(status=d.status,accepted=d.accepted,active=after.active,capacity=after.capacity,candidate_fixed_cal=d.fixed_cal_rmse,candidate_grown_cal=d.grown_cal_rmse,candidate_failure=d.candidate_failure)
                direction_overlap=float(np.sum((after.reserve_basis[:,:after.active].T@true[:,rank+stage])**2))
                decision[key]['new_axis_overlap_in_reserve']=direction_overlap
            else:
                candidate=model.revise_anchor(anchor,new,ridge=.01) if key=='fixed_paid' else OrientedMetric.fit(fit_basis(current_fit,rank+reserve_count,'effect',seed=seed),current_fit,ridge=.01)
                cal_score=score(candidate,newcal)
                accepted=cal_score<.98*before_cal;after=candidate if accepted else model
                decision[key]=dict(status='revised' if accepted else 'no_qualified_gain',accepted=accepted,candidate_cal=cal_score,new_axis_overlap=float(np.sum((after.frame.basis.T@true[:,rank+stage])**2)))
                cal_score=score(after,newcal)
            fit_ms=1000*(time.perf_counter()-t0)
            if after.numeric_nbytes!=result['numeric_nbytes']:raise AssertionError('rank budget changed')
            beforeold=np.concatenate([predict(model,b) for b in old]);afterold=np.concatenate([predict(after,b) for b in old]);obs=np.concatenate([b.effect_squared for b in old])
            decision[key].update(before_cal_rmse=before_cal,after_cal_rmse=cal_score,new_held_before_rmse=score(model,newheld),new_held_after_rmse=score(after,newheld),old_rmse_before=rmse(beforeold,obs),old_rmse_after=rmse(afterold,obs),old_exact=int(np.sum(beforeold==afterold)),old_total=len(obs),fit_ms=fit_ms,held_read_ms=timings(lambda:predict(after,newheld)))
            if key.startswith('reserve') or key=='fixed_paid':
                if decision[key]['old_exact']!=len(obs):raise AssertionError('local orientation revision changed protected context')
            next_models[key]=after
        models=next_models
        result['revisions'].append(dict(stage=stage+1,anchor=anchor,new_hidden_axis=rank+stage,fit_rows=len(new.left),cal_rows=len(newcal.left),held_rows=len(newheld.left),protected_old_rows=sum(len(b.left) for b in old),results=decision))
    # Explicit nonnumeric source ledger overhead for every arm if it retains
    # the same distinct FIT/CAL source IDs. This is separate from rank payload.
    source_model=models['reserve_effect']; result['source_evidence_utf8_bytes']=sum(len(s.encode()) for s in source_model.seen_evidence_ids);result['source_groups_utf8_bytes']=sum(len(s.encode()) for s in source_model.seen_source_groups);result['growth_receipt_utf8_bytes']=sum(sum(len(s.encode()) for s in row) for row in source_model.receipts)
    return result


def aggregate(rows):
    out={}
    for world in sorted({r['world'] for r in rows}):
        rr=[r for r in rows if r['world']==world]; summary=dict(panels=len(rr),same_reserved_numeric_nbytes=rr[0]['numeric_nbytes'],initial_reserved_held_rmse=float(np.mean([r['initial_reserved_held_rmse'] for r in rr])),initial_paid_held_rmse=float(np.mean([r['initial_paid_held_rmse'] for r in rr])),stages=[])
        for j in range(3):
            stage={}; rs=[r['revisions'][j]['results'] for r in rr]
            for k in rs[0]:
                fields=('new_held_before_rmse','new_held_after_rmse','old_rmse_before','old_rmse_after','before_cal_rmse','after_cal_rmse','fit_ms','held_read_ms','new_axis_overlap_in_reserve','new_axis_overlap')
                s={f:float(np.mean([z[k][f] for z in rs])) for f in fields if all(f in z[k] for z in rs)}
                s.update(status_counts={v:sum(z[k]['status']==v for z in rs) for v in sorted({z[k]['status'] for z in rs})},old_exact=sum(z[k]['old_exact'] for z in rs),old_total=sum(z[k]['old_total'] for z in rs))
                if 'active' in rs[0][k]:s['mean_active']=float(np.mean([z[k]['active'] for z in rs]))
                stage[k]=s
            summary['stages'].append(stage)
        out[world]=summary
    return out


def run(seeds=(29301,29303,29311,29327,29333,29339),worlds=('isotropic-input','nuisance'),n=1800):
    rows=[run_panel(seed,world,n=n) for seed in seeds for world in worlds]
    return dict(scope='Detached controlled latent effect-law changes, no HKB/native claims.',budget='64D rank6+2 reserve vs paid-up rank8, identical reserved float payload, equal new FIT/CAL recipients; full refit reuses prior archive, metadata separately reported. Reserve and random one candidate direction each stage, CAL-gated.',rows=rows,summary=aggregate(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO05_RESERVED_RESULTS.json'));p.add_argument('--quick',action='store_true'); a=p.parse_args()
    r=run(seeds=(29301,) if a.quick else (29301,29303,29311,29327,29333,29339),n=900 if a.quick else 1800);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
