"""GOA Orange geometry comparison. Detached controlled worlds, not native speech.

Each panel has group-disjoint FIT/CAL/HELD rows; CAL and HELD use unseen context
mixtures, HELD additionally uses a new combination of all anchors. Curvature
selection and all hyperparameters are CAL-only; the all-flat control gets the
same number of fits. A full-context PSD control gets MORE numerical parameters,
not a claim of equal memory. The topology target is tree path length and cyclic
arc, NOT computed from the model's distances. The comparator has access to the
same embeddings. All targets are simulated outcomes, not HKB facts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .geometry import (ProductChart, EffectBatch, ContextMetric, assert_independent_batches)

VERSION='controlled-world-v1'
MIXED_SIGNATURES=((0.,0.,0.),)+tuple((a,b,0.) for a in (-2.25,-1.,-.25) for b in (.25,1.,1.44))
RIDGES=np.logspace(-5,2,len(MIXED_SIGNATURES))
WEIGHTS=np.array([[1.25,.04,.16],[.09,1.35,.04],[.06,.08,1.2]])


def _reference_dist(x,y,k):
    """Independent ambient cos-law oracle used ONLY in analytic sanity world."""
    if k==0: return np.sum((x-y)**2,axis=-1)
    s=np.sqrt(abs(k)); rx=np.linalg.norm(x,axis=1); ry=np.linalg.norm(y,axis=1)
    cs=np.sum(x*y,axis=-1)/np.maximum(rx*ry,1e-30)
    cs=np.clip(cs,-1,1)
    if k<0:
        dot=np.cosh(s*rx)*np.cosh(s*ry)-np.sinh(s*rx)*np.sinh(s*ry)*cs
        return (np.arccosh(np.maximum(1,dot))/s)**2
    dot=np.cos(s*rx)*np.cos(s*ry)+np.sin(s*rx)*np.sin(s*ry)*cs
    return (np.arccos(np.clip(dot,-1,1))/s)**2


def _context(rng,n,split,anchor=None):
    if anchor is not None: return np.repeat(np.eye(3)[[anchor]],n,axis=0)
    if split=='fit': return np.eye(3)[rng.integers(0,3,n)]
    if split=='cal':
        c=np.eye(3)[rng.integers(0,3,n)]
        # Every CAL context has precisely two anchors, never the HELD mixtures.
        z=rng.integers(0,3,n); c[np.arange(n),(c.argmax(axis=1)+1+z%2)%3]=rng.uniform(.15,.55,n)
        return c/c.sum(axis=1,keepdims=True)
    return .1+.7*rng.dirichlet(np.ones(3),size=n)


def _tree(rng,n):
    depth=rng.integers(1,7,n); bits=rng.integers(0,2,(n,6)); codes=(bits*2.**(-np.arange(1,7))).sum(axis=1)
    # Angle of interval center of each hierarchical node, not future pair labels.
    codes=(np.floor(codes*2.**depth)+.5)/2.**depth
    angle=2*np.pi*codes
    coord=.36*depth[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    return coord,depth,bits


def _raw_points(rng,n):
    tree,depth,bits=_tree(rng,n)
    phase=rng.uniform(-np.pi,np.pi,n)
    circle=1.07*np.column_stack((np.cos(phase),np.sin(phase)))
    xy=rng.uniform(-1.3,1.3,(n,2))
    return (tree,circle,xy),depth,bits,phase


def world_batch(seed,split,world,dims,rotations,*,n,truth=WEIGHTS,anchor=None, prefix=None):
    rng=np.random.default_rng(seed)
    x,depth_x,bits_x,phase_x=_raw_points(rng,n)
    y,depth_y,bits_y,phase_y=_raw_points(rng,n)
    if world=='topology':
        # exact shortest path in a binary tree from the length of the common prefix
        equal=bits_x==bits_y
        common=np.cumprod(equal,axis=1).sum(axis=1)
        common=np.minimum(common,np.minimum(depth_x,depth_y))
        d_tree=(.36*(depth_x+depth_y-2*common))**2
        d_phase=(1.07*np.abs((phase_x-phase_y+np.pi)%(2*np.pi)-np.pi))**2
        actual=np.column_stack((d_tree,d_phase,np.sum((x[2]-y[2])**2,axis=1)))
    elif world=='ambient':
        actual=np.column_stack([_reference_dist(a,b,k) for a,b,k in zip(x,y,(-1.,1.,0.))])
    elif world=='flat':
        actual=np.column_stack([np.sum((a-b)**2,axis=1) for a,b in zip(x,y)])
    else: raise ValueError(world)
    c=_context(rng,n,split,anchor)
    effects=np.sum(actual*(c@truth),axis=1)
    # Independent detector noise, clipped by nonnegative physical squared effect.
    effects=np.maximum(0,effects+rng.normal(0,.035,size=n)*max(np.mean(effects),.1))
    # Embed every two-dimensional physical factor into a common declared D;
    # all arms get identical, seed-specific orthogonal projection plus nuisance.
    def embed(blocks):
        return np.concatenate([a@r + rng.normal(0,.015/np.sqrt(d),size=(n,d)) for a,d,r in zip(blocks,dims,rotations)],axis=1)
    left,right=embed(x),embed(y)
    prefix=prefix or f'{world}:{seed}:{split}'
    return EffectBatch(left,right,c,effects,tuple(f'{prefix}:row:{i}' for i in range(n)),tuple(f'{prefix}:source:{i//4}' for i in range(n)),VERSION)


def rmse(pred,obs,batch=None):
    if batch is None: return float(np.sqrt(np.mean((pred-obs)**2)))
    return float(np.sqrt(np.average((pred-obs)**2,weights=batch.group_weights())))


def predict(model,batch):
    return model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)


def timings(fn,n=31):
    for _ in range(3): fn()
    t=[]
    for _ in range(n):
        t0=time.perf_counter_ns(); fn(); t.append((time.perf_counter_ns()-t0)/1e6)
    return float(np.median(t))


def _full_design(batch):
    delta=batch.left-batch.right
    d=delta.shape[1]; ix,jx=np.triu_indices(d)
    scale=np.where(ix==jx,1.,np.sqrt(2.))
    x=delta[:,ix]*delta[:,jx]*scale
    design=(batch.context[:,:,None]*x[:,None,:]).reshape(len(x),-1)
    return design,ix,jx,scale


def _fit_full(batch,ridge):
    design,ix,jx,scale=_full_design(batch)
    weight=np.sqrt(batch.group_weights())
    a=design*weight[:,None]; b=batch.effect_squared*weight
    pr=np.zeros(len(ix)); pr[ix==jx]=1.
    prior=np.tile(pr,batch.context.shape[1]); residual=b-a@prior
    if a.shape[0]<a.shape[1]: w=prior+a.T@np.linalg.solve(a@a.T+ridge*np.eye(len(a)),residual)
    else: w=prior+np.linalg.solve(a.T@a+ridge*np.eye(a.shape[1]),a.T@residual)
    d=batch.left.shape[1]; k=batch.context.shape[1]
    def matrices(vec):
        mats=[]
        for v in vec.reshape(k,-1):
            m=np.zeros((d,d)); m[ix,jx]=v/scale; m[jx,ix]=v/scale
            eig,vecs=np.linalg.eigh(m)
            mats.append((vecs*np.maximum(eig,1e-5))@vecs.T)
        return np.stack(mats)
    def project(vec): return (matrices(vec)[:,ix,jx]*scale).ravel()
    # Strengthen the Euclidean comparator with convex projected optimization
    # after spectral clipping, not just a clipped unconstrained least square.
    gram=a.T@a+ridge*np.eye(a.shape[1]); rhs=a.T@b+ridge*prior
    lip=float(np.linalg.eigvalsh(gram)[-1]); w=project(w); z=w.copy(); t=1.
    def objective(v): return .5*v@gram@v-rhs@v
    prev=objective(w)
    for _ in range(600):
        new=project(z-(gram@z-rhs)/lip); value=objective(new)
        if value>prev+1e-12:
            z=w.copy(); t=1.; new=project(w-(gram@w-rhs)/lip); value=objective(new)
        if np.max(np.abs(new-w))<=1e-8*(1+np.max(np.abs(w))):
            w=new; break
        nextt=(1+np.sqrt(1+4*t*t))/2; z=new+((t-1)/nextt)*(new-w); w=new; t=nextt; prev=value
    return matrices(w)


def _full_predict(mats,batch):
    dx=batch.left-batch.right
    z=np.einsum('nd,kde,ne->nk',dx,mats,dx,optimize=True)
    return np.sum(z*batch.context,axis=-1)


def select_models(dims,fit,cal):
    assert_independent_batches(fit,cal)
    flat=[]; curved=[]; full=[]
    for ridge in RIDGES:
        model=ContextMetric.fit(ProductChart(dims,(0.,0.,0.)),fit,ridge=float(ridge))
        flat.append((rmse(predict(model,cal),cal.effect_squared,cal),float(ridge),model))
    # Exact same number of FIT/CAL evaluations as the all-flat selection.
    for ks in MIXED_SIGNATURES:
        model=ContextMetric.fit(ProductChart(dims,ks),fit,ridge=.001)
        curved.append((rmse(predict(model,cal),cal.effect_squared,cal),ks,model))
    # Full PSD control is practical for 6D only, stronger capacity than either;
    # don't pretend it is equal parameter memory. Same observation/selection budget.
    if sum(dims)<=12:
        for ridge in RIDGES:
            mat=_fit_full(fit,float(ridge))
            full.append((rmse(_full_predict(mat,cal),cal.effect_squared,cal),float(ridge),mat))
    f=min(flat,key=lambda z:z[0]); c=min(curved,key=lambda z:z[0])
    # No curvature promotion without an independent CAL advantage >2%; held never selects.
    selected=c[2] if c[0] < .98*f[0] and any(c[1]) else f[2]
    return f,c,min(full,key=lambda z:z[0]) if full else None,selected


def run_panel(seed,world,dims,n=480):
    rng=np.random.default_rng(seed)
    rotations=tuple(np.linalg.qr(rng.normal(size=(d,2)))[0].T for d in dims)
    fit=world_batch(seed+1,'fit',world,dims,rotations,n=n)
    cal=world_batch(seed+2,'cal',world,dims,rotations,n=n//2)
    held=world_batch(seed+3,'held',world,dims,rotations,n=n//2)
    assert_independent_batches(fit,cal,held)
    t0=time.perf_counter()
    flat,curved,full,selected=select_models(dims,fit,cal)
    fit_ms=1000*(time.perf_counter()-t0)
    result={'seed':seed,'world':world,'dims':dims,'fit_rows':len(fit.left),'cal_rows':len(cal.left),'held_rows':len(held.left),'fit_sources':len(set(fit.source_groups)),'cal_sources':len(set(cal.source_groups)),'held_sources':len(set(held.source_groups)),'fitting_ms_all_arms':fit_ms,'curved_signature':curved[1],'curvature_promoted':any(selected.chart.curvatures),'cal_flat':flat[0],'cal_curved':curved[0],'flat_ridge':flat[1],'numeric_nbytes_equal_budget':selected.numeric_nbytes,'hkb_calls':0}
    for label,model in (('flat',flat[2]),('curved',curved[2]),('selected',selected)):
        pred=predict(model,held)
        result[label+'_held_rmse']=rmse(pred,held.effect_squared,held)
        result[label+'_latency_ms_per_held_batch']=timings(lambda:predict(model,held))
        # Pairwise discrimination across consecutive entries, not a query retrieval claim.
        t=np.sign(np.diff(held.effect_squared)); p=np.sign(np.diff(pred)); ok=t!=0
        result[label+'_pair_order_fraction']=float(np.mean(t[ok]==p[ok]))
    if full is not None:
        result.update(full_held_rmse=rmse(_full_predict(full[2],held),held.effect_squared,held),full_cal_rmse=full[0],full_ridge=full[1],full_numeric_nbytes=full[2].nbytes,full_latency_ms_per_held_batch=timings(lambda:_full_predict(full[2],held)))
    # Ablation: shuffled training effect values, same chart and FIT evidence count.
    shuffled=EffectBatch(fit.left,fit.right,fit.context,rng.permutation(fit.effect_squared),fit.evidence_ids,fit.source_groups,fit.source_version)
    sham=ContextMetric.fit(selected.chart,shuffled,ridge=.001)
    result['shuffled_held_rmse']=rmse(predict(sham,held),held.effect_squared,held)
    # Counterfactual intervention: world changes only the effect law for anchor1.
    truth=WEIGHTS.copy(); truth[1]=[.7,.3,1.1]
    new=world_batch(seed+4,'fit',world,dims,rotations,n=n,truth=truth,anchor=1,prefix=f'new-{seed}')
    newheld=world_batch(seed+5,'held',world,dims,rotations,n=n//2,truth=truth,anchor=1,prefix=f'newheld-{seed}')
    old0=world_batch(seed+6,'held',world,dims,rotations,n=n//2,anchor=0,prefix=f'old0-{seed}')
    old2=world_batch(seed+7,'held',world,dims,rotations,n=n//2,anchor=2,prefix=f'old2-{seed}')
    assert_independent_batches(fit,cal,held,new,newheld,old0,old2)
    t0=time.perf_counter(); after=selected.update_anchor(1,new); result['local_update_ms']=1000*(time.perf_counter()-t0)
    result['new_anchor_before_rmse']=rmse(predict(selected,newheld),newheld.effect_squared,newheld)
    result['new_anchor_after_rmse']=rmse(predict(after,newheld),newheld.effect_squared,newheld)
    beforeold=np.concatenate([predict(selected,b) for b in (old0,old2)])
    afterold=np.concatenate([predict(after,b) for b in (old0,old2)])
    result['protected_old_exact']=int(np.sum(beforeold==afterold)); result['protected_old_total']=len(beforeold)
    result['old_max_absolute_delta']=float(np.max(np.abs(beforeold-afterold)))
    assert result['protected_old_exact']==result['protected_old_total']
    return result


def aggregate(rows):
    out={}
    for world,dims in sorted({(x['world'],tuple(x['dims'])) for x in rows}):
        rr=[r for r in rows if r['world']==world and tuple(r['dims'])==dims]
        fields=('flat_held_rmse','curved_held_rmse','selected_held_rmse','full_held_rmse','shuffled_held_rmse','new_anchor_before_rmse','new_anchor_after_rmse','flat_latency_ms_per_held_batch','selected_latency_ms_per_held_batch','full_latency_ms_per_held_batch','flat_pair_order_fraction','selected_pair_order_fraction')
        report={f:float(np.mean([r[f] for r in rr if f in r])) for f in fields if any(f in r for r in rr)}
        report.update(panels=len(rr),curvature_promoted=sum(bool(r['curvature_promoted']) for r in rr),same_budget_numeric_bytes=rr[0]['numeric_nbytes_equal_budget'],protected_old_exact=sum(r['protected_old_exact'] for r in rr),protected_old_total=sum(r['protected_old_total'] for r in rr))
        if 'full_numeric_nbytes' in rr[0]: report['full_numeric_bytes']=rr[0]['full_numeric_nbytes']
        out[f'{world}/{sum(dims)}D']=report
    return out


def run(seeds=(10531,10537,10559,10567,10589,10601),dims_list=((2,2,2),(24,24,16)),worlds=('ambient','topology','flat'),n=480):
    rows=[run_panel(seed,world,dims,n) for seed in seeds for world in worlds for dims in dims_list]
    return dict(scope='Detached synthetic intervention worlds; no native, speech, HKB read, source authority or physical causal claim.',seed_groups=list(seeds),fits_per_arm=len(MIXED_SIGNATURES),selection='CAL independent sources and two-anchor mixtures; held three-anchor mixtures; >2% CAL advantage required; no HELD fitting.',equal_budget='same embedding widths, same weights shape, same evidence rows, same fit/CAL count; full PSD gets more bytes and is separate',rows=rows,summary=aggregate(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO01_RESULTS.json')); p.add_argument('--quick',action='store_true'); a=p.parse_args()
    result=run(seeds=(10531,) if a.quick else (10531,10537,10559,10567,10589,10601),n=240 if a.quick else 480)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result['summary'],indent=2))
