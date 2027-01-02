"""GEO17 true 12D observed-role inputs, actual future missing-device preference."""
from dataclasses import dataclass
from pathlib import Path
from itertools import product
import argparse,hashlib,json,time
import numpy as np
from .benchmark_cross_role_metric import _g30,_time,G30_SHA
from .missing_role_metric import MissingBatch,MissingRoleMetric,observed_roles,ROLE_MAP,MODES,RIDGES,fit_metric,fit_future_affine,design

SEEDS=(170901,170907,170913,170921,170927,170933,170941,170947,170953,170959,170963,170971)
OMITTED=tuple(range(1,13))
PRIMARY=('raw_two','fit_single','fit_grid','cal_best_single','product2','diag3_shared_std','diag3_shared_mean','role_psd2')
AUDIT=('diag4','diagonal12','full_psd12','future_affine')
PERM=np.array([0,1,2,3,4,5,7,8,6,10,11,9])

@dataclass(frozen=True,eq=False)
class ContextView:
    target:int
    roles:tuple
    x:np.ndarray
    y:np.ndarray
    actors:np.ndarray
    activities:np.ndarray
    starts:np.ndarray
    version:str

    def __post_init__(self):
        a=np.asarray(self.x,dtype=np.float64);b=np.asarray(self.y,dtype=np.float64);n=len(a)
        if a.shape!=(n,12) or b.shape!=(n,6) or not n or not np.isfinite(a).all() or not np.isfinite(b).all() or tuple(self.roles)!=observed_roles(self.target):raise ValueError('only literal two observed-role view and actual future label allowed')
        for name,value,dt in (('x',a,np.float64),('y',b,np.float64),('actors',self.actors,np.int64),('activities',self.activities,np.int64),('starts',self.starts,np.int64)):
            v=np.ascontiguousarray(value,dtype=dt)
            if name not in ('x','y') and v.shape!=(n,):raise ValueError('source row metadata mismatch')
            object.__setattr__(self,name,np.frombuffer(v.tobytes(),dtype=dt).reshape(v.shape))

    @property
    def digest(self):
        h=hashlib.sha256(f'GEO17:view:v1:{self.version}:{self.target}:{self.roles}'.encode())
        for v,t in ((self.x,'<f8'),(self.y,'<f8'),(self.actors,'<i8'),(self.activities,'<i8'),(self.starts,'<i8')):h.update(str(v.shape).encode()+b'\0');h.update(np.asarray(v,dtype=t).tobytes())
        return h.hexdigest()


def context_views(rows,people,omitted,target,version):
    roles=observed_roles(target);selected=[[r for r in rows if r[0] in group and (j==2 or r[1]!=omitted)] for j,group in enumerate(people)]
    # Slice literal observed-role coordinates BEFORE any normalization/check.
    # Current target values are never used even for FIT scales or labels.
    xs=[np.stack([r[3][list(roles)].reshape(12) for r in part]) for part in selected];ys=[np.stack([r[4][target] for r in part]) for part in selected]
    scale_x=np.maximum(xs[0].std(0),1e-8);scale_y=np.maximum(ys[0].std(0),1e-8);out=[]
    for i,part in enumerate(selected):out.append(ContextView(target,roles,xs[i]/scale_x,ys[i]/scale_y,np.asarray([r[0] for r in part]),np.asarray([r[1] for r in part]),np.asarray([r[2] for r in part]),version))
    return out,scale_x,scale_y


def _context_triplets(view,seed,partition):
    near=[];far=[];groups=[];possible=0
    for actor in sorted(set(view.actors)):
        idx=np.flatnonzero(view.actors==actor);rng=np.random.default_rng(seed+int(actor)*1009+partition);chosen=set();cap=128 if partition<2 else 256
        while len(chosen)<min(cap,len(idx)*(len(idx)-1)*(len(idx)-2)//2):
            q,a,b=map(int,rng.choice(len(idx),3,replace=False));a,b=sorted((a,b));chosen.add((q,a,b))
        for q,a,b in sorted(chosen):
            q,a,b=map(lambda i:int(idx[i]),(q,a,b));qa=view.x[q]-view.x[a];qb=view.x[q]-view.x[b];ta=view.y[q]-view.y[a];tb=view.y[q]-view.y[b];da=float(ta@ta);db=float(tb@tb);possible+=1
            if abs(da-db)<=.05*max(da+db,1e-12):continue
            n,f=(qa,qb) if da<db else (qb,qa);near.append(n);far.append(f);groups.append(f'actor{actor}')
    n=len(near);return MissingBatch(np.asarray(near),np.asarray(far),np.full(n,view.target,dtype=np.int64),np.tile(np.asarray(view.roles,dtype=np.int64),(n,1)),tuple(groups),view.version),possible


def make_splits(rows,people,omitted,seed,source_sha):
    version=f'{source_sha}:GEO17:{seed}';views=[[],[],[]];parts=[[],[],[]];possible=[0,0,0];poison=[]
    for target in range(3):
        v,xs,ys=context_views(rows,people,omitted,target,version)
        # Strong leakage test: replace withheld current role by NaN in every
        # row, then rebuild the exact view and preference inventory. No input
        # value, scaling, target label, or source digest may change.
        changed=[]
        for row in rows:
            x=row[3].copy();x[target]=np.nan;changed.append((*row[:3],x,row[4]))
        pv,px,py=context_views(changed,people,omitted,target,version)
        if not np.array_equal(xs,px) or not np.array_equal(ys,py) or any(a.digest!=b.digest for a,b in zip(v,pv)):raise AssertionError('target-current poison changed observed view')
        exact_rows=0;exact_triplets=0
        for j,(a,b) in enumerate(zip(v,pv)):
            t,n=_context_triplets(a,seed,j);q,m=_context_triplets(b,seed,j)
            if t.digest!=q.digest or n!=m:raise AssertionError('target-current poison changed preference inventory')
            views[j].append(a);parts[j].append(t);possible[j]+=n;exact_rows+=len(a.x);exact_triplets+=len(t.near)
        poison.append(dict(target=target,observed_roles=list(observed_roles(target)),exact_view_rows=exact_rows,exact_triplets=exact_triplets,poison='NaN withheld current source role',fit_input_scale=xs.tolist(),fit_future_target_scale=ys.tolist()))
    batches=[]
    for p in parts:batches.append(MissingBatch(np.concatenate([t.near for t in p]),np.concatenate([t.far for t in p]),np.concatenate([t.context for t in p]),np.concatenate([t.roles for t in p]),tuple(g for t in p for g in t.groups),version))
    if any(set(a.groups)&set(b.groups) for i,a in enumerate(batches) for b in batches[:i]):raise AssertionError('actor leakage')
    return batches,views,possible,poison


def accuracy(m,batch,take=None):
    if take is None:take=np.ones(len(m),dtype=bool)
    a=np.where(m>1e-12,1.,np.where(m<-1e-12,0.,.5));return float(np.average(a[take],weights=batch.weights[take]))


def scores(m,b):
    g=np.asarray(b.groups);return dict(accuracy=accuracy(m,b),per_actor={x:accuracy(m,b,g==x) for x in sorted(set(g))},per_context={str(j):accuracy(m,b,b.context==j) for j in range(3)},correct=int(np.sum(m>1e-12)),wrong=int(np.sum(m<-1e-12)),ties=int(np.sum(np.abs(m)<=1e-12)),triplets=len(m))


def _time(fn):
    a=[]
    for _ in range(3):t=time.perf_counter_ns();fn();a.append((time.perf_counter_ns()-t)/1e6)
    return float(np.median(a))


def _base(z,b,m):return np.sum(z*m[b.context],axis=1)


def _forecast_stats(model,views,fit_views,omitted):
    rows=[];allerr=[];allbase=[];known=[];groups=[]
    for v,f in zip(views,fit_views):
        p=model.predict(v.x,v.target,v.roles,source_version=v.version);_,ix,n=np.unique(f.actors,return_inverse=True,return_counts=True);w=1./n[ix];w=w/w.sum();mu=w@f.y;e=np.mean((p-v.y)**2,axis=1);base=np.mean((v.y-mu)**2,axis=1);allerr.extend(e);allbase.extend(base);known.extend(v.activities!=omitted);groups.extend(v.actors);rows.append(dict(target=v.target,count=len(e),rmse=float(np.sqrt(np.mean(e))),fit_mean_rmse=float(np.sqrt(np.mean(base)))))
    e=np.asarray(allerr);b=np.asarray(allbase);k=np.asarray(known);g=np.asarray(groups);_,ix,n=np.unique(g,return_inverse=True,return_counts=True);w=1./n[ix]
    def rmse(x,t):return float(np.sqrt(np.average(x[t],weights=w[t])))if np.any(t)else None
    return dict(scope='inferred standardized next-window target descriptors, NOT observed or authoritative',count=len(e),actor_weighted_rmse=rmse(e,np.ones(len(e),dtype=bool)),fit_mean_rmse=rmse(b,np.ones(len(b),dtype=bool)),known_rmse=rmse(e,k),omitted_rmse=rmse(e,~k),per_context=rows)


def panel(g,rows,seed,omitted):
    people=np.random.default_rng(seed).permutation(np.arange(1,11));batches,views,possible,poison=make_splits(rows,(people[:5],people[5:7],people[7:]),omitted,seed,g.SOURCE_SHA);fit,cal,held=batches;vf,vc,vh=views;za,zb,zc=[design(b,'product2')for b in batches];rr={};fits={};mc={};mh={}
    grid=tuple(np.array([a,4-a],float)/4 for a in range(5));grid_weights=np.stack([max(grid,key=lambda w:(accuracy(za@w,fit,fit.context==j),-np.count_nonzero(w),tuple(w)))for j in range(3)]);single=np.stack([max(np.eye(2),key=lambda w:accuracy(za@w,fit,fit.context==j))for j in range(3)]);routes=tuple(np.eye(2)[list(x)]for x in product(range(2),repeat=3));cal_single=max(routes,key=lambda m:accuracy(_base(zb,cal,m),cal));base={'raw_two':np.ones((3,2)),'fit_grid':grid_weights,'fit_single':single,'cal_best_single':cal_single}
    for name,w in base.items():
        ca=_base(zb,cal,w);he=_base(zc,held,w);mc[name]=ca;mh[name]=he;rr[name]=dict(cal=scores(ca,cal),held=scores(he,held),learned_numeric_bytes=0 if name=='raw_two' else w.nbytes,weights=w.tolist(),held_margin_ms=_time(lambda:_base(design(held,'product2'),held,w)))
    for mode in MODES:
        choices=[]
        for ridge in RIDGES:
            m,st=fit_metric(fit,mode,ridge);ca=m.margin(cal);choices.append((accuracy(ca,cal),ridge,m,st,ca))
        _,ridge,m,st,ca=max(choices,key=lambda a:(a[0],a[1]));he=m.margin(held);mc[mode]=ca;mh[mode]=he;fits[mode]=m;rr[mode]=dict(cal=scores(ca,cal),held=scores(he,held),ridge=ridge,coefficients=m.coefficients.tolist(),learned_numeric_bytes=m.numeric_bytes,fit_digest=m.fit_digest,metric_digest=m.digest,fit_status=st,all_cal=[dict(accuracy=a[0],ridge=a[1],fit_status=a[3]) for a in choices],held_margin_ms=_time(lambda:m.margin(held)))
    choices=[]
    for ridge in RIDGES:
        m,st=fit_future_affine(vf,ridge,fit.version);ca=m.margin(cal);choices.append((accuracy(ca,cal),ridge,m,st,ca))
    _,ridge,m,st,ca=max(choices,key=lambda a:(a[0],a[1]));he=m.margin(held);mc['future_affine']=ca;mh['future_affine']=he;rr['future_affine']=dict(cal=scores(ca,cal),held=scores(he,held),ridge=ridge,coefficients=m.coefficients.tolist(),learned_numeric_bytes=m.numeric_bytes,fit_digest=m.fit_digest,metric_digest=m.digest,fit_status=st,all_cal=[dict(accuracy=a[0],ridge=a[1],fit_status=a[3]) for a in choices],cal_future_forecast=_forecast_stats(m,vc,vf,omitted),held_future_forecast=_forecast_stats(m,vh,vf,omitted),held_margin_ms=_time(lambda:m.margin(held)))
    control=max(PRIMARY,key=lambda m:rr[m]['cal']['accuracy']);audit=max(AUDIT,key=lambda m:rr[m]['cal']['accuracy']);gains={x:accuracy(mc['coupled3'],cal,np.asarray(cal.groups)==x)-accuracy(mc[control],cal,np.asarray(cal.groups)==x) for x in sorted(set(cal.groups))};guard='coupled3' if rr['coupled3']['cal']['accuracy']>rr[control]['cal']['accuracy']+.03 and min(gains.values())>0 else control
    # Frozen same-role component permutation, no target-current read.
    perm=[MissingBatch(b.near[:,PERM],b.far[:,PERM],b.context,b.roles,b.groups,b.version) for b in batches];invariant={k:float(np.max(np.abs(design(held,k)-design(perm[2],k)))) for k in ('product2','diag4','diag3_shared_std','diag3_shared_mean')}
    if max(invariant.values())>1e-12:raise AssertionError('permutation changed pure-role group norms')
    orig=fits['coupled3'];pm,st=fit_metric(perm[0],'coupled3',orig.ridge);permutation=dict(invariant_design_max_abs=invariant,cal=scores(pm.margin(perm[1]),perm[1]),held=scores(pm.margin(perm[2]),perm[2]),fit_status=st,coefficients=pm.coefficients.tolist())
    coef=orig.coefficients.copy();coef[:,2]=0.;ab=MissingRoleMetric('coupled3',coef,orig.source_version,orig.fit_digest,orig.ridge);zero=dict(cal=scores(ab.margin(cal),cal),held=scores(ab.margin(held),held),changed_margin_rows=int(np.sum(orig.margin(held)!=ab.margin(held))))
    n=fit.near.copy();f=fit.far.copy();rng=np.random.default_rng(seed+399);flipped=0;grou=np.asarray(fit.groups)
    for actor in sorted(set(grou)):
        for j in range(3):
            ix=np.flatnonzero((grou==actor)&(fit.context==j));take=rng.choice(ix,len(ix)//2,replace=False);n[take],f[take]=f[take].copy(),n[take].copy();flipped+=len(take)
    sh=MissingBatch(n,f,fit.context,fit.roles,fit.groups,fit.version);sm,st=fit_metric(sh,'coupled3',orig.ridge);shuffle=dict(flipped=flipped,cal=scores(sm.margin(cal),cal),held=scores(sm.margin(held),held),fit_status=st)
    return dict(seed=seed,omitted_activity=omitted,fit_people=people[:5].tolist(),cal_people=people[5:7].tolist(),held_people=people[7:].tolist(),fit_triplets=len(fit.near),cal_triplets=len(cal.near),held_triplets=len(held.near),fit_possible=possible[0],cal_possible=possible[1],held_possible=possible[2],source_inventory_sha256=[b.digest for b in batches],source_view_sha256=[[v.digest for v in group] for group in views],poison_proof=poison,rows=rr,control_selected=control,larger_audit_selected=audit,guarded_selected=guard,cal_group_gains=gains,coupling_gamma_active=int(np.sum(orig.coefficients[:,2]>1e-6)),coupling_gamma_sum=float(np.sum(orig.coefficients[:,2])),product_weight_sum=float(np.sum(orig.coefficients[:,:2])),permuted_roles=permutation,zero_coupling=zero,shuffled_fit=shuffle)


def summarize(panels):
    def stat(x):return dict(mean=float(np.mean(x)),median=float(np.median(x)),minimum=float(np.min(x)),maximum=float(np.max(x)))
    return dict(panels=len(panels),held_triplets=sum(p['held_triplets'] for p in panels),cal_promotions=sum(p['guarded_selected']=='coupled3' for p in panels),held_wins=sum(p['rows']['coupled3']['held']['accuracy']>p['rows'][p['control_selected']]['held']['accuracy'] for p in panels),promoted_and_held_wins=sum(p['guarded_selected']=='coupled3' and p['rows']['coupled3']['held']['accuracy']>p['rows'][p['control_selected']]['held']['accuracy'] for p in panels),held_vs_larger_wins=sum(p['rows']['coupled3']['held']['accuracy']>p['rows'][p['larger_audit_selected']]['held']['accuracy'] for p in panels),coupled=stat([p['rows']['coupled3']['held']['accuracy'] for p in panels]),control_selected=stat([p['rows'][p['control_selected']]['held']['accuracy'] for p in panels]),larger_audit_selected=stat([p['rows'][p['larger_audit_selected']]['held']['accuracy'] for p in panels]),guarded=stat([p['rows'][p['guarded_selected']]['held']['accuracy'] for p in panels]),per_mode={m:stat([p['rows'][m]['held']['accuracy'] for p in panels])for m in panels[0]['rows']},future_affine_descriptor_rmse=stat([p['rows']['future_affine']['held_future_forecast']['actor_weighted_rmse']for p in panels]),future_fit_mean_rmse=stat([p['rows']['future_affine']['held_future_forecast']['fit_mean_rmse']for p in panels]),poison_exact_view_rows=sum(r['exact_view_rows'] for p in panels for r in p['poison_proof']),poison_exact_triplets=sum(r['exact_triplets'] for p in panels for r in p['poison_proof']),permuted_coupling=stat([p['permuted_roles']['held']['accuracy']for p in panels]),zero_coupling=stat([p['zero_coupling']['held']['accuracy']for p in panels]),shuffled_fit=stat([p['shuffled_fit']['held']['accuracy']for p in panels]))


def run(path,quick=False):
    g,_=_g30();rows=g.load(path)
    if len(rows)!=480:raise ValueError('source window inventory changed')
    panels=[]
    for seed,omit in zip(SEEDS[:1] if quick else SEEDS,OMITTED):
        t=time.perf_counter();p=panel(g,rows,seed,omit);panels.append(p);print(f'{seed} omit {omit} control {p["control_selected"]} audit {p["larger_audit_selected"]} guard {p["guarded_selected"]} {time.perf_counter()-t:.1f}s',flush=True)
    return dict(scope='Literal two present-role 12D input, withheld current target never used even in scaling, actual next-window target-device preference and larger inferred affine descriptor audit. No source fact added, graph/HKB/native/medical/causal claim.',source_sha256=g.SOURCE_SHA,g30_loader_sha256=G30_SHA,source_windows=len(rows),quick=quick,panels=panels,summary=summarize(panels))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO17_MISSING_ROLE_RESULTS.json'));a=p.parse_args();d=run(a.mhealth,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
