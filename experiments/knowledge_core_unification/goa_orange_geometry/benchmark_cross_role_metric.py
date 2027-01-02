"""GEO16 exact G30 MHEALTH source splits, local learned role coupling."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from .cross_role_metric import MODES,PARAMS,RIDGES,CrossRoleMetric,fit_metric,inventory_digest,design

SEEDS=(5413,5431,5449,5471,5501,5507,5521,5557)
OMITTED=(1,3,4,6,7,9,10,12)
G30_SHA='23178bfc1e113619f1dd0f0224e7e65ce788c487d50ac56b8ef7b2dda1cfa21d'
REL_SHA='d34dc12d2e3e1acd55554eed36604d93ad299b59a66548b1aff800abe5ffba55'
PRIMARY_CONTROLS=('uniform','same_device','fit_single','fit_grid','product3','diagonal6','role_psd6')
AUDIT=('diagonal18','full_psd18')
PERM=np.array([0,1,2,3,4,5,7,8,6,10,11,9,14,12,13,17,15,16])


def _g30():
    # Read-only dependency on actual repository G30, not reconstructed split.
    from ..goa_orange_integration import benchmark_mhealth_context as g
    from ..goa_orange_integration import relative_orientation as r
    if hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()!=G30_SHA or hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest()!=REL_SHA:raise ValueError('G30 source/split implementation changed; use pinned edition from commit1f8d1e4 and relative_orientation pin')
    return g,r


def _accuracy(margin,batch,take=None):
    if take is None:take=np.ones(len(margin),dtype=bool)
    a=np.where(margin>1e-12,1.,np.where(margin<-1e-12,0.,.5));return float(np.average(a[take],weights=batch.weights[take]))


def _scores(margin,batch):
    groups=np.asarray(batch.groups);return dict(accuracy=_accuracy(margin,batch),per_actor={g:_accuracy(margin,batch,groups==g) for g in sorted(set(groups))},per_context={str(j):_accuracy(margin,batch,batch.context==j) for j in range(3)},correct=int(np.sum(margin>1e-12)),wrong=int(np.sum(margin<-1e-12)),ties=int(np.sum(np.abs(margin)<=1e-12)),triplets=len(margin))


def _time(fn,n=3):
    t=[]
    for _ in range(n):a=time.perf_counter_ns();fn();t.append((time.perf_counter_ns()-a)/1e6)
    return float(np.median(t))


def _permuted(batch,relative):return relative.RelativeBatch(batch.near[:,PERM],batch.far[:,PERM],batch.context,batch.groups,batch.version)


def _shuffle(batch,relative,seed,only_context=None,version=None):
    a=np.array(batch.near,copy=True);b=np.array(batch.far,copy=True);groups=np.asarray(batch.groups);rng=np.random.default_rng(seed);n=0
    for g in sorted(set(groups)):
        for c in range(3):
            if only_context is not None and c!=only_context:continue
            j=np.flatnonzero((groups==g)&(batch.context==c));ix=rng.choice(j,len(j)//2,replace=False);a[ix],b[ix]=b[ix].copy(),a[ix].copy();n+=len(ix)
    return relative.RelativeBatch(a,b,batch.context,batch.groups,version or batch.version),n


def controlled_teacher(relative):
    def make(seed,tag):
        r=np.random.default_rng(seed);n=180;c=np.arange(n)%3;near=np.empty((n,3,6));far=np.empty_like(near)
        for i,j in enumerate(c):
            a=(j+1)%3;b=(j+2)%3;v=r.normal(size=6);u=r.normal(size=6);near[i,a]=v;near[i,b]=v;near[i,j]=u;far[i]=near[i];far[i,b]=-v
        return relative.RelativeBatch(near.reshape(n,18),far.reshape(n,18),c,tuple(f'{tag}{i%5}' for i in range(n)),'GEO16:controlled')
    fit=make(14001,'FIT');held=make(14009,'HELD');out={}
    for mode in ('laplacian6','role_psd6','diagonal6','product3'):
        m,st=fit_metric(fit,mode,.002);out[mode]=dict(held=_scores(m.margin(held),held),coefficients=m.coefficients.tolist(),status=st,numeric_bytes=m.numeric_bytes)
    return dict(scope='Synthetic identical role/group norms with chosen aligned/opposite pair relation only, source groups disjoint, not physical evidence.',rows=out)


def panel(g,relative,rows,seed,omitted):
    people=np.random.default_rng(seed).permutation(np.arange(1,11));(fit,fp),(cal,cp),(held,hp)=g.split(rows,(people[:5],people[5:7],people[7:]),omitted,seed)
    fits={};rr={};margins_cal={};margins_held={}
    # Original G30 fixed and FIT-only source controls preserved exactly.
    za,zb,zc=map(g.factor_design,(fit,cal,held));shares={'uniform':np.ones((3,3))/3,'same_device':np.eye(3),'fit_grid':g.grid_shares(fit),'fit_single':np.stack([max(np.eye(3),key=lambda w:g.accuracy(za@w,fit,fit.context==j))for j in range(3)])}
    def baseline(z,b,m):return np.sum(z*m[b.context],axis=1)
    for mode,c in shares.items():
        ca=baseline(zb,cal,c);he=baseline(zc,held,c);margins_cal[mode]=ca;margins_held[mode]=he;rr[mode]=dict(cal=_scores(ca,cal),held=_scores(he,held),learned_numeric_bytes=0 if mode in ('uniform','same_device') else c.nbytes,coefficients=c.tolist(),held_margin_ms=_time(lambda:baseline(g.factor_design(held),held,c)))
    # Equal input, context and group weights; CAL chooses ridge for each arm.
    for mode in MODES:
        choices=[]
        for ridge in RIDGES:
            model,status=fit_metric(fit,mode,ridge);ca=model.margin(cal);choices.append((_accuracy(ca,cal),ridge,model,status,ca))
        _,ridge,m,status,ca=max(choices,key=lambda a:(a[0],a[1]));he=m.margin(held);fits[mode]=m;margins_cal[mode]=ca;margins_held[mode]=he
        rr[mode]=dict(cal=_scores(ca,cal),held=_scores(he,held),ridge=ridge,coefficients=m.coefficients.tolist(),learned_numeric_bytes=m.numeric_bytes,fit_digest=m.fit_digest,metric_digest=m.digest,fit_status=status,all_cal=[dict(accuracy=a[0],ridge=a[1],fit_status=a[3]) for a in choices],held_margin_ms=_time(lambda:m.margin(held)))
    control=max(PRIMARY_CONTROLS,key=lambda n:rr[n]['cal']['accuracy']);audit=max(AUDIT,key=lambda n:rr[n]['cal']['accuracy']);cm=margins_cal[control];gm=margins_cal['laplacian6'];groups=np.asarray(cal.groups);gains={x:_accuracy(gm,cal,groups==x)-_accuracy(cm,cal,groups==x) for x in sorted(set(groups))}
    guard='laplacian6' if rr['laplacian6']['cal']['accuracy']>rr[control]['cal']['accuracy']+.03 and min(gains.values())>0 else control
    # Original G30 diagonal default reference ensures same design/weights.
    rootdiag=relative.RelativeMetric.fit(fit,0,'diagonal');rmargin=rootdiag.margin(held)
    reference=dict(g30_diag_accuracy=_accuracy(rmargin,held),g30_diag_numeric_bytes=rootdiag.numeric_nbytes)
    # Negative alignment control: preserve per-role and within mean/std group
    # norms, destroy chosen component correspondence. No retuning ridge.
    pf,pc,ph=[_permuted(b,relative) for b in (fit,cal,held)];permutation={}
    for mode in ('product3','diagonal6'):
        diff=float(np.max(np.abs(design(held,mode)-design(ph,mode))));permutation[mode+'_invariant_design_max_abs']=diff
        if diff>1e-12:raise AssertionError('role/group norm permutation changed matched control')
    for mode in ('laplacian6','role_psd6'):
        m,st=fit_metric(pf,mode,fits[mode].ridge);permutation[mode]=dict(cal=_scores(m.margin(pc),pc),held=_scores(m.margin(ph),ph),coefficients=m.coefficients.tolist(),fit_digest=m.fit_digest,fit_status=st)
    shuffled,n=_shuffle(fit,relative,seed+313);sm,ss=fit_metric(shuffled,'laplacian6',fits['laplacian6'].ridge);shuffle=dict(flipped=n,cal=_scores(sm.margin(cal),cal),held=_scores(sm.margin(held),held),coefficients=sm.coefficients.tolist(),fit_digest=sm.fit_digest,fit_status=ss)
    m=fits['laplacian6'];coeff=m.coefficients.copy();coeff[:,3:]=0.;ab=CrossRoleMetric('laplacian6',coeff,m.source_version,m.fit_digest,m.ridge);zero=dict(cal=_scores(ab.margin(cal),cal),held=_scores(ab.margin(held),held),numeric_effect_max_abs=float(np.max(np.abs(m.margin(held)-ab.margin(held)))))
    # Artificial context-local Fit preference revision. No source authorization
    # transfer; new source pin must be used explicitly for numeric replay.
    version=fit.version+':geo16-synthetic-context2-revision';rev,n2=_shuffle(fit,relative,seed+937,only_context=2,version=version);revised,status=fit_metric(rev,'laplacian6',m.ridge);reheld=relative.RelativeBatch(held.near,held.far,held.context,held.groups,version);old=m.margin(held);new=revised.margin(reheld);other=held.context!=2
    exact_coeff=bool(np.array_equal(m.coefficients[:2],revised.coefficients[:2]));exact_scores=bool(np.array_equal(old[other],new[other]))
    if not exact_coeff or not exact_scores:raise AssertionError('pure context locality changed independent task rows')
    stale=[]
    for model,batch in ((m,reheld),(revised,held)):
        try:model.margin(batch);stale.append(False)
        except ValueError:stale.append(True)
    if not all(stale):raise AssertionError('stale source pin accepted')
    locality=dict(flipped_context2=n2,exact_independent_coefficients=exact_coeff,exact_independent_margin_rows=int(other.sum()),revised_context_rows=int((~other).sum()),revised_context_changed_margins=int(np.sum(old[~other]!=new[~other])),stale_refusals=len(stale),old_fit_digest=m.fit_digest,new_fit_digest=revised.fit_digest,old_metric_digest=m.digest,new_metric_digest=revised.digest,refit_status=status)
    return dict(seed=seed,omitted=omitted,fit_people=people[:5].tolist(),cal_people=people[5:7].tolist(),held_people=people[7:].tolist(),fit_triplets=len(fit.near),cal_triplets=len(cal.near),held_triplets=len(held.near),fit_possible=fp,cal_possible=cp,held_possible=hp,fit_inventory_sha256=inventory_digest(fit),cal_inventory_sha256=inventory_digest(cal),held_inventory_sha256=inventory_digest(held),source_version=fit.version,rows=rr,control_selected=control,larger_audit_selected=audit,guarded_selected=guard,cal_group_gains=gains,laplacian_gamma_active=int(np.sum(m.coefficients[:,3:]>1e-6)),laplacian_gamma_sum=float(np.sum(m.coefficients[:,3:])),laplacian_product_sum=float(np.sum(m.coefficients[:,:3])),laplacian_role_eigenvalues=[np.linalg.eigvalsh(m.role_matrix(j)).tolist() for j in range(3)],g30_reference=reference,permuted_roles=permutation,shuffled_fit=shuffle,zero_coupling=zero,source_locality=locality)


def summarize(panels):
    def stat(rs):return dict(median=float(np.median(rs)),mean=float(np.mean(rs)),min=float(np.min(rs)),max=float(np.max(rs)))
    a=dict(panels=len(panels),held_triplets=sum(p['held_triplets'] for p in panels),cal_promotions=sum(p['guarded_selected']=='laplacian6' for p in panels),held_wins=sum(p['rows']['laplacian6']['held']['accuracy']>p['rows'][p['control_selected']]['held']['accuracy'] for p in panels),held_vs_larger_wins=sum(p['rows']['laplacian6']['held']['accuracy']>p['rows'][p['larger_audit_selected']]['held']['accuracy'] for p in panels),promoted_and_held_wins=sum(p['guarded_selected']=='laplacian6' and p['rows']['laplacian6']['held']['accuracy']>p['rows'][p['control_selected']]['held']['accuracy'] for p in panels),laplacian=stat([p['rows']['laplacian6']['held']['accuracy'] for p in panels]),control_selected=stat([p['rows'][p['control_selected']]['held']['accuracy'] for p in panels]),larger_audit_selected=stat([p['rows'][p['larger_audit_selected']]['held']['accuracy'] for p in panels]),guarded=stat([p['rows'][p['guarded_selected']]['held']['accuracy'] for p in panels]),per_mode={m:stat([p['rows'][m]['held']['accuracy'] for p in panels]) for m in panels[0]['rows']},permuted_lap=stat([p['permuted_roles']['laplacian6']['held']['accuracy'] for p in panels]),permuted_psd=stat([p['permuted_roles']['role_psd6']['held']['accuracy'] for p in panels]),shuffled_fit_lap=stat([p['shuffled_fit']['held']['accuracy'] for p in panels]),zero_coupling=stat([p['zero_coupling']['held']['accuracy'] for p in panels]),pure_context_locality_exact_rows=sum(p['source_locality']['exact_independent_margin_rows'] for p in panels),stale_refusals=sum(p['source_locality']['stale_refusals'] for p in panels));return a


def run(path,quick=False):
    g,r=_g30();rows=g.load(path)
    if len(rows)!=480:raise ValueError('G30 source inventory changed')
    panels=[]
    for seed,omit in zip(SEEDS[:1] if quick else SEEDS,OMITTED):
        t=time.perf_counter();p=panel(g,r,rows,seed,omit);panels.append(p);print(f'{seed} omit {omit} control {p["control_selected"]} audit {p["larger_audit_selected"]} guard {p["guarded_selected"]} {time.perf_counter()-t:.1f}s',flush=True)
    result=summarize(panels)
    if not quick and (result['held_triplets']!=16568 or abs(result['per_mode']['same_device']['median']-.87918)>1e-5):raise AssertionError('original G30 control/split replay changed')
    return dict(scope='Detached G30 observed next-window relative device geometry, explicit per-task positive product/pair coupling, no graph, HKB, native, medical interpretation or causal effect. Role axes standardized locally, not guaranteed physical correspondence.',source_sha256=g.SOURCE_SHA,source_url='https://doi.org/10.24432/C5TW22',g30_loader_sha256=G30_SHA,relative_batch_module_sha256=REL_SHA,source_windows=len(rows),quick=quick,controlled=controlled_teacher(r),panels=panels,summary=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO16_ROLE_COUPLING_RESULTS.json'));a=p.parse_args();d=run(a.mhealth,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
