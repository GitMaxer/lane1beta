"""GEO14 exact finite-cloud topology, controlled stress and MHEALTH acceleration."""
from dataclasses import dataclass
from pathlib import Path
import argparse,collections,hashlib,json,time,zipfile
import numpy as np
from .local_persistent_topology import normalize_cloud,persistent_h0_h1,full_boundary_oracle,sample_delay,signature
from .local_topology_features import MODES,GEOMETRY_MODES,CONTROL_MODES,WIDTHS,extract_window,future_recurrence

MHEALTH_SHA='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'
USECOLS=(0,1,2,5,6,7,14,15,16,23)
SEEDS=(140901,140907,140913,140921,140927,140933)
OMITTED=(1,4,6,9,11,12)
CLASS_RIDGES=(.1,1.,10.)
REG_RIDGES=(.01,.1,1.,10.)

@dataclass(frozen=True)
class Window:
    actor:int
    activity:int
    start:int
    end:int
    acceleration:np.ndarray

    @property
    def source_id(self):return hashlib.sha256(f'{MHEALTH_SHA}:subject{self.actor}:{self.start}:{self.end}:{self.activity}'.encode()).hexdigest()


def load_mhealth(path,cap=6):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=MHEALTH_SHA:raise ValueError('archive digest changed')
    if not 1<=cap<=20:raise ValueError('unsupported window cap')
    rows=[];meta=[]
    with zipfile.ZipFile(path) as z:
        for actor in range(1,11):
            name=f'MHEALTHDATASET/mHealth_subject{actor}.log'
            # Explicit selected columns only: acceleration and observed activity.
            # No ECG/gyro/magnetic variable materialized in memory or analyzed.
            with z.open(name) as f:a=np.loadtxt(f,dtype=np.float64,usecols=USECOLS)
            if a.ndim!=2 or a.shape[1]!=10 or not np.isfinite(a).all() or not np.all(a[:,-1]==np.floor(a[:,-1])):raise ValueError('invalid acceleration/activity source')
            y=a[:,-1].astype(np.int64)
            if np.any((y<0)|(y>12)):raise ValueError('unexpected activity label')
            starts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)];by=collections.defaultdict(list)
            for i,j in zip(starts[:-1],starts[1:]):
                k=int(y[i])
                if k>0:by[k].extend(range(int(i),int(j)-249,250))
            counts={}
            for k in range(1,13):
                options=by[k]
                if not options:counts[str(k)]=dict(available=0,selected=0);continue
                ids=np.rint(np.linspace(0,len(options)-1,min(cap,len(options)))).astype(int);counts[str(k)]=dict(available=len(options),selected=len(ids))
                for j in ids:
                    start=options[int(j)];v=np.array(a[start:start+250,:9].reshape(250,3,3),copy=True);v.flags.writeable=False;rows.append(Window(actor,k,start,start+250,v))
            meta.append(dict(actor=actor,source_samples=len(a),observed_activity_samples=int(np.sum(y>0)),null_samples=int(np.sum(y==0)),activity_windows=counts))
    for actor in range(1,11):
        ss=sorted((r.start,r.end) for r in rows if r.actor==actor)
        if any(s[1]>t[0] for s,t in zip(ss,ss[1:])):raise AssertionError('overlapping selected source windows')
    return rows,meta


def _shape_points(name,n=24):
    theta=np.arange(n)*2*np.pi/n
    if name=='circle':return np.c_[np.cos(theta),np.sin(theta)]
    if name=='line':return np.c_[np.linspace(-1,1,n),np.zeros(n)]
    if name=='open_arc':
        t=np.linspace(0,1.5*np.pi,n);return np.c_[np.cos(t),np.sin(t)]
    if name=='figure_eight':return np.c_[np.sin(theta),np.sin(theta)*np.cos(theta)]
    raise ValueError('unknown synthetic shape')


def controlled_stress():
    rows=[];shapes=('circle','line','open_arc','figure_eight');sigmas=(0.,.02,.05,.1,.2)
    for name in shapes:
        base,_=normalize_cloud(_shape_points(name));p=persistent_h0_h1(base);ref=p.longest_loop
        for seed in range(14001,14007):
            rng=np.random.default_rng(seed);q=rng.normal(size=base.shape);q/=np.sqrt(np.mean(np.sum(q*q,axis=1)))
            for sigma in sigmas:
                x,_=normalize_cloud(base+sigma*q);z=persistent_h0_h1(x);actual=float(np.max(np.linalg.norm(x-base,axis=1)));delta=abs(z.longest_loop-ref)
                if delta>4*actual+1e-10:raise AssertionError('finite point-correspondence stability check missed bound')
                rows.append(dict(shape=name,seed=seed,noise_rms=sigma,reference_longest_h1=ref,longest_h1=z.longest_loop,positive_h1_bars=len(z.h1),h0_max=float(z.h0.max()),actual_max_matched_displacement=actual,longest_h1_change=delta,stability_bound=4*actual))
        rng=np.random.default_rng(14099);rot=np.array([[.6,-.8],[.8,.6]]);x,_=normalize_cloud((base@rot*2.7+np.array([3.,-4.]))[rng.permutation(len(base))]);z=persistent_h0_h1(x)
        np.testing.assert_allclose(z.h0,p.h0,atol=1e-12,rtol=0);np.testing.assert_allclose(z.h1,p.h1,atol=1e-12,rtol=0)
    rng=np.random.default_rng(14119);oracle_checks=0
    for _ in range(120):
        a=rng.integers(-2,3,(int(rng.integers(3,9)),3)).astype(np.float64);p=persistent_h0_h1(a);h0,h1=full_boundary_oracle(a);np.testing.assert_array_equal(p.h0,h0);np.testing.assert_array_equal(p.h1,h1);oracle_checks+=1
    t=np.arange(250)/50.;s=np.sin(2*np.pi*1.25*t);lag=10;rng=np.random.default_rng(14121);rr={}
    for name,a in (('sinusoid',s),('ramp',np.linspace(-1,1,250)),('time_shuffled_sinusoid',s[rng.permutation(len(s))])):
        p=persistent_h0_h1(sample_delay(a,lag));ui=np.rint(np.linspace(0,len(a)-2*lag-1,24)).astype(int);old,_=normalize_cloud(np.c_[a[ui],a[ui+lag],a[ui+2*lag]]);uniform=persistent_h0_h1(old);rr[name]=dict(longest_h1=p.longest_loop,positive_h1_bars=len(p.h1),signature6=signature(p,6).tolist(),uniform_anchor_diagnostic_longest_h1=uniform.longest_loop)
    summary={name:{str(sigma):dict(mean_longest_h1=float(np.mean([r['longest_h1'] for r in rows if r['shape']==name and r['noise_rms']==sigma])),min_longest_h1=float(np.min([r['longest_h1'] for r in rows if r['shape']==name and r['noise_rms']==sigma])),max_longest_h1=float(np.max([r['longest_h1'] for r in rows if r['shape']==name and r['noise_rms']==sigma]))) for sigma in sigmas} for name in shapes}
    return dict(scope='Controlled finite geometric point clouds, no HKB/native, no true sensor loop/medical claims.',oracle_exact_checks=oracle_checks,isometry_permutation_scale_checks=len(shapes),stability_checks=len(rows),rows=rows,summary=summary,delay_diagnostic=rr)


def feature_bank(rows):
    features={s:{m:{w:[] for w in WIDTHS} for m in MODES} for s in ('full','prefix')};times={s:{m:[] for m in MODES} for s in ('full','prefix')};work={s:{m:[] for m in GEOMETRY_MODES} for s in ('full','prefix')};targets=[]
    for i,r in enumerate(rows):
        for scope,a in (('full',r.acceleration),('prefix',r.acceleration[:125])):
            fs,ts,ws=extract_window(a)
            for m in MODES:
                for w in WIDTHS:features[scope][m][w].append(fs[m][w])
                times[scope][m].append(ts[m])
            for m in GEOMETRY_MODES:work[scope][m].extend(ws[m])
        targets.append(future_recurrence(r.acceleration[125:]))
        if (i+1)%120==0 or i+1==len(rows):print(f'features {i+1}/{len(rows)}',flush=True)
    features={s:{m:{w:np.stack(v) for w,v in q.items()} for m,q in a.items()} for s,a in features.items()}
    timing={}
    for s in times:
        timing[s]={}
        for m,v in times[s].items():
            x=dict(windows=len(v),mean_descriptor_ms=float(np.mean(v)),median_descriptor_ms=float(np.median(v)),total_descriptor_ms=float(np.sum(v)))
            if m in GEOMETRY_MODES:
                a=work[s][m];x.update(clouds=len(a),total_edges=sum(r['edges'] for r in a),total_triangles=sum(r['triangles'] for r in a),total_xor_reductions=sum(r['xor_reductions'] for r in a),median_ph_ms=float(np.median([r['ph_ms'] for r in a])),mean_ph_ms=float(np.mean([r['ph_ms'] for r in a])),max_numeric_workspace_bytes=max(r['numeric_workspace_bytes'] for r in a),max_logical_pivot_payload_bytes=max(r['logical_pivot_payload_bytes'] for r in a))
            timing[s][m]=x
    return features,np.stack(targets),timing


def _indices_for(rows,seed,omit):
    order=np.random.default_rng(seed).permutation(np.arange(1,11));groups=(order[:5],order[5:7],order[7:]);idx=tuple(np.array([i for i,r in enumerate(rows) if r.actor in g and (j!=0 or r.activity!=omit)],dtype=np.int64) for j,g in enumerate(groups))
    if any(set(groups[i])&set(g) for i in range(len(groups)) for g in groups[:i]):raise AssertionError('actor leakage')
    return groups,idx


def _quality(pred,truth,actors,omit):
    pred=np.asarray(pred);truth=np.asarray(truth);actors=np.asarray(actors);known=truth!=omit;unknown=~known;admit=pred>=1
    b=dict(known=int(known.sum()),unknown=int(unknown.sum()),correct_known=int(np.sum(known&admit&(pred==truth))),wrong_known=int(np.sum(known&admit&(pred!=truth))),refused_known=int(np.sum(known&~admit)),refused_unknown=int(np.sum(unknown&~admit)),false_unknown=int(np.sum(unknown&admit)))
    if not b['known'] or not b['unknown']:raise ValueError('known/unknown source unsupported')
    b['utility']=.5*(b['correct_known']/b['known']+b['refused_unknown']/b['unknown']);b['per_actor']={str(int(a)):dict(count=int(np.sum(actors==a)),known=int(np.sum((actors==a)&known)),correct_known=int(np.sum((actors==a)&known&admit&(pred==truth))),unknown=int(np.sum((actors==a)&unknown)),refused_unknown=int(np.sum((actors==a)&unknown&~admit))) for a in sorted(set(actors))};return b


def _nearest(q,bank,y,width):
    pred=[];score=[]
    for start in range(0,len(q),32):
        d=np.sum((q[start:start+32,None,:]-bank[None,:,:])**2,axis=2);j=np.argmin(d,axis=1);pred.extend(y[j]);score.extend(np.exp(-d[np.arange(len(j)),j]/(2*width)))
    return np.asarray(pred),np.asarray(score)


def _threshold(pred,score,truth,omit):
    known=truth!=omit;unknown=~known;ts=np.unique(np.r_[-1.,score,np.nextafter(score,np.inf),1.])
    def utility(t):return .5*(np.mean(((pred==truth)&(score>=t))[known])+np.mean((score<t)[unknown]))
    return float(max(ts,key=lambda t:(utility(t),t)))


def _class_arm(x,y,actor,idx,omit):
    fit,cal,held=idx;mean=x[fit].mean(0);std=np.maximum(x[fit].std(0),1e-8);xf,xc,xh=[(x[i]-mean)/std for i in idx];width=x.shape[1];choices=[];t=time.perf_counter()
    for lam in CLASS_RIDGES:
        cov=np.cov(xf.T)+lam*np.eye(width);e,v=np.linalg.eigh(cov);w=v/np.sqrt(e);bank=xf@w;p,s=_nearest(xc@w,bank,y[fit],width);threshold=_threshold(p,s,y[cal],omit);q=_quality(np.where(s>=threshold,p,0),y[cal],actor[cal],omit);choices.append((q['utility'],lam,w,bank,threshold,q))
    _,lam,w,bank,threshold,cq=max(choices,key=lambda a:(a[0],a[1]));fit_ms=1000*(time.perf_counter()-t);xh=xh@w;t=time.perf_counter();p,s=_nearest(xh,bank,y[fit],width);query_ms=1000*(time.perf_counter()-t);hq=_quality(np.where(s>=threshold,p,0),y[held],actor[held],omit);known=y[held]!=omit
    return dict(cal=cq,held=hq,known_top1=int(np.sum((p==y[held])&known)),fit_bank_numeric_bytes=bank.nbytes,reader_operator_numeric_bytes=mean.nbytes+std.nbytes+w.nbytes+8,selected_ridge=lam,threshold=threshold,fit_ms=fit_ms,held_query_ms=query_ms,all_cal=[dict(utility=a[0],ridge=a[1]) for a in choices])


def _reg_arm(x,target,y,actor,idx,omit):
    fit,cal,held=idx;cal=cal[y[cal]!=omit]
    if np.any(y[fit]==omit) or np.any(y[cal]==omit):raise ValueError('omitted activity leaked into regression FIT/CAL')
    mean=x[fit].mean(0);std=np.maximum(x[fit].std(0),1e-8);xf,xc,xh=[(x[i]-mean)/std for i in (fit,cal,held)];ym=target[fit].mean(0);choices=[];t=time.perf_counter()
    for lam in REG_RIDGES:
        w=np.linalg.solve(xf.T@xf+lam*np.eye(x.shape[1]),xf.T@(target[fit]-ym));p=np.clip(xc@w+ym,0.,1.);rmse=float(np.sqrt(np.mean((p-target[cal])**2)));choices.append((rmse,lam,w))
    crmse,lam,w=min(choices,key=lambda a:(a[0],-a[1]));fit_ms=1000*(time.perf_counter()-t);t=time.perf_counter();p=np.clip(xh@w+ym,0.,1.);query_ms=1000*(time.perf_counter()-t);err=p-target[held];known=y[held]!=omit
    return dict(cal_rmse=crmse,held_rmse=float(np.sqrt(np.mean(err**2))),held_known_rmse=float(np.sqrt(np.mean(err[known]**2))),held_omitted_rmse=float(np.sqrt(np.mean(err[~known]**2))),held_count=len(held),held_known_count=int(known.sum()),held_omitted_count=int((~known).sum()),constant_fit_mean_rmse=float(np.sqrt(np.mean((target[held]-ym)**2))),reader_numeric_bytes=mean.nbytes+std.nbytes+w.nbytes+ym.nbytes,fit_numeric_bytes=x[fit].nbytes+target[fit].nbytes,selected_ridge=lam,fit_ms=fit_ms,held_query_ms=query_ms,all_cal=[dict(rmse=a[0],ridge=a[1]) for a in choices],held_per_actor_rmse={str(int(a)):float(np.sqrt(np.mean(err[actor[held]==a]**2))) for a in sorted(set(actor[held]))})


def panel(rows,features,targets,seed,omit,width):
    y=np.asarray([r.activity for r in rows]);actor=np.asarray([r.actor for r in rows]);groups,idx=_indices_for(rows,seed,omit);cr={};pr={}
    for m in MODES:cr[m]=_class_arm(features['full'][m][width],y,actor,idx,omit);pr[m]=_reg_arm(features['prefix'][m][width],targets,y,actor,idx,omit)
    g=max(GEOMETRY_MODES,key=lambda m:cr[m]['cal']['utility']);e=max(CONTROL_MODES,key=lambda m:cr[m]['cal']['utility']);guard=g if cr[g]['cal']['utility']>cr[e]['cal']['utility']+.02 else e
    rg=min(GEOMETRY_MODES,key=lambda m:pr[m]['cal_rmse']);re=min(CONTROL_MODES,key=lambda m:pr[m]['cal_rmse']);rguard=rg if pr[rg]['cal_rmse']<.98*pr[re]['cal_rmse'] else re
    return dict(seed=seed,omitted_activity=omit,width=width,fit_actors=list(map(int,groups[0])),cal_actors=list(map(int,groups[1])),held_actors=list(map(int,groups[2])),fit_rows=len(idx[0]),cal_rows=len(idx[1]),held_rows=len(idx[2]),fit_source_sha256=hashlib.sha256(''.join(rows[int(i)].source_id for i in idx[0]).encode()).hexdigest(),cal_source_sha256=hashlib.sha256(''.join(rows[int(i)].source_id for i in idx[1]).encode()).hexdigest(),held_source_sha256=hashlib.sha256(''.join(rows[int(i)].source_id for i in idx[2]).encode()).hexdigest(),classification=dict(rows=cr,cal_geometry_selected=g,cal_control_selected=e,guarded_selected=guard),future_recurrence=dict(rows=pr,cal_geometry_selected=rg,cal_control_selected=re,guarded_selected=rguard))


def summary(panels):
    out={}
    for width in WIDTHS:
        pp=[p for p in panels if p['width']==width]
        if not pp:continue
        def cls(rs):
            c={k:sum(r['held'][k] for r in rs) for k in ('known','unknown','correct_known','wrong_known','refused_known','refused_unknown','false_unknown')};return dict(**c,known_top1=sum(r['known_top1'] for r in rs),mean_held_utility=float(np.mean([r['held']['utility'] for r in rs])),mean_cal_utility=float(np.mean([r['cal']['utility'] for r in rs])),mean_query_ms=float(np.mean([r['held_query_ms'] for r in rs])),mean_fit_bank_numeric_bytes=float(np.mean([r['fit_bank_numeric_bytes'] for r in rs])),reader_operator_numeric_bytes=rs[0]['reader_operator_numeric_bytes'])
        def reg(rs):return dict(**{k:float(np.mean([r[k] for r in rs])) for k in ('cal_rmse','held_rmse','held_known_rmse','held_omitted_rmse','constant_fit_mean_rmse','held_query_ms','fit_ms')},held_count=sum(r['held_count'] for r in rs),held_omitted_count=sum(r['held_omitted_count'] for r in rs),reader_numeric_bytes=rs[0]['reader_numeric_bytes'],mean_fit_numeric_bytes=float(np.mean([r['fit_numeric_bytes'] for r in rs])))
        ss={}
        for task,f in (('classification',cls),('future_recurrence',reg)):
            qq=[p[task] for p in pp];ss[task]=dict(panels=len(qq),promoted=sum(p['guarded_selected'] in GEOMETRY_MODES for p in qq),geometry_held_wins=sum((p['rows'][p['cal_geometry_selected']]['held']['utility']>p['rows'][p['cal_control_selected']]['held']['utility']) if task=='classification' else (p['rows'][p['cal_geometry_selected']]['held_rmse']<p['rows'][p['cal_control_selected']]['held_rmse']) for p in qq),geometry_selected=f([p['rows'][p['cal_geometry_selected']] for p in qq]),control_selected=f([p['rows'][p['cal_control_selected']] for p in qq]),guarded=f([p['rows'][p['guarded_selected']] for p in qq]),arms={m:f([p['rows'][m] for p in qq]) for m in MODES})
        out[str(width)+'D']=ss
    return out


def run(path,quick=False):
    controlled=controlled_stress();rows,meta=load_mhealth(path,cap=1 if quick else 6);print(f'MHEALTH acceleration-only {len(rows)} windows / {len(set(r.actor for r in rows))} actors',flush=True);features,targets,timing=feature_bank(rows);panels=[]
    for seed,omit in zip(SEEDS[:1] if quick else SEEDS,OMITTED):
        for width in WIDTHS:panels.append(panel(rows,features,targets,seed,omit,width));print(f'{seed} omit {omit} width {width}',flush=True)
    return dict(scope='Exact finite local geometric proximity topology; MHEALTH accelerometer-only observed activity retrieval and future recurrence proxy, no ECG/medical inference, no HKB/native, no knowledge graph search or facts.',source_sha256=MHEALTH_SHA,source_url='https://doi.org/10.24432/C5TW22',source_attribution='Banos, O., Garcia, R., & Saez, A. (2014). MHEALTH [Dataset]. UCI Machine Learning Repository. CC BY 4.0.',parsed_zero_based_columns=USECOLS,quick=quick,actors=len(meta),windows=len(rows),source_metadata=meta,controlled=controlled,feature_timing=timing,panels=panels,summary=summary(panels))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO14_MHEALTH_RESULTS.json'));a=p.parse_args();d=run(a.mhealth,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
