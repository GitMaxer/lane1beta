"""GEO15 bounded ordered local rotations, observed transfer vs future forecast."""
from dataclasses import dataclass
from pathlib import Path
import argparse,collections,hashlib,json,time,zipfile
import numpy as np
from .benchmark_local_topology import load_mhealth,MHEALTH_SHA
from .ordered_so3_geometry import LOCAL_MODES,LOCAL_CONTROLS,LOCAL_RIDGES,LOCAL_ACTIVE_BYTES,LOCAL_RESERVED_BYTES,local_observed_transfer,exp_rotvec,log_rotation,proper_kabsch,linear_map,unit
from .ordered_so3_forecast import FORECAST_MODES,FORECAST_CONTROLS,FORECAST_RIDGES,FORECAST_RESERVED_BYTES,fit_forecast,prefix_logs

HAPT_SHA='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
BEFORE={7:5,8:4,9:4,10:6,11:5,12:6}
LOCAL_SEEDS=(150901,150907,150913,150921,150927,150933)
LOCAL_OMIT=(1,4,6,9,11,12)
FORECAST_SEEDS=(151001,151003,151009,151013,151021,151027)


def controlled():
    r1=exp_rotvec(np.array([np.pi/3,0.,0.]));r2=exp_rotvec(np.array([0.,np.pi/4,0.]));ordered=r2@r1;reverse=r1@r2;abelian=exp_rotvec(log_rotation(r1)+log_rotation(r2));rng=np.random.default_rng(515);a=rng.normal(size=(80,3));b=a@r1.T+np.array([.3,-.4,.1]);c=b@r2.T+np.array([-.7,.2,.4]);p=local_observed_transfer(np.stack([a,b,c]))
    if not p['qualified']:raise AssertionError('controlled probe underqualified')
    rows=p['rows']['0.0']['rows'];u=rng.normal(size=(80,3));v=u@ordered.T;direct,s,sign=proper_kabsch(u[::2],v[::2]);lin=linear_map(u[::2],v[::2]);
    def err(m):return float(np.sqrt(np.mean((u[1::2]@m.T-v[1::2])**2)))
    return dict(scope='Controlled exact supplied rotation/affine correspondences, no result about body pose or causal/native cognition.',noncommutator=float(np.linalg.norm(ordered-reverse)),ordered_probe_rmse=err(ordered),reverse_probe_rmse=err(reverse),abelian_probe_rmse=err(abelian),direct_procrustes_probe_rmse=err(direct),direct_linear_probe_rmse=err(lin),max_inverse_error=float(np.max(np.abs(ordered.T@ordered-np.eye(3)))),determinant=float(np.linalg.det(ordered)),local_relative_rmse={m:float(np.sqrt(v['relative_mse'])) for m,v in rows.items()})


def _dig(ids):return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def _local_cases(windows):
    out=[]
    for i,w in enumerate(windows):
        for sensor in range(3):
            a=w.acceleration[:,sensor,:];segments=np.stack([a[:80],a[85:165],a[170:250]]);r=local_observed_transfer(segments);out.append(dict(actor=w.actor,activity=w.activity,source_id=w.source_id+':sensor'+str(sensor),**r))
        if (i+1)%140==0 or i+1==len(windows):print(f'observed local cases {i+1}/{len(windows)}',flush=True)
    return out


def _local_stats(cases,mode,lam,omit):
    rr=[x['rows'][str(lam)]['rows'][mode] for x in cases];known=[r for r,x in zip(rr,cases) if x['activity']!=omit];unknown=[r for r,x in zip(rr,cases) if x['activity']==omit]
    def err(a,k):return float(np.sqrt(np.mean([x[k] for x in a]))) if a else None
    by={}
    for actor in sorted({x['actor'] for x in cases}):
        a=[r for r,x in zip(rr,cases) if x['actor']==actor];by[str(actor)]=dict(count=len(a),relative_rmse=err(a,'relative_mse'),vector_rmse=err(a,'vector_mse'))
    return dict(cases=len(rr),held_offsets=sum(x['held_rows'] for x in cases),relative_rmse=err(rr,'relative_mse'),vector_rmse=err(rr,'vector_mse'),scalar_rmse=err(rr,'scalar_mse'),known_relative_rmse=err(known,'relative_mse'),omitted_relative_rmse=err(unknown,'relative_mse'),known_cases=len(known),omitted_cases=len(unknown),mean_query_ms=float(np.mean([r['query_ms'] for r in rr])),active_numeric_bytes=LOCAL_ACTIVE_BYTES[mode],reserved_numeric_bytes=LOCAL_RESERVED_BYTES,per_actor=by)


def local_panel(cases,seed,omit):
    order=np.random.default_rng(seed).permutation(np.arange(1,11));groups=(order[:5],order[5:7],order[7:]);split=[[x for x in cases if x['actor'] in g and (i==2 or x['activity']!=omit)] for i,g in enumerate(groups)];qual=[[x for x in a if x['qualified']] for a in split]
    if any(not x for x in qual) or any(set(groups[i])&set(g) for i in range(len(groups)) for g in groups[:i]):raise ValueError('unsupported group-disjoint local inventory')
    rows={}
    for m in LOCAL_MODES:
        vv=[(_local_stats(qual[1],m,lam,omit)['relative_rmse'],lam) for lam in LOCAL_RIDGES];_,lam=min(vv);rows[m]=dict(selected_ridge=lam,fit=_local_stats(qual[0],m,lam,omit),cal=_local_stats(qual[1],m,lam,omit),held=_local_stats(qual[2],m,lam,omit),all_cal=[dict(lam=l,relative_rmse=v) for v,l in vv])
    g='ordered_rotation';e=min(LOCAL_CONTROLS,key=lambda m:rows[m]['cal']['relative_rmse']);guard=g if rows[g]['cal']['relative_rmse']<.98*rows[e]['cal']['relative_rmse'] else e;lam=rows[g]['selected_ridge'];comm=[x['rows'][str(lam)]['noncommutator_frobenius'] for x in qual[2]]
    rejected=[x for x in split[2] if not x['qualified']]
    diag={k:float(np.sqrt(np.mean([x[k]['vector_mse'] for x in rejected]))) if rejected else None for k in ('additive_all_diagnostic','direct_affine_all_diagnostic')}
    return dict(seed=seed,omitted_activity=omit,fit_actors=list(map(int,groups[0])),cal_actors=list(map(int,groups[1])),held_actors=list(map(int,groups[2])),all_cases=[len(x) for x in split],qualified_cases=[len(x) for x in qual],all_omitted_held_cases=sum(x['activity']==omit for x in split[2]),qualified_omitted_held_cases=sum(x['activity']==omit for x in qual[2]),source_sha256=[_dig(x['source_id'] for x in a) for a in split],qualified_source_sha256=[_dig(x['source_id'] for x in a) for a in qual],refusal_reasons=[dict(collections.Counter(x['reason'] for x in a if not x['qualified'])) for a in split],held_rejected_raw_vector_rmse=diag,rows=rows,cal_control_selected=e,guarded_selected=guard,held_reverse_same_rotors=_local_stats(qual[2],'reverse_rotation',lam,omit),held_abelian_same_rotors=_local_stats(qual[2],'abelian_logsum',lam,omit),held_median_noncommutator=float(np.median(comm)),held_noncommutator_gt_1e3=sum(v>1e-3 for v in comm),mean_local_gate_ms=float(np.mean([x['gate_ms'] for x in split[2]])),mean_local_rotor_family_fit_ms=float(np.mean([x['rows'][str(lam)]['rotation_family_fit_ms'] for x in qual[2]])),mean_local_linear_family_fit_ms=float(np.mean([x['rows'][str(lam)]['linear_family_fit_ms'] for x in qual[2]])))


@dataclass(frozen=True)
class HaptPrefix:
    actor:int
    transition:int
    source_id:str
    v:np.ndarray
    logs:np.ndarray
    target:np.ndarray


def load_hapt_acc(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=HAPT_SHA:raise ValueError('HAPT archive pin mismatch')
    events={};cache={};reject=collections.Counter()
    with zipfile.ZipFile(path) as z:
        labels=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,row in enumerate(labels):
            exp,user,activity,start,end=map(int,row)
            if activity not in BEFORE or (user,activity) in events or ix==0:continue
            prev=labels[ix-1]
            if prev[0]!=exp or prev[2]!=BEFORE[activity] or prev[4]!=start-1 or prev[4]-prev[3]+1<64:continue
            if end-start+1<32:reject['short_motion']+=1;continue
            if exp not in cache:cache[exp]=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{user:02d}.txt'))
            x=cache[exp]
            if x.ndim!=2 or x.shape[1]!=3 or start<=64 or end+64>len(x):continue
            before=x[start-1-64:start-1];early=x[start-1:start-1+16];after=x[end:end+64]
            if not all(np.isfinite(v).all() for v in (before,early,after)):raise ValueError('nonfinite accelerometer')
            if start-1+16>end:raise AssertionError('prefix overlaps actual after segment')
            sid=f'exp{exp:02d}:user{user:02d}:samples{start}-{end}'
            events[user,activity]=(sid,np.stack([before.mean(0),early[:8].mean(0),early[8:].mean(0)]),after.mean(0))
    users=sorted({u for u,k in events if all((u,j) in events for j in BEFORE)});out=[]
    for u in users:
        for k in BEFORE:
            sid,v,target=events[u,k]
            try:a=unit(v);b=unit(target);logs=prefix_logs(a)
            except ValueError:reject['direction_or_antipodal']+=1;continue
            out.append(HaptPrefix(u,k,sid,a,logs,b))
    return out,users,dict(reject)


def _forecast_stats(pred,target,group,label,omit,fallback=0):
    p=np.asarray(pred);y=np.asarray(target);err=np.mean((p-y)**2,axis=1);angle=np.degrees(np.arccos(np.clip(np.sum(p*y,axis=1),-1.,1.)));known=label!=omit
    def row(j):return dict(count=int(np.sum(j)),scalar_rmse=float(np.sqrt(np.mean(err[j]))) if np.any(j) else None,mean_angle_deg=float(np.mean(angle[j])) if np.any(j) else None)
    return dict(**row(np.ones(len(err),dtype=bool)),median_angle_deg=float(np.median(angle)),known=row(known),omitted=row(~known),fallback_count=fallback,per_actor={str(int(a)):row(group==a) for a in sorted(set(group))})


def forecast_panel(records,users,seed,omit):
    order=np.random.default_rng(seed).permutation(users);groups=(order[:12],order[12:19],order[19:]);v=np.stack([r.v for r in records]);u=np.stack([r.logs for r in records]);y=np.stack([r.target for r in records]);a=np.asarray([r.actor for r in records]);k=np.asarray([r.transition for r in records]);idx=[np.flatnonzero(np.isin(a,g)&((k!=omit) if i<2 else np.ones(len(a),dtype=bool))) for i,g in enumerate(groups)];fit,cal,held=idx
    if np.any(k[fit]==omit) or np.any(k[cal]==omit) or any(set(groups[i])&set(g) for i in range(len(groups)) for g in groups[:i]):raise AssertionError('actor/transition leakage')
    h=hashlib.sha256(b'GEO15:HAPT:FIT:v1\0'+HAPT_SHA.encode()+_dig(records[i].source_id for i in fit).encode());
    for x in (v[fit],u[fit],y[fit]):h.update(np.asarray(x,dtype='<f8').tobytes())
    digest=h.hexdigest();rows={};models={}
    for mode in FORECAST_MODES:
        vv=[]
        for lam in FORECAST_RIDGES:
            model,status=fit_forecast(v[fit],u[fit],y[fit],mode,lam,digest);p,fb=model.predict(v[cal],u[cal]);cs=_forecast_stats(p,y[cal],a[cal],k[cal],omit,fb);vv.append((cs['scalar_rmse'],lam,model,status,cs))
        _,lam,m,status,cs=min(vv,key=lambda x:(x[0],-x[1]));models[mode]=m;t=time.perf_counter_ns();p,fb=m.predict(v[held],u[held]);ms=(time.perf_counter_ns()-t)/1e6;hs=_forecast_stats(p,y[held],a[held],k[held],omit,fb);rows[mode]=dict(ridge=lam,fit_status=status,model_sha256=m.digest,active_numeric_bytes=m.active_numeric_bytes,reserved_numeric_bytes=m.reserved_numeric_bytes,cal=cs,held=hs,held_query_ms=ms,all_cal=[dict(ridge=x[1],rmse=x[0],fit_status=x[3]) for x in vv])
    g='ordered_lie';e=min(FORECAST_CONTROLS,key=lambda m:rows[m]['cal']['scalar_rmse']);guard=g if rows[g]['cal']['scalar_rmse']<.98*rows[e]['cal']['scalar_rmse'] else e;p,fb=models[g].predict(v[held],u[held],reverse=True);rev=_forecast_stats(p,y[held],a[held],k[held],omit,fb)
    return dict(seed=seed,omitted_transition=omit,fit_actors=list(map(int,groups[0])),cal_actors=list(map(int,groups[1])),held_actors=list(map(int,groups[2])),fit_rows=len(fit),cal_rows=len(cal),held_rows=len(held),fit_inventory_sha256=digest,source_sha256=[_dig(records[i].source_id for i in j) for j in idx],rows=rows,cal_control_selected=e,guarded_selected=guard,held_reverse_same_model=rev,prefix_continuation_diagnostic=_forecast_stats(v[held,2],y[held],a[held],k[held],omit))


def summarize_local(panels):
    def agg(rs):
        keys=('relative_rmse','vector_rmse','scalar_rmse','known_relative_rmse','omitted_relative_rmse','mean_query_ms');out={k:float(np.mean([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None for k in keys};out.update(cases=sum(r['cases'] for r in rs),known_cases=sum(r['known_cases'] for r in rs),omitted_cases=sum(r['omitted_cases'] for r in rs),omitted_supported_panels=sum(r['omitted_relative_rmse'] is not None for r in rs),active_numeric_bytes=rs[0]['active_numeric_bytes'],reserved_numeric_bytes=rs[0]['reserved_numeric_bytes']);return out
    return dict(panels=len(panels),promotions=sum(p['guarded_selected']=='ordered_rotation' for p in panels),held_wins=sum(p['rows']['ordered_rotation']['held']['relative_rmse']<p['rows'][p['cal_control_selected']]['held']['relative_rmse'] for p in panels),promoted_and_held_wins=sum(p['guarded_selected']=='ordered_rotation' and p['rows']['ordered_rotation']['held']['relative_rmse']<p['rows'][p['cal_control_selected']]['held']['relative_rmse'] for p in panels),all_held_cases=sum(p['all_cases'][2] for p in panels),qualified_held_cases=sum(p['qualified_cases'][2] for p in panels),all_omitted_held_cases=sum(p['all_omitted_held_cases'] for p in panels),qualified_omitted_held_cases=sum(p['qualified_omitted_held_cases'] for p in panels),ordered=agg([p['rows']['ordered_rotation']['held'] for p in panels]),control_selected=agg([p['rows'][p['cal_control_selected']]['held'] for p in panels]),guarded=agg([p['rows'][p['guarded_selected']]['held'] for p in panels]),reverse_same_rotors=agg([p['held_reverse_same_rotors'] for p in panels]),abelian_same_rotors=agg([p['held_abelian_same_rotors'] for p in panels]),mean_held_noncommutator=float(np.mean([p['held_median_noncommutator'] for p in panels])),held_noncommutator_gt_1e3=sum(p['held_noncommutator_gt_1e3'] for p in panels),arms={m:agg([p['rows'][m]['held'] for p in panels]) for m in LOCAL_MODES})


def summarize_forecast(panels):
    def agg(rs):return dict(count=sum(r['count'] for r in rs),mean_scalar_rmse=float(np.mean([r['scalar_rmse'] for r in rs])),mean_angle_deg=float(np.mean([r['mean_angle_deg'] for r in rs])),known_rmse=float(np.mean([r['known']['scalar_rmse'] for r in rs])),omitted_rmse=float(np.mean([r['omitted']['scalar_rmse'] for r in rs])),known_count=sum(r['known']['count'] for r in rs),omitted_count=sum(r['omitted']['count'] for r in rs),fallback_count=sum(r['fallback_count'] for r in rs))
    return dict(panels=len(panels),promotions=sum(p['guarded_selected']=='ordered_lie' for p in panels),held_wins=sum(p['rows']['ordered_lie']['held']['scalar_rmse']<p['rows'][p['cal_control_selected']]['held']['scalar_rmse'] for p in panels),promoted_and_held_wins=sum(p['guarded_selected']=='ordered_lie' and p['rows']['ordered_lie']['held']['scalar_rmse']<p['rows'][p['cal_control_selected']]['held']['scalar_rmse'] for p in panels),ordered=agg([p['rows']['ordered_lie']['held'] for p in panels]),control_selected=agg([p['rows'][p['cal_control_selected']]['held'] for p in panels]),guarded=agg([p['rows'][p['guarded_selected']]['held'] for p in panels]),reverse_same_model=agg([p['held_reverse_same_model'] for p in panels]),prefix_continuation=agg([p['prefix_continuation_diagnostic'] for p in panels]),arms={m:agg([p['rows'][m]['held'] for p in panels]) for m in FORECAST_MODES})


def run(mhealth,hapt,quick=False):
    ctrl=controlled();windows,meta=load_mhealth(mhealth,cap=1 if quick else 6);cases=_local_cases(windows);local=[]
    for seed,omit in zip(LOCAL_SEEDS[:1] if quick else LOCAL_SEEDS,LOCAL_OMIT):local.append(local_panel(cases,seed,omit));print(f'local {seed} omitted {omit}',flush=True)
    rec,users,reject=load_hapt_acc(hapt);forecast=[];print(f'HAPT qualified prefix events {len(rec)}/{len(users)*6}, actors{len(users)}',flush=True)
    for seed,omit in zip(FORECAST_SEEDS[:1] if quick else FORECAST_SEEDS,range(7,13)):
        t=time.perf_counter();forecast.append(forecast_panel(rec,users,seed,omit));print(f'forecast {seed} omitted {omit} {time.perf_counter()-t:.1f}s',flush=True)
    return dict(scope='Detached explicit observed local relative acceleration geometry and independent prefix-only future direction forecast. No verified physical pose, causal intervention, graph, HKB, native authority, ECG.',controlled=ctrl,mhealth_sha256=MHEALTH_SHA,hapt_sha256=HAPT_SHA,mhealth_windows=len(windows),mhealth_local_sensor_cases=len(cases),mhealth_qualified_cases=sum(x['qualified'] for x in cases),mhealth_refusal_reasons=dict(collections.Counter(x['reason'] for x in cases if not x['qualified'])),mhealth_source_metadata=meta,hapt_actors=len(users),hapt_boundary_eligible=len(users)*6,hapt_direction_qualified=len(rec),hapt_reject=reject,quick=quick,local_panels=local,forecast_panels=forecast,summary_local=summarize_local(local),summary_forecast=summarize_forecast(forecast))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO15_ORDERED_SO3_RESULTS.json'));a=p.parse_args();d=run(a.mhealth,a.hapt,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
