"""GEO22 additional raw first-view features, exact same acquisition budget."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import (SOURCE_SHA,INNER_SHA,EXTRACT_SHA,fit_cross,predict)
from .benchmark_source_observation_value import (load_windows,priority as old_priority,evaluate as old_evaluate,average_random,mse)
from .predictive_geometry_uncertainty import (group_weights)
from .source_observation_value import (SourceWindowBank,top_slots,fit_risk,weighted_quantile)
from .first_window_repeatability import repeatability,fit_combined
from .extract_first_window_repeatability import frame_hash

PANELS=tuple(zip((220901,220907,220913,220921,220927,220933),'BEIKQS'))
BUDGETS=(.25,.5,.75)
CONTROLS=('expected_gain','predicted_error','leverage','nearest','motion_high','motion_low','fixed','random','raw_axis_gain','repeat_high','repeat_low')
RANDOM_REPS=8
# Set to the direct archive replay content digest before held benchmark.
FIRST_FRAME_SHA='8b240d90a0365e690842c032f6d205f5c9e8b339b12810c34f8f787cf68e3a9d'


def axis_features(raw):
    a=raw[:,:,:3];w=raw[:,:,3:]
    return np.c_[a.mean(1),a.std(1),w.mean(1),w.std(1)]


def models(w,raw,y,g):
    first=w[:,0,:];both=w.mean(1);rep=repeatability(raw);axis=axis_features(raw)
    m1,l1,oof1,c1=fit_cross(first,y,g);m2,l2,oof2,c2=fit_cross(both,y,g)
    np.testing.assert_array_equal(m1[3],m2[3]);sy=m1[3]
    e1=np.mean(((y-oof1)/sy)**2,axis=1);e2=np.mean(((y-oof2)/sy)**2,axis=1);diff=e1-e2
    gain=fit_risk(first,diff,g);r1=fit_risk(first,e1,g,True);r2=fit_risk(both,e2,g,True)
    wt=group_weights(g);z=(first-m1[0])/m1[1]
    return dict(m1=m1,m2=m2,gain=gain,risk1=r1,risk2=r2,threshold=weighted_quantile(r1(first),wt,.9),zfit=z,
               leverage=np.linalg.solve((z*wt[:,None]).T@z+.1*np.eye(12),np.eye(12)),
               repeat_gain=fit_risk(rep,diff,g),raw_axis_gain=fit_risk(axis,diff,g),combined_gain=fit_combined(np.c_[first,rep],diff,g),
               point_ridge=[l1,l2],point_choices=[c1,c2],fit_cross_mse=[float(wt@e1),float(wt@e2)])


def priority(name,first,raw,m,seed):
    # Raw view is the already observed first measurement only. Old priorities
    # consume the existing summary, not raw samples or target.
    start=time.perf_counter()
    if name in ('repeat_gain','repeat_high','repeat_low','combined_gain'):
        r=repeatability(raw);features_ms=(time.perf_counter()-start)*1e3
        if name=='repeat_gain':scores=m[name](r)
        elif name=='combined_gain':scores=m[name](np.c_[first,r])
        else:scores=np.linalg.norm(r,axis=1)*(1 if name=='repeat_high'else -1)
    elif name=='raw_axis_gain':
        r=axis_features(raw);features_ms=(time.perf_counter()-start)*1e3;scores=m[name](r)
    else:
        features_ms=0.;scores=old_priority(name,first,m,seed)
    return scores,features_ms


def acquire(w,raw,m,name,k,seed,oracle=None,proof=False):
    bank=SourceWindowBank(w);t=time.perf_counter();first=bank.first();start=time.perf_counter()
    if name=='oracle_retrospective':
        if oracle is None:raise ValueError("explicit retrospective upper bound")
        p=oracle;feature_ms=0.
    else:p,feature_ms=priority(name,first,raw,m,seed)
    idx=top_slots(p,k);rank_ms=(time.perf_counter()-start)*1e3
    pred=predict(m['m1'],first);risk=m['risk1'](first)
    both=(first[idx]+bank.second(idx))/2
    pred[idx]=predict(m['m2'],both);risk[idx]=m['risk2'](both)
    if bank.counts!=(len(w),k):raise AssertionError("exact second observation budget")
    np.testing.assert_array_equal(bank.acquired,np.sort(idx))
    read_predict_ms=(time.perf_counter()-t)*1e3
    selected=np.zeros(len(w),bool);selected[idx]=True;poison_count=0
    if proof:
        poisoned=np.array(w,copy=True);poisoned[~selected,1,:]=np.nan
        pbank=SourceWindowBank(poisoned);pf=pbank.first();pp,_=priority(name,pf,raw,m,seed);pi=top_slots(pp,k)
        np.testing.assert_array_equal(pi,idx);np.testing.assert_array_equal(pp,p)
        pr=predict(m['m1'],pf);ru=m['risk1'](pf);pb=(pf[pi]+pbank.second(pi))/2
        pr[pi]=predict(m['m2'],pb);ru[pi]=m['risk2'](pb)
        np.testing.assert_array_equal(pr,pred);np.testing.assert_array_equal(ru,risk)
        poison_count=int((~selected).sum())
    return pred,risk,selected,dict(first_reads=len(w),second_reads=k,feature_ms=feature_ms,rank_ms=rank_ms,read_predict_ms=read_predict_ms,poison_unselected_exact=poison_count)


def evaluate(w,raw,y,g,o,m,name,k,seed,e1,e2,oracle=None,proof=False):
    pred,risk,sel,count=acquire(w,raw,m,name,k,seed,oracle,proof)
    err=np.mean(((y-pred)/m['m1'][3])**2,1);actual=e1-e2
    np.testing.assert_allclose(err,np.where(sel,e2,e1),atol=2e-13,rtol=2e-13)
    accepted=risk<=m['threshold']
    return dict(**count,mse=mse(err,g),known_mse=mse(err,g,~o),omitted_mse=mse(err,g,o),per_actor={str(a):float(np.mean(err[g==a]))for a in np.unique(g)},
      acquired_gain=float(np.mean(actual[sel])),unacquired_gain=float(np.mean(actual[~sel])),harmful_extra=int(np.sum(sel&(actual<0))),
      accepted=int(accepted.sum()),accepted_mse=mse(err,g,accepted),accepted_known=int(np.sum(accepted&~o)),accepted_omitted=int(np.sum(accepted&o)),omitted_count=int(o.sum()))


def evaluate_split(w,raw,y,g,o,m,seed):
    e1=np.mean(((y-predict(m['m1'],w[:,0,:]))/m['m1'][3])**2,1);e2=np.mean(((y-predict(m['m2'],w.mean(1)))/m['m1'][3])**2,1)
    oracle=group_weights(g)*(e1-e2)
    endpoints={mode:old_evaluate(w,y,g,o,m,mode,k,seed,e1,e2)for mode,k in (('always_one',0),('always_two',len(w)))}
    bds={}
    for b in BUDGETS:
        rr={};k=int(np.floor(b*len(w)))
        for mode in ('repeat_gain',)+CONTROLS+('combined_gain','oracle_retrospective'):
            if mode=='random':
                samples=[evaluate(w,raw,y,g,o,m,mode,k,seed+1009*(j+1),e1,e2)for j in range(RANDOM_REPS)]
                rr[mode]=average_random(samples);rr[mode]['all_random_mse']=[a['mse']for a in samples]
            else:rr[mode]=evaluate(w,raw,y,g,o,m,mode,k,seed,e1,e2,oracle if mode=='oracle_retrospective'else None,mode=='repeat_gain')
        bds[str(b)]=rr
    return dict(rows=len(w),omitted_rows=int(o.sum()),endpoints=endpoints,budgets=bds,actual_positive_gain_rows=int(np.sum(e1>e2)))


def compare(cal,held):
    out={}
    for b in BUDGETS:
        bb=str(b);r=cal['budgets'][bb];h=held['budgets'][bb]
        control=min(CONTROLS,key=lambda mode:(r[mode]['mse'],mode))
        def gain(a):
            p=a['repeat_gain'];c=a[control]
            return dict(relative_mse_gain=(c['mse']-p['mse'])/c['mse'],actors_improved=sum(p['per_actor'][d]<c['per_actor'][d]-1e-12 for d in c['per_actor']),control=control)
        cg=gain(r);hg=gain(h)
        cp=cg['relative_mse_gain']>=.02 and cg['actors_improved']>=12;hp=hg['relative_mse_gain']>=.02 and hg['actors_improved']>=7
        out[bb]=dict(cal=cg,held=hg,cal_promotes=cp,held_gate=hp,joint=cp and hp,guarded_policy='repeat_gain'if cp else control)
    return out


def panel(a,acts,views,frames,seed,omit,src):
    people=np.random.default_rng(seed).permutation(np.unique(a));target='watch'if src=='phone'else'phone'
    f=np.isin(a,people[:19])&(acts!=omit);c=np.isin(a,people[19:39])&(acts!=omit);h=np.isin(a,people[39:])
    if tuple(len(np.unique(a[ix]))for ix in (f,c,h))!=(19,20,12):raise ValueError("disjoint source groups")
    w=views[src];raw=frames[src];y=views[target].mean(1)
    start=time.perf_counter();m=models(w[f],raw[f],y[f],a[f]);fit_ms=(time.perf_counter()-start)*1e3
    cal=evaluate_split(w[c],raw[c],y[c],a[c],acts[c]==omit,m,seed+7);held=evaluate_split(w[h],raw[h],y[h],a[h],acts[h]==omit,m,seed+17)
    # Named array storage only; raw data already acquired, feature computation
    # creates residual and horizontal 200x3 each, vertical/norm 200 each.
    raw_first_bytes=int(raw[h].nbytes);named_intermediate=int(len(raw[h])*(2*200*3+3*200+4*6+12)*8)
    return dict(seed=seed,omitted_activity=omit,source_device=src,target_device=target,fit_groups=people[:19].tolist(),cal_groups=people[19:39].tolist(),held_groups=people[39:].tolist(),fit_rows=int(f.sum()),fit_ms=fit_ms,fit_point_ridges=m['point_ridge'],fit_choices=m['point_choices'],fit_cross_mse=m['fit_cross_mse'],risk_threshold=m['threshold'],
      gain_bytes=m['gain'].nbytes,repeat_gain_bytes=m['repeat_gain'].nbytes,raw_axis_gain_bytes=m['raw_axis_gain'].nbytes,combined_gain_bytes=m['combined_gain'].nbytes,held_already_acquired_raw_first_bytes=raw_first_bytes,repeat_named_intermediate_bytes=named_intermediate,
      cal=cal,held=held,compare=compare(cal,held))


def summarize(panels):
    avg=lambda vals:float(np.mean(vals));out={}
    for b in BUDGETS:
        bb=str(b);cc=[p['compare'][bb]for p in panels];rows={}
        for mode in ('repeat_gain',)+CONTROLS+('combined_gain','oracle_retrospective'):
            rr=[p['held']['budgets'][bb][mode]for p in panels]
            rows[mode]=dict(mean_mse=avg([v['mse']for v in rr]),known_mse=avg([v['known_mse']for v in rr]),omitted_mse=avg([v['omitted_mse']for v in rr]),first_reads=sum(v['first_reads']for v in rr),second_reads=sum(v['second_reads']for v in rr),harmful_extra=sum(v['harmful_extra']for v in rr),mean_acquired_gain=avg([v['acquired_gain']for v in rr]),mean_unacquired_gain=avg([v['unacquired_gain']for v in rr]),accepted=sum(v['accepted']for v in rr),accepted_omitted=sum(v['accepted_omitted']for v in rr),accepted_mse=avg([v['accepted_mse']for v in rr]),poison_unselected_exact=sum(v['poison_unselected_exact']for v in rr),mean_feature_ms=avg([v['feature_ms']for v in rr]),mean_rank_ms=avg([v['rank_ms']for v in rr]),mean_read_predict_ms=avg([v['read_predict_ms']for v in rr]))
        out[bb]=dict(cal_promotes=sum(v['cal_promotes']for v in cc),held_gate=sum(v['held_gate']for v in cc),joint=sum(v['joint']for v in cc),mean_cal_control_mse=avg([p['held']['budgets'][bb][p['compare'][bb]['held']['control']]['mse']for p in panels]),modes=rows)
    return dict(panels=len(panels),held_rows=sum(p['held']['rows']for p in panels),cal_rows=sum(p['cal']['rows']for p in panels),held_omitted_rows=sum(p['held']['omitted_rows']for p in panels),actual_positive_gain_rows=sum(p['held']['actual_positive_gain_rows']for p in panels),endpoints={m:dict(mean_mse=avg([p['held']['endpoints'][m]['mse']for p in panels]),omitted_mse=avg([p['held']['endpoints'][m]['omitted_mse']for p in panels]))for m in ('always_one','always_two')},budgets=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--descriptors',required=True,type=Path);parser.add_argument('--frames',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO22_FIRST_REPEATABILITY_RESULTS.json'));ar=parser.parse_args()
    a,acts,views=load_windows(ar.descriptors)
    with np.load(ar.frames,allow_pickle=False)as data:frames={k:data[k]for k in ('phone','watch')}
    h=frame_hash(frames)
    if h!=FIRST_FRAME_SHA:raise ValueError("verified first-view replay digest")
    if any(v.shape!=(len(a),200,6)or not np.isfinite(v).all()for v in frames.values()):raise ValueError("verified first-view shape")
    rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        for src in ('phone','watch'):
            r=panel(a,acts,views,frames,seed,omit,src);rows.append(r);print(seed,omit,src,r['compare']['0.5'],flush=True)
    obj=dict(scope='Raw first view repeatability, same actual acquisition budget; independent target activity-average inference not observation/native/HKB, no synchronized clock claim.',source_sha256=SOURCE_SHA,inner_sha256=INNER_SHA,extractor_sha256=EXTRACT_SHA,first_raw_frames_sha256=h,quick=ar.quick,panels=rows,summary=summarize(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
