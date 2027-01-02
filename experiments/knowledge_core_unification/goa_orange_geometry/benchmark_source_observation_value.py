"""GEO21 source-only allocation of a measured second observation."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import (SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,fit_cross,predict)
from .predictive_geometry_uncertainty import (group_weights,nearest_distance,motion_gate)
from .source_observation_value import (SourceWindowBank,top_slots,fit_risk,weighted_quantile)

PANELS=tuple(zip((210901,210907,210913,210921,210927,210933),'ACGJPR'))
BUDGETS=(.25,.5,.75)
CONTROLS=('predicted_error','leverage','nearest','motion_high','motion_low','fixed','random')
RANDOM_REPS=8


def load_windows(path):
    actors,acts,avg=load(path)
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError("verified descriptor inventory")
    rows=json.loads(raw)['rows']
    windows={s:np.array([r[s+'_invariant']for r in rows],float)for s in ('phone','watch')}
    for s,w in windows.items():np.testing.assert_array_equal(w.mean(1),avg[s+'_invariant'])
    return actors,acts,windows


def models(w,y,g):
    first=w[:,0,:];both=w.mean(1)
    m1,l1,oof1,c1=fit_cross(first,y,g);m2,l2,oof2,c2=fit_cross(both,y,g)
    np.testing.assert_array_equal(m1[3],m2[3])
    sy=m1[3]
    e1=np.mean(((y-oof1)/sy)**2,axis=1);e2=np.mean(((y-oof2)/sy)**2,axis=1)
    gain=fit_risk(first,e1-e2,g)
    risk1=fit_risk(first,e1,g,True);risk2=fit_risk(both,e2,g,True)
    threshold=weighted_quantile(risk1(first),group_weights(g),.9)
    z=(first-m1[0])/m1[1];wt=group_weights(g)
    leverage=np.linalg.solve((z*wt[:,None]).T@z+.1*np.eye(12),np.eye(12))
    return dict(m1=m1,m2=m2,gain=gain,risk1=risk1,risk2=risk2,threshold=threshold,zfit=z,leverage=leverage,
                point_ridge=[l1,l2],point_choices=[c1,c2],fit_cross_mse=[float(wt@e1),float(wt@e2)])


def priority(name,first,model,seed):
    if name=='expected_gain':return model['gain'](first)
    if name=='predicted_error':return model['risk1'](first)
    if name in ('leverage','nearest'):
        z=(first-model['m1'][0])/model['m1'][1]
        if name=='leverage':return np.einsum('bi,ij,bj->b',z,model['leverage'],z)
        return nearest_distance(model['zfit'],z)
    if name=='motion_high':return motion_gate(first)
    if name=='motion_low':return -motion_gate(first)
    if name=='fixed':return -np.arange(len(first),dtype=float)
    if name=='random':return np.random.default_rng(seed).random(len(first))
    raise ValueError("source-only priority")


def apply(w,model,name,k,seed,oracle_priority=None,poison_proof=False):
    bank=SourceWindowBank(w);t=time.perf_counter();first=bank.first()
    start=time.perf_counter()
    if name=='oracle_retrospective':
        if oracle_priority is None:raise ValueError("oracle must be explicit offline")
        score=oracle_priority
    elif name in ('always_one','always_two'):score=np.zeros(len(first))
    else:score=priority(name,first,model,seed)
    chosen=top_slots(score,k)
    rank_ms=(time.perf_counter()-start)*1e3
    pred=predict(model['m1'],first);risk=model['risk1'](first)
    if len(chosen):
        second=bank.second(chosen);both=(first[chosen]+second)/2
        pred[chosen]=predict(model['m2'],both);risk[chosen]=model['risk2'](both)
    if bank.counts!=(len(first),k):raise AssertionError("actual acquisition budget")
    np.testing.assert_array_equal(bank.acquired,np.sort(chosen))
    elapsed=(time.perf_counter()-t)*1e3
    proof=0
    if poison_proof:
        poison=np.array(w,copy=True);unselected=np.ones(len(w),bool);unselected[chosen]=False;poison[unselected,1,:]=np.nan
        pbank=SourceWindowBank(poison);pf=pbank.first();ps=priority(name,pf,model,seed)
        pc=top_slots(ps,k);np.testing.assert_array_equal(pc,chosen)
        pp=predict(model['m1'],pf);pr=model['risk1'](pf)
        if len(pc):
            pb=(pf[pc]+pbank.second(pc))/2
            pp[pc]=predict(model['m2'],pb);pr[pc]=model['risk2'](pb)
        np.testing.assert_array_equal(pp,pred);np.testing.assert_array_equal(pr,risk)
        proof=len(unselected)-k
    selected=np.zeros(len(w),bool);selected[chosen]=True
    return pred,risk,selected,dict(first_reads=len(first),second_reads=k,rank_ms=rank_ms,read_predict_ms=elapsed,poison_unselected_exact=proof)


def mse(e,g,mask=None):
    if mask is not None:e=e[mask];g=g[mask]
    return float(group_weights(g)@e)if len(e)else None


def evaluate(w,y,g,omit,model,name,k,seed,e1,e2,oracle_priority=None,proof=False):
    pred,risk,sel,count=apply(w,model,name,k,seed,oracle_priority,proof)
    err=np.mean(((y-pred)/model['m1'][3])**2,axis=1)
    np.testing.assert_allclose(err,np.where(sel,e2,e1),atol=2e-13,rtol=2e-13)
    accepted=risk<=model['threshold'];actual=e1-e2
    return dict(**count,mse=mse(err,g),known_mse=mse(err,g,~omit),omitted_mse=mse(err,g,omit),
                per_actor={str(a):float(np.mean(err[g==a]))for a in np.unique(g)},
                acquired_gain=float(np.mean(actual[sel]))if sel.any()else None,
                unacquired_gain=float(np.mean(actual[~sel]))if (~sel).any()else None,
                harmful_extra=int(np.sum(sel&(actual<0))),
                acquired_source_difference=float(np.mean(np.linalg.norm(w[sel,1,:]-w[sel,0,:],axis=1)))if sel.any()else None,
                accepted=int(accepted.sum()),accepted_mse=mse(err,g,accepted),accepted_known=int(np.sum(accepted&~omit)),accepted_omitted=int(np.sum(accepted&omit)),
                accepted_omitted_mse=mse(err,g,accepted&omit),omitted_count=int(omit.sum()))


def average_random(results):
    out={}
    for k in results[0]:
        if k=='per_actor':out[k]={a:float(np.mean([r[k][a]for r in results]))for a in results[0][k]}
        elif all(r[k] is None for r in results):out[k]=None
        else:out[k]=float(np.mean([r[k]for r in results if r[k]is not None]))
    return out


def evaluate_split(w,y,g,omit,model,seed):
    pred1=predict(model['m1'],w[:,0,:]);pred2=predict(model['m2'],w.mean(1))
    e1=np.mean(((y-pred1)/model['m1'][3])**2,axis=1);e2=np.mean(((y-pred2)/model['m1'][3])**2,axis=1)
    # Evaluation-only measured gain; no feasible scheduler receives it.
    oracle_priority=group_weights(g)*(e1-e2)
    endpoints={m:evaluate(w,y,g,omit,model,m,k,seed,e1,e2)for m,k in (('always_one',0),('always_two',len(w)))}
    eref=np.mean(((y-predict(model['m1'],w.mean(1)))/model['m1'][3])**2,axis=1)
    endpoints['both_no_refit']=dict(mse=mse(eref,g),known_mse=mse(eref,g,~omit),omitted_mse=mse(eref,g,omit),first_reads=len(w),second_reads=len(w))
    budgets={}
    for b in BUDGETS:
        k=int(np.floor(b*len(w)));r={}
        for m in ('expected_gain',)+CONTROLS+('oracle_retrospective',):
            if m=='random':
                samples=[evaluate(w,y,g,omit,model,m,k,seed+1009*(j+1),e1,e2)for j in range(RANDOM_REPS)];r[m]=average_random(samples)
                r[m]['all_random_mse']=[v['mse']for v in samples]
            else:r[m]=evaluate(w,y,g,omit,model,m,k,seed,e1,e2,oracle_priority if m=='oracle_retrospective'else None,m=='expected_gain')
        budgets[str(b)]=r
    return dict(endpoints=endpoints,budgets=budgets,rows=len(w),omitted_rows=int(omit.sum()),measured_gain=float(mse(e1-e2,g)),actual_positive_gain_rows=int(np.sum(e1>e2)))


def compare(cal,held):
    out={}
    for b in BUDGETS:
        r=cal['budgets'][str(b)];h=held['budgets'][str(b)]
        control=min(CONTROLS,key=lambda m:(r[m]['mse'],m))
        def gain(a):
            p=a['expected_gain'];c=a[control]
            return dict(relative_mse_gain=(c['mse']-p['mse'])/c['mse'],actors_improved=sum(p['per_actor'][d]<c['per_actor'][d]-1e-12 for d in c['per_actor']),control=control)
        cg=gain(r);hg=gain(h)
        promote=cg['relative_mse_gain']>=.02 and cg['actors_improved']>=12
        hgate=hg['relative_mse_gain']>=.02 and hg['actors_improved']>=7
        out[str(b)]=dict(cal=cg,held=hg,cal_promotes=promote,held_gate=hgate,joint=promote and hgate,guarded_policy='expected_gain'if promote else control)
    return out


def panel(a,acts,views,seed,omit,src):
    people=np.random.default_rng(seed).permutation(np.unique(a));target='watch'if src=='phone'else'phone'
    f=np.isin(a,people[:19])&(acts!=omit);c=np.isin(a,people[19:39])&(acts!=omit);h=np.isin(a,people[39:])
    if tuple(len(np.unique(a[ix]))for ix in (f,c,h))!=(19,20,12):raise ValueError("disjoint source groups")
    w=views[src];y=views[target].mean(1)
    start=time.perf_counter();m=models(w[f],y[f],a[f]);fit_ms=(time.perf_counter()-start)*1e3
    cal=evaluate_split(w[c],y[c],a[c],acts[c]==omit,m,seed+7)
    held=evaluate_split(w[h],y[h],a[h],acts[h]==omit,m,seed+17)
    return dict(seed=seed,omitted_activity=omit,source_device=src,target_device=target,fit_groups=people[:19].tolist(),cal_groups=people[19:39].tolist(),held_groups=people[39:].tolist(),fit_rows=int(f.sum()),
                fit_ms=fit_ms,fit_point_ridges=m['point_ridge'],fit_choices=m['point_choices'],fit_cross_mse=m['fit_cross_mse'],risk_threshold=m['threshold'],
                point_numeric_bytes=sum(v.nbytes for v in m['m1'])+sum(v.nbytes for v in m['m2']),gain_numeric_bytes=m['gain'].nbytes,risk_numeric_bytes=m['risk1'].nbytes+m['risk2'].nbytes,nearest_fit_numeric_bytes=m['zfit'].nbytes,leverage_numeric_bytes=m['leverage'].nbytes,
                cal=cal,held=held,compare=compare(cal,held))


def summarize(panels):
    avg=lambda vals:float(np.mean(vals))
    ends={mode:dict(mean_mse=avg([p['held']['endpoints'][mode]['mse']for p in panels]),known_mse=avg([p['held']['endpoints'][mode]['known_mse']for p in panels]),omitted_mse=avg([p['held']['endpoints'][mode]['omitted_mse']for p in panels]),second_reads=sum(p['held']['endpoints'][mode]['second_reads']for p in panels))for mode in ('always_one','always_two','both_no_refit')}
    budgets={}
    for b in BUDGETS:
        bb=str(b);cc=[p['compare'][bb]for p in panels]
        rows={}
        for mode in ('expected_gain',)+CONTROLS+('oracle_retrospective',):
            rr=[p['held']['budgets'][bb][mode]for p in panels];rows[mode]=dict(mean_mse=avg([v['mse']for v in rr]),known_mse=avg([v['known_mse']for v in rr]),omitted_mse=avg([v['omitted_mse']for v in rr]),first_reads=sum(v['first_reads']for v in rr),second_reads=sum(v['second_reads']for v in rr),harmful_extra=sum(v['harmful_extra']for v in rr),mean_acquired_gain=avg([v['acquired_gain']for v in rr]),mean_unacquired_gain=avg([v['unacquired_gain']for v in rr]),accepted=sum(v['accepted']for v in rr),accepted_omitted=sum(v['accepted_omitted']for v in rr),accepted_mse=avg([v['accepted_mse']for v in rr]),poison_unselected_exact=sum(v['poison_unselected_exact']for v in rr),mean_rank_ms=avg([v['rank_ms']for v in rr]),mean_read_predict_ms=avg([v['read_predict_ms']for v in rr]))
        budgets[bb]=dict(cal_promotes=sum(v['cal_promotes']for v in cc),held_gate=sum(v['held_gate']for v in cc),joint=sum(v['joint']for v in cc),
             mean_cal_control_mse=avg([p['held']['budgets'][bb][p['compare'][bb]['held']['control']]['mse']for p in panels]),mean_guarded_mse=avg([p['held']['budgets'][bb][p['compare'][bb]['guarded_policy']]['mse']for p in panels]),modes=rows)
    return dict(panels=len(panels),held_rows=sum(p['held']['rows']for p in panels),held_omitted_rows=sum(p['held']['omitted_rows']for p in panels),cal_rows=sum(p['cal']['rows']for p in panels),actual_positive_gain_rows=sum(p['held']['actual_positive_gain_rows']for p in panels),endpoints=ends,budgets=budgets)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--descriptors',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO21_SOURCE_OBSERVATION_VALUE_RESULTS.json'));ar=parser.parse_args()
    a,acts,views=load_windows(ar.descriptors);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        for src in ('phone','watch'):
            r=panel(a,acts,views,seed,omit,src);rows.append(r);print(seed,omit,src,r['compare']['0.5'],flush=True)
    obj=dict(scope='Source-only additional measured nonoverlap observation allocation, independent target activity-average inference, not synchronous/causal or HKB truth.',source_sha256=SOURCE_SHA,inner_sha256=INNER_SHA,extractor_sha256=EXTRACT_SHA,quick=ar.quick,panels=rows,summary=summarize(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
