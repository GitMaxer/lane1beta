"""Actual deterministic native FIT/CAL/HELD source and phase-disjoint qualification.
Fit per-zone susceptibility mixture from physically observed pair event credit;
calibrate on disjoint source/phase cohorts, then freeze before held inference.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,CAL,HELD,PAIRS
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,observe_actual,flatten,phase_digest,cmp,metrics
from adaptive_readout import AdaptiveAdapter,evidence_pair,choose,LAM
from observe_pre import observe_pre
PHASE_FIT=(1,5,21,55,89,144,200)
PHASE_CAL=(3,13,34,111,177,201)
PHASE_HELD=(2,7,22,56,90,145,178,202)
TRAIN={'typed':((0.,0.),'typed'),'fixed':((0.,0.),'direct'),'fixed_sham':((0.,0.),'sham'),'mix50':((.5,.5),'direct'),'sham50':((.5,.5),'sham'),'analytic':((1.,1.),'direct'),'analytic_sham':((1.,1.),'sham')}

def fork(q,src,k,policy,variant,seed,anchor,w):
    a=AdaptiveAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,policy=policy,variant=variant)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            a.prior=prior;rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    maxerr=0.;n=0;supra_mismatch=0
    for key,v in a.predictions.items():
        actual=diag[key]['margin'];maxerr=max(maxerr,float(np.max(abs(actual-v))));n+=actual.size;supra_mismatch+=int(np.count_nonzero((actual>0)!=(v>0)))
    if maxerr>2e-5 or supra_mismatch:raise RuntimeError(f'physical predictor mismatch {maxerr} {supra_mismatch}')
    return dict(rows=rows,diag=flatten(diag,rows),predict_error=maxerr,predict_cells=n)

def certify(a,b,typed=None):
    r=cmp(a,b);c=r['counts'];
    if not r['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('same-source dose mismatch')
    rr=[]
    for i,j in zip(a['rows'][0]['branches'],b['rows'][0]['branches'],strict=True):
        if any(i[k]!=j[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha','redistribution_angle')):raise RuntimeError('same-angle control mismatch')
        x,y=np.asarray(i['tree_conductance'],float),np.asarray(j['tree_conductance'],float);o=np.asarray(i['native_tree_before_redistribution'],float)
        actual_x=next(d['g_tree'] for key,d in a['diag'].items() if key[1]==i['zone']);actual_y=next(d['g_tree'] for key,d in b['diag'].items() if key[1]==j['zone']);
        if not np.array_equal(x,actual_x) or not np.array_equal(y,actual_y):raise RuntimeError('actual native delivery')
        rr.append(dict(zone=i['zone'],angle=i['redistribution_angle'],max_sum_error=max(abs(x.sum()-o.sum()),abs(y.sum()-o.sum())),max_l2_error=max(abs(np.linalg.norm(x)-np.linalg.norm(o)),abs(np.linalg.norm(y)-np.linalg.norm(o))),matched_deviation_error=abs(np.linalg.norm(x-o)-np.linalg.norm(y-o))))
    return dict(comparison=r,conservation=rr)

def zone_spikes(a,z):return np.asarray(a['rows'][0]['spikes'])[z]

def campaign(q,src,seed,phases,keys,arms,control_pairs,cohort,w):
    initial=_checkpoint(q);history=0;ticks=0;out=[];evidence=[]
    with q.evaluation_context(strict_content=True):
        for phase in phases:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in keys:
                v={name:fork(q,src,k,policy,variant,seed,anchor,w) for name,(policy,variant) in arms.items()};ticks+=len(v)
                comparison={name:certify(v[left],v[right]) for name,(left,right) in control_pairs.items()}
                cases.append(v);results.append(dict(key=k,arms={m:{**metrics(a),'predict_error':a['predict_error'],'predict_cells':a['predict_cells'],'local_predict_ns':sum(r['predict_ns'] for r in a['rows'][0]['branches']),'local_rotation_ns':sum(r['rotation_ns'] for r in a['rows'][0]['branches']),'near_count':sum(r['near_count'] for r in a['rows'][0]['branches'])} for m,a in v.items()},comparisons=comparison))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in arms};
                for name,r in p.items():
                    c=r['counts'];
                    if not r['same_sensory'] or not r['same_route'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('paired role source/dose mismatch')
                ev={}
                for name,(left,right) in control_pairs.items():
                    e=[]
                    for z in cases[i]['typed']['rows'][0]['active_experts']:
                        a,b=cases[i],cases[j]
                        e.append(dict(zone=z,**evidence_pair(zone_spikes(a[left],z),zone_spikes(b[left],z),zone_spikes(a['typed'],z),zone_spikes(b['typed'],z),zone_spikes(a[right],z),zone_spikes(b[right],z))))
                    ev[name]=e
                pairs.append(dict(pair=[i,j],arms=p,event_credit=ev));evidence.append(ev)
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('adaptive',seed,cohort,phase,[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in arms],flush=True)
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('campaign rollback')
    return dict(cohort=cohort,phases=out,history_ticks=history,actual_ticks=ticks,evidence=evidence)

def fit_policy(fit,n):
    ans=[];reports=[]
    for z in range(n):
        data={l:[r for ev in fit['evidence'] for r in ev[name] if r['zone']==z] for l,name in ((0.,'fixed'),(.5,'mix50'),(1.,'analytic'))}
        if any(not v for v in data.values()):a=0.;r={}
        else:a,r=choose(data)
        ans.append(a);reports.append(dict(zone=z,selected=a,fit=r))
    return tuple(ans),reports

def cal_gate(cal,fitted):
    gated=[];reports=[]
    for z,lam in enumerate(fitted):
        vals={name:[r for ev in cal['evidence'] for r in ev[name] if r['zone']==z] for name in ('fixed','fitted')}
        totals={name:{k:sum(r[k] for r in v) for k in ('reward','bits','neutral','sham_bits','drift')} for name,v in vals.items()};a,b=totals['fitted'],totals['fixed']
        passed=lam!=0 and a['reward']>b['reward'] and a['neutral']>=b['neutral'] and a['bits']>a['sham_bits']
        gated.append(lam if passed else 0.);reports.append(dict(zone=z,fitted=lam,admitted=bool(passed),cal=totals))
    return tuple(gated),reports

def run(seed,root,quick=False):
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q)
    try:
        f=campaign(q,src,seed,PHASE_FIT[:1] if quick else PHASE_FIT,FIT,TRAIN,{'fixed':('fixed','fixed_sham'),'mix50':('mix50','sham50'),'analytic':('analytic','analytic_sham')},'FIT',w)
        pol,fr=fit_policy(f,2)
        ca=dict(typed=TRAIN['typed'],fixed=TRAIN['fixed'],fixed_sham=TRAIN['fixed_sham'],fitted=(pol,'direct'),fitted_sham=(pol,'sham'))
        c=campaign(q,src,seed,PHASE_CAL[:1] if quick else PHASE_CAL,CAL,ca,{'fixed':('fixed','fixed_sham'),'fitted':('fitted','fitted_sham')},'CAL',w)
        gate,cr=cal_gate(c,pol)
        he=dict(ca,analytic=TRAIN['analytic'],analytic_sham=TRAIN['analytic_sham'],gated=(gate,'direct'),gated_sham=(gate,'sham'),shuffled=((1.,1.),'shuffled'),heuristic=((1.,1.),'heuristic'))
        controls={'fixed':('fixed','fixed_sham'),'fitted':('fitted','fitted_sham'),'analytic':('analytic','analytic_sham'),'gated':('gated','gated_sham')}
        h=campaign(q,src,seed,PHASE_HELD[:1] if quick else PHASE_HELD,HELD,he,controls,'HELD_PHASE_DISJOINT',w)
        hs=campaign(q,src,seed,PHASE_FIT[:1] if quick else PHASE_FIT,HELD,he,controls,'HELD_SOURCE_DISJOINT',w)
        if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('full rollback')
        for x in (f,c,h,hs):del x['evidence']
        return dict(seed=seed,actual_ticks=sum(x['actual_ticks'] for x in (f,c,h,hs)),source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,fitted=pol,gated=gate,fit_report=fr,cal_report=cr,campaigns=[f,c,h,hs])
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
