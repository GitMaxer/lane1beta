"""G43 relative map vs absolute point map on real WISDM observed views."""
import argparse,json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from itertools import combinations
import numpy as np
from ..goa_orange.wisdm_interspace import extract,WISDM_SHA,WISDM_OUTER_SHA,VERSION
from .relative_chart_map import fit_relative_family

def pair_deltas(x,y,g):
    dx=[];dy=[];groups=[]
    for group in sorted(set(g.tolist())):
        ix=np.flatnonzero(g==group)
        for i,j in combinations(ix,2):
            dx.append(x[j]-x[i]);dy.append(y[j]-y[i]);groups.append(group)
    return np.asarray(dx),np.asarray(dy),np.asarray(groups)

def balanced(values,groups):
    return float(np.mean([np.mean(values[groups==g])for g in sorted(set(groups.tolist()))]))

def metrics(model,pairs):
    dx,dy,g=pairs
    if model is None:return dict(full_diagnostic_rmse=float(np.sqrt(balanced(np.sum(dy**2,1),g))),overlap_rmse=None,unknown_rms=None)
    if model=='identity':return dict(full_diagnostic_rmse=float(np.sqrt(balanced(np.sum((dy-dx)**2,1),g))),overlap_rmse=None,unknown_rms=None)
    z=model.displacement(np.zeros_like(dx),dx);q=model.map.Q;actual=dy@q.T;res=dy-actual@q
    known=np.sum((z-actual)**2,1);unknown=np.sum(res**2,1)
    return dict(full_diagnostic_rmse=float(np.sqrt(balanced(known+unknown,g))),overlap_rmse=float(np.sqrt(balanced(known,g))),unknown_rms=float(np.sqrt(balanced(unknown,g))),unknown_rank=model.unknown_rank,map_bytes=model.map_bytes)

def run(data):
    if (data['version'],data['inner_sha'],data['outer_sha'])!=(VERSION,WISDM_SHA,WISDM_OUTER_SHA):raise ValueError('source pins')
    records=data['rows'];actor=np.asarray([r['person']for r in records]);activity=np.asarray([r['activity']for r in records]);people=sorted(set(actor.tolist()));rows=[]
    for seed,omitted in zip((7001,7013,7039,7057,7079,7103),('C','F','I','L','P','S')):
        p=np.random.default_rng(seed).permutation(people);F=np.isin(actor,p[:24])&(activity!=omitted);C=np.isin(actor,p[24:36])&(activity!=omitted);H=np.isin(actor,p[36:])
        for src,tar in (('phone','watch'),('watch','phone')):
            X0=np.stack([np.asarray(r[src+'_invariant']).mean(0)for r in records]);Y0=np.stack([np.asarray(r[tar+'_invariant']).mean(0)for r in records])
            X=(X0-X0[F].mean(0))/np.maximum(X0[F].std(0),1e-8);Y=(Y0-Y0[F].mean(0))/np.maximum(Y0[F].std(0),1e-8)
            cal=pair_deltas(X[C],Y[C],actor[C]);held=pair_deltas(X[H],Y[H],actor[H])
            models={'zero':None,'identity':'identity'};fit_scores={};fit_times={}
            for mode in ('relative','absolute_control'):
                t=perf_counter();family,scores=fit_relative_family(X[F],Y[F],actor[F],ranks=(2,4,12),mode=mode);fit_times[mode]=(perf_counter()-t)*1000;fit_scores[mode]=scores
                for m in family:models[f'{mode}_{m.map.requested_rank}']=m
            results={n:dict(cal=metrics(m,cal),held=metrics(m,held))for n,m in models.items()}
            selected={}
            for rank in (2,4,12):
                r=f'relative_{rank}';a=f'absolute_control_{rank}';control=min((a,'zero','identity'),key=lambda n:results[n]['cal']['full_diagnostic_rmse'])
                selected[str(rank)]=dict(control=control,selected=r if results[r]['cal']['full_diagnostic_rmse']<.98*results[control]['cal']['full_diagnostic_rmse']else control)
            rows.append(dict(seed=seed,omitted=omitted,src=src,tar=tar,fit_people=p[:24].tolist(),cal_people=p[24:36].tolist(),held_people=p[36:].tolist(),fit_rows=int(F.sum()),cal_pairs=len(cal[0]),held_pairs=len(held[0]),fit_times=fit_times,fit_scores=fit_scores,selected=selected,results=results))
    summary={}
    for rank in (2,4,12):
        rr=rows;summary[str(rank)]=dict(panels=len(rr),promotions=sum(x['selected'][str(rank)]['selected']==f'relative_{rank}'for x in rr),held_wins=sum(x['results'][x['selected'][str(rank)]['selected']]['held']['full_diagnostic_rmse']<x['results'][x['selected'][str(rank)]['control']]['held']['full_diagnostic_rmse']for x in rr),median_held_relative=median(x['results'][f'relative_{rank}']['held']['full_diagnostic_rmse']for x in rr),median_held_absolute=median(x['results'][f'absolute_control_{rank}']['held']['full_diagnostic_rmse']for x in rr),median_held_control=median(x['results'][x['selected'][str(rank)]['control']]['held']['full_diagnostic_rmse']for x in rr))
    return dict(caveat='Observed coarse WISDM participant/activity views; within-actor displacement only, repeated pairs grouped, no clocks/causality or HKB authority. Rank-limited full error is diagnostic (known error+unknown residual), never filled candidate. FIT group centering removes translation nuisance; strong absolute map peers same width/rank/budget, identity and zero. Entire activity withheld FIT/CAL; new splits on same corpus, not independent confirmation.',summary=summary,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--wisdm',type=Path);g.add_argument('--descriptors',type=Path);a=p.parse_args()
    if a.descriptors:
        raw=a.descriptors.read_bytes()
        if sha256(raw).hexdigest()!='3ee85c653d6b731fb064af9e78f4e5c632aa4bf60f9d24569a3f9af41813fafc':raise ValueError('descriptor bytes')
        data=json.loads(raw)
    else:data=extract(a.wisdm)
    print(json.dumps(run(data),indent=2))
