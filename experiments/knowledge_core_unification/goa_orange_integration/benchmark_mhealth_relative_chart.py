"""G44 external MHEALTH within-actor displacement transfer (accelerometers only)."""
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse,json
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA,DEVICES
from .benchmark_relative_chart_map import pair_deltas,metrics
from .relative_chart_map import fit_relative_family

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3]for r in records]);rows=[]
    for seed,omitted in zip((7121,7151,7177,7193,7211,7237,7253,7277),(1,3,4,6,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted);C=np.isin(actor,p[5:7])&(activity!=omitted);H=np.isin(actor,p[7:])
        for src,tar in ((0,1),(1,2),(2,0),(1,0),(2,1),(0,2)):
            X0=data[:,src,:];Y0=data[:,tar,:]
            X=(X0-X0[F].mean(0))/np.maximum(X0[F].std(0),1e-8);Y=(Y0-Y0[F].mean(0))/np.maximum(Y0[F].std(0),1e-8)
            cal=pair_deltas(X[C],Y[C],actor[C]);held=pair_deltas(X[H],Y[H],actor[H])
            models={'zero':None,'identity':'identity'};fit_times={}
            for mode in ('relative','absolute_control'):
                t=perf_counter();family,_=fit_relative_family(X[F],Y[F],actor[F],ranks=(2,4,6),mode=mode);fit_times[mode]=(perf_counter()-t)*1000
                for m in family:models[f'{mode}_{m.map.requested_rank}']=m
            results={n:dict(cal=metrics(m,cal),held=metrics(m,held))for n,m in models.items()}
            selected={}
            for rank in (2,4,6):
                r=f'relative_{rank}';a=f'absolute_control_{rank}';control=min((a,'zero','identity'),key=lambda n:results[n]['cal']['full_diagnostic_rmse'])
                group_gains=[]
                for g in sorted(set(cal[2].tolist())):
                    keep=cal[2]==g;local=tuple(x[keep]for x in cal)
                    group_gains.append(metrics(models[control],local)['full_diagnostic_rmse']-metrics(models[r],local)['full_diagnostic_rmse'])
                selected[str(rank)]=dict(control=control,selected=r if results[r]['cal']['full_diagnostic_rmse']<.98*results[control]['cal']['full_diagnostic_rmse']and min(group_gains)>0 else control,group_cal_gains=group_gains)
            rows.append(dict(seed=seed,omitted=omitted,src=DEVICES[src],tar=DEVICES[tar],fit_people=p[:5].tolist(),cal_people=p[5:7].tolist(),held_people=p[7:].tolist(),fit_rows=int(F.sum()),cal_pairs=len(cal[0]),held_pairs=len(held[0]),fit_times=fit_times,selected=selected,results=results))
    summary={}
    for rank in (2,4,6):
        summary[str(rank)]=dict(panels=len(rows),promotions=sum(x['selected'][str(rank)]['selected']==f'relative_{rank}'for x in rows),held_wins=sum(x['results'][x['selected'][str(rank)]['selected']]['held']['full_diagnostic_rmse']<x['results'][x['selected'][str(rank)]['control']]['held']['full_diagnostic_rmse']for x in rows),median_held_relative=median(x['results'][f'relative_{rank}']['held']['full_diagnostic_rmse']for x in rows),median_held_absolute=median(x['results'][f'absolute_control_{rank}']['held']['full_diagnostic_rmse']for x in rows),median_held_control=median(x['results'][x['selected'][str(rank)]['control']]['held']['full_diagnostic_rmse']for x in rows),median_held_selected=median(x['results'][x['selected'][str(rank)]['selected']]['held']['full_diagnostic_rmse']for x in rows))
    return dict(caveat='External MHEALTH synchronized acceleration only, 10 actors, 6 directed device pairs, 8 repeated split seeds FIT5/CAL2/HELD3 disjoint and omitted whole activity FIT/CAL. Same 6D with matched ranks, group-centered displacement vs absolute-fit displacement. CAL requires >2% and both independent actors improve; only two CAL actors not universal guarantee. No clinical/causal/HKB/native or filled output claim.',source_sha=SOURCE_SHA,source='https://doi.org/10.24432/C5TW22',summary=summary,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args();print(json.dumps(run(load(a.mhealth)),indent=2))
