"""Artificial clock reparameterization of actual HAPT held paths.

Same ordered sensor vertices and overall duration, change only timestamp schedule.
This is a numerical geometry control, not a physical speed change: real
accelerometer/gyro values could themselves change with motion timing.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .trajectory_geometry import ObservedTrajectory,TrajectoryEncoder,GEOMETRY_MODES,CONTROL_MODES,EXPLORATORY_MODES,assert_actor_disjoint
from .benchmark_trajectory_geometry import hapt_records,hapt_splits,G15_SEEDS,HAPT_PHRASES,HAPT_SHA,WIDTHS


def retime(row,power):
    duration=row.times[-1]-row.times[0];u=(row.times-row.times[0])/duration
    t=row.times[0]+duration*u**power;t[0]=row.times[0];t[-1]=row.times[-1]
    return ObservedTrajectory(row.source_id+f':synthetic-clock-power:{power}',row.source_group,row.source_version,t,row.signal)


def run(path,seeds=G15_SEEDS,widths=WIDTHS):
    records,_,_,users=hapt_records(path);rows=[]
    modes=GEOMETRY_MODES+CONTROL_MODES+EXPLORATORY_MODES+('g15_area','g15_variation')
    for seed,unknown in zip(seeds,HAPT_PHRASES):
        u=np.random.default_rng(seed).permutation(users);fit,cal,held=hapt_splits(records,u,unknown)
        assert_actor_disjoint(*([r for a,r in s]for s in (fit,cal,held)))
        for width in widths:
            for mode in modes:
                if mode.startswith('g15_') and width!=14:continue
                enc=TrajectoryEncoder.fit([r for a,r in fit],mode,width,seed=seed+431)
                exact=0;total=0;max_delta=0.;relative=[]
                for a,row in held:
                    original=enc.encode(row)
                    for power in (.6,1.65):
                        after=enc.encode(retime(row,power));total+=1
                        if not np.array_equal(original[:8],after[:8]):raise AssertionError('retiming changed common geometry/duration')
                        exact+=int(np.array_equal(original,after));max_delta=max(max_delta,float(np.max(np.abs(original-after))));relative.append(float(np.linalg.norm(original[8:]-after[8:])/(1+np.linalg.norm(original[8:]))))
                rows.append(dict(seed=seed,width=width,mode=mode,retimed_paths=total,bitwise_exact_full_features=exact,max_abs_delta=max_delta,mean_relative_extra_drift=float(np.mean(relative))))
    summary={}
    for width,mode in sorted({(x['width'],x['mode'])for x in rows}):
        rr=[r for r in rows if (r['width'],r['mode'])==(width,mode)]
        summary[f'{width}D/{mode}']=dict(retimed_paths=sum(r['retimed_paths']for r in rr),bitwise_exact_full_features=sum(r['bitwise_exact_full_features']for r in rr),max_abs_delta=max(r['max_abs_delta']for r in rr),mean_relative_extra_drift=float(np.mean([r['mean_relative_extra_drift']for r in rr])))
    return dict(scope='Artificial monotone timestamp warp of actual actor-held HAPT path vertices, unchanged duration; numerical descriptor invariance only, not physical speed/causal/native result.',source_sha256=HAPT_SHA,rows=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO09_RETIMING_RESULTS.json'));a=p.parse_args()
    r=run(a.hapt);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
