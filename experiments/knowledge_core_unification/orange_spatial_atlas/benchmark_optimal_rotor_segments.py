"""A56 WISDM exact sample-boundary optimization and path-specific qualification."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_rotor_segments import load,PIN
from .adaptive_rotor_segments import prefix,encode,segment_error
from .optimal_rotor_segments import costs,solve,encode_plan,wire_error,qualified
def run(root,prior):
    data,miss=load(root)
    before=json.loads(prior.read_text());old={(r['group'],r['device'],r['activity']):r['results']for r in before['rows']}
    assert len(old)==len(data)
    rows=[];t0=time.monotonic()
    for i,(u,device,act,steps)in enumerate(data):
        p=prefix(steps);s,m=costs(p);plan=solve(s,m,32);con=solve(s,m,32,max_error=.35)
        results={}
        for k in (2,4,8,16,24,32):
            results[str(k)]=wire_error(p,encode_plan(p,plan,k))
        key=(u-1600,device,act);ref=old[key]
        for k in (2,4,8,16):
            # Same source path and point count, same FP32 rotor bytes.
            assert results[str(k)]['rmse']<=min(ref[f'uniform/{k}']['rmse'],ref[f'adaptive/{k}']['rmse'])+1e-6
        if i%31==0:
            # Independent SciPy objective parity on several concrete segments.
            for a,b in [(0,128),(2,40),(31,99),(127,128)]:
                e=segment_error(p,a,b);assert abs(s[a,b]-e@e)<1e-9 and abs(m[a,b]-e.max())<1e-9
        code,error=qualified(p,con)
        rows.append(dict(group=key[0],device=device,activity=act,optimal=results,
            qualified=(None if code is None else dict(k=len(code.ends),**error))))
        if (i+1)%200==0:print('paths',i+1,'elapsed_s',round(time.monotonic()-t0,1),flush=True)
    summ={}
    for k in (2,4,8,16,24,32):
        v=[r['optimal'][str(k)]for r in rows];summ[str(k)]=dict(mean_rmse=float(np.mean([x['rmse']for x in v])),
            mean_max=float(np.mean([x['max']for x in v])),p90_rmse=float(np.quantile([x['rmse']for x in v],.9)),p90_max=float(np.quantile([x['max']for x in v],.9)),bytes=v[0]['bytes'])
    q=[r['qualified']for r in rows if r['qualified']is not None]
    return dict(scope='observed WISDM gyro SO(3) discrete-boundary optimal segmentation; FP32 sample-index reconstruction tolerance, not future or true pose',archive=PIN,records=len(rows),missing=miss,participants=len(set(r['group']for r in rows)),summary=summ,qualification=dict(rms=.15,max=.35,limit=32,qualified=len(q),refused=len(rows)-len(q),mean_bytes=float(np.mean([v['bytes']for v in q])),median_bytes=float(np.median([v['bytes']for v in q])),max_bytes=max(v['bytes']for v in q)),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root,Path(__file__).with_name('A54_RESULTS.json'));Path(__file__).with_name('A56_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n');print(j['summary'],j['qualification'],flush=True)
