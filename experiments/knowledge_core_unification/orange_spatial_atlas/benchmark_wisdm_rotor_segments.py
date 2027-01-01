"""A54 independent UCI WISDM measured gyro paths, fixed and adaptive
segments. The exact ordered integral is a numerical reference, not a
true independently measured orientation. All times from raw timestamps.
"""
import argparse,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from .adaptive_rotor_segments import prefix,encode,commuter
from scipy.spatial.transform import Rotation
PIN='6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469'
def load(root,*,with_times=False):
    outer=root/'uci507.zip';inner=root/'wisdm-dataset.zip'
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(1<<20):h.update(b)
        return h.hexdigest()
    if digest(outer)!=PIN:raise ValueError('outer exact source pin')
    with zipfile.ZipFile(outer) as a:
        h=hashlib.sha256()
        with a.open('wisdm-dataset.zip')as f:
            while b:=f.read(1<<20):h.update(b)
        if digest(inner)!=h.hexdigest():raise ValueError('inner archive mismatch')
    rows=[];skips=0
    with zipfile.ZipFile(inner) as z:
        names=set(z.namelist())
        for u in range(1600,1651):
            for device in ('phone','watch'):
                name=f'wisdm-dataset/raw/{device}/gyro/data_{u}_gyro_{device}.txt'
                if name not in names:skips+=18;continue
                last=None;run=[];found=set()
                for line in z.open(name):
                    try:
                        a,b,t,x,y,q=line.decode().strip().rstrip(';').split(',')
                        t=int(t);v=np.array([float(x),float(y),float(q)])
                        if int(a)!=u or t<=0 or not np.isfinite(v).all():raise ValueError()
                    except (ValueError,UnicodeDecodeError):
                        last=None;run=[];continue
                    if not last or b!=last[0]or not .02<=(t-last[1])*1e-9<=.12:run=[]
                    if b not in found:
                        run.append((t,v))
                        if len(run)==129:
                            time=np.array([r[0]for r in run],np.int64);dt=np.diff(time)*1e-9
                            vec=np.stack([r[1]for r in run[:-1]])
                            row=(u,device,b,vec*dt[:,None]);rows.append(row+((time-time[0])*1e-9,) if with_times else row);found.add(b);run=[]
                    last=(b,t)
                skips+=18-len(found)
    return rows,skips
def run(root):
    records,miss=load(root);print('records',len(records),'missing',miss,flush=True)
    metrics=[]
    for i,(u,device,a,steps)in enumerate(records):
        p=prefix(steps)
        out={}
        for count in (2,4,8,16):
            for mode in ('uniform','adaptive','commuting'):
                code=encode(p,count,adaptive=(mode=='adaptive'))
                q=commuter(steps,code.ends)if mode=='commuting'else code.reconstruct()
                # FP32 end-to-end wire roundtrip, normalized by SciPy
                # (actual geometry precision comparison reported).
                if mode!='commuting':
                    from .adaptive_rotor_segments import SegmentPath
                    q=SegmentPath(code.ends,code.rotors.astype(np.float32),code.samples).reconstruct()
                d=(q*p.inv()).magnitude()
                out[f'{mode}/{count}']=dict(rmse=float(np.sqrt(np.mean(d*d))),max=float(d.max()),endpoint=float(d[-1]),bytes=(14 if mode=='commuting'else 18)*count)
        metrics.append(dict(group=u-1600,device=device,activity=a,results=out))
        if (i+1)%200==0:print('paths',i+1,flush=True)
    user=np.array([r['group']for r in metrics]);summary={}
    for mode in ('uniform','adaptive','commuting'):
        for count in (2,4,8,16):
            vals=[r['results'][f'{mode}/{count}']for r in metrics]
            summary[f'{mode}/{count}']=dict(rmse=float(np.mean([v['rmse']for v in vals])),mean_max=float(np.mean([v['max']for v in vals])),endpoint=float(np.mean([v['endpoint']for v in vals])),bytes=vals[0]['bytes'])
    # Predeclared max RMSE percentile target .15 rad: choose smallest count
    # satisfying 90% CAL observed paths, evaluate untouched participants.
    panels=[]
    for seed in range(11401,11407):
        p=np.random.default_rng(seed).permutation(sorted(set(user)));cal=np.flatnonzero(np.isin(user,p[:25]));held=np.flatnonzero(np.isin(user,p[25:]))
        for mode in ('uniform','adaptive','commuting'):
            candidates=[]
            for cnt in (2,4,8,16):
                key=f'{mode}/{cnt}';values=[metrics[i]['results'][key]['rmse']for i in cal]
                if np.quantile(values,.9)<=.15:candidates.append(cnt)
            chosen=min(candidates)if candidates else 16
            key=f'{mode}/{chosen}';err=[metrics[i]['results'][key]['rmse']for i in held]
            panels.append(dict(seed=seed,mode=mode,cal_certified=bool(candidates),blocks=chosen,held=len(held),held_rmse=float(np.mean(err)),held_fraction_under=.0+float(np.mean(np.asarray(err)<=.15)),bytes=metrics[held[0]]['results'][key]['bytes']))
    return dict(scope='WISDM public measured gyro paths: actual timestamp integration, numerical reconstruction not ground-truth orientation',source='https://doi.org/10.24432/C5HK59',archive=PIN,participants=len(set(user)),records=len(metrics),missing=miss,summary=summary,panels=panels,rows=metrics)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root);Path(__file__).with_name('A54_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n');print(j['summary'],flush=True)
