"""A64 independent WISDM actual measured accelerometer endpoint proxy.
Same-device timestamp-aligned gyro integrals, quasi-static endpoint filter
from accelerometer alone, no outcome-based selection. Gravity direction is
a partial orientation proxy (yaw unobserved, residual acceleration possible).
"""
import argparse,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_rotor_segments import PIN

def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()

def validate(root):
    outer=root/'uci507.zip';inner=root/'wisdm-dataset.zip'
    if filehash(outer)!=PIN:raise ValueError('exact WISDM archive')
    with zipfile.ZipFile(outer) as a:
        h=hashlib.sha256()
        with a.open('wisdm-dataset.zip')as f:
            while b:=f.read(1<<20):h.update(b)
        if filehash(inner)!=h.hexdigest():raise ValueError('inner archive mismatch')
    return inner

def parse(z,path):
    with z.open(path)as f:
        d=pd.read_csv(f,header=None,names=['u','a','t','x','y','z'],dtype={'a':str,'z':str},on_bad_lines='skip')
    d['z']=pd.to_numeric(d.z.str.rstrip(';'),errors='coerce')
    for k in ('u','t','x','y'):d[k]=pd.to_numeric(d[k],errors='coerce')
    d=d.dropna()
    return d

def interval(a,t):
    # ±0.25s near actual sensor timestamp, same source activity, at
    # least 8 observations and coverage on both sides. Fixed proxy filter.
    times,vec=a
    lo=np.searchsorted(times,t-250_000_000);hi=np.searchsorted(times,t+250_000_000,side='right')
    if hi-lo<8 or times[lo]>t-150_000_000 or times[hi-1]<t+150_000_000:return None
    v=vec[lo:hi];m=v.mean(0);norm=float(np.linalg.norm(m));spread=float(np.sqrt(np.mean(np.sum((v-m)**2,axis=1))))
    if not 8.5<=norm<=11.1 or spread>.9:return None
    return m/norm,spread,norm

def load(root):
    inner=validate(root);rows=[];miss=0
    with zipfile.ZipFile(inner) as z:
        names=set(z.namelist())
        for u in range(1600,1651):
            for dev in ('phone','watch'):
                paths=[f'wisdm-dataset/raw/{dev}/{kind}/data_{u}_{kind}_{dev}.txt'for kind in ('gyro','accel')]
                if not all(p in names for p in paths):miss+=18;continue
                g,a=[parse(z,p)for p in paths]
                g=g[g.u==u];a=a[a.u==u]
                acts=sorted(set(g.a)&set(a.a));found=0
                for act in acts:
                    gg=g[g.a==act];aa=a[a.a==act].sort_values('t')
                    gt=gg.t.to_numpy(np.int64);gv=gg[['x','y','z']].to_numpy(float)
                    at=aa.t.to_numpy(np.int64);av=aa[['x','y','z']].to_numpy(float)
                    if len(gt)<65 or not np.isfinite(gv).all()or not np.isfinite(av).all():continue
                    record=None
                    for n in (128,64):
                        for i in range(0,len(gt)-n,16):
                            j=i+n;dt=np.diff(gt[i:j+1])*1e-9
                            if not np.all((dt>=.02)&(dt<=.12)):continue
                            x=interval((at,av),gt[i]);y=interval((at,av),gt[j])
                            if x is None or y is None:continue
                            d=gv[i:j]*dt[:,None]
                            if np.linalg.norm(d,axis=1).sum()<.20:continue
                            record=(u-1600,dev,act,x,y,d,dt);break
                        if record is not None:break
                    if record is not None:rows.append(record);found+=1
                miss+=18-found
            if (u-1599)%10==0:print('parsed',u-1599,'qualified windows',len(rows),flush=True)
    return rows,miss

def apply(d,x,sign,left=True):
    q=Rotation.identity()
    for r in Rotation.from_rotvec(sign*d):q=r*q if left else q*r
    return q.apply(x)
def error(x,y):return float(np.linalg.norm(x-y))
def run(root):
    rows,miss=load(root);print('records',len(rows),'unqualified',miss,flush=True)
    if not rows:raise ValueError('no quasi-static endpoint windows')
    out=[]
    for i,(u,dev,a,xm,ym,d,dt) in enumerate(rows):
        x,y=xm[0],ym[0];err={}
        for sign in (-1,1):
            for left in (True,False):
                err[f'{sign}/{int(left)}']=error(apply(d,x,sign,left),y)
        # Compare the same sign/order convention, dose and samples.
        for sign in (-1,1):
            for left in (True,False):
                k=f'{sign}/{int(left)}'
                err[k+'/reverse']=error(apply(d[::-1],x,sign,left),y)
                order=np.random.default_rng(12100+i).permutation(len(d))
                err[k+'/shuffle']=error(apply(d[order],x,sign,left),y)
                err[k+'/sum']=error(Rotation.from_rotvec(sign*d.sum(0)).apply(x),y)
        err['identity']=error(x,y)
        out.append(dict(group=u,device=dev,activity=a,samples=len(d),duration=float(dt.sum()),angle_dose=float(np.linalg.norm(d,axis=1).sum()),start_spread=xm[1],end_spread=ym[1],errors=err))
    panels=[];users=sorted({r['group']for r in out})
    for seed in range(12101,12107):
        p=np.random.default_rng(seed).permutation(users);fit=set(p[:len(p)//2]);held=set(p[len(p)//2:])
        for dev in ('phone','watch'):
            F=[r for r in out if r['device']==dev and r['group']in fit];H=[r for r in out if r['device']==dev and r['group']in held]
            if not F or not H:continue
            mode=min(('-1/0','-1/1','1/0','1/1'),key=lambda k:float(np.mean([r['errors'][k]for r in F])))
            q=dict(seed=seed,device=dev,fit=len(F),held=len(H),mode=mode,order=float(np.mean([r['errors'][mode]for r in H])),identity=float(np.mean([r['errors']['identity']for r in H])))
            q.update({c:float(np.mean([r['errors'][mode+'/'+c]for r in H]))for c in ('reverse','sum','shuffle')})
            q.update({f'wins_{c}':sum(r['errors'][mode]<r['errors'][mode+'/'+c]for r in H)for c in ('reverse','sum','shuffle')})
            panels.append(q);print(q,flush=True)
    return dict(scope='WISDM aligned same-device quasi-static accelerometer gravity proxy and actual gyro chronology; proxy not ground truth or future',source='https://doi.org/10.24432/C5HK59',archive=PIN,participants=len(users),records=len(rows),unqualified=miss,panels=panels,rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root);Path(__file__).with_name('A64_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')
