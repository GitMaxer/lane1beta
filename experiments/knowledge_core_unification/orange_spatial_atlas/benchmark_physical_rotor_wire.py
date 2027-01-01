"""A80: test continuous rotor wire at independently observed interior
accelerometer gravity proxies. Numerical segmentation sees gyro only.
Quasi-static proxy is partial orientation, not true pose or prediction.
"""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import validate,parse,interval,PIN
from .adaptive_rotor_segments import prefix,encode,commuter
from .optimal_rotor_segments import costs,solve,encode_plan
from .continuous_rotor_wire import ContinuousRotorWire

def windows(root):
    inner=validate(root)
    with zipfile.ZipFile(inner) as z:
        names=set(z.namelist())
        for u in range(1600,1651):
            for dev in ('phone','watch'):
                paths=[f'wisdm-dataset/raw/{dev}/{kind}/data_{u}_{kind}_{dev}.txt'for kind in ('gyro','accel')]
                if not all(p in names for p in paths):continue
                g,a=[parse(z,p)for p in paths];g=g[g.u==u];a=a[a.u==u]
                for act in sorted(set(g.a)&set(a.a)):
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
                            mid=[(k,v) for k in range(8,n,8) if (v:=interval((at,av),gt[i+k])) is not None]
                            if not mid:continue
                            d=gv[i:j]*dt[:,None]
                            if np.linalg.norm(d,axis=1).sum()<.20:continue
                            record=(u-1600,dev,act,x,y,d,dt,mid);break
                        if record is not None:break
                    if record is not None:yield record
            if (u-1599)%10==0:print('parsed',u-1599,flush=True)

def evaluate(row):
    u,dev,act,x,y,d,dt,mid=row
    # Sign/chronology selected in A64 from independent participant splits.
    p=prefix(-d);times=np.r_[0.,np.cumsum(dt)];n=len(d)
    ix=np.array([k for k,v in mid]);t=times[ix]/times[-1];Y=np.array([v[0]for k,v in mid]);X=x[0]
    def err(R):return float(np.mean(np.linalg.norm(R.apply(X)-Y,axis=1)))
    def numeric(R):return float(np.sqrt(np.mean((R*p[ix].inv()).magnitude()**2)))
    S,M=costs(p,times,time_weight=True);plan=solve(S,M,16);rows=[]
    for b in (2,4,8,16):
        for name,code in [('uniform',encode(p,b)),('optimal',encode_plan(p,plan,b))]:
            wire=ContinuousRotorWire.encode(code,times);v=ContinuousRotorWire.parse(wire.wire())
            R=v.evaluate(t);rows.append(dict(mode=name,segments=b,bytes=len(wire.wire()),mid_error=err(R),numeric_rmse=numeric(R),
                endpoint_error=float(np.linalg.norm(v.evaluate(np.array([1.])).apply(X)[0]-y[0]))))
        # Commuting local sum control has equal number of time intervals;
        # evaluate at original actual proxy sample indices.
        C=commuter(-d,tuple(map(int,np.linspace(0,n,b+1,dtype=int)[1:])))
        rows.append(dict(mode='commuting',segments=b,bytes=6+14*b,mid_error=err(C[ix]),numeric_rmse=numeric(C[ix]),endpoint_error=float(np.linalg.norm(C[-1].apply(X)-y[0]))))
    return dict(group=u,device=dev,activity=act,n=n,interior=len(ix),identity=float(np.mean(np.linalg.norm(X-Y,axis=1))),full=err(p[ix]),result=rows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);p=a.parse_args();rows=[]
    for row in windows(p.root):rows.append(evaluate(row))
    print('windows',len(rows),'interior witnesses',sum(r['interior']for r in rows),flush=True)
    Path(__file__).with_name('A80_RESULTS.json').write_text(json.dumps(dict(scope='WISDM actual measured quasi-static intermediate accelerometer gravity proxy, gyro-only numerical segmentation, matched rotor bytes; partial orientation not true pose or forecast',archive=PIN,source='https://doi.org/10.24432/C5HK59',rows=rows,complete=True),separators=(',',':'),sort_keys=True)+'\n')
