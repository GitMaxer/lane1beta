"""A66 bounded FIT/CAL physical calibration of ordered rotor law.
Actual WISDM gravity proxy separated by participant/device. No semantic
labels or future states beyond observed endpoint calibration.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,PIN

def batch(rows):
    n=len(rows);d=np.zeros((n,128,3));dt=np.zeros((n,128));x=[];y=[]
    for i,(_,_,_,a,b,v,t)in enumerate(rows):
        d[i,:len(v)]=v;dt[i,:len(t)]=t;x.append(a[0]);y.append(b[0])
    return d,dt,np.stack(x),np.stack(y)
def predict(data,theta):
    d,dt,x,y=data
    # θ units: bias rad/s (3) and global multiplicative scale offset.
    # Bounded physical model, body-frame gravity transport.
    v=-(d-dt[...,None]*theta[:3])*(1+theta[3]);q=Rotation.identity(len(d))
    for k in range(v.shape[1]):q=Rotation.from_rotvec(v[:,k])*q
    return q.apply(x)
def loss(data,theta):return float(np.mean(np.linalg.norm(predict(data,theta)-data[-1],axis=1)))
def fit(data,lam,*,device_bias=True):
    t=np.zeros(4);bounds=np.array([.15,.15,.15,.2]);active=4 if device_bias else 1
    cols=list(range(4))if device_bias else [3]
    for _ in range(3):
        q=predict(data,t);r=(data[-1]-q).ravel()
        J=[]
        for i in cols:
            h=np.zeros(4);h[i]=1e-4;J.append(((predict(data,t+h)-q)/1e-4).ravel())
        J=np.stack(J,axis=1);A=J.T@J/len(r)+lam*np.eye(active);b=J.T@r/len(r)-lam*t[cols]
        d=np.linalg.solve(A,b);u=t.copy();u[cols]+=d
        t=np.clip(u,-bounds,bounds)
    return t

def run(root):
    rows,miss=load(root);users=sorted({r[0]for r in rows});out=[];ref=np.zeros(4)
    for seed in range(12301,12304):
        p=np.random.default_rng(seed).permutation(users);F,C,H=[set(x)for x in (p[:20],p[20:35],p[35:])]
        for dev in ('phone','watch'):
            def data(device,part):return batch([r for r in rows if r[1]==device and r[0]in part])
            train=data(dev,F);cal=data(dev,C);held=data(dev,H);other=data('watch'if dev=='phone'else'phone',H)
            options=[(loss(cal,ref),'uncalibrated',None,ref)]
            for lam in (.001,.01,.1):
                for bias in (False,True):
                    t=fit(train,lam,device_bias=bias)
                    options.append((loss(cal,t),'bias_scale'if bias else'scale',lam,t))
            q=min(options,key=lambda a:a[0]);err=lambda d,t:np.linalg.norm(predict(d,t)-d[-1],axis=1)
            e0=err(held,ref);e1=err(held,q[3]);r0=err(other,ref);r1=err(other,q[3])
            res=dict(seed=seed,device=dev,fit=len(train[0]),cal=len(cal[0]),held=len(held[0]),cross_held=len(other[0]),choice=q[1],lambda_=q[2],theta=q[3].tolist(),cal_before=loss(cal,ref),cal_after=q[0],held_before=float(e0.mean()),held_after=float(e1.mean()),held_wins=int((e1<e0).sum()),cross_before=float(r0.mean()),cross_after=float(r1.mean()),cross_wins=int((r1<r0).sum()))
            out.append(res);print(res,flush=True)
    return dict(scope='WISDM actual measured accelerometer gravity proxy, bounded gyro bias/scale correction trained FIT and selected CAL, held participants and cross-device',archive=PIN,records=len(rows),unqualified=miss,rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root);Path(__file__).with_name('A66_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')
