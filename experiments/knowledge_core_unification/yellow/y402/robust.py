"""Conservative robust schedule on fit-only physical counts, no runtime hook.
Minimize worst L1 distance to entire observed trajectories at fixed total.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

def robust(schedules, baseline):
    arr=np.asarray(schedules)
    x=np.asarray(baseline)
    if arr.ndim!=3 or arr.shape[0]<2 or x.shape!=arr.shape[1:]:raise ValueError('schedule shape')
    if not np.issubdtype(arr.dtype,np.integer) or not np.issubdtype(x.dtype,np.integer) or np.any(arr<0):raise ValueError('nonnegative integer schedules required')
    k=arr.shape[0];d=x.size;v=arr.reshape(k,d).astype(np.int64);b=x.ravel().astype(np.int64)
    lo=v.min(axis=0);hi=v.max(axis=0);total=int(v.sum(axis=1).min())
    if np.any(b<lo) or np.any(b>hi) or b.sum()!=total:raise ValueError('invalid conservative baseline')
    def loss(a):return int(np.abs(v-a[None,:]).sum(axis=1).max())
    threshold=loss(b)
    # z schedule, delta absolute differences, worst-case radius r.
    n=d+k*d+1;r=n-1;rows=[];lower=[];upper=[]
    def add(row,l,u):rows.append(row);lower.append(l);upper.append(u)
    a=np.zeros(n);a[:d]=1;add(a,total,total)
    for i in range(k):
        for j in range(d):
            z=d+i*d+j
            a=np.zeros(n);a[j]=1;a[z]=-1;add(a,-np.inf,v[i,j])
            a=np.zeros(n);a[j]=-1;a[z]=-1;add(a,-np.inf,-v[i,j])
        a=np.zeros(n);a[d+i*d:d+(i+1)*d]=1;a[r]=-1;add(a,-np.inf,0)
    lb=np.r_[lo,np.zeros(k*d+1)];ub=np.r_[hi,np.full(k*d,threshold),threshold]
    objective=np.zeros(n);objective[r]=1
    integer=np.r_[np.ones(d),np.zeros(k*d),1]
    def solve(obj,lo0,hi0):
        res=milp(obj,integrality=integer,bounds=Bounds(lo0,hi0),constraints=LinearConstraint(np.array(rows),lower,upper),options={'mip_rel_gap':0.0})
        if not res.success or res.status!=0 or res.x is None:raise RuntimeError('robust optimum not certified')
        return res
    res=solve(objective,lb,ub);opt=round(float(res.x[r]))
    if abs(res.x[r]-opt)>1e-6 or opt>threshold:raise RuntimeError('invalid minimax radius')
    if opt==threshold:return x.copy(),dict(baseline=threshold,optimum=opt,changed=False)
    # Canonical lexicographic optimum, not solver-specific tie order.
    lb[r]=ub[r]=opt
    for j in range(d):
        obj=np.zeros(n);obj[j]=1;res=solve(obj,lb,ub);val=round(float(res.x[j]))
        if abs(res.x[j]-val)>1e-6:raise RuntimeError('nonintegral coordinate')
        lb[j]=ub[j]=val
    out=lb[:d].astype(np.int64)
    if out.sum()!=total or np.any(out<lo) or np.any(out>hi) or loss(out)!=opt:raise RuntimeError('invalid robust certificate')
    return out.reshape(x.shape),dict(baseline=threshold,optimum=opt,changed=True)
