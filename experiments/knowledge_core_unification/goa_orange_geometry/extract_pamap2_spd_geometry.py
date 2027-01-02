"""Exact protocol first/next observed 1s window moment snapshot, no raw commit."""
from __future__ import annotations
import argparse,hashlib,zipfile
from pathlib import Path
import numpy as np
from .external_role_geometry import PAMAP2_SHA,PAMAP2_COLS,filehash,read_cohorts,acceleration_descriptor
from .benchmark_external_role_geometry import COHORT_SHA
from .spd_observed_geometry import moments


def hash_snapshot(a,k,t,v):
    h=hashlib.sha256()
    for name,value,dtype in (('actor',a,'<i8'),('activity',k,'<i8'),('start',t,'<f8'),('moments',v,'<f8')):
        r=np.ascontiguousarray(value,dtype=dtype);h.update(name.encode());h.update(str(r.shape).encode());h.update(r.tobytes())
    return h.hexdigest()


def extract(archive,cohorts):
    if filehash(archive)!=PAMAP2_SHA:raise ValueError("verified original archive")
    p=read_cohorts(cohorts,COHORT_SHA)['pamap2']
    values=np.empty((len(p.actor),2,3,9))
    with zipfile.ZipFile(archive)as z:
        for actor in np.unique(p.actor):
            with z.open(f'PAMAP2_Dataset/Protocol/subject{actor}.dat')as f:d=np.loadtxt(f,usecols=PAMAP2_COLS)
            t=d[:,0];label=d[:,1];a=d[:,2:].reshape(-1,3,3)
            for i in np.flatnonzero(p.actor==actor):
                ii=np.flatnonzero((t==p.start[i])&(label==p.activity[i]))
                if len(ii)!=1:raise ValueError("exact qualified time slot")
                s=int(ii[0]);v=a[s:s+200]
                if v.shape!=(200,3,3)or not np.isfinite(v).all()or not np.all(label[s:s+200]==p.activity[i])or not np.all(abs(np.diff(t[s:s+200])-.01)<=.001):raise ValueError("qualified physical interval mismatch")
                c=np.stack([acceleration_descriptor(v[:100,j])for j in range(3)])
                f=np.stack([acceleration_descriptor(v[100:,j])for j in range(3)])
                np.testing.assert_array_equal(c,p.current[i]);np.testing.assert_array_equal(f,p.future[i])
                # role then samples, no cross-device coordinate merge.
                values[i,0]=moments(np.swapaxes(v[:100],0,1));values[i,1]=moments(np.swapaxes(v[100:],0,1))
    return p.actor,p.activity,p.start,values


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pamap2',required=True,type=Path);p.add_argument('--cohorts',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    actor,activity,start,v=extract(a.pamap2,a.cohorts);np.savez(a.output,actor=actor,activity=activity,start=start,moments=v);print(hash_snapshot(actor,activity,start,v),v.shape,flush=True)
