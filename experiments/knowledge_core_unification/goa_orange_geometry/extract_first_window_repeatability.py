"""Reconstruct fixed first raw observed device frames with descriptor parity."""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import SOURCE_SHA,INNER_SHA,EXTRACT_SHA
from ..orange_morphogenesis.wisdm_sensor_geometry import parse,DT,N


def read_fixed_first(acc,gyro,start):
    grid=int(start)+np.arange(N,dtype=np.int64)*DT
    def read(pair):
        t,v=pair;j=np.searchsorted(t,grid,side='left')
        if np.any(j==0)or np.any(j>=len(t))or np.max(t[j]-t[j-1])>3*DT:raise ValueError("fixed first frame unsupported")
        f=(grid-t[j-1])/(t[j]-t[j-1]);return v[j-1]+f[:,None]*(v[j]-v[j-1])
    return np.c_[read(acc)/9.80665,read(gyro)]


def frame_hash(frames):
    h=hashlib.sha256()
    for dev in ('phone','watch'):
        x=np.ascontiguousarray(frames[dev],dtype='<f8')
        h.update(dev.encode());h.update(str(x.shape).encode());h.update(x.tobytes())
    return h.hexdigest()


def extract(archive,descriptors):
    from ..goa_orange import wisdm_interspace as extractor
    p=Path(extractor.__file__)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=EXTRACT_SHA:raise ValueError("pinned root descriptor function")
    if extractor.filehash(archive)!=INNER_SHA:raise ValueError("verified archive")
    raw=Path(descriptors).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError("verified descriptor snapshot")
    rows=json.loads(raw)['rows']
    by_person={}
    for i,r in enumerate(rows):by_person.setdefault(int(r['person']),[]).append((i,r))
    out={dev:np.empty((len(rows),N,6))for dev in ('phone','watch')}
    with zipfile.ZipFile(archive)as z:
        for actor,rs in by_person.items():
            for dev in out:
                a=parse(z,f'wisdm-dataset/raw/{dev}/accel/data_{actor}_accel_{dev}.txt',actor)
                g=parse(z,f'wisdm-dataset/raw/{dev}/gyro/data_{actor}_gyro_{dev}.txt',actor)
                for i,r in rs:
                    k=r['activity'];x=read_fixed_first(a[k],g[k],r[dev+'_times'][0]);d=extractor.descriptor(x)
                    if d is None:raise ValueError("first window unexpectedly invalid")
                    for mode in ('raw','invariant'):np.testing.assert_array_equal(d[mode],np.array(r[dev+'_'+mode][0]))
                    out[dev][i]=x
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wisdm',required=True,type=Path);p.add_argument('--descriptors',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    f=extract(a.wisdm,a.descriptors);np.savez(a.output,**f);print(frame_hash(f),{k:v.shape for k,v in f.items()},flush=True)
