"""PAMAP2 exact synchronized 16g accelerometers only, no physiological data."""
from __future__ import annotations
import argparse,json,zipfile
from pathlib import Path
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash

PAMAP2_SHA='6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4'
ACTIVITIES=(1,2,3,4,5,6,7,12,13,16,17,24)
WINDOW=200


def descriptor(a):
    g=a.mean(0);norm=np.linalg.norm(g);u=g/norm if norm>1e-10 else np.zeros(3);z=a@u;h=a-z[:,None]*u;mag=np.linalg.norm(a,axis=1);m=mag-mag.mean();power=abs(np.fft.rfft(m))**2;total=power.sum()
    centroid=float(power@np.fft.rfftfreq(len(a),d=.01)/total/50)if total>1e-14 else 0.
    auto=float(m[:-20]@m[20:]/(m@m))if m@m>1e-14 else 0.
    return np.r_[np.log1p([norm,np.sqrt(np.mean(np.sum((a-g)**2,axis=1))),np.std(z),np.sqrt(np.mean(np.sum((h-h.mean(0))**2,axis=1))),np.std(mag),np.sqrt(np.mean(np.sum(np.diff(a,axis=0)**2,axis=1)))]),centroid,auto]


def extract(path):
    if file_hash(path)!=PAMAP2_SHA:raise ValueError('pinned PAMAP2 archive')
    rows=[];missing=[];start=perf_counter()
    with zipfile.ZipFile(path)as z:
        # Protocol subjects101–108 fixed; subject109 has truncated protocol
        # capture, not used. No subject demographics parsed.
        for actor in range(101,109):
            with z.open(f'PAMAP2_Dataset/Protocol/subject{actor}.dat')as f:
                # Timestamp, activity, three actual ±16g accelerometers.
                a=np.loadtxt(f,usecols=(0,1,4,5,6,21,22,23,38,39,40),dtype=np.float64)
            valid=np.isfinite(a).all(axis=1);labels=a[:,1].astype(int)
            for activity in ACTIVITIES:
                idx=np.flatnonzero(valid&(labels==activity));splits=np.flatnonzero((np.diff(idx)!=1)|(abs(np.diff(a[idx,0])-.01)>.005))+1 if len(idx)>1 else []
                runs=np.split(idx,splits);starts=[]
                for run in runs:
                    if len(run)>=WINDOW:starts.extend(int(run[i])for i in range(0,len(run)-WINDOW+1,WINDOW))
                if len(starts)<4:missing.append((actor,activity,len(starts)))
                chosen=np.asarray(starts)[np.linspace(0,len(starts)-1,min(4,len(starts)),dtype=int)]if starts else []
                for j in chosen:
                    assert valid[j:j+WINDOW].all()and np.all(labels[j:j+WINDOW]==activity)
                    x=a[j:j+WINDOW,2:];desc=np.stack([descriptor(x[:,k:k+3])for k in (0,3,6)])
                    rows.append((actor,activity,int(j),desc.tolist()))
            print(f'PAMAP2 {actor}: {len(rows)} exact simultaneous windows',file=__import__('sys').stderr,flush=True)
    common=tuple(k for k in ACTIVITIES if all(sum(r[0]==u and r[1]==k for r in rows)==4 for u in range(101,109)))
    chosen=[r for r in rows if r[1]in common]
    return dict(version='goa.pamap2-sync-descriptors.v1',archive_sha=PAMAP2_SHA,rows=chosen,all_rows=len(rows),missing=missing,common_activities=common,extract_ms=1000*(perf_counter()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=extract(a.archive);a.out.write_text(json.dumps(d,sort_keys=True,allow_nan=False));print(json.dumps({k:v for k,v in d.items()if k!='rows'}))
