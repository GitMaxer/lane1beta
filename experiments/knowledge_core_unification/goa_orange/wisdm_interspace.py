"""Real WISDM phone/watch coarse paired device descriptors.

Pair identity is (public participant, annotated activity), never device
clock equality or independent physical truth. Two non-overlap windows per
device are repeated views of one source group, not two independent votes.
No biometric inference or HKB admission.
"""
from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import zipfile,json
import numpy as np

from ..orange_morphogenesis.wisdm_sensor_geometry import (
    WISDM_SHA,WISDM_OUTER_SHA,PHRASES,parse,aligned_windows,N)


VERSION="goa.wisdm-descriptor.v1"


def filehash(path):
    h=sha256()
    with Path(path).open("rb")as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()


def descriptor(x):
    """Fixed 12D physical orientation-invariant signature, no labels.

    Acceleration (g units) and angular speed (rad/s), energy along and
    across measured mean-gravity proxy; magnitude dynamics and spectral
    shape. This is measured device behavior, not a causal effect or true
    orientation. A near-zero mean acceleration has no known gravity axis.
    """
    s=np.asarray(x,dtype=float)
    if s.shape!=(N,6)or not np.isfinite(s).all():
        raise ValueError("fixed finite aligned device window")
    a,w=s[:,:3],s[:,3:]
    g=a.mean(0);norm=np.linalg.norm(g)
    if norm<1e-8:
        return None
    u=g/norm
    an=np.linalg.norm(a,axis=1);wn=np.linalg.norm(w,axis=1)
    az=a@u;wz=w@u
    ah=a-az[:,None]*u;wh=w-wz[:,None]*u
    rms=lambda v:float(np.sqrt(np.mean(np.sum(v*v,axis=1)))) if v.ndim==2 else float(np.sqrt(np.mean(v*v)))
    features=np.log1p([np.std(an),rms(a-g),rms(ah),np.std(az),
                       rms(wn),np.std(wn),rms(wz),rms(wh)])
    def temporal(v):
        z=v-v.mean();p=abs(np.fft.rfft(z))**2
        total=p.sum()
        centroid=float((p@np.fft.rfftfreq(len(z),d=.05))/total/10.) if total>1e-14 else 0.
        denom=float(np.sum(z*z))
        auto=float(np.sum(z[:-10]*z[10:])/denom) if denom>1e-14 else 0.
        return centroid,auto
    invariant=np.r_[features,temporal(an),temporal(wn)]
    # Equal-width source-only control using raw sensor-axis moments. Both
    # source representations predict the SAME invariant target descriptors.
    raw=np.r_[a.mean(0),a.std(0),w.mean(0),w.std(0)]
    return dict(invariant=invariant,raw=raw)


def extract(path):
    path=Path(path)
    if filehash(path)!=WISDM_SHA:
        raise ValueError("pinned official WISDM inner archive")
    rows=[];missing=[]
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        for person in range(1600,1651):
            views={}
            for device in ("phone","watch"):
                ap=f"wisdm-dataset/raw/{device}/accel/data_{person}_accel_{device}.txt"
                gp=f"wisdm-dataset/raw/{device}/gyro/data_{person}_gyro_{device}.txt"
                if ap not in names or gp not in names:
                    continue
                a=parse(z,ap,person);g=parse(z,gp,person)
                for activity in PHRASES:
                    if activity not in a or activity not in g:
                        continue
                    w=aligned_windows(a[activity],g[activity])
                    if len(w)!=2:
                        continue
                    desc=[descriptor(x) for _,x in w]
                    if any(d is None for d in desc):
                        continue
                    views[device,activity]=dict(
                       times=tuple(int(t)for t,_ in w),
                       invariant=np.stack([d["invariant"]for d in desc]),
                       raw=np.stack([d["raw"]for d in desc]))
            for activity in PHRASES:
                if ("phone",activity) not in views or ("watch",activity) not in views:
                    missing.append((person,activity))
                    continue
                p,w=views["phone",activity],views["watch",activity]
                rows.append(dict(person=person,activity=activity,
                                 phone_times=p["times"],watch_times=w["times"],
                                 phone_invariant=p["invariant"].tolist(),
                                 watch_invariant=w["invariant"].tolist(),
                                 phone_raw=p["raw"].tolist(),watch_raw=w["raw"].tolist()))
    return dict(version=VERSION,inner_sha=WISDM_SHA,outer_sha=WISDM_OUTER_SHA,
                rows=rows,missing=missing)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--wisdm",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(extract(a.wisdm),sort_keys=True,allow_nan=False))
