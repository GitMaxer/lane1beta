"""M80 additional actual pre-state window from official archive.
Only if inside the same contiguous annotated stable posture and separate
from primary 64 samples. Correlated observations, not independent sources.
"""
from pathlib import Path
import zipfile
import numpy as np
from .benchmark_hapt_effects import load
def load_secondary(path):
    events,users=load(path);raw={};secondary={}
    with zipfile.ZipFile(path) as z:
        a=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,r in enumerate(a):
            exp,p,act,start,end=map(int,r)
            if (p,act) not in events or ix==0:continue
            key=f'exp{exp:02d}:user{p:02d}:samples{start}-{end}'
            if events[p,act]['source']!=key:continue
            prev=a[ix-1]
            # use disjoint 64 frames, with 64-frame gap to avoid shared samples
            if prev[4]!=start-1 or prev[3]>start-192:continue
            if exp not in raw:
                x=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{p:02d}.txt'));y=np.loadtxt(z.open(f'RawData/gyro_exp{exp:02d}_user{p:02d}.txt'));raw[exp]=np.c_[x,y]
            b=raw[exp][start-1-192:start-1-128]
            if b.shape==(64,6) and np.isfinite(b).all():secondary[p,act]=b.copy()
    return events,users,secondary
