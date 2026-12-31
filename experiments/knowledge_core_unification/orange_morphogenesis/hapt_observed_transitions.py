"""Pinned HAPT reader without native runtime dependencies.
Same observed boundary selection as M42 benchmark_hapt_effects.py.
Source: https://doi.org/10.24432/C54G7M (CC BY 4.0).
"""
from pathlib import Path
import zipfile
from hashlib import sha256
import numpy as np

HAPT_SHA='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
PHRASES={7:'sit down from standing',8:'stand up from sitting',9:'lie down from sitting',10:'sit up from lying',11:'lie down from standing',12:'stand up from lying'}
BEFORE={7:5,8:4,9:4,10:6,11:5,12:6}
OOD=('walk forward','walk upstairs','walk downstairs','jump','turn around','run fast')


def load(path):
    if sha256(path.read_bytes()).hexdigest()!=HAPT_SHA:raise ValueError('HAPT archive pin mismatch')
    events={};cache={}
    with zipfile.ZipFile(path) as z:
        a=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,row in enumerate(a):
            exp,user,activity,start,end=map(int,row)
            if activity not in PHRASES or (user,activity) in events or ix==0:continue
            prev=a[ix-1]
            if prev[0]!=exp or prev[2]!=BEFORE[activity] or prev[4]!=start-1 or prev[4]-prev[3]+1<64:continue
            if exp not in cache:
                acc=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{user:02d}.txt'));gyro=np.loadtxt(z.open(f'RawData/gyro_exp{exp:02d}_user{user:02d}.txt'))
                if acc.shape!=gyro.shape or acc.shape[1]!=3:raise ValueError('sensor pair shape')
                cache[exp]=np.concatenate((acc,gyro),axis=1)
            sig=cache[exp]
            if start<=64 or end+64>len(sig) or end<=start:continue
            before=sig[start-1-64:start-1];motion=sig[start-1:end];after=sig[end:end+64]
            if not all(np.isfinite(v).all() for v in (before,motion,after)):raise ValueError('nonfinite sensor')
            events[user,activity]=dict(source=f'exp{exp:02d}:user{user:02d}:samples{start}-{end}',before=before.copy(),motion=motion.copy(),after=after.copy())
    users=sorted({u for u,k in events if all((u,j) in events for j in PHRASES)});return events,users

