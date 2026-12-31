"""M59 source-observed local numeric cue support calibration.
A held query sees only numeric point, no event/action identity.
Calibration positive means root+raw effect child agree independently.
"""
import numpy as np
def threshold(rows,min_good=2):
    rows=tuple(rows)
    if not rows:return None
    a=np.asarray(rows,float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() or not np.isin(a[:,2],(0,1)).all():raise ValueError('finite independent CAL margin/support/truth rows')
    m,s,y=a.T;choices=[]
    for mn in np.r_[0.,[np.nextafter(v,np.inf) for v in m]]:
        for sn in np.r_[-1.,[np.nextafter(v,np.inf) for v in s]]:
            active=(m>=mn)&(s>=sn);good=int(np.sum(active&(y==1)));bad=int(np.sum(active&(y==0)))
            if bad==0 and good>=min_good:choices.append((good,-float(mn),-float(sn)))
    if not choices:return None
    n,m,s=max(choices);return (-m,-s,n)
def qualify(th,m,s):return th is not None and m>=th[0] and s>=th[1]
