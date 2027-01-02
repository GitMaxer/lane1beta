"""Cross-phase teachers from actual observed role events, excluding query phase.
Two distinct FIT phases same sign, no opposite sign; no synthetic targets.
"""
import numpy as np
from pair_local import observed
def bank(pairs,z,n):
    phases={}
    for pair in pairs:
        if z not in pair['zones']:continue
        t,_,_=observed(*pair['zones'][z])
        pos,neg=phases.setdefault(int(pair['phase']),(np.zeros(n,bool),np.zeros(n,bool)))
        pos|=t>0;neg|=t<0
    return phases
def cross_phase_teacher(phases,exclude,n):
    p=np.zeros(n,int);m=np.zeros(n,int)
    for k,(a,b) in phases.items():
        if k==int(exclude):continue
        p+=a;m+=b
    return ((p>=2)&(m==0)).astype(float)-((m>=2)&(p==0)).astype(float)
