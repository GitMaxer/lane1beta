"""Reversible task-specific energy lens on a fixed multidimensional memory.

Only the read geometry is reweighted; M's full vector and source authority
remain unchanged. Each typed block already has fixed sphere energy. A query
for an observed relation can devote a larger share to its qualified block,
while all other independent typed coordinates remain invertible.
"""
import math
import numpy as np
from .context_reference_lease import ReferenceLease,encode,inverse
from .authority import current,issued
from ..blue_wave18_ca3_source_gate.gate import require

def basis(lease,block):
    g=lease.calibration;indices=[i for i,b in enumerate(g.frame.blocks)if b.name==block];require(len(indices)==1,'one qualified typed block');i=indices[0]
    return np.concatenate([np.asarray(g.frame.blocks[i].embedding),np.asarray(g.radii[i])[:,None]],axis=1),len(g.frame.blocks)

def project(source,lease,vector,block='relation',beta=.7):
    require(type(lease)is ReferenceLease and current(lease,source,lease.source_pin)and issued(lease.calibration),'current source geometry lens');require(type(beta)in (float,int)and 0<beta<=1,'bounded energy share')
    x=np.asarray(vector,float);require(x.shape==(64,)and np.isfinite(x).all()and abs(np.linalg.norm(x)-1)<1e-8,'unit carrier')
    # Verify original carrier's actual manifold before changing the read view.
    inverse(source,lease,x);E,k=basis(lease,block);a=E@(E.T@x);b=x-a
    require(abs(float(a@a)-1/k)<1e-8 and abs(float(b@b)-(k-1)/k)<1e-8,'fixed typed sphere budget')
    result=math.sqrt(k*beta)*a+math.sqrt(k*(1-beta)/(k-1))*b;require(abs(np.linalg.norm(result)-1)<1e-8,'same total energy read lens');return result

def unproject(source,lease,lens,block='relation',beta=.7):
    require(type(lease)is ReferenceLease and current(lease,source,lease.source_pin),'current lens');require(0<beta<1,'relation-only has no inverse')
    y=np.asarray(lens,float);require(y.shape==(64,)and np.isfinite(y).all(),'finite lens');E,k=basis(lease,block);a=E@(E.T@y);b=y-a
    require(abs(float(a@a)-beta)<1e-8 and abs(float(b@b)-(1-beta))<1e-8,'lens sphere budget')
    x=a/math.sqrt(k*beta)+b/math.sqrt(k*(1-beta)/(k-1));inverse(source,lease,x);return x
