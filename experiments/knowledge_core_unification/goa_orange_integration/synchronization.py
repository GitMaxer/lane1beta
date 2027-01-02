"""Temporary flat chart triplet reconciliation, no chart/graph search.

Inspired by O(d) synchronization/connection Laplacian: user-supplied three
pair maps only. This spectral relaxation is NOT SE-Sync's certifiably optimal
algorithm. Cycle closure is a modeling assumption for compatible flat charts;
nontrivial curvature/holonomy must be handled separately. Source pins union
and current authority checks survive. A fitted candidate requires external
independent CAL evidence before use; no HKB truth is inferred.
"""
from dataclasses import dataclass,field
import numpy as np
from .transport import Transport,discrepancy


def polar(a):
    u,s,v=np.linalg.svd(a,full_matrices=False)
    if s[-1]<1e-8:raise ValueError('rank-deficient local reconciliation')
    return u@v

@dataclass(frozen=True)
class Triplet:
    ab:Transport
    bc:Transport
    ac:Transport
    spectral_gap:float
    fit_rotation_error:float
    fit_translation_error:float
    workspace_numeric_bytes:int
    execution_permitted:bool=field(default=False,init=False)


def synchronize(ab,bc,ac,*,versions):
    if not all(type(v)is Transport for v in (ab,bc,ac)):raise ValueError('explicit three transports required')
    if (ab.scope,ab.context,ab.start,bc.end,ab.dim)!=(ac.scope,ac.context,ac.start,ac.end,ac.dim) or (ab.scope,ab.context,ab.end,ab.dim)!=(bc.scope,bc.context,bc.start,bc.dim) or len({ab.start,ab.end,bc.end})!=3:
        raise ValueError('nonconforming chart triplet')
    for t in (ab,bc,ac):t.qualify(versions)
    if np.linalg.det(ab.rotation@bc.rotation@ac.rotation.T)<0:raise ValueError('incompatible orientation parity')
    d=ab.dim
    if d>64:raise ValueError('bounded local synchronization width')
    edges=((0,1,ab),(1,2,bc),(0,2,ac));S=np.zeros((3*d,3*d))
    for i,j,t in edges:
        S[j*d:(j+1)*d,i*d:(i+1)*d]=t.rotation
        S[i*d:(i+1)*d,j*d:(j+1)*d]=t.rotation.T
    vals,vecs=np.linalg.eigh(S);gap=float(vals[-d]-vals[-d-1])
    if gap<=1e-8:raise ValueError('unidentified synchronization subspace')
    bases=[polar(vecs[i*d:(i+1)*d,-d:]*np.sqrt(3.))for i in range(3)]
    if any(np.linalg.det(bases[j]@bases[i].T@t.rotation.T)<0 for i,j,t in edges):raise ValueError('reconciled orientation parity mismatch')
    gauge=bases[0].T;bases=[b@gauge for b in bases];bases[0]=np.eye(d)
    # Gauge q_A=0; solve all supplied pair translation constraints with fitted rotations.
    A=np.zeros((3*d,2*d));y=np.zeros(3*d);rots=[]
    for n,(i,j,t) in enumerate(edges):
        r=bases[j]@bases[i].T;rots.append(r)
        sl=slice(n*d,(n+1)*d)
        if i:A[sl,(i-1)*d:i*d]=-r
        if j:A[sl,(j-1)*d:j*d]=np.eye(d)
        y[sl]=t.shift
    q,_,rank,_=np.linalg.lstsq(A,y,rcond=None)
    if rank!=2*d or not np.isfinite(q).all():raise ValueError('unidentified translation gauge')
    shifts=[np.zeros(d),q[:d],q[d:]];pins=ab.pins+bc.pins+ac.pins;maps=[]
    for (i,j,t),r in zip(edges,rots):
        maps.append(Transport(t.scope,t.context,t.start,t.end,r,shifts[j]-r@shifts[i],pins))
    re=float(np.mean([np.linalg.norm(m.rotation-t.rotation,'fro')**2 for m,(_,_,t) in zip(maps,edges)]))
    te=float(np.mean([np.linalg.norm(m.shift-t.shift)**2 for m,(_,_,t) in zip(maps,edges)]))
    return Triplet(*maps,gap,re,te,S.nbytes+A.nbytes+y.nbytes+vecs.nbytes+vals.nbytes)


def average_direct_and_via(direct,via,*,versions):
    """Strong same-input local baseline: polar average and translation mean.

    This is edge-wise rather than joint and need not close all three cycles.
    """
    discrepancy(direct,via,versions=versions)
    return Transport(direct.scope,direct.context,direct.start,direct.end,polar((direct.rotation+via.rotation)/2.),(direct.shift+via.shift)/2.,direct.pins+via.pins)
