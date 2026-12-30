"""Bounded source-role active-block rotation, detached reference only.
No owner mutation, no target ids or logits, no authority, no native call.
Prospective insertion is before temporal transmission ONLY after separate
causal capture localizes source-axis loss to upstream mixture. Archived
post-codec geometry use is a separate counterfactual diagnostic.
"""
import numpy as np
from dataclasses import dataclass
ANGLE=1/16
ROLES=("giver","receiver")
MODES=("stock","source","sham","opposite")
TOL=2e-7
def need(ok,msg):
    if not ok:raise ValueError(msg)
def finite64(x):
    return type(x) is np.ndarray and x.shape==(64,)and x.dtype==np.float32 and np.isfinite(x).all()
def unit(x):
    n=float(np.linalg.norm(x));need(n>1e-10,"nonzero finite direction");return x/n
@dataclass(frozen=True)
class Rotation:
    vectors:tuple
    status:str
    requested_angle:float
    diagnostics:tuple
    execution_permitted:bool=False

def rotate_all(x,q,role,*,observed_source:bool):
    """Pure paired vectors. Source qualification and native receipt ownership
    must be independently validated by caller; boolean is not a security gate.
    Ended/stale/foreign scopes must not call this routine at all.
    """
    need(finite64(x) and finite64(q),"exact native-shaped float32")
    need(type(role) is str and role in ROLES and type(observed_source) is bool,"typed input witness")
    if not observed_source:return Rotation((x,)*4,"unqualified_source",0.,())
    r=ROLES.index(role);lo=24*r;hi=lo+24
    z=x[lo:hi].astype(np.float64);a=q[lo:hi].astype(np.float64);rho=float(np.linalg.norm(z))
    if rho<=1e-10 or np.linalg.norm(a)<=1e-10:return Rotation((x,)*4,"no_active_support",0.,())
    u=unit(z);a=unit(a);c=float(np.clip(a@u,-1.,1.));phi=float(np.arccos(c))
    t=a-c*u
    if np.linalg.norm(t)<=1e-10 or phi<=1e-10 or phi>=np.pi-ANGLE:return Rotation((x,)*4,"degenerate_tangent",0.,())
    t=unit(t);delta=min(ANGLE,phi)
    # Deterministic target-independent unit tangent perpendicular to true
    # source tangent. Choose maximal projected canonical basis residual.
    basis=np.eye(24)-np.outer(u,u)-np.outer(t,t)
    j=int(np.argmax(np.linalg.norm(basis,axis=0)));h=unit(basis[:,j])
    need(abs(float(u@h))<1e-12 and abs(float(t@h))<1e-12,"sham tangent")
    vectors=[x];diag=[]
    for mode,direction in zip(MODES[1:],(t,h,-t)):
        v=rho*(np.cos(delta)*u+np.sin(delta)*direction)
        y=x.copy();y[lo:hi]=v.astype(np.float32)
        yy=y[lo:hi].astype(np.float64);nn=float(np.linalg.norm(yy))
        need(np.array_equal(y[:lo],x[:lo]) and np.array_equal(y[hi:],x[hi:]),"unchanged inactive coordinates")
        need(abs(nn-rho)<=TOL*max(1.,rho),"represented active norm")
        distance=float(np.linalg.norm(yy-z));ideal=2*rho*np.sin(delta/2)
        need(abs(distance-ideal)<=TOL*max(1.,rho),"represented equal angular dose")
        diag.append(dict(mode=mode,active_norm=nn,distance=distance,anchor_cos=float(a@unit(yy)),prior_cos=c,angle=delta))
        vectors.append(y)
    if max(d["distance"]for d in diag)-min(d["distance"]for d in diag)>TOL*max(1.,rho):
        raise ValueError("unmatched represented angular dose")
    need(diag[0]["anchor_cos"]>=c-TOL and diag[2]["anchor_cos"]<=c+TOL,"true/opposite direction")
    return Rotation(tuple(vectors),"candidate",delta,tuple(diag))
