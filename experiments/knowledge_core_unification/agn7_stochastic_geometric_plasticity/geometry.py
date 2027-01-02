"""Role/context tangent chart on the EXISTING native dendritic output.
No new physical contacts, thresholds, weights or prediction of future noise.
Each view reads only actually delivered coordinates. Orthogonal tangent
components preserve a bounded role coefficient while exposing a context
complement. Shared admission across every declared non-stock control.
"""
from __future__ import annotations
import numpy as np

ROLE=(0,1,3)
CONTEXT=(2,4,5,6)
WRONG_ROLE=(2,4,5)
WRONG_CONTEXT=(0,1,3,6)
ANGLE_LADDER=(.60,.45,.30,.15)
CONTEXT_AMPLITUDE=.35
MAX_GAIN=.60


def unit(x):
    x=np.asarray(x,float);n=np.linalg.norm(x)
    return x/n if n>1e-12 else np.zeros_like(x)


def centered(x):
    x=np.asarray(x,float)
    return x-x.mean()


def project_gains(x):
    x=np.asarray(x,float).copy()
    if x.shape[-1:]!=(7,) or not np.isfinite(x).all():
        raise ValueError("seven finite independent branch gains")
    for group in (ROLE,CONTEXT):
        a=x[...,list(group)]
        a=a-a.mean(axis=-1,keepdims=True)
        a*=np.minimum(1.,MAX_GAIN/np.maximum(np.max(abs(a),axis=-1,keepdims=True),1e-30))
        x[...,list(group)]=a
    return x


def view(alpha,branch,ff,contacts,log_gain,group):
    mask=np.zeros(7);mask[list(group)]=np.exp(log_gain[list(group)])
    # Role-local branch and full-contact interaction remain distinguishable.
    a=unit(centered(alpha@(branch*mask)))
    b=unit(centered(ff@(contacts*mask[:,None]).sum(0)))
    return .5*(a+b)


def tangent(direction,u):
    v=centered(direction)
    return unit(v-u*(u@v))


def dual_tangent(r,c,u,eta=CONTEXT_AMPLITUDE):
    if not 0<=eta<=1:raise ValueError("bounded context amplitude")
    r=tangent(r,u);c=tangent(c,u)
    if np.linalg.norm(r)<1e-12:return c
    c=unit(c-r*(r@c))
    if np.linalg.norm(c)<1e-12:return r
    return np.sqrt(1.-eta**2)*r+eta*c


def proposal_pack(g,alpha,branch,ff,contacts,specs,random_direction):
    """specs[name]=(view_name, seven log gains). Return actual FP32 candidate
    for each name, one common angle, and active direction diagnostics.
    No clipping of conductance; joint nonnegative box constraint or no-op.
    """
    g=np.asarray(g,float);alpha=np.asarray(alpha,float);branch=np.asarray(branch,float)
    ff=np.asarray(ff,float);contacts=np.asarray(contacts,float)
    rnd=np.asarray(random_direction,float)
    if g.ndim!=1 or alpha.shape!=(len(g),7) or branch.shape!=(7,) or ff.shape!=(len(g),64) or contacts.shape!=(7,64) or rnd.shape!=g.shape:
        raise ValueError("native chart ABI")
    if not all(np.isfinite(x).all() for x in (g,alpha,branch,ff,contacts,rnd)) or np.any((g<0)|(g>8)):
        raise ValueError("finite native conductance")
    x=centered(g);radius=np.linalg.norm(x);u=unit(x)
    baseline={k:g.astype(np.float32) for k in specs}
    if radius<1e-10:return baseline,0.,{}
    dirs={}
    for name,(mode,weights) in specs.items():
        w=np.asarray(weights,float)
        if w.shape!=(7,) or not np.isfinite(w).all() or np.max(abs(w))>MAX_GAIN+1e-10:
            raise ValueError("local gain outside trust region")
        if mode=="full":d=tangent(view(alpha,branch,ff,contacts,w,range(7)),u)
        elif mode=="role":d=tangent(view(alpha,branch,ff,contacts,w,ROLE),u)
        elif mode in ("dual","wrong"):
            a,b=(ROLE,CONTEXT) if mode=="dual" else (WRONG_ROLE,WRONG_CONTEXT)
            d=dual_tangent(view(alpha,branch,ff,contacts,w,a),view(alpha,branch,ff,contacts,w,b),u)
        elif mode=="random":d=tangent(rnd,u)
        else:raise ValueError("unknown view")
        dirs[name]=d
    if not dirs or any(np.linalg.norm(d)<1e-10 for d in dirs.values()):
        return baseline,0.,{}
    for ang in ANGLE_LADDER:
        ys={k:g.mean()+radius*(np.cos(ang)*u+np.sin(ang)*d) for k,d in dirs.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):
                raise RuntimeError("conserved conductance drift")
        return ys,ang,{k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()}
    return baseline,0.,{}
