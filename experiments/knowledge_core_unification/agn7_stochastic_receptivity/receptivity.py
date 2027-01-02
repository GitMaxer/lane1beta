"""Distribution-aware antecedent receptivity, never a future RNG oracle.
Preserve dual tangent geometry and the shared physical dose/angle.
"""
import numpy as np
from geometry import (ROLE,CONTEXT,WRONG_ROLE,WRONG_CONTEXT,MAX_GAIN,ANGLE_LADDER,
                      centered,unit,view,tangent,dual_tangent)

def headroom_weights(mean,sd,reach,opened,*,floor=.10):
    mu,sd,r=map(lambda x:np.asarray(x,float),(mean,sd,reach))
    o=np.asarray(opened,bool)
    if mu.shape!=sd.shape or mu.shape!=r.shape or mu.shape!=o.shape or not np.isfinite(np.stack([mu,sd,r])).all() or np.any(sd<0) or np.any(r<0) or not 0<=floor<=1:
        raise ValueError("finite antecedent margin distribution")
    # Smooth likelihood of a boundary opportunity, broadened by a local
    # linearized conductance reach. Not a calibrated event probability.
    width=np.sqrt(sd**2+r**2+.025**2)
    q=np.exp(-.5*(mu/width)**2)*o
    return floor+(1.-floor)*q


def weighted_pack(g,alpha,branch,ff,contacts,specs,rnd,weights):
    g=np.asarray(g,float);alpha=np.asarray(alpha,float);branch=np.asarray(branch,float)
    ff=np.asarray(ff,float);contacts=np.asarray(contacts,float);rnd=np.asarray(rnd,float)
    wt=np.asarray(weights,float)
    n=len(g)
    if g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64) or rnd.shape!=(n,) or wt.shape!=(n,):
        raise ValueError("native chart ABI")
    if not all(np.isfinite(x).all() for x in (g,alpha,branch,ff,contacts,rnd,wt)) or np.any((g<0)|(g>8)) or np.any((wt<0)|(wt>1)):raise ValueError("bounded chart")
    x=centered(g);radius=np.linalg.norm(x);u=unit(x)
    baseline={k:g.astype(np.float32) for k in specs}
    if not specs or radius<1e-10:return baseline,0.,{}
    unique={};mapping={};dirs={}
    for name,(mode,w) in specs.items():
        w=np.asarray(w,float);key=(mode,w.tobytes())
        if w.shape!=(7,) or not np.isfinite(w).all() or np.max(abs(w))>MAX_GAIN+1e-10:raise ValueError("gain bounds")
        if key in unique:mapping[name]=unique[key];continue
        mapping[name]=unique[key]=name
        weighted=mode.endswith("_sus")
        v=wt if weighted else 1.
        t=mode.removesuffix("_sus")
        def group(ids):return view(alpha,branch,ff,contacts,w,ids)*v
        if t=="role":d=tangent(group(ROLE),u)
        elif t=="full":d=tangent(group(range(7)),u)
        elif t=="dual":d=dual_tangent(group(ROLE),group(CONTEXT),u)
        elif t=="wrong":d=dual_tangent(group(WRONG_ROLE),group(WRONG_CONTEXT),u)
        elif t=="random":d=tangent(rnd*v,u)
        else:raise ValueError("view")
        dirs[name]=d
    if any(np.linalg.norm(d)<1e-10 for d in dirs.values()):return baseline,0.,{}
    for ang in ANGLE_LADDER:
        ys={k:g.mean()+radius*(np.cos(ang)*u+np.sin(ang)*d) for k,d in dirs.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):raise RuntimeError("dose")
        ds={k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()}
        return {k:ys[j] for k,j in mapping.items()},ang,{k:ds[j] for k,j in mapping.items()}
    return baseline,0.,{}
