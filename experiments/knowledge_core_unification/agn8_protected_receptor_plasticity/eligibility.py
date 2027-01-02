"""Physical-event qualified sparse receptor acquisition.
All labels are prior observed native role-swapped event differences, never
target tokens or a future stochastic word. Cohort admission is external.
"""
from __future__ import annotations
import numpy as np
from receptor import Receiver,DIM,normal_residual

def protected_projector(features):
    f=np.asarray(features,float).reshape(-1,DIM)
    if not np.isfinite(f).all():raise ValueError("finite past physical features")
    if len(f)==0:return np.eye(DIM),0
    _,s,v=np.linalg.svd(f,full_matrices=False)
    rank=int((s>1e-10*max(s[0],1.)).sum())
    q=v[:rank];return np.eye(DIM)-q.T@q,rank

def event_teacher(pairs,phase,z,n):
    """Cross-fit: exclude the current physical phase altogether.
    A cell earns a nonzero signed teacher only through compatible
    observed differences on >=2 other independent phases."""
    by={}
    for p in pairs:
        if p["phase"]==phase or z not in p["zones"]:continue
        a,b=p["zones"][z]
        e=(a["spikes"]!=0).astype(float)-(b["spikes"]!=0).astype(float)
        by.setdefault(p["phase"],[]).append(e)
    if not by:return np.zeros(n)
    # A phase with opposing context effects does not vote for either.
    votes=np.stack([np.sign(np.sum(x,axis=0)) for x in by.values()])
    pos=(votes>0).sum(0);neg=(votes<0).sum(0)
    # Two distinct phase votes and no contradictory majority.
    good=(np.maximum(pos,neg)>=2)&(abs(pos-neg)>=2)&(abs(pos-neg)>=.5*(pos+neg))
    return np.where(good,np.sign(pos-neg),0.)

def endpoint_gradient(rec,teacher):
    t=np.asarray(teacher,float);margin=np.asarray(rec["margin"],float).reshape(-1)
    slope=np.asarray(rec["slope"],float).reshape(-1);sd=np.asarray(rec["sd"],float).reshape(-1)
    opened=np.asarray(rec["open"],bool).reshape(-1)
    f=np.asarray(rec["feature"],float);gscale=float(rec["radius"])*np.sin(float(rec["angle"]))
    if not (t.shape==margin.shape==slope.shape==sd.shape==opened.shape) or f.shape!=(DIM,) or not np.isfinite(np.concatenate([t,margin,slope,sd,f])).all() or not 0<=rec["chemistry"]<=1 or not 0<=gscale:
        raise ValueError("causal endpoint receipt")
    # The current trial has already ended. Only observed local margins,
    # prior open state and physical derivative are used to propose future
    # adaptation. Encourage a small real margin reserve using earlier
    # event teacher; far/saturated cells do not dominate the proposal.
    reach=abs(slope)*gscale*.55
    width=np.sqrt(sd**2+reach**2+.025**2)
    guard=.25*width
    residual=np.clip((guard-t*margin)/width,0.,1.)
    near=np.exp(-.5*(margin/np.maximum(width,1e-10))**2)
    raw=t*slope*gscale*residual*near*opened
    raw*=float(rec["chemistry"])
    v=normal_residual(raw,rec["basis"])
    return np.outer(v,f),int(np.count_nonzero(abs(raw)>1e-10))
def truncated_delta(G,protect,chemistry,rank=2,cap=.80):
    G=np.asarray(G,float);P,r=protected_projector(protect)
    if G.ndim!=2 or G.shape[1]!=DIM or not np.isfinite(G).all() or not 0<=chemistry<=1 or not 1<=rank<=2:
        raise ValueError("gradient ABI")
    n=G.shape[0];M=G@P
    if np.linalg.norm(M)<1e-12 or chemistry<=0:
        return Receiver.zero(n),dict(protected_rank=r,update_norm=0.,protected_error=0.,delta_rank=0)
    u,s,v=np.linalg.svd(M,full_matrices=False);k=min(rank,int((s>1e-12*max(s[0],1.)).sum()))
    if not k:return Receiver.zero(n),dict(protected_rank=r,update_norm=0.,protected_error=0.,delta_rank=0)
    a=u[:,:k]*s[:k];b=P@v[:k].T
    # Direction of the local gradient is scaled by a measured chemical trust
    # radius (not silently normalized away); per-exposure tangent also bounded.
    trust=cap*min(1.,chemistry/.25)
    norm=np.linalg.norm(a@b.T)
    if norm<1e-13:return Receiver.zero(n),dict(protected_rank=r,update_norm=0.,protected_error=0.,delta_rank=0)
    a*=trust/norm
    d=Receiver(a,b)
    err=max((np.linalg.norm(d.respond(f)) for f in protect),default=0.)
    if err>1e-9:raise RuntimeError("protected source direction moved")
    return d,dict(protected_rank=r,update_norm=d.norm,protected_error=float(err),delta_rank=d.rank)
def acquire(pairs,zones,neurons,protected):
    delta=[];unprotected=[];reports=[]
    for z in range(zones):
        G=np.zeros((neurons,DIM));assigned=0;cells=0;teachers=0;chem=[]
        phase_teacher={}
        for p in pairs:
            if z not in p["zones"]:continue
            ph=p["phase"]
            if ph not in phase_teacher:phase_teacher[ph]=event_teacher(pairs,ph,z,neurons)
            t=phase_teacher[ph]
            if not np.any(t):continue
            teachers=max(teachers,int(np.count_nonzero(t)))
            for rec,sign in zip(p["zones"][z],(1.,-1.),strict=True):
                g,active=endpoint_gradient(rec,sign*t)
                if active:
                    G+=g;cells+=active;assigned+=1;chem.append(rec["chemistry"])
        avg=float(np.mean(chem)) if chem else 0.
        d,r=truncated_delta(G,protected[z],avg)
        raw,ur=truncated_delta(G,[],avg)
        # Match the realized proposal norm, not parameter count.
        raw=raw.scaled(min(1.,d.norm/max(raw.norm,1e-30)))
        delta.append(d);unprotected.append(raw)
        reports.append(dict(zone=z,assigned_endpoints=assigned,eligible_cells=cells,max_teacher_cells=teachers,chemical_gate=avg,
                            gradient_norm=float(np.linalg.norm(G)),unprotected_norm=raw.norm,**r))
    return delta,unprotected,reports
def permute_delta(d,seed):
    if d.rank==0:return d
    return Receiver(d.left[np.random.default_rng(seed).permutation(d.n)],d.right)
