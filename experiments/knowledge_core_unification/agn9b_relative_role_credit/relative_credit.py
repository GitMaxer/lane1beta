"""Role-relative physical credit, not a copied per-cell target.
Exact normalized receptor geometry, measured local comparator slope only
as a FIT surrogate; actual native CAL/confirm/HELD are authoritative.
"""
import numpy as np,torch
from receptor import Receiver,DIM
from inverse_credit import pack_rows,geometry
from consolidation import metabolic_budget,matrix
from eligibility import truncated_delta

def objective(M,data,guard=1.):
    geom,margin,slope,actual,role_sign,role_target,role_weight,ctx_sign,ctx_target,ctx_weight=data
    y=geometry(M,geom);m=margin+slope*(y-actual)
    delta=m[::2]-m[1::2]
    role=torch.relu(role_target-role_sign*delta)*role_weight
    # Retain actual signed context event at each endpoint (not a synthetic
    # role target). Loss is a proxy; native admission remains strict.
    ctx=torch.relu(ctx_target-ctx_sign*m)*ctx_weight
    invalid=torch.relu(-y)+torch.relu(y-8.)
    return .5*(role.square().sum()+guard*ctx.square().sum()+10.*invalid.square().sum())/max(1.,float((role_weight>0).sum()))+.0005*M.square().sum()

def tensorize(rows,n):
    if not rows:return None
    ep=[r for p in rows for r in p['endpoints']]
    geom=pack_rows(ep,n)
    return (geom,*[torch.as_tensor(np.stack([x[k] for x in ep]),dtype=torch.float64) for k in ('margin','slope','actual')],
        *[torch.as_tensor(np.stack([x[k] for x in rows]),dtype=torch.float64) for k in ('role_sign','role_target','role_weight')],
        *[torch.as_tensor(np.stack([x[k] for x in ep]),dtype=torch.float64) for k in ('ctx_sign','ctx_target','ctx_weight')])

def fit(rows,protect,n,ready,guard=1.,steps=100):
    data=tensorize(rows,n);cap=metabolic_budget(ready)
    if data is None or not cap['rank']:return Receiver.zero(n),dict(rows=len(rows),before=0.,full=0.,rank=0.,norm=0.,accepted=0)
    P=torch.tensor(np.array(protect,float,copy=True).reshape(DIM,-1));trust=.4*min(1.,ready/.25)
    M=torch.zeros((n,DIM),dtype=torch.float64,requires_grad=True);opt=torch.optim.Adam([M],lr=.008)
    init=float(objective(M,data,guard).detach());best=init;B=M.detach().clone()
    for _ in range(steps):
        opt.zero_grad();loss=objective(M,data,guard);loss.backward();opt.step()
        with torch.no_grad():
            M-=M@P@P.T;M*=min(1.,trust/max(float(torch.linalg.vector_norm(M)),1e-30))
            val=float(objective(M,data,guard))
            if val<best:best=val;B=M.detach().clone()
    d,_=truncated_delta(B.numpy(),P.T.numpy(),ready,rank=min(2,cap['rank']),cap=.4)
    if d.rank==0:return d,dict(rows=len(rows),before=init,full=best,rank=init,norm=0.,accepted=0)
    d=d.scaled(min(1.,float(torch.linalg.vector_norm(B))/max(d.norm,1e-30)))
    L=torch.tensor(d.left.copy(),requires_grad=True);R=torch.tensor(d.right.copy(),requires_grad=True);opt=torch.optim.Adam([L,R],lr=.003)
    initial_rank=float(objective(torch.as_tensor(matrix(d)),data,guard));br=min(init,initial_rank);S=matrix(d).copy() if initial_rank<init else np.zeros((n,DIM));accepted=int(initial_rank<init)
    for _ in range(steps):
        opt.zero_grad();MP=L@(R-P@(P.T@R)).T;val=objective(MP,data,guard);val.backward();opt.step()
        with torch.no_grad():
            R-=P@(P.T@R);MP=L@R.T;L*=min(1.,trust/max(float(torch.linalg.vector_norm(MP)),1e-30));MP=L@R.T
            v=float(objective(MP,data,guard))
            if v<br:br=v;S=MP.numpy().copy();accepted+=1
    if accepted:
        U,s,V=np.linalg.svd(S,full_matrices=False);k=min(d.rank,int((s>1e-12).sum()));d=Receiver(U[:,:k]*s[:k],V[:k].T)
    else:d=Receiver.zero(n)
    if d.norm>trust+1e-9 or np.linalg.norm(matrix(d)@P.numpy())>1e-8:raise RuntimeError('trust/protection')
    return d,dict(rows=len(rows),before=init,full=best,rank=br,norm=d.norm,accepted=accepted)
