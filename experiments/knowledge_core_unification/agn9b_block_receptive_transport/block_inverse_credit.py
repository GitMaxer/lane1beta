"""FIT-only nonlinear inverse credit: exact comparator threshold -> contact target.
Use observed role/sister contrasts, actual past noise, preserve context signs.
No target tokens, future innovation, native threshold changes or writes.
"""
import numpy as np,torch
from receptor import Receiver,DIM,MAX_RESIDUAL
from consolidation import metabolic_budget,matrix
from eligibility import truncated_delta
from receptive_transport import physical_to_rank
from block_receptive_transport import block_rank

def inverse_threshold(predict,lo,hi,target,sign,valid,iterations=22):
    lo=np.asarray(lo,float).copy();hi=np.asarray(hi,float).copy();target=np.asarray(target,float);sign=np.asarray(sign,float);valid=np.asarray(valid,bool)
    ml,mh=predict(lo),predict(hi)
    valid=valid&(sign!=0)&(ml<=mh+2e-4)&(np.where(sign>0,mh,-ml)>=abs(target))
    # If monotone and one endpoint already satisfies the inequality, the
    # limiting bound is that endpoint (no need to push farther).
    for _ in range(iterations):
        mid=(lo+hi)*.5;m=predict(mid);left=m<target;lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    return (lo+hi)*.5,valid

def pack_rows(rows,n):
    if not rows:return None
    e=len(rows);q=np.zeros((e,n,3));qopen=np.zeros((e,n,4));f=[];d=[];g=[];coef=[];y=[];sign=[];weight=[];opened=[];state=[];perm=[];block=[]
    for i,r in enumerate(rows):
        Q=r['basis'];q[i,:,:Q.shape[1]]=Q
        f.append(r['feature']);d.append(r['direction']);g.append(r['base']);coef.append(r['coef']);y.append(r['target']);sign.append(r['sign']);weight.append(r['weight'])
        op=np.asarray(r['opened'],bool);opened.append(op);state.append(r['state_weight']);perm.append(physical_to_rank(r['state_weight'],'rank'));block.append(block_rank(r['state_weight'],r['groups'],'block'))
        if np.any(op):
            X=np.column_stack([np.ones(n)/np.sqrt(n),Q])[op]
            U,S,_=np.linalg.svd(X,full_matrices=False);rk=int((S>1e-10*max(1.,S[0])).sum());qopen[i,op,:rk]=U[:,:rk]
    return tuple(torch.as_tensor(x,dtype=torch.float64) for x in (np.stack(f),q,np.stack(d),np.stack(g),np.asarray(coef)[:,None],np.stack(y),np.stack(sign),np.stack(weight),np.stack(opened),np.stack(state),qopen,np.stack(perm),np.stack(block)))

def geometry(M,data,policy="block"):
    f,Q,d,g,c,target,sign,w,opened,state,U,perm,block=data
    x=f@M.T;
    if policy=='rank':x=torch.gather(x,1,perm.long())
    elif policy=='block':x=torch.gather(x,1,block.long())
    elif policy!='static':raise ValueError('transport policy')
    x=x-x.mean(dim=1,keepdim=True);x=x-torch.bmm(Q,torch.bmm(Q.transpose(1,2),x[:,:,None]))[:,:,0]
    nr=torch.linalg.vector_norm(x,dim=1,keepdim=True);x=x*torch.clamp(MAX_RESIDUAL/nr.clamp_min(1e-30),max=1.)
    v=d+x;v=v/torch.linalg.vector_norm(v,dim=1,keepdim=True).clamp_min(1e-30)
    return g+c*v

def objective(M,data,ridge=.001,policy="block"):
    f,Q,d,g,c,target,sgn,w,*_=data;y=geometry(M,data,policy)
    miss=torch.relu((target-y)*sgn)*w
    invalid=torch.relu(-y)+torch.relu(y-8.)
    return .5*(miss.square().sum()+10.*invalid.square().sum())/max(1.,float((w>0).sum()))+.5*ridge*M.square().sum()

def fit(rows,protect,n,ready,steps=100,policy="block"):
    data=pack_rows(rows,n);cap=metabolic_budget(ready)
    if data is None or not cap['rank']:return Receiver.zero(n),dict(rows=len(rows),before=0.,full=0.,rank=0.,norm=0.,accepted=0)
    P=torch.as_tensor(np.asarray(protect,float).reshape(DIM,-1),dtype=torch.float64);trust=.4*min(1.,ready/.25)
    M=torch.zeros((n,DIM),dtype=torch.float64,requires_grad=True);opt=torch.optim.Adam([M],lr=.008)
    init=float(objective(M,data,policy=policy).detach());best=init;B=M.detach().clone()
    for _ in range(steps):
        opt.zero_grad();loss=objective(M,data,policy=policy);loss.backward();opt.step()
        with torch.no_grad():
            M-=M@P@P.T;M*=min(1.,trust/max(float(torch.linalg.vector_norm(M)),1e-30))
            val=float(objective(M,data,policy=policy));
            if val<best:best=val;B=M.detach().clone()
    d,_=truncated_delta(B.numpy(),P.T.numpy(),ready,rank=min(2,cap['rank']),cap=.4)
    if d.rank==0:return d,dict(rows=len(rows),before=init,full=best,rank=init,norm=0.,accepted=0)
    d=d.scaled(min(1.,float(torch.linalg.vector_norm(B))/max(d.norm,1e-30)))
    # Optimize native rank <=2 directly, not just truncate a dense optimum.
    L=torch.tensor(d.left.copy(),requires_grad=True);R=torch.tensor(d.right.copy(),requires_grad=True);opt=torch.optim.Adam([L,R],lr=.003)
    initial_rank=float(objective(torch.as_tensor(matrix(d)),data,policy=policy));br=min(init,initial_rank);S=matrix(d).copy() if initial_rank<init else np.zeros((n,DIM));accepted=int(initial_rank<init)
    for _ in range(steps):
        opt.zero_grad();MP=L@(R-P@(P.T@R)).T;val=objective(MP,data,policy=policy);val.backward();opt.step()
        with torch.no_grad():
            R-=P@(P.T@R);MP=L@R.T;L*=min(1.,trust/max(float(torch.linalg.vector_norm(MP)),1e-30));MP=L@R.T
            v=float(objective(MP,data,policy=policy))
            if v<br:br=v;S=MP.numpy().copy();accepted+=1
    if accepted:
        U,s,V=np.linalg.svd(S,full_matrices=False);k=min(d.rank,int((s>1e-12).sum()));d=Receiver(U[:,:k]*s[:k],V[:k].T)
    else:d=Receiver.zero(n)
    if d.norm>trust+1e-9 or np.linalg.norm(matrix(d)@P.numpy())>1e-8:raise RuntimeError('trust/protection')
    return d,dict(rows=len(rows),before=init,full=best,rank=br,norm=d.norm,accepted=accepted)
