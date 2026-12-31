"""Detached local population math only; no native admission changes."""
import torch
import torch.nn.functional as F

def native_outer(raw,c=None):
    n=raw.norm()
    if n<=1e-6:return raw if c is None else c
    u=raw/n
    return u if c is None else (c-u*(u@c))/n

def f_norm(raw,c=None):
    n=raw.norm();den=n.clamp_min(1e-12);u=raw/den
    if c is None:return u
    return (c-u*(u@c))/den if n>1e-12 else c/den

def normalize(raw,first,c=None):
    v=f_norm(raw) if first else raw
    if c is None:return native_outer(v)
    q=native_outer(v,c);return f_norm(raw,q) if first else q

def validate(x,src,ff,sp,ticks,E,T):
    if (x.ndim!=2 or src.shape!=x.shape or src.dtype not in (torch.int32,torch.int64) or ff.ndim!=3 or ff.shape[0]!=len(x) or ff.shape[-1]!=64 or sp.shape!=(len(x),ff.shape[1],x.shape[1]) or tuple(E.shape)!=(x.shape[1],T.shape[0]) or T.shape[1]!=128 or len(ticks)!=len(x) or len(ticks)==0 or any(type(t) is not int for t in ticks) or any(b<=a for a,b in zip(ticks,ticks[1:]))):raise ValueError('ordered real packet')
    z=ff.shape[1];ix=src.long().clamp(0,z-1);legal=(src>=-2)&(src<z);fired=(sp>0).any(-1).gather(1,ix)
    if not bool(legal.all()&((src<0)|fired).all()&(x>=0).all()&torch.isfinite(x).all()&torch.isfinite(ff).all()&torch.isfinite(sp).all()&torch.isfinite(E).all()&torch.isfinite(T).all()):raise ValueError('invalid same-tick source')

@torch.no_grad()
def source_clock(x,src,ff,sp,ticks,E,T,credit):
    validate(x,src,ff,sp,ticks,E,T);w=T.shape[1]//2;raw=T.new_zeros(2,w);cache=[];ids=torch.arange(ff.shape[1]*64,device=x.device).reshape(ff.shape[1],64)%len(E);B=E[ids];X=x.new_zeros(x.shape);DE=torch.zeros_like(E);DT=torch.zeros_like(T)
    for i,t in enumerate(ticks):
        active=(src[i]>=0).nonzero().flatten()
        if not len(active):continue
        zones=src[i,active].long();pre=(ff[i,:,:,None]*B).sum(1);m=x[i,active];bound=(m[:,None]*E[active]*pre[zones]).sum(0);code=bound@T[:,:w];f=1./(1+t-ticks[0]);raw[0]+=code*f;raw[1]+=code*(1-f);cache.append((i,active,zones,pre,m,bound,f))
    value=normalize(raw.flatten(),True);g=normalize(raw.flatten(),True,credit).reshape(2,w)
    for i,active,zones,pre,m,bound,f in cache:
        dc=f*g[0]+(1-f)*g[1];db=T[:,:w]@dc;DT[:,:w]+=torch.outer(bound,dc);X[i,active]=(E[active]*pre[zones])@db;DE.index_add_(0,active,m[:,None]*pre[zones]*db);dpre=torch.zeros_like(pre).index_add_(0,zones,m[:,None]*E[active]*db);DE.index_add_(0,ids.flatten(),(ff[i,:,:,None]*dpre[:,None,:]).reshape(-1,E.shape[1]))
    return value,(X,DE,DT)

@torch.no_grad()
def population(x,src,ff,sp,ticks,E,T,credit,bins,first):
    validate(x,src,ff,sp,ticks,E,T);live=(src>=0).any(1);p=torch.where(live[:,None],x,0.);vb=F.adaptive_avg_pool1d((p@E).T[None],bins)[0].T;raw=vb.mean(0)@T;value=normalize(raw,first);g=normalize(raw,first,credit);lat=g.expand(bins,-1)/bins;v=lat@T.T;vt=torch.zeros(len(x),E.shape[1],dtype=x.dtype,device=x.device)
    for i,row in enumerate(v):
        a=(i*len(x))//bins;b=((i+1)*len(x)+bins-1)//bins;vt[a:b]+=row/(b-a)
    return value,((vt@E.T)*live[:,None],p.T@vt,vb.T@lat)
