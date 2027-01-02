"""Detached joint query/target prefix refinement, safe current numeric pair proof."""
from dataclasses import dataclass,field
import struct
import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_bounds import bound_partition_joint,_square_range
from .partition_score_bounds import ratio_bounds_fast

@dataclass(frozen=True)
class JointPrefixRefinement:
    query_lower:tuple
    query_upper:tuple
    target_lower:tuple
    target_upper:tuple
    winner:int|None
    possible:tuple
    logical_bits:int
    query_bits:int
    target_bits:int
    records:bytes
    rounds:int
    bound_evaluations:int
    reference_checks:int
    policy:str
    execution_permitted:bool=field(default=False,init=False)

def _mid(lo,hi):return lo+(hi-lo)*.5

def choose_joint_slots(model,lo,hi,yl,yh,known,b,*,policy,quota):
    D=model.dimension;n=len(yl)
    L=np.r_[lo,yl.ravel()];H=np.r_[hi,yh.ravel()];width=H-L
    mask=np.asarray(known,dtype=bool)&(_mid(L,H)>L)&(_mid(L,H)<H)
    ids=np.flatnonzero(mask)
    if quota<1 or not len(ids):return ()
    def order(v,p):return v[np.argsort(-p[v],kind='stable')]
    if policy=='balanced':
        left=order(ids[ids<D],width)[:quota//2];right=order(ids[ids>=D],width)[:quota-quota//2]
        first=tuple(map(int,np.r_[left,right]));rest=order(np.array([i for i in ids if i not in first],dtype=int),width)
        return first+tuple(map(int,rest[:max(0,quota-len(first))]))
    priority=width.copy()
    if policy in ('linear','sensitivity','pivot_linear','pivot_context'):
        q=np.asarray(model.coefficients);w=q[:D];P=q[D:].reshape(D,D)
        pl=np.asarray(b.pair_lower);ph=np.asarray(b.pair_upper)
        pairs=[(i,j)for i in b.pair_possible for j in range(n)if i!=j and pl[i,j]<=0.<=ph[i,j]]
        pivot_mode=policy in ('pivot_linear','pivot_context')
        if pivot_mode and b.pair_possible:
            pivot=min(b.pair_possible,key=lambda i:(b.ratio_upper[i],b.ratio_lower[i],i))
            rivals=sorted((j for j in range(n)if j!=pivot and ph[pivot,j]>=0.),key=lambda j:(pl[j,pivot],-ph[pivot,j],j))[:2]
            if rivals:pairs=[(pivot,j)for j in rivals]
        if pairs:
            i,j=np.array(pairs).T
            dl=yl[i]-yh[j];dh=yh[i]-yl[j]
            linear=2*abs(w)*np.maximum(abs(dl),abs(dh))
            Lz=np.r_[lo[:-1],0.];Hz=np.r_[hi[:-1],0.]
            _,pmax=ratio_bounds_fast(Lz,Hz,P.T)
            if policy in ('sensitivity','pivot_context'):
                y2l,y2h=_square_range(yl,yh);vl=(y2l[i]-y2h[j])@P.T;vh=(y2h[i]-y2l[j])@P.T
                _,gmax=ratio_bounds_fast(Lz,Hz,np.eye(D));rl,_=ratio_bounds_fast(Lz,Hz,vl);_,rh=ratio_bounds_fast(Lz,Hz,vh)
                extra=np.maximum(abs(vl-rh[:,None]),abs(vh-rl[:,None]))*gmax[None]
                extra[:,-1]=0.;linear=linear+extra
            qder=linear.sum(axis=0)if pivot_mode else linear.max(axis=0)
            tder=2*pmax[None]*np.maximum(abs(yl),abs(yh))+2*abs(w)[None]*np.maximum(abs(lo),abs(hi))[None]
            involved=set(map(int,np.r_[i,j]));tder[[k for k in range(n)if k not in involved]]=0.
            if pivot_mode:
                multiplicity=np.bincount(np.r_[i,j],minlength=n)
                tder*=multiplicity[:,None]
            sens=np.r_[qder,tder.ravel()]
            if sens.max()>0:priority=width*sens
    if policy in ('pivot_linear','pivot_context'):
        positive=order(ids[priority[ids]>0.],priority)[:quota]
        first=tuple(map(int,positive));rest=order(np.array([i for i in ids if i not in first],dtype=int),width)
        return first+tuple(map(int,rest[:max(0,quota-len(first))]))
    return tuple(map(int,order(ids,priority)[:quota]))

def replay_joint_prefix(query_lower,query_upper,target_lower,target_upper,records):
    lo=np.asarray(query_lower,dtype=float);hi=np.asarray(query_upper,dtype=float);yl=np.asarray(target_lower,dtype=float);yh=np.asarray(target_upper,dtype=float)
    if lo.ndim!=1 or hi.shape!=lo.shape or yl.ndim!=2 or yl.shape!=yh.shape or yl.shape[1]!=len(lo)or type(records)is not bytes or len(records)%2:raise ValueError('canonical finite joint prefix')
    L=np.r_[lo,yl.ravel()];H=np.r_[hi,yh.ravel()]
    if not np.isfinite(np.r_[L,H]).all()or (L>H).any():raise ValueError('finite ordered joint prefix')
    for (record,)in struct.iter_unpack('!H',records):
        i=record>>1;bit=record&1
        if i>=len(L):raise ValueError('invalid joint prefix slot')
        m=_mid(L[i],H[i])
        if not L[i]<m<H[i]:raise ValueError('saturated joint prefix slot')
        if bit:L[i]=m
        else:H[i]=m
    D=len(lo);return tuple(map(float,L[:D])),tuple(map(float,H[:D])),tuple(tuple(map(float,z))for z in L[D:].reshape(yl.shape)),tuple(tuple(map(float,z))for z in H[D:].reshape(yh.shape))

def refine_partition_joint(model,query_lower,query_upper,target_lower,target_upper,query_observed,target_observed,*,budget_bits,policy='uniform',round_width=8):
    if type(model)is not PartitionLocalMetric or type(budget_bits)is not int or not 0<=budget_bits<=4096 or policy not in ('uniform','balanced','linear','sensitivity','pivot_linear','pivot_context')or type(round_width)is not int or not 1<=round_width<=32:raise ValueError('bounded joint reading policy')
    D=model.dimension;lo=np.asarray(query_lower,dtype=float);hi=np.asarray(query_upper,dtype=float);yl=np.asarray(target_lower,dtype=float);yh=np.asarray(target_upper,dtype=float);x=np.asarray(query_observed,dtype=float);y=np.asarray(target_observed,dtype=float)
    if lo.shape!=(D,)or hi.shape!=lo.shape or x.shape!=lo.shape or yl.ndim!=2 or yl.shape!=yh.shape or yl.shape!=y.shape or yl.shape[1]!=D or not 1<=len(y)<=64:raise ValueError('bounded joint observation inventory')
    L=np.r_[lo,yl.ravel()];H=np.r_[hi,yh.ravel()];actual=np.r_[x,y.ravel()];known=np.isfinite(actual)
    if np.isinf(actual).any()or not np.isfinite(np.r_[L,H]).all()or (L>H).any()or ((actual[known]<L[known])|(actual[known]>H[known])).any():raise ValueError('actual joint observation outside admitted prefix')
    def split():return L[:D],H[:D],L[D:].reshape(y.shape),H[D:].reshape(y.shape)
    b=bound_partition_joint(model,*split());evals=1;checks=b.reference_checks;records=bytearray();rounds=0;qbits=0;bits=0
    while b.pair_winner is None and bits<budget_bits:
        ids=choose_joint_slots(model,*split(),known,b,policy=policy,quota=min(round_width,budget_bits-bits))
        if not ids:break
        for i in ids:
            m=_mid(L[i],H[i]);bit=int(actual[i]>m);records.extend(struct.pack('!H',i*2+bit));bits+=1;qbits+=int(i<D)
            if bit:L[i]=m
            else:H[i]=m
        rounds+=1;b=bound_partition_joint(model,*split());evals+=1;checks+=b.reference_checks
    a,c,d,e=split()
    return JointPrefixRefinement(tuple(map(float,a)),tuple(map(float,c)),tuple(tuple(map(float,z))for z in d),tuple(tuple(map(float,z))for z in e),
        b.pair_winner,b.pair_possible,bits,qbits,bits-qbits,bytes(records),rounds,evals,checks,policy)
