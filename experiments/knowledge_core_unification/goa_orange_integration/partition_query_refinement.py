"""Detached producer/receiver scalar prefix refinement under exact pair certificates."""
from dataclasses import dataclass,field
import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_score_bounds import bound_partition_scores,ratio_bounds_fast

@dataclass(frozen=True)
class PartitionQueryRefinement:
    lower:tuple
    upper:tuple
    winner:int|None
    possible:tuple
    logical_bits:int
    records:bytes
    rounds:int
    bound_evaluations:int
    reference_checks:int
    policy:str
    execution_permitted:bool=field(default=False,init=False)

def _mid(lo,hi):return lo+(hi-lo)*.5

def choose_query_slots(model,targets,lower,upper,known,bounds,*,policy,quota):
    lo=np.asarray(lower,dtype=float);hi=np.asarray(upper,dtype=float);known=np.asarray(known,dtype=bool);y=np.asarray(targets,dtype=float)
    D=model.dimension;eligible=np.flatnonzero(known&(_mid(lo,hi)>lo)&(_mid(lo,hi)<hi));width=hi-lo
    if quota<1 or not len(eligible):return ()
    priority=width.copy()
    if policy!='uniform':
        q=np.asarray(model.coefficients);w=q[:D];P=q[D:].reshape(D,D)
        pl=np.asarray(bounds.pair_lower);ph=np.asarray(bounds.pair_upper);pairs=[]
        for i in bounds.pair_possible:
            for j in range(len(y)):
                if i!=j and pl[i,j]<=0.<=ph[i,j]:pairs.append((i,j))
        if pairs:
            i,j=np.array(pairs).T
            linear=np.abs(-2*(y[i]-y[j])*w)
            if policy=='sensitivity':
                v=((y[i]**2-y[j]**2)@P.T)
                logslo=np.r_[lo[:-1],0.];logshi=np.r_[hi[:-1],0.]
                _,gmax=ratio_bounds_fast(logslo,logshi,np.eye(D))
                l,h=ratio_bounds_fast(logslo,logshi,v)
                extra=np.maximum(abs(v-l[:,None]),abs(v-h[:,None]))*gmax[None]
                extra[:,-1]=0. # reference logit fixed
                linear=linear+extra
            weight=linear.max(axis=0)
            if weight.max()>0:priority=width*weight
    indices=eligible[np.argsort(-priority[eligible],kind='stable')[:min(quota,len(eligible))]]
    return tuple(map(int,indices))

def replay_query_refinement(lower,upper,records):
    lo=np.array(lower,dtype=float,copy=True);hi=np.array(upper,dtype=float,copy=True)
    if lo.ndim!=1 or hi.shape!=lo.shape or not 1<=len(lo)<=32 or not np.isfinite(np.r_[lo,hi]).all()or (lo>hi).any()or type(records)is not bytes:
        raise ValueError('canonical finite source prefix')
    for record in records:
        i=record>>1;bit=record&1
        if i>=len(lo):raise ValueError('invalid prefix coordinate')
        m=_mid(lo[i],hi[i])
        if not lo[i]<m<hi[i]:raise ValueError('saturated prefix coordinate')
        if bit:lo[i]=m
        else:hi[i]=m
    return tuple(map(float,lo)),tuple(map(float,hi))

def refine_partition_query(model,targets,lower,upper,observations,*,budget_bits,policy='uniform',round_width=4):
    if type(model)is not PartitionLocalMetric or type(budget_bits)is not int or not 0<=budget_bits<=4096 or policy not in ('uniform','linear','sensitivity')or type(round_width)is not int or not 1<=round_width<=32:
        raise ValueError('bounded explicit source refinement policy')
    lo=np.array(lower,dtype=float,copy=True);hi=np.array(upper,dtype=float,copy=True);x=np.asarray(observations,dtype=float)
    if lo.shape!=(model.dimension,)or hi.shape!=lo.shape or x.shape!=lo.shape or not np.isfinite(np.r_[lo,hi]).all()or(lo>hi).any()or np.isinf(x).any():raise ValueError('bounded actual producer/receiver prefix')
    known=np.isfinite(x)
    if ((x[known]<lo[known])|(x[known]>hi[known])).any():raise ValueError('actual observed producer point outside admitted prefix')
    b=bound_partition_scores(model,lo,hi,targets);evals=1;checks=b.reference_checks;records=bytearray();rounds=0
    while b.pair_winner is None and len(records)<budget_bits:
        ids=choose_query_slots(model,targets,lo,hi,known,b,policy=policy,quota=min(round_width,budget_bits-len(records)))
        if not ids:break
        # The complete slot list is fixed before any new actual child is read.
        for i in ids:
            m=_mid(lo[i],hi[i]);bit=int(x[i]>m);records.append(i*2+bit)
            if bit:lo[i]=m
            else:hi[i]=m
        rounds+=1;b=bound_partition_scores(model,lo,hi,targets);evals+=1;checks+=b.reference_checks
    return PartitionQueryRefinement(tuple(map(float,lo)),tuple(map(float,hi)),b.pair_winner,b.pair_possible,len(records),bytes(records),rounds,evals,checks,policy)
