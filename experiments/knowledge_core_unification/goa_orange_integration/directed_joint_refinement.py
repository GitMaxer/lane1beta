"""Joint dyadic reading under a full directed score."""
import struct
import numpy as np
from .contrastive_orientation import ContrastiveOrientation
from .directed_joint_bounds import bound_directed_joint,_lin
from .partition_joint_refinement import JointPrefixRefinement,_mid,replay_joint_prefix

def choose_directed_slots(model,lo,hi,yl,yh,known,b,*,policy,quota):
    d=model.dimension;n=len(yl);L=np.r_[lo,yl.ravel()];H=np.r_[hi,yh.ravel()];width=H-L
    ids=np.flatnonzero(np.asarray(known,dtype=bool)&(_mid(L,H)>L)&(_mid(L,H)<H))
    priority=width.copy()
    if policy!='uniform':
        c=np.asarray(model.coefficients);W=c[:d*d].reshape(d,d);p=c[d*d:];pl=np.asarray(b.pair_lower);ph=np.asarray(b.pair_upper)
        pairs=[(i,j)for i in b.pair_possible for j in range(n)if i!=j and pl[i,j]<=0<=ph[i,j]]
        pivot_mode=policy=='pivot_linear'
        if pivot_mode and b.pair_possible:
            pivot=min(b.pair_possible,key=lambda i:(b.ratio_upper[i],b.ratio_lower[i],i))
            rivals=sorted((j for j in range(n)if j!=pivot and ph[pivot,j]>=0),key=lambda j:(pl[j,pivot],-ph[pivot,j],j))[:2]
            if rivals:pairs=[(pivot,j)for j in rivals]
        if pairs:
            i,j=np.array(pairs).T
            a,z=_lin(yl[i]-yh[j],yh[i]-yl[j],W.T)
            der=2*np.maximum(abs(a),abs(z));qder=der.sum(axis=0)if pivot_mode else der.max(axis=0)
            a,z=_lin(lo,hi,W);tder=2*np.maximum(abs(p*yl-z),abs(p*yh-a));m=np.bincount(np.r_[i,j],minlength=n)
            tder*=m[:,None]if pivot_mode else (m[:,None]>0)
            sens=np.r_[qder,tder.ravel()]
            if sens.max()>0:priority=width*sens
    def order(v,p):return v[np.argsort(-p[v],kind='stable')]
    if policy=='pivot_linear':
        first=tuple(map(int,order(ids[priority[ids]>0],priority)[:quota]));rest=order(np.array([i for i in ids if i not in first],dtype=int),width)
        return first+tuple(map(int,rest[:max(0,quota-len(first))]))
    return tuple(map(int,order(ids,priority)[:quota]))

def refine_directed_joint(model,query_lower,query_upper,target_lower,target_upper,query_observed,target_observed,*,budget_bits,policy='uniform',round_width=8):
    if type(model)is not ContrastiveOrientation or type(budget_bits)is not int or not 0<=budget_bits<=4096 or policy not in ('uniform','linear','pivot_linear')or type(round_width)is not int or not 1<=round_width<=32:raise ValueError('bounded joint reading policy')
    D=model.dimension;lo=np.asarray(query_lower,dtype=float);hi=np.asarray(query_upper,dtype=float);yl=np.asarray(target_lower,dtype=float);yh=np.asarray(target_upper,dtype=float);x=np.asarray(query_observed,dtype=float);y=np.asarray(target_observed,dtype=float)
    if lo.shape!=(D,)or hi.shape!=lo.shape or x.shape!=lo.shape or yl.ndim!=2 or yl.shape!=yh.shape or yl.shape!=y.shape or yl.shape[1]!=D or not 1<=len(y)<=64:raise ValueError('bounded joint observation inventory')
    L=np.r_[lo,yl.ravel()];H=np.r_[hi,yh.ravel()];actual=np.r_[x,y.ravel()];known=np.isfinite(actual)
    if np.isinf(actual).any()or not np.isfinite(np.r_[L,H]).all()or (L>H).any()or ((actual[known]<L[known])|(actual[known]>H[known])).any():raise ValueError('actual joint observation outside admitted prefix')
    def split():return L[:D],H[:D],L[D:].reshape(y.shape),H[D:].reshape(y.shape)
    b=bound_directed_joint(model,*split());evals=1;checks=b.reference_checks;records=bytearray();rounds=0;qbits=0;bits=0
    while b.pair_winner is None and bits<budget_bits:
        ids=choose_directed_slots(model,*split(),known,b,policy=policy,quota=min(round_width,budget_bits-bits))
        if not ids:break
        for i in ids:
            m=_mid(L[i],H[i]);bit=int(actual[i]>m);records.extend(struct.pack('!H',i*2+bit));bits+=1;qbits+=int(i<D)
            if bit:L[i]=m
            else:H[i]=m
        rounds+=1;b=bound_directed_joint(model,*split());evals+=1;checks+=b.reference_checks
    a,c,d,e=split()
    return JointPrefixRefinement(tuple(map(float,a)),tuple(map(float,c)),tuple(tuple(map(float,z))for z in d),tuple(tuple(map(float,z))for z in e),
        b.pair_winner,b.pair_possible,bits,qbits,bits-qbits,bytes(records),rounds,evals,checks,policy)
