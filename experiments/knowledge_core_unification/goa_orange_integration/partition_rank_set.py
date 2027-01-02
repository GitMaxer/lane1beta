"""Detached rank-threshold set proof using shared local query/target gap bounds."""
from dataclasses import dataclass,field
import numpy as np
from .candidate_set_calibration import CandidateSetCalibration
from .interval_candidate_set import lift_candidate_set
from .partition_joint_bounds import bound_partition_joint,_square_range,_bilinear_range
from .partition_score_bounds import DecimalRatioReference

@dataclass(frozen=True)
class SharedPartitionRankSet:
    status:str
    possible:tuple
    guaranteed:tuple
    exact_numeric_set:bool
    independent_possible:tuple
    independent_guaranteed:tuple
    independent_exact:bool
    extra_exclusions:int
    extra_guarantees:int
    reference_checks:int
    reference_refused:int
    calibration_sha:str
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

class _JointPairReference:
    """Same G145 coefficient/linear intervals with directed ideal replay."""
    def __init__(self,model,lo,hi,yl,yh):
        self.lo=np.asarray(lo,dtype=float);self.hi=np.asarray(hi,dtype=float);self.yl=np.asarray(yl,dtype=float);self.yh=np.asarray(yh,dtype=float)
        self.D=model.dimension;D=self.D;q=np.asarray(model.coefficients);self.w=q[:D];P=q[D:].reshape(D,D)
        a,b=_square_range(self.yl,self.yh);self.vl=a@P.T;self.vh=b@P.T
        scale=max(1.,float(abs(self.vl).max()),float(abs(self.vh).max()),2*abs(self.w).max()*max(abs(self.lo).max(),abs(self.hi).max())*max(abs(self.yl).max(),abs(self.yh).max())*D)
        self.pad=(2e-10+128*np.finfo(float).eps*(D+max(abs(self.lo).max(),abs(self.hi).max())))*scale
        self.ref=DecimalRatioReference(np.r_[self.lo[:-1],0.],np.r_[self.hi[:-1],0.]);self.memo={}
    def gap(self,i,j):
        k=(i,j)
        if k not in self.memo:
            a,_=self.ref.bounds(self.vl[i]-self.vh[j]);_,b=self.ref.bounds(self.vh[i]-self.vl[j])
            l,h=_bilinear_range(self.lo,self.hi,self.yl[i]-self.yh[j],self.yh[i]-self.yl[j],self.w)
            self.memo[k]=(float(np.nextafter((a+l-2*self.pad)/self.D,-np.inf)),float(np.nextafter((b+h+2*self.pad)/self.D,np.inf)))
        return self.memo[k]

def lift_shared_partition_rank_set(model,calibration,*,candidates,query_lower,query_upper,target_lower,target_upper):
    if (type(calibration)is not CandidateSetCalibration or calibration.mode!='rank'or type(candidates)is not tuple or not 1<=len(candidates)<=64 or
        any(type(c)is not str or not 1<=len(c)<=256 for c in candidates)or len(set(candidates))!=len(candidates)or len(target_lower)!=len(candidates)):
        raise ValueError('explicit bounded calibrated rank inventory')
    z=bound_partition_joint(model,query_lower,query_upper,target_lower,target_upper,verify_pair=False)
    base=lift_candidate_set(calibration,candidates=candidates,lower=z.ratio_lower,upper=z.ratio_upper)
    if calibration.threshold is None:
        return SharedPartitionRankSet(base.status,base.possible,base.guaranteed_numeric_inclusion,base.exact_numeric_set,base.possible,base.guaranteed_numeric_inclusion,base.exact_numeric_set,0,0,0,0,calibration.identity_sha)
    k=int(calibration.threshold);n=len(candidates);lower=np.asarray(z.pair_lower);upper=np.asarray(z.pair_upper)
    always=(lower>0.);maybe=(upper>0.);np.fill_diagonal(always,False);np.fill_diagonal(maybe,False)
    possible=set(base.possible);certain=set(base.guaranteed_numeric_inclusion)
    proposed_ex=[i for i,c in enumerate(candidates)if c in possible and always[i].sum()>=k]
    proposed_gu=[i for i,c in enumerate(candidates)if c not in certain and maybe[i].sum()<k]
    ref=None
    if proposed_ex or proposed_gu:ref=_JointPairReference(model,query_lower,query_upper,target_lower,target_upper)
    extra_ex=extra_gu=refused=0
    for i in proposed_ex:
        ids=sorted(np.flatnonzero(always[i]),key=lambda j:(-lower[i,j],j));count=0
        for j in ids:
            if ref.gap(i,int(j))[0]>0.:count+=1
            if count>=k:break
        if count>=k:possible.discard(candidates[i]);extra_ex+=1
        else:refused+=1
    for i in proposed_gu:
        need=max(0,n-k);ids=sorted((j for j in range(n)if j!=i and not maybe[i,j]),key=lambda j:(upper[i,j],j));count=0
        if need:
            for j in ids:
                if ref.gap(i,int(j))[1]<=0.:count+=1
                if count>=need:break
        if count>=need:certain.add(candidates[i]);extra_gu+=1
        else:refused+=1
    if not certain<=possible:
        return SharedPartitionRankSet('pair_reference_conflict_refused',base.possible,base.guaranteed_numeric_inclusion,base.exact_numeric_set,base.possible,base.guaranteed_numeric_inclusion,base.exact_numeric_set,0,0,len(ref.memo)if ref else 0,refused+1,calibration.identity_sha)
    p=tuple(c for c in candidates if c in possible);g=tuple(c for c in candidates if c in certain)
    return SharedPartitionRankSet('exact_numeric_set_only'if p==g else'bounded_numeric_candidate_set',p,g,p==g,base.possible,base.guaranteed_numeric_inclusion,
        base.exact_numeric_set,extra_ex,extra_gu,len(ref.memo)if ref else 0,refused,calibration.identity_sha)
